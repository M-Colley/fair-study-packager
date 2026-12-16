"""FAIR study archive builder: RO-Crate 1.1, Frictionless Data Package, DataCite v4.5.

Enforces a strict pre-flight PII gate rejecting raw voice audio, unverified
video streams, direct-identifier tabular columns, and residual text PII before
emitting synchronized RO-Crate, Frictionless, DataCite, and SHA-256 manifests.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from .transcript_anonymizer import find_residual_text_pii
from .video_anonymizer import VideoRedactionReport

ArtifactKind = Literal[
    "kinematics",
    "telemetry",
    "psychometrics",
    "transcript",
    "video",
    "codebook",
]

_FORBIDDEN_AUDIO_EXTS: frozenset[str] = frozenset(
    {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".wma"}
)
_VIDEO_EXTS: frozenset[str] = frozenset({".mp4", ".mov", ".avi", ".mkv", ".webm"})
_TEXT_EXTS: frozenset[str] = frozenset(
    {".csv", ".tsv", ".json", ".txt", ".vtt", ".srt", ".md"}
)
_FORBIDDEN_PII_COLUMNS: frozenset[str] = frozenset(
    {
        "name",
        "full_name",
        "first_name",
        "last_name",
        "participant_name",
        "email",
        "e_mail",
        "phone",
        "phone_number",
        "telephone",
        "address",
        "street",
        "dob",
        "birth_date",
        "date_of_birth",
        "ip_address",
        "ssn",
        "iban",
        "matriculation_id",
    }
)

_SPDX_URLS: dict[str, str] = {
    "CC-BY-4.0": "https://spdx.org/licenses/CC-BY-4.0.html",
    "CC0-1.0": "https://spdx.org/licenses/CC0-1.0.html",
    "MIT": "https://spdx.org/licenses/MIT.html",
    "Apache-2.0": "https://spdx.org/licenses/Apache-2.0.html",
}


class RawPiiAuditError(ValueError):
    """Raised when pre-flight audit detects unredacted PII or raw biometric media."""


@dataclass(frozen=True)
class CreatorRecord:
    """Dataset author metadata for RO-Crate and DataCite v4.5."""

    name: str
    affiliation: str | None = None
    orcid: str | None = None


@dataclass(frozen=True)
class StudyMetadata:
    """Top-level bibliographic and license metadata for a FAIR study archive."""

    study_id: str
    title: str
    description: str
    creators: tuple[CreatorRecord, ...]
    publication_year: int = 2026
    license_spdx: str = "CC-BY-4.0"
    keywords: tuple[str, ...] = ()
    doi: str | None = None
    publisher: str = "Zenodo"

    def __post_init__(self) -> None:
        if not self.study_id.strip() or not self.title.strip():
            raise ValueError("study_id and title must be non-empty")
        if not self.creators:
            raise ValueError("creators must contain at least one CreatorRecord")
        if not 1900 <= int(self.publication_year) <= 2100:
            raise ValueError("publication_year must lie in [1900, 2100]")


@dataclass(frozen=True)
class StudyArtifactSpec:
    """Single data or documentation file to include in the FAIR package."""

    relative_path: str
    content: bytes | str | Path
    media_type: str = "text/csv"
    description: str = ""
    artifact_kind: ArtifactKind = "telemetry"
    redaction_report: VideoRedactionReport | None = None

    def normalized_relpath(self) -> str:
        """Validate and normalize relative POSIX path inside the archive."""
        raw = self.relative_path.replace("\\", "/").strip()
        if not raw or raw.startswith("/") or ":" in raw:
            raise RawPiiAuditError(
                f"Artifact path {self.relative_path!r} must be relative"
            )
        posix = PurePosixPath(raw)
        if ".." in posix.parts:
            raise RawPiiAuditError(
                f"Path traversal forbidden in {self.relative_path!r}"
            )
        return posix.as_posix()

    def read_bytes(self) -> bytes:
        """Resolve artifact payload as raw bytes."""
        if isinstance(self.content, bytes):
            return self.content
        if isinstance(self.content, Path):
            return self.content.read_bytes()
        return self.content.encode("utf-8")


@dataclass(frozen=True)
class PackageManifest:
    """Summary of an emitted FAIR study archive."""

    output_dir: Path
    zip_path: Path | None
    file_sha256: dict[str, str]
    ro_crate_path: Path
    datapackage_path: Path
    datacite_path: Path


def _infer_csv_frictionless_schema(
    csv_text: str, delimiter: str = ","
) -> dict[str, Any]:
    reader = csv.reader(io.StringIO(csv_text), delimiter=delimiter)
    rows = [r for r in reader if any(cell.strip() for cell in r)]
    if not rows:
        return {"fields": []}
    headers = [h.strip() for h in rows[0]]
    data_rows = rows[1:]
    fields: list[dict[str, str]] = []

    for col_idx, col_name in enumerate(headers):
        col_vals = [
            r[col_idx].strip()
            for r in data_rows
            if col_idx < len(r) and r[col_idx].strip() != ""
        ]
        inferred = "string"
        if col_vals:
            if all(v.lower() in {"true", "false"} for v in col_vals):
                inferred = "boolean"
            else:
                try:
                    for v in col_vals:
                        int(v)
                    inferred = "integer"
                except ValueError:
                    try:
                        for v in col_vals:
                            float(v)
                        inferred = "number"
                    except ValueError:
                        inferred = "string"
        fields.append({"name": col_name, "type": inferred})
    return {"fields": fields}


def _scan_json_keys_for_pii(node: Any, path_label: str) -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            norm_k = str(k).strip().lower()
            if norm_k in _FORBIDDEN_PII_COLUMNS:
                msg = f"Direct-identifier JSON key {k!r} forbidden in {path_label}"
                raise RawPiiAuditError(msg)
            _scan_json_keys_for_pii(v, path_label)
    elif isinstance(node, list):
        for item in node[:200]:
            _scan_json_keys_for_pii(item, path_label)


def audit_no_raw_pii(
    artifacts: Sequence[StudyArtifactSpec],
    *,
    forbidden_terms: Sequence[str] = (),
) -> None:
    """Enforce zero-raw-PII rules across all candidate study artifacts."""
    if not artifacts:
        raise ValueError("artifacts must contain at least one StudyArtifactSpec")

    seen_paths: set[str] = set()
    for art in artifacts:
        rel = art.normalized_relpath()
        if rel in seen_paths:
            raise ValueError(f"Duplicate artifact path {rel!r}")
        seen_paths.add(rel)

        ext = PurePosixPath(rel).suffix.lower()
        if ext in _FORBIDDEN_AUDIO_EXTS:
            msg = (
                f"Raw voice audio file {rel!r} is forbidden in FAIR open packages; "
                "include only PII-scrubbed transcripts"
            )
            raise RawPiiAuditError(msg)

        if ext in _VIDEO_EXTS:
            rep = art.redaction_report
            if rep is None or not rep.verified_zero_residual or not rep.audio_stripped:
                msg = (
                    f"Video artifact {rel!r} requires a VideoRedactionReport with "
                    "verified_zero_residual=True and audio_stripped=True"
                )
                raise RawPiiAuditError(msg)
            payload_sha = hashlib.sha256(art.read_bytes()).hexdigest()
            if rep.sha256_redacted and rep.sha256_redacted != payload_sha:
                msg = f"Video artifact {rel!r} SHA-256 does not match redaction report"
                raise RawPiiAuditError(msg)

        if ext in _TEXT_EXTS:
            text = art.read_bytes().decode("utf-8")
            if ext in {".csv", ".tsv"}:
                delim = "\t" if ext == ".tsv" else ","
                reader = csv.reader(io.StringIO(text), delimiter=delim)
                first_row = next(reader, [])
                bad_cols = [
                    c.strip()
                    for c in first_row
                    if c.strip().lower() in _FORBIDDEN_PII_COLUMNS
                ]
                if bad_cols:
                    msg = f"Direct-identifier column(s) {bad_cols} forbidden in {rel!r}"
                    raise RawPiiAuditError(msg)
            elif ext == ".json":
                parsed = json.loads(text)
                _scan_json_keys_for_pii(parsed, rel)

            residual = find_residual_text_pii(text, forbidden_terms=forbidden_terms)
            if residual:
                msg = f"Residual text PII {residual} detected in {rel!r}"
                raise RawPiiAuditError(msg)


def _build_ro_crate(
    metadata: StudyMetadata,
    file_entries: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    license_url = _SPDX_URLS.get(
        metadata.license_spdx,
        f"https://spdx.org/licenses/{metadata.license_spdx}.html",
    )
    creator_refs: list[dict[str, str]] = []
    creator_entities: list[dict[str, Any]] = []
    for idx, cr in enumerate(metadata.creators, start=1):
        cid = f"https://orcid.org/{cr.orcid}" if cr.orcid else f"#creator-{idx}"
        creator_refs.append({"@id": cid})
        ent: dict[str, Any] = {
            "@id": cid,
            "@type": "Person",
            "name": cr.name,
        }
        if cr.affiliation:
            ent["affiliation"] = cr.affiliation
        creator_entities.append(ent)

    root_dataset: dict[str, Any] = {
        "@id": "./",
        "@type": "Dataset",
        "identifier": metadata.doi or metadata.study_id,
        "name": metadata.title,
        "description": metadata.description,
        "datePublished": str(metadata.publication_year),
        "license": {"@id": license_url},
        "creator": creator_refs,
        "keywords": ", ".join(metadata.keywords),
        "hasPart": [{"@id": f["relpath"]} for f in file_entries],
    }

    graph: list[dict[str, Any]] = [
        {
            "@id": "ro-crate-metadata.json",
            "@type": "CreativeWork",
            "conformsTo": {"@id": "https://w3id.org/ro/crate/1.1"},
            "about": {"@id": "./"},
        },
        root_dataset,
        {
            "@id": license_url,
            "@type": "CreativeWork",
            "name": metadata.license_spdx,
        },
        *creator_entities,
    ]
    for f in file_entries:
        graph.append(
            {
                "@id": f["relpath"],
                "@type": "File",
                "name": PurePosixPath(f["relpath"]).name,
                "description": f["description"],
                "encodingFormat": f["media_type"],
                "contentSize": str(f["size_bytes"]),
                "sha256": f["sha256"],
            }
        )
    return {
        "@context": "https://w3id.org/ro/crate/1.1/context",
        "@graph": graph,
    }


def _build_frictionless_datapackage(
    metadata: StudyMetadata,
    file_entries: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    resources: list[dict[str, Any]] = []
    for idx, f in enumerate(file_entries, start=1):
        slug = (
            PurePosixPath(f["relpath"]).stem.lower().replace(" ", "-").replace("_", "-")
        )
        res: dict[str, Any] = {
            "name": f"{slug}-{idx}",
            "path": f["relpath"],
            "mediatype": f["media_type"],
            "bytes": f["size_bytes"],
            "hash": f"sha256:{f['sha256']}",
            "description": f["description"],
        }
        if f.get("schema") is not None:
            res["profile"] = "tabular-data-resource"
            res["schema"] = f["schema"]
        else:
            res["profile"] = "data-resource"
        resources.append(res)

    return {
        "profile": "data-package",
        "name": metadata.study_id.lower().replace("_", "-").replace(" ", "-"),
        "title": metadata.title,
        "description": metadata.description,
        "licenses": [
            {
                "name": metadata.license_spdx,
                "path": _SPDX_URLS.get(
                    metadata.license_spdx,
                    f"https://spdx.org/licenses/{metadata.license_spdx}.html",
                ),
            }
        ],
        "contributors": [
            {"title": c.name, "role": "author"} for c in metadata.creators
        ],
        "keywords": list(metadata.keywords),
        "resources": resources,
    }


def _build_datacite_v45(
    metadata: StudyMetadata,
    file_entries: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    creators_dc: list[dict[str, Any]] = []
    for c in metadata.creators:
        entry: dict[str, Any] = {"name": c.name, "nameType": "Personal"}
        if c.affiliation:
            entry["affiliations"] = [{"name": c.affiliation}]
        if c.orcid:
            entry["nameIdentifiers"] = [
                {
                    "nameIdentifier": f"https://orcid.org/{c.orcid}",
                    "nameIdentifierScheme": "ORCID",
                    "schemeUri": "https://orcid.org",
                }
            ]
        creators_dc.append(entry)

    total_bytes = sum(int(f["size_bytes"]) for f in file_entries)
    formats = sorted({str(f["media_type"]) for f in file_entries})
    identifiers = (
        [{"identifier": metadata.doi, "identifierType": "DOI"}]
        if metadata.doi
        else [{"identifier": metadata.study_id, "identifierType": "Local"}]
    )

    return {
        "schemaVersion": "http://datacite.org/schema/kernel-4",
        "identifiers": identifiers,
        "creators": creators_dc,
        "titles": [{"title": metadata.title}],
        "publisher": metadata.publisher,
        "publicationYear": metadata.publication_year,
        "types": {
            "resourceTypeGeneral": "Dataset",
            "resourceType": "De-identified Human-Subjects Empirical Study",
        },
        "subjects": [{"subject": kw} for kw in metadata.keywords],
        "rightsList": [
            {
                "rights": metadata.license_spdx,
                "rightsIdentifier": metadata.license_spdx,
                "rightsIdentifierScheme": "SPDX",
                "rightsUri": _SPDX_URLS.get(
                    metadata.license_spdx,
                    f"https://spdx.org/licenses/{metadata.license_spdx}.html",
                ),
            }
        ],
        "descriptions": [
            {
                "description": metadata.description,
                "descriptionType": "Abstract",
            }
        ],
        "sizes": [f"{len(file_entries)} files", f"{total_bytes} bytes"],
        "formats": formats,
    }


def build_fair_study_package(
    metadata: StudyMetadata,
    artifacts: Sequence[StudyArtifactSpec],
    output_dir: str | Path,
    *,
    create_zip: bool = False,
    forbidden_terms: Sequence[str] = (),
) -> PackageManifest:
    """Audit artifacts for zero PII and write a complete FAIR archive directory."""
    audit_no_raw_pii(artifacts, forbidden_terms=forbidden_terms)

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    file_entries: list[dict[str, Any]] = []
    checksums: dict[str, str] = {}

    for art in artifacts:
        rel = art.normalized_relpath()
        raw = art.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        dest = out_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
        checksums[rel] = digest

        ext = PurePosixPath(rel).suffix.lower()
        table_schema: dict[str, Any] | None = None
        if ext in {".csv", ".tsv"}:
            delim = "\t" if ext == ".tsv" else ","
            table_schema = _infer_csv_frictionless_schema(
                raw.decode("utf-8"), delimiter=delim
            )

        file_entries.append(
            {
                "relpath": rel,
                "size_bytes": len(raw),
                "sha256": digest,
                "media_type": art.media_type,
                "description": art.description or f"{art.artifact_kind} dataset file",
                "schema": table_schema,
            }
        )

    ro_crate_path = out_root / "ro-crate-metadata.json"
    datapackage_path = out_root / "datapackage.json"
    datacite_path = out_root / "datacite.json"

    for meta_path, payload in (
        (ro_crate_path, _build_ro_crate(metadata, file_entries)),
        (datapackage_path, _build_frictionless_datapackage(metadata, file_entries)),
        (datacite_path, _build_datacite_v45(metadata, file_entries)),
    ):
        encoded = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode(
            "utf-8"
        )
        meta_path.write_bytes(encoded)
        checksums[meta_path.name] = hashlib.sha256(encoded).hexdigest()

    sums_lines = [f"{sha}  {rel}" for rel, sha in sorted(checksums.items())]
    (out_root / "SHA256SUMS.txt").write_text(
        "\n".join(sums_lines) + "\n", encoding="utf-8"
    )

    zip_path: Path | None = None
    if create_zip:
        zip_path = out_root.with_suffix(".zip")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file_path in sorted(out_root.rglob("*")):
                if file_path.is_file():
                    arc = file_path.relative_to(out_root).as_posix()
                    zf.writestr(arc, file_path.read_bytes())

    return PackageManifest(
        output_dir=out_root,
        zip_path=zip_path,
        file_sha256=checksums,
        ro_crate_path=ro_crate_path,
        datapackage_path=datapackage_path,
        datacite_path=datacite_path,
    )


def verify_fair_study_package(
    package_dir: str | Path,
    *,
    forbidden_terms: Sequence[str] = (),
) -> dict[str, Any]:
    """Verify SHA-256 integrity, FAIR metadata files, and zero-PII compliance."""
    root = Path(package_dir)
    for required in (
        "ro-crate-metadata.json",
        "datapackage.json",
        "datacite.json",
        "SHA256SUMS.txt",
    ):
        if not (root / required).is_file():
            raise FileNotFoundError(f"Missing required FAIR metadata file {required}")

    ro_crate = json.loads((root / "ro-crate-metadata.json").read_text(encoding="utf-8"))
    datapackage = json.loads((root / "datapackage.json").read_text(encoding="utf-8"))
    datacite = json.loads((root / "datacite.json").read_text(encoding="utf-8"))

    if ro_crate.get("@context") != "https://w3id.org/ro/crate/1.1/context":
        raise ValueError("Invalid RO-Crate 1.1 @context")
    if datapackage.get("profile") != "data-package":
        raise ValueError("Invalid Frictionless datapackage profile")
    if datacite.get("schemaVersion") != "http://datacite.org/schema/kernel-4":
        raise ValueError("Invalid DataCite v4.5 schemaVersion")

    verified_count = 0
    for line in (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        clean = line.strip()
        if not clean:
            continue
        expected_sha, rel = clean.split("  ", 1)
        target = root / rel
        if not target.is_file():
            raise FileNotFoundError(f"Manifest entry {rel!r} missing on disk")
        actual_sha = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {rel!r}: {actual_sha} != {expected_sha}"
            )
        verified_count += 1

        ext = PurePosixPath(rel).suffix.lower()
        if ext in _FORBIDDEN_AUDIO_EXTS:
            raise RawPiiAuditError(f"Forbidden audio file {rel!r} in archive")
        if ext in _TEXT_EXTS and rel not in {
            "ro-crate-metadata.json",
            "datapackage.json",
            "datacite.json",
            "SHA256SUMS.txt",
        }:
            residual = find_residual_text_pii(
                target.read_text(encoding="utf-8"),
                forbidden_terms=forbidden_terms,
            )
            if residual:
                raise RawPiiAuditError(
                    f"Residual PII {residual} detected in packaged file {rel!r}"
                )

    return {
        "valid": True,
        "verified_files": verified_count,
        "title": datapackage.get("title"),
    }
