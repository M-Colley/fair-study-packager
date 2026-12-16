"""Deterministic PII scrubbing for diarized Whisper, noScribe, VTT, SRT, and text.

Scrubs direct and quasi-identifiers (emails, international phone numbers, URLs,
IBAN/ID tokens, UK and German postal codes, dates, speaker labels, and custom
participant lexicons) into consistent per-document pseudonyms.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_URL_RE = re.compile(r"\bhttps?://[^\s<>\"']+\b")
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){3,7}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,5}\)[\s.-]?|\d{2,5}[\s.-])"
    r"\d{3,4}[\s.-]?\d{3,5}(?!\w)"
)
_UK_POSTCODE_RE = re.compile(
    r"\b[A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2}\b",
    re.IGNORECASE,
)
_DE_POSTCODE_CITY_RE = re.compile(r"\b\d{5}\s+[A-ZÄÖÜ][a-zäöüß]{2,}\b")
_DATE_RE = re.compile(r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}[./]\d{1,2}[./]\d{2,4})\b")
_TIMECODE_LINE_RE = re.compile(
    r"^\s*\d{2}:\d{2}(?::\d{2})?[.,]\d{3}\s*-->\s*\d{2}:\d{2}(?::\d{2})?[.,]\d{3}"
)


@dataclass(frozen=True)
class TranscriptRedactionSummary:
    """Counts of scrubbed PII categories across one transcript document."""

    emails_redacted: int
    phones_redacted: int
    urls_redacted: int
    ids_redacted: int
    locations_redacted: int
    dates_redacted: int
    names_pseudonymized: int
    speakers_pseudonymized: int

    @property
    def total_redactions(self) -> int:
        """Total PII replacements performed."""
        return (
            self.emails_redacted
            + self.phones_redacted
            + self.urls_redacted
            + self.ids_redacted
            + self.locations_redacted
            + self.dates_redacted
            + self.names_pseudonymized
            + self.speakers_pseudonymized
        )

    def to_dict(self) -> dict[str, int]:
        """Serialize summary counts to a dictionary."""
        return {
            "emails_redacted": self.emails_redacted,
            "phones_redacted": self.phones_redacted,
            "urls_redacted": self.urls_redacted,
            "ids_redacted": self.ids_redacted,
            "locations_redacted": self.locations_redacted,
            "dates_redacted": self.dates_redacted,
            "names_pseudonymized": self.names_pseudonymized,
            "speakers_pseudonymized": self.speakers_pseudonymized,
            "total_redactions": self.total_redactions,
        }


class TranscriptScrubber:
    """Consistent PII scrubber for text, VTT/SRT, and Whisper/noScribe JSON."""

    def __init__(
        self,
        *,
        known_names: Sequence[str] = (),
        custom_locations: Sequence[str] = (),
    ) -> None:
        cleaned_names = sorted(
            {n.strip() for n in known_names if n and n.strip()},
            key=len,
            reverse=True,
        )
        self._name_map: dict[str, str] = {}
        self._name_patterns: list[tuple[re.Pattern[str], str]] = []
        for idx, raw_name in enumerate(cleaned_names, start=1):
            token = f"[PERSON_{idx:02d}]"
            self._name_map[raw_name.lower()] = token
            pat = re.compile(rf"\b{re.escape(raw_name)}\b", re.IGNORECASE)
            self._name_patterns.append((pat, token))

        cleaned_locs = sorted(
            {loc.strip() for loc in custom_locations if loc and loc.strip()},
            key=len,
            reverse=True,
        )
        self._loc_patterns: list[re.Pattern[str]] = [
            re.compile(rf"\b{re.escape(loc)}\b", re.IGNORECASE) for loc in cleaned_locs
        ]
        self._speaker_map: dict[str, str] = {}

    def pseudonymize_speaker(self, speaker: str) -> tuple[str, bool]:
        """Map raw speaker labels to deterministic ``SPEAKER_XX`` tokens."""
        clean = speaker.strip()
        if not clean:
            return "SPEAKER_00", False
        if re.fullmatch(r"SPEAKER_\d{2,}", clean):
            return clean, False
        key = clean.lower()
        if key not in self._speaker_map:
            self._speaker_map[key] = f"SPEAKER_{len(self._speaker_map) + 1:02d}"
        return self._speaker_map[key], True

    def scrub_text(self, text: str) -> tuple[str, TranscriptRedactionSummary]:
        """Scrub PII tokens from plain text, WebVTT, or SRT subtitle text."""
        emails = phones = urls = ids = locs = dates = names = speakers = 0
        out_lines: list[str] = []

        for line in text.splitlines(keepends=True):
            # Preserve VTT/SRT timing lines intact without matching phone/date regexes
            if _TIMECODE_LINE_RE.match(line):
                out_lines.append(line)
                continue

            work = line
            work, c_url = _URL_RE.subn("[URL_REDACTED]", work)
            urls += c_url

            work, c_email = _EMAIL_RE.subn("[EMAIL_REDACTED]", work)
            emails += c_email

            work, c_iban = _IBAN_RE.subn("[ID_REDACTED]", work)
            ids += c_iban

            work, c_uk = _UK_POSTCODE_RE.subn("[LOCATION_REDACTED]", work)
            work, c_de = _DE_POSTCODE_CITY_RE.subn("[LOCATION_REDACTED]", work)
            locs += c_uk + c_de
            for loc_pat in self._loc_patterns:
                work, c_cloc = loc_pat.subn("[LOCATION_REDACTED]", work)
                locs += c_cloc

            work, c_date = _DATE_RE.subn("[DATE_REDACTED]", work)
            dates += c_date

            work, c_phone = _PHONE_RE.subn("[PHONE_REDACTED]", work)
            phones += c_phone

            # Pseudonymize leading speaker prefixes like "Alice:" or "<v Alice>"
            v_match = re.match(r"^(\s*<v\s+)([^>]+)(>.*)$", work, flags=re.DOTALL)
            if v_match:
                pseudo, changed = self.pseudonymize_speaker(v_match.group(2))
                if changed:
                    speakers += 1
                work = f"{v_match.group(1)}{pseudo}{v_match.group(3)}"

            for pat, token in self._name_patterns:
                work, c_name = pat.subn(token, work)
                names += c_name

            out_lines.append(work)

        summary = TranscriptRedactionSummary(
            emails_redacted=emails,
            phones_redacted=phones,
            urls_redacted=urls,
            ids_redacted=ids,
            locations_redacted=locs,
            dates_redacted=dates,
            names_pseudonymized=names,
            speakers_pseudonymized=speakers,
        )
        return "".join(out_lines), summary

    def scrub_diarized_json(
        self,
        transcript: Mapping[str, Any],
    ) -> tuple[dict[str, Any], TranscriptRedactionSummary]:
        """Scrub a Whisper or noScribe diarized JSON transcript structure."""
        emails = phones = urls = ids = locs = dates = names = speakers = 0
        result: dict[str, Any] = {}

        # Strip file-identifying top-level metadata keys while keeping language/duration
        forbidden_meta = {"audio_path", "source_file", "participant_name", "email"}
        for k, v in transcript.items():
            if k in forbidden_meta or k == "segments":
                continue
            if isinstance(v, str):
                clean_v, s_v = self.scrub_text(v)
                result[k] = clean_v
                emails += s_v.emails_redacted
                phones += s_v.phones_redacted
                urls += s_v.urls_redacted
                ids += s_v.ids_redacted
                locs += s_v.locations_redacted
                dates += s_v.dates_redacted
                names += s_v.names_pseudonymized
                speakers += s_v.speakers_pseudonymized
            else:
                result[k] = v

        raw_segments = transcript.get("segments", [])
        if not isinstance(raw_segments, Sequence):
            raise ValueError("transcript['segments'] must be a sequence")

        clean_segments: list[dict[str, Any]] = []
        for seg in raw_segments:
            if not isinstance(seg, Mapping):
                raise ValueError("Each transcript segment must be a mapping")
            seg_out: dict[str, Any] = {}
            for sk, sv in seg.items():
                if sk == "speaker" and isinstance(sv, str):
                    pseudo, changed = self.pseudonymize_speaker(sv)
                    seg_out["speaker"] = pseudo
                    if changed:
                        speakers += 1
                elif sk == "text" and isinstance(sv, str):
                    clean_txt, s_txt = self.scrub_text(sv)
                    seg_out["text"] = clean_txt
                    emails += s_txt.emails_redacted
                    phones += s_txt.phones_redacted
                    urls += s_txt.urls_redacted
                    ids += s_txt.ids_redacted
                    locs += s_txt.locations_redacted
                    dates += s_txt.dates_redacted
                    names += s_txt.names_pseudonymized
                    speakers += s_txt.speakers_pseudonymized
                elif sk == "words" and isinstance(sv, Sequence):
                    clean_words: list[dict[str, Any]] = []
                    for w_item in sv:
                        if isinstance(w_item, Mapping):
                            w_copy = dict(w_item)
                            if "word" in w_copy and isinstance(w_copy["word"], str):
                                cw, sw = self.scrub_text(w_copy["word"])
                                w_copy["word"] = cw
                                names += sw.names_pseudonymized
                                emails += sw.emails_redacted
                            clean_words.append(w_copy)
                    seg_out["words"] = clean_words
                else:
                    seg_out[sk] = sv
            clean_segments.append(seg_out)

        result["segments"] = clean_segments
        if "text" in transcript and isinstance(transcript["text"], str):
            result["text"] = " ".join(
                str(s.get("text", "")).strip() for s in clean_segments
            ).strip()

        summary = TranscriptRedactionSummary(
            emails_redacted=emails,
            phones_redacted=phones,
            urls_redacted=urls,
            ids_redacted=ids,
            locations_redacted=locs,
            dates_redacted=dates,
            names_pseudonymized=names,
            speakers_pseudonymized=speakers,
        )
        return result, summary


def find_residual_text_pii(
    text: str,
    *,
    forbidden_terms: Sequence[str] = (),
) -> list[str]:
    """Scan text for unredacted emails, phone numbers, IBANs, or forbidden terms."""
    findings: list[str] = []
    for line in text.splitlines():
        if _TIMECODE_LINE_RE.match(line):
            continue
        if _EMAIL_RE.search(line):
            findings.append("residual_email")
        if _PHONE_RE.search(line):
            findings.append("residual_phone")
        if _IBAN_RE.search(line):
            findings.append("residual_iban")
        for term in forbidden_terms:
            clean = term.strip()
            if clean and re.search(rf"\b{re.escape(clean)}\b", line, re.IGNORECASE):
                findings.append(f"forbidden_term:{clean}")
    return sorted(set(findings))


def scrub_transcript_payload(
    content: str,
    *,
    format_hint: str = "txt",
    known_names: Sequence[str] = (),
    custom_locations: Sequence[str] = (),
) -> tuple[str, TranscriptRedactionSummary]:
    """Scrub a serialized ``.json``, ``.vtt``, ``.srt``, or ``.txt`` transcript."""
    scrubber = TranscriptScrubber(
        known_names=known_names,
        custom_locations=custom_locations,
    )
    fmt = format_hint.lower().lstrip(".")
    if fmt == "json":
        parsed = json.loads(content)
        if not isinstance(parsed, Mapping):
            raise ValueError("JSON transcript root must be an object")
        scrubbed_obj, summary = scrubber.scrub_diarized_json(parsed)
        return json.dumps(scrubbed_obj, indent=2, ensure_ascii=False) + "\n", summary
    return scrubber.scrub_text(content)
