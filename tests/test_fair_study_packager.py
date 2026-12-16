"""Tests for video redaction, transcript scrubbing, and FAIR archive packaging."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from fair_study_packager import (
    BoundingBox,
    CallableFaceDetector,
    CreatorRecord,
    RawPiiAuditError,
    ResidualPiiError,
    StudyArtifactSpec,
    StudyMetadata,
    VideoRedactionReport,
    anonymize_frame_sequence,
    build_fair_study_package,
    find_residual_text_pii,
    redact_frame,
    scrub_transcript_payload,
    verify_fair_study_package,
)
from fair_study_packager.cli import main as main_cli_entry


def _bright_patch_detector(frame: NDArray[np.uint8]) -> list[BoundingBox]:
    """Synthetic face detector triggered when patch [20:44, 30:54] mean > 180."""
    patch = frame[20:44, 30:54]
    if float(np.mean(patch)) > 180.0:
        return [BoundingBox(30, 20, 54, 44, confidence=0.98)]
    return []


def test_video_redaction_modes_and_zero_residual_verification() -> None:
    rng = np.random.default_rng(0)
    base = rng.integers(10, 60, size=(80, 100, 3), dtype=np.uint8)
    base[20:44, 30:54] = 240  # synthetic bright face signature

    for mode in ("solid", "mosaic", "gaussian"):
        out = redact_frame(
            base,
            [BoundingBox(30, 20, 54, 44)],
            mode=mode,
            mosaic_block=8,
            gaussian_sigma=12.0,
            box_padding=0.35,
        )
        assert out.shape == base.shape
        assert out.dtype == np.uint8
        assert not np.array_equal(out[20:44, 30:54], base[20:44, 30:54])

    detector = CallableFaceDetector(_bright_patch_detector)
    frames, report = anonymize_frame_sequence(
        [base, base.copy()],
        detector,
        mode="solid",
    )
    assert len(frames) == 2
    assert report.total_detections_redacted == 2
    assert report.residual_detections_after_pass == 0
    assert report.verified_zero_residual
    assert VideoRedactionReport.from_dict(report.to_dict()) == report

    # If verifier still sees a residual detection, anonymize_frame_sequence must abort
    always_detects = CallableFaceDetector(
        lambda _f: [BoundingBox(10, 10, 20, 20, confidence=0.95)]
    )
    with pytest.raises(ResidualPiiError, match="Residual face/PII detected"):
        anonymize_frame_sequence([base], detector, verify_detector=always_detects)


def test_transcript_scrubber_preserves_timecodes_and_scrubs_diarized_json() -> None:
    vtt_raw = (
        "WEBVTT\n\n"
        "00:00:01.250 --> 00:00:05.500\n"
        "<v Hannah Meyer>Reach me at hannah.meyer@uni-ulm.de or +49 731 5024123 "
        "in 89081 Ulm on 2026-05-14.</v>\n"
    )
    clean_vtt, vtt_sum = scrub_transcript_payload(
        vtt_raw,
        format_hint="vtt",
        known_names=["Hannah Meyer", "Hannah"],
    )
    assert "00:00:01.250 --> 00:00:05.500" in clean_vtt
    assert "hannah" not in clean_vtt.lower()
    assert "5024123" not in clean_vtt
    assert "89081 Ulm" not in clean_vtt
    assert "SPEAKER_01" in clean_vtt
    assert vtt_sum.emails_redacted == 1
    assert vtt_sum.phones_redacted == 1
    assert vtt_sum.locations_redacted == 1
    assert vtt_sum.dates_redacted == 1
    assert find_residual_text_pii(clean_vtt, forbidden_terms=["Hannah"]) == []

    whisper_json = json.dumps(
        {
            "audio_path": "/secret/raw_recordings/Hannah_Meyer.wav",
            "language": "en",
            "segments": [
                {
                    "id": 0,
                    "start": 0.0,
                    "end": 3.4,
                    "speaker": "Hannah Meyer",
                    "text": "My postcode is SW1A 1AA and Hannah visited https://private.lab.org/u/hannah.",
                }
            ],
        }
    )
    clean_json_text, json_sum = scrub_transcript_payload(
        whisper_json,
        format_hint="json",
        known_names=["Hannah Meyer", "Hannah"],
    )
    parsed = json.loads(clean_json_text)
    assert "audio_path" not in parsed
    assert parsed["segments"][0]["speaker"] == "SPEAKER_01"
    assert "[PERSON_02]" in parsed["segments"][0]["text"]
    assert "[LOCATION_REDACTED]" in parsed["segments"][0]["text"]
    assert "[URL_REDACTED]" in parsed["segments"][0]["text"]
    assert json_sum.total_redactions >= 4


def test_fair_package_blocks_raw_pii_and_emits_valid_ro_crate_datacite(
    tmp_path: Path,
) -> None:
    meta = StudyMetadata(
        study_id="kinematics-ux-2026",
        title="Upper-Body Kinematics and Cognitive-Motor Telemetry",
        description="Synchronized MHR-70 posture trajectories and Fitts task outcomes.",
        creators=(
            CreatorRecord(
                name="Mark Colley",
                affiliation="UCL Interaction Centre",
                orcid="0000-0001-9962-5909",
            ),
        ),
        keywords=("hci", "kinematics", "ro-crate"),
    )

    # 1. Raw voice audio must be rejected
    with pytest.raises(RawPiiAuditError, match="Raw voice audio"):
        build_fair_study_package(
            meta,
            [
                StudyArtifactSpec(
                    relative_path="audio/interview.wav",
                    content=b"RIFF....",
                    media_type="audio/wav",
                )
            ],
            tmp_path / "bad_audio",
        )

    # 2. Unverified video must be rejected
    with pytest.raises(RawPiiAuditError, match="VideoRedactionReport"):
        build_fair_study_package(
            meta,
            [
                StudyArtifactSpec(
                    relative_path="video/cabin.mp4",
                    content=b"fake_mp4_bytes",
                    media_type="video/mp4",
                    artifact_kind="video",
                )
            ],
            tmp_path / "bad_video",
        )

    # 3. Direct-identifier CSV columns must be rejected
    with pytest.raises(RawPiiAuditError, match="Direct-identifier column"):
        build_fair_study_package(
            meta,
            [
                StudyArtifactSpec(
                    relative_path="tables/participants.csv",
                    content="participant_id,email,age\nP01,a@b.com,29\n",
                    media_type="text/csv",
                )
            ],
            tmp_path / "bad_csv",
        )

    # 4. Valid de-identified multimodal package succeeds and passes CLI verification
    video_bytes = b"redacted_silent_mp4_stream"
    video_report = VideoRedactionReport(
        n_frames=60,
        mode="mosaic",
        total_detections_redacted=60,
        residual_detections_after_pass=0,
        audio_stripped=True,
        verified_zero_residual=True,
        sha256_redacted=hashlib.sha256(video_bytes).hexdigest(),
    )

    out_dir = tmp_path / "fair_bundle"
    manifest = build_fair_study_package(
        meta,
        [
            StudyArtifactSpec(
                relative_path="kinematics/mhr70_p01.csv",
                content="frame,time_s,neck_flexion_deg,valid\n0,0.00,12.4,true\n1,0.02,12.6,true\n",
                media_type="text/csv",
                artifact_kind="kinematics",
            ),
            StudyArtifactSpec(
                relative_path="psychometrics/ssq_fms.json",
                content=json.dumps(
                    {"participant_id": "P01", "fms_max": 5, "sus": 82.5}
                ),
                media_type="application/json",
                artifact_kind="psychometrics",
            ),
            StudyArtifactSpec(
                relative_path="video/p01_redacted.mp4",
                content=video_bytes,
                media_type="video/mp4",
                artifact_kind="video",
                redaction_report=video_report,
            ),
        ],
        out_dir,
        create_zip=True,
    )

    assert manifest.zip_path is not None and manifest.zip_path.is_file()
    verified = verify_fair_study_package(out_dir)
    assert verified["valid"] is True
    assert verified["verified_files"] == 6

    dp = json.loads((out_dir / "datapackage.json").read_text(encoding="utf-8"))
    csv_res = next(
        r for r in dp["resources"] if r["path"] == "kinematics/mhr70_p01.csv"
    )
    assert csv_res["schema"]["fields"] == [
        {"name": "frame", "type": "integer"},
        {"name": "time_s", "type": "number"},
        {"name": "neck_flexion_deg", "type": "number"},
        {"name": "valid", "type": "boolean"},
    ]

    assert main_cli_entry(["verify", str(out_dir)]) == 0
