# fair-study-packager

`fair-study-packager` automates face and transcript PII de-identification and builds verified open-science archives conforming to RO-Crate 1.1, Frictionless Data Package v1, and DataCite Metadata Schema v4.5.

## Core Capabilities

1. **Video Face Redaction and Zero-Residual Verification** (`fair_study_packager.video_anonymizer`):
   - Pluggable `FaceDetector` protocol supporting `DefaceOnnxDetector` (`deface` CenterFace ONNX), `OpenCvCascadeDetector` (OpenCV Haar cascades), and deterministic `CallableFaceDetector` pipelines.
   - Pure NumPy `mosaic`, separable `gaussian`, and `solid` pixel redaction alongside `ffmpeg -an` audio-track stripping (`strip_video_audio_ffmpeg` and `verify_no_audio_stream_ffprobe`).
   - Mandatory post-redaction verification pass (`anonymize_frame_sequence`) that raises `ResidualPiiError` whenever residual detections exceed `max_residual_detections`.

2. **Diarized Transcript PII Scrubbing** (`fair_study_packager.transcript_anonymizer`):
   - Scrubs Whisper and `noScribe` diarized `.json`, WebVTT (`.vtt`), SubRip (`.srt`), and plain-text (`.txt`) transcripts while preserving subtitle timing lines.
   - Replaces emails, international phone numbers, URLs, IBAN tokens, UK and German postal codes, calendar dates, speaker labels, and participant name lexicons with consistent per-session pseudonyms (`[PERSON_01]`, `SPEAKER_01`).

3. **FAIR Study Packaging and Pre-Flight PII Gate** (`fair_study_packager.packager`):
   - `audit_no_raw_pii` blocks raw voice audio containers (`.wav`, `.mp3`, `.flac`, `.m4a`), unverified video files lacking a zero-residual `VideoRedactionReport`, direct-identifier CSV/JSON columns (`email`, `name`, `phone`, `dob`, `ip_address`), and residual text PII before writing output files.
   - `build_fair_study_package` emits synchronized `ro-crate-metadata.json` (RO-Crate 1.1), `datapackage.json` (Frictionless Data Package with inferred CSV column types), `datacite.json` (DataCite v4.5 with ORCID and SPDX identifiers), `SHA256SUMS.txt`, and an optional deterministic `.zip` archive.
   - `verify_fair_study_package` validates every SHA-256 checksum, schema header, and zero-PII invariant on disk.

## Installation

```bash
pip install fair-study-packager
# Optional ONNX / OpenCV face detectors:
pip install "fair-study-packager[video]"
```

## Quick Start

```python
from pathlib import Path
from fair_study_packager import (
    CreatorRecord,
    StudyArtifactSpec,
    StudyMetadata,
    build_fair_study_package,
    scrub_transcript_payload,
    verify_fair_study_package,
)

clean_vtt, summary = scrub_transcript_payload(
    "WEBVTT\n\n00:00:01.000 --> 00:00:04.000\n<v Alice>Email alice@example.org</v>\n",
    format_hint="vtt",
    known_names=["Alice"],
)

meta = StudyMetadata(
    study_id="ergonomics-2026-01",
    title="Kinematics and Psychometrics Dataset",
    description="De-identified motion telemetry and questionnaire scores.",
    creators=(CreatorRecord(name="Mark Colley", orcid="0000-0001-9962-5909"),),
    keywords=("hci", "kinematics", "fair-data"),
)

artifacts = [
    StudyArtifactSpec(
        relative_path="tables/trials.csv",
        content="participant_id,trial_id,completion_time_s,correct\nP01,1,0.74,true\n",
        media_type="text/csv",
        artifact_kind="telemetry",
    ),
    StudyArtifactSpec(
        relative_path="transcripts/interview_p01.vtt",
        content=clean_vtt,
        media_type="text/vtt",
        artifact_kind="transcript",
    ),
]

manifest = build_fair_study_package(meta, artifacts, Path("dist_study"), create_zip=True)
report = verify_fair_study_package(manifest.output_dir, forbidden_terms=["Alice"])
```

## License

Released under the MIT License.
