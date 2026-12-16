"""Automated PII de-identification and FAIR study packaging toolkit."""

from .packager import (
    ArtifactKind,
    CreatorRecord,
    PackageManifest,
    RawPiiAuditError,
    StudyArtifactSpec,
    StudyMetadata,
    audit_no_raw_pii,
    build_fair_study_package,
    verify_fair_study_package,
)
from .transcript_anonymizer import (
    TranscriptRedactionSummary,
    TranscriptScrubber,
    find_residual_text_pii,
    scrub_transcript_payload,
)
from .video_anonymizer import (
    BoundingBox,
    CallableFaceDetector,
    DefaceOnnxDetector,
    FaceDetector,
    OpenCvCascadeDetector,
    RedactionMode,
    ResidualPiiError,
    VideoRedactionReport,
    anonymize_frame_sequence,
    redact_frame,
    strip_video_audio_ffmpeg,
    verify_no_audio_stream_ffprobe,
)

__version__ = "0.1.0"

__all__ = [
    "ArtifactKind",
    "BoundingBox",
    "CallableFaceDetector",
    "CreatorRecord",
    "DefaceOnnxDetector",
    "FaceDetector",
    "OpenCvCascadeDetector",
    "PackageManifest",
    "RawPiiAuditError",
    "RedactionMode",
    "ResidualPiiError",
    "StudyArtifactSpec",
    "StudyMetadata",
    "TranscriptRedactionSummary",
    "TranscriptScrubber",
    "VideoRedactionReport",
    "__version__",
    "anonymize_frame_sequence",
    "audit_no_raw_pii",
    "build_fair_study_package",
    "find_residual_text_pii",
    "redact_frame",
    "scrub_transcript_payload",
    "strip_video_audio_ffmpeg",
    "verify_fair_study_package",
    "verify_no_audio_stream_ffprobe",
]
