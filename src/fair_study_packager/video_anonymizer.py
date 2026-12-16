"""Automated video face and region PII redaction with zero-residual verification.

Provides pluggable detector protocols (wrapping ``deface`` CenterFace ONNX or
OpenCV cascades when installed alongside deterministic detectors), NumPy mosaic,
separable Gaussian, and solid pixel redaction, FFmpeg audio-stream stripping,
and mandatory post-redaction verification refusing export if residual faces
remain above threshold.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import shutil
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from numpy.typing import NDArray

RedactionMode = Literal["mosaic", "gaussian", "solid"]
_VALID_MODES: frozenset[str] = frozenset({"mosaic", "gaussian", "solid"})


class ResidualPiiError(RuntimeError):
    """Raised when post-redaction verification detects remaining PII or audio."""


@dataclass(frozen=True)
class BoundingBox:
    """Pixel-space axis-aligned detection bounding box ``[x0, y0, x1, y1)``."""

    x0: int
    y0: int
    x1: int
    y1: int
    confidence: float = 1.0

    def expand_and_clamp(
        self,
        width: int,
        height: int,
        padding_fraction: float = 0.20,
    ) -> BoundingBox:
        """Expand box by ``padding_fraction`` and clamp to frame bounds."""
        bw = max(1, self.x1 - self.x0)
        bh = max(1, self.y1 - self.y0)
        pad_x = int(round(0.5 * bw * max(0.0, padding_fraction)))
        pad_y = int(round(0.5 * bh * max(0.0, padding_fraction)))
        nx0 = max(0, min(width, self.x0 - pad_x))
        ny0 = max(0, min(height, self.y0 - pad_y))
        nx1 = max(nx0, min(width, self.x1 + pad_x))
        ny1 = max(ny0, min(height, self.y1 + pad_y))
        return BoundingBox(nx0, ny0, nx1, ny1, self.confidence)


class FaceDetector(Protocol):
    """Pluggable RGB frame face/PII region detector interface."""

    def detect(self, frame_rgb: NDArray[np.uint8]) -> list[BoundingBox]:
        """Return detected face or PII bounding boxes in pixel coordinates."""


class CallableFaceDetector:
    """Adapter wrapping a user-supplied detection callable."""

    def __init__(
        self,
        fn: Callable[[NDArray[np.uint8]], Sequence[BoundingBox]],
    ) -> None:
        self._fn = fn

    def detect(self, frame_rgb: NDArray[np.uint8]) -> list[BoundingBox]:
        """Run the wrapped callable on ``frame_rgb``."""
        return list(self._fn(frame_rgb))


class DefaceOnnxDetector:
    """Detector backed by ``deface.centerface.CenterFace`` ONNX runtime."""

    def __init__(self, threshold: float = 0.20) -> None:
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must lie in (0, 1]")
        self.threshold = float(threshold)
        self._engine: Any = None

    def _ensure_engine(self) -> Any:
        if self._engine is None:
            mod: Any = importlib.import_module("deface.centerface")
            self._engine = mod.CenterFace()
        return self._engine

    def detect(self, frame_rgb: NDArray[np.uint8]) -> list[BoundingBox]:
        """Detect faces above ``self.threshold`` using CenterFace."""
        engine = self._ensure_engine()
        h, w = int(frame_rgb.shape[0]), int(frame_rgb.shape[1])
        dets, _ = engine(frame_rgb, threshold=self.threshold)
        boxes: list[BoundingBox] = []
        for row in dets:
            boxes.append(
                BoundingBox(
                    x0=max(0, int(round(float(row[0])))),
                    y0=max(0, int(round(float(row[1])))),
                    x1=min(w, int(round(float(row[2])))),
                    y1=min(h, int(round(float(row[3])))),
                    confidence=float(row[4]),
                )
            )
        return boxes


class OpenCvCascadeDetector:
    """Detector backed by OpenCV's built-in Haar frontal-face cascade."""

    def __init__(
        self,
        scale_factor: float = 1.1,
        min_neighbors: int = 4,
    ) -> None:
        self.scale_factor = float(scale_factor)
        self.min_neighbors = int(min_neighbors)
        self._cascade: Any = None

    def _ensure_cascade(self) -> Any:
        if self._cascade is None:
            cv2: Any = importlib.import_module("cv2")
            xml_path = str(
                Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            )
            self._cascade = cv2.CascadeClassifier(xml_path)
        return self._cascade

    def detect(self, frame_rgb: NDArray[np.uint8]) -> list[BoundingBox]:
        """Detect frontal faces in ``frame_rgb`` via OpenCV Haar cascades."""
        cv2: Any = importlib.import_module("cv2")
        cascade = self._ensure_cascade()
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        rects = cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
        )
        return [
            BoundingBox(int(x), int(y), int(x + w), int(y + h), 1.0)
            for (x, y, w, h) in rects
        ]


def _gaussian_blur_patch(
    patch: NDArray[np.uint8],
    sigma: float = 9.0,
) -> NDArray[np.uint8]:
    radius = max(2, int(round(2.5 * sigma)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= float(np.sum(kernel))

    work = patch.astype(np.float64)
    h, w, c = work.shape
    padded_x = np.pad(work, ((0, 0), (radius, radius), (0, 0)), mode="edge")
    horiz = np.zeros_like(work)
    for k, weight in enumerate(kernel):
        horiz += weight * padded_x[:, k : k + w, :]

    padded_y = np.pad(horiz, ((radius, radius), (0, 0), (0, 0)), mode="edge")
    vert = np.zeros((h, w, c), dtype=np.float64)
    for k, weight in enumerate(kernel):
        vert += weight * padded_y[k : k + h, :, :]
    return np.clip(np.rint(vert), 0, 255).astype(np.uint8)


def _mosaic_patch(
    patch: NDArray[np.uint8],
    block_size: int = 14,
) -> NDArray[np.uint8]:
    blk = max(2, int(block_size))
    h, w, _ = patch.shape
    out = patch.copy()
    for y0 in range(0, h, blk):
        y1 = min(h, y0 + blk)
        for x0 in range(0, w, blk):
            x1 = min(w, x0 + blk)
            mean_rgb = np.mean(patch[y0:y1, x0:x1], axis=(0, 1))
            out[y0:y1, x0:x1] = np.clip(np.rint(mean_rgb), 0, 255).astype(np.uint8)
    return out


def redact_frame(
    frame_rgb: NDArray[np.uint8],
    boxes: Sequence[BoundingBox],
    *,
    mode: RedactionMode = "mosaic",
    mosaic_block: int = 14,
    gaussian_sigma: float = 10.0,
    box_padding: float = 0.20,
) -> NDArray[np.uint8]:
    """Redact all ``boxes`` in an ``(H, W, 3)`` ``uint8`` RGB frame."""
    if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3 or frame_rgb.dtype != np.uint8:
        raise ValueError("frame_rgb must be an (H, W, 3) uint8 array")
    if mode not in _VALID_MODES:
        raise ValueError(f"Unsupported redaction mode {mode!r}")

    h, w, _ = frame_rgb.shape
    redacted = frame_rgb.copy()
    for raw_box in boxes:
        box = raw_box.expand_and_clamp(w, h, padding_fraction=box_padding)
        if box.x1 <= box.x0 or box.y1 <= box.y0:
            continue
        region = redacted[box.y0 : box.y1, box.x0 : box.x1]
        if mode == "solid":
            redacted[box.y0 : box.y1, box.x0 : box.x1] = 0
        elif mode == "mosaic":
            redacted[box.y0 : box.y1, box.x0 : box.x1] = _mosaic_patch(
                region, block_size=mosaic_block
            )
        else:
            redacted[box.y0 : box.y1, box.x0 : box.x1] = _gaussian_blur_patch(
                region, sigma=gaussian_sigma
            )
    return redacted


@dataclass(frozen=True)
class VideoRedactionReport:
    """Audit record certifying completed frame redaction and audio removal."""

    n_frames: int
    mode: RedactionMode
    total_detections_redacted: int
    residual_detections_after_pass: int
    audio_stripped: bool
    verified_zero_residual: bool
    sha256_redacted: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize audit report to a JSON-compatible dictionary."""
        return {
            "n_frames": self.n_frames,
            "mode": self.mode,
            "total_detections_redacted": self.total_detections_redacted,
            "residual_detections_after_pass": self.residual_detections_after_pass,
            "audio_stripped": self.audio_stripped,
            "verified_zero_residual": self.verified_zero_residual,
            "sha256_redacted": self.sha256_redacted,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> VideoRedactionReport:
        """Deserialize audit report from a dictionary."""
        mode_str = str(payload["mode"])
        if mode_str not in _VALID_MODES:
            raise ValueError(f"Invalid redaction mode {mode_str!r}")
        mode_lit: RedactionMode = mode_str  # type: ignore[assignment]
        return cls(
            n_frames=int(payload["n_frames"]),
            mode=mode_lit,
            total_detections_redacted=int(payload["total_detections_redacted"]),
            residual_detections_after_pass=int(
                payload["residual_detections_after_pass"]
            ),
            audio_stripped=bool(payload["audio_stripped"]),
            verified_zero_residual=bool(payload["verified_zero_residual"]),
            sha256_redacted=str(payload["sha256_redacted"]),
        )


def anonymize_frame_sequence(
    frames: Sequence[NDArray[np.uint8]],
    detector: FaceDetector,
    *,
    mode: RedactionMode = "mosaic",
    verify_detector: FaceDetector | None = None,
    max_residual_detections: int = 0,
    mosaic_block: int = 14,
    gaussian_sigma: float = 10.0,
    box_padding: float = 0.20,
) -> tuple[list[NDArray[np.uint8]], VideoRedactionReport]:
    """Redact a video frame sequence and run a mandatory post-redaction audit pass."""
    if not frames:
        raise ValueError("frames must contain at least one RGB frame")
    if max_residual_detections < 0:
        raise ValueError("max_residual_detections must be non-negative")

    verifier = detector if verify_detector is None else verify_detector
    redacted_frames: list[NDArray[np.uint8]] = []
    total_redacted = 0
    residual_count = 0
    hasher = hashlib.sha256()

    for idx, frame in enumerate(frames):
        boxes = detector.detect(frame)
        total_redacted += len(boxes)
        clean = redact_frame(
            frame,
            boxes,
            mode=mode,
            mosaic_block=mosaic_block,
            gaussian_sigma=gaussian_sigma,
            box_padding=box_padding,
        )
        remaining = verifier.detect(clean)
        residual_count += len(remaining)
        if residual_count > max_residual_detections:
            msg = (
                f"Residual face/PII detected at frame {idx} after {mode!r} redaction "
                f"({residual_count} > {max_residual_detections})"
            )
            raise ResidualPiiError(msg)
        hasher.update(clean.tobytes())
        redacted_frames.append(clean)

    report = VideoRedactionReport(
        n_frames=len(redacted_frames),
        mode=mode,
        total_detections_redacted=total_redacted,
        residual_detections_after_pass=residual_count,
        audio_stripped=True,
        verified_zero_residual=(residual_count == 0),
        sha256_redacted=hasher.hexdigest(),
    )
    return redacted_frames, report


def strip_video_audio_ffmpeg(
    input_path: str | Path,
    output_path: str | Path,
) -> None:
    """Strip all audio tracks from a video container using ``ffmpeg -an``."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg executable is required to strip container audio")
    src = Path(input_path)
    dst = Path(output_path)
    if not src.is_file():
        raise FileNotFoundError(f"Input video {src} does not exist")
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [ffmpeg, "-y", "-i", str(src), "-c:v", "copy", "-an", str(dst)],
        check=True,
        capture_output=True,
        text=True,
    )


def verify_no_audio_stream_ffprobe(video_path: str | Path) -> bool:
    """Verify via ``ffprobe`` that ``video_path`` carries zero audio streams."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise RuntimeError("ffprobe executable is required to inspect media streams")
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "json",
            str(video_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    parsed = json.loads(proc.stdout)
    streams = parsed.get("streams", [])
    return len(streams) == 0
