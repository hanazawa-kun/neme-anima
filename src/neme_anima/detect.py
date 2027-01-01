"""Anime person + face detection via DeepGHS imgutils (YOLOv8 fine-tunes)."""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from enum import Enum
from typing import Literal

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

_PERSON_REPO_ID = "deepghs/anime_person_detection"
_PERSON_IOU = 0.5  # imgutils.detect.detect_person default; kept identical on purpose
DEFAULT_DETECT_BATCH = 16


class DetectionKind(str, Enum):
    PERSON = "person"
    FACE = "face"


@dataclass(frozen=True)
class Detection:
    """A single detected entity in a frame, in pixel coordinates of that frame."""
    kind: DetectionKind
    x1: int
    y1: int
    x2: int
    y2: int
    label: str           # imgutils returns a class label string ("person", "face", etc.)
    score: float

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def area(self) -> int:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)

    def contains_point(self, x: float, y: float) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


@dataclass(frozen=True)
class FrameDetections:
    """All detections found in a single frame."""
    frame_idx: int
    persons: tuple[Detection, ...]
    faces: tuple[Detection, ...]


def detect_batch_size() -> int:
    """Frames per YOLO forward pass (``NEME_DETECT_BATCH``, default 16, 1 = v4 behaviour).

    1 keeps the original one-frame-at-a-time imgutils call. Values above 1 use
    :func:`_person_batch`, which shares ONE ONNX session across all detect threads.
    """
    try:
        v = int(os.environ.get("NEME_DETECT_BATCH", str(DEFAULT_DETECT_BATCH)))
    except ValueError:
        v = DEFAULT_DETECT_BATCH
    return max(1, min(v, 64))


class _SharedYolo:
    __slots__ = ("model", "max_infer_size", "labels", "lock", "model_type", "dynamic_batch")

    def __init__(self, model, max_infer_size, labels, lock, model_type, dynamic_batch):
        self.model = model
        self.max_infer_size = max_infer_size
        self.labels = labels
        self.lock = lock
        self.model_type = model_type
        self.dynamic_batch = dynamic_batch


_SHARED_LOCK = threading.Lock()
_SHARED: dict[tuple[str, str], _SharedYolo] = {}
_BATCH_BROKEN = False  # set once if the imgutils internals we rely on are missing


def release_shared_sessions() -> None:
    """Drop the shared YOLO sessions (called together with the imgutils cache clears)."""
    with _SHARED_LOCK:
        _SHARED.clear()


def _get_shared(repo_id: str, model_name: str) -> _SharedYolo:
    key = (repo_id, model_name)
    with _SHARED_LOCK:
        got = _SHARED.get(key)
        if got is not None:
            return got
        from imgutils.generic import yolo as _y

        ym = _y._open_models_for_repo_id(repo_id)
        model, max_infer_size, labels, lock = ym._open_model(model_name)
        model_type = ym._get_model_type(model_name)
        shape0 = model.get_inputs()[0].shape[0]
        got = _SharedYolo(model, max_infer_size, labels, lock, model_type,
                          dynamic_batch=not isinstance(shape0, int))
        _SHARED[key] = got
        return got


def _person_batch(
    frames: list[np.ndarray], *, level: str, version: str, conf_threshold: float,
) -> list[list[tuple[tuple[int, int, int, int], str, float]]]:
    """Batched equivalent of ``imgutils.detect.detect_person`` for many frames.

    Same preprocessing (PIL resize to the model size, ``rgb_encode``), same
    post-processing (imgutils' own NMS), same thresholds; only the ONNX call is
    made once for a stack of frames. ``imgutils`` opens one session PER THREAD
    (its cache key contains the thread id); this uses one shared session.
    """
    from imgutils.data import rgb_encode
    from imgutils.generic import yolo as _y

    sh = _get_shared(_PERSON_REPO_ID, f"person_detect_{version}_{level}")
    prepared = []
    for fr in frames:
        img = Image.fromarray(fr if fr.dtype == np.uint8 else fr.astype(np.uint8), mode="RGB")
        new_img, old_size, new_size = _y._image_preprocess(img, sh.max_infer_size)
        prepared.append((rgb_encode(new_img), old_size, new_size))

    def run(datas: list[np.ndarray]) -> np.ndarray:
        from neme_anima._winenv import batch_bucket

        batch = np.zeros(
            (batch_bucket(len(datas), detect_batch_size()), *datas[0].shape), dtype=np.float32)
        for i, d in enumerate(datas):
            batch[i] = d
        with sh.lock:
            (out,) = sh.model.run(["output0"], {"images": batch})
        return out

    outputs: list[np.ndarray] = []
    if sh.dynamic_batch and len(prepared) > 1:
        try:
            out = run([p[0] for p in prepared])
            outputs = [out[i] for i in range(len(prepared))]
        except Exception as exc:  # noqa: BLE001 - e.g. a model that only accepts batch=1
            logger.warning("batched YOLO call failed (%s: %s); using one frame per call",
                           type(exc).__name__, exc)
            sh.dynamic_batch = False
    if not outputs:
        outputs = [run([p[0]])[0] for p in prepared]

    post = _y._rtdetr_postprocess if sh.model_type == "rtdetr" else _y._yolo_postprocess
    if sh.model_type not in ("yolo", "rtdetr"):
        raise ValueError(f"Unknown object detection model type - {sh.model_type!r}.")
    return [
        post(output=o, conf_threshold=conf_threshold, iou_threshold=_PERSON_IOU,
             old_size=old, new_size=new, labels=sh.labels)
        for o, (_, old, new) in zip(outputs, prepared, strict=True)
    ]


class Detector:
    """Anime person + face detector. Uses imgutils YOLOv8 anime fine-tunes.

    Both detectors run on the same frame; faces are kept independently and matched
    to person bboxes downstream (in identify.py).
    """

    def __init__(
        self,
        person_level: Literal["n", "s", "m", "x"] = "m",
        person_version: str = "v1.1",
        person_score_min: float = 0.3,
        face_level: Literal["s", "n"] = "s",
        face_version: str = "v1.4",
        face_score_min: float = 0.25,
    ) -> None:
        self.person_level = person_level
        self.person_version = person_version
        self.person_score_min = person_score_min
        self.face_level = face_level
        self.face_version = face_version
        self.face_score_min = face_score_min

    @staticmethod
    def _to_pil(frame_rgb: np.ndarray) -> Image.Image:
        if frame_rgb.dtype != np.uint8:
            frame_rgb = frame_rgb.astype(np.uint8)
        return Image.fromarray(frame_rgb, mode="RGB")

    def detect_persons(self, frame_rgb: np.ndarray) -> tuple[Detection, ...]:
        from imgutils.detect import detect_person

        img = self._to_pil(frame_rgb)
        raw = detect_person(
            img,
            level=self.person_level,
            version=self.person_version,
            conf_threshold=self.person_score_min,
        )
        return tuple(
            Detection(
                kind=DetectionKind.PERSON,
                x1=int(b[0]), y1=int(b[1]), x2=int(b[2]), y2=int(b[3]),
                label=label,
                score=float(score),
            )
            for (b, label, score) in raw
        )

    def detect_faces(self, frame_rgb: np.ndarray) -> tuple[Detection, ...]:
        from imgutils.detect import detect_faces as _detect_faces

        img = self._to_pil(frame_rgb)
        raw = _detect_faces(
            img,
            level=self.face_level,
            version=self.face_version,
            conf_threshold=self.face_score_min,
        )
        return tuple(
            Detection(
                kind=DetectionKind.FACE,
                x1=int(b[0]), y1=int(b[1]), x2=int(b[2]), y2=int(b[3]),
                label=label,
                score=float(score),
            )
            for (b, label, score) in raw
        )

    def detect_frame(
        self, frame_idx: int, frame_rgb: np.ndarray, *, with_faces: bool = True
    ) -> FrameDetections:
        return FrameDetections(
            frame_idx=frame_idx,
            persons=self.detect_persons(frame_rgb),
            faces=self.detect_faces(frame_rgb) if with_faces else (),
        )

    def detect_persons_batch(self, frames_rgb: list[np.ndarray]) -> list[tuple[Detection, ...]]:
        """Persons for many frames, in input order (batched when ``NEME_DETECT_BATCH`` > 1)."""
        global _BATCH_BROKEN
        size = detect_batch_size()
        if size <= 1 or _BATCH_BROKEN or not frames_rgb:
            return [self.detect_persons(f) for f in frames_rgb]
        out: list[tuple[Detection, ...]] = []
        for i in range(0, len(frames_rgb), size):
            part = frames_rgb[i:i + size]
            try:
                raw_list = _person_batch(
                    part, level=self.person_level, version=self.person_version,
                    conf_threshold=self.person_score_min,
                )
            except (ImportError, AttributeError, TypeError, KeyError) as exc:
                logger.warning("batched person detection unavailable (%s: %s); "
                               "falling back to one frame per call", type(exc).__name__, exc)
                _BATCH_BROKEN = True
                out.extend(self.detect_persons(f) for f in part)
                continue
            for raw in raw_list:
                out.append(tuple(
                    Detection(kind=DetectionKind.PERSON,
                              x1=int(b[0]), y1=int(b[1]), x2=int(b[2]), y2=int(b[3]),
                              label=label, score=float(score))
                    for (b, label, score) in raw
                ))
        return out

    def detect_frames(
        self, items: list[tuple[int, np.ndarray]], *, with_faces: bool = True,
    ) -> list[FrameDetections]:
        """``detect_frame`` for ``(frame_idx, frame_rgb)`` items; same results, fewer GPU calls."""
        persons = self.detect_persons_batch([f for _, f in items])
        return [
            FrameDetections(
                frame_idx=fi, persons=p,
                faces=self.detect_faces(fr) if with_faces else (),
            )
            for (fi, fr), p in zip(items, persons, strict=True)
        ]


def assign_face_to_person(
    face: Detection, persons: tuple[Detection, ...]
) -> Detection | None:
    """Return the person bbox most likely to contain this face, or None.

    Heuristic: the face center must lie inside a person bbox; if multiple match,
    pick the smallest-area enclosing box (tightest fit).
    """
    cx = (face.x1 + face.x2) / 2
    cy = (face.y1 + face.y2) / 2
    candidates = [p for p in persons if p.contains_point(cx, cy)]
    if not candidates:
        return None
    return min(candidates, key=lambda p: p.area)
