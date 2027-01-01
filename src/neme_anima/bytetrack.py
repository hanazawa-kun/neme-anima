"""ByteTrack tanpa ``supervision`` (hanya NumPy + SciPy).

Logikanya mengikuti ``supervision.ByteTrack`` 0.27 (yang mengikuti ByteTrack asli)
supaya hasil pelacakan setara; alasan dan bukti kesetaraan ada di CHANGELOG
(Fase 2) dan ``tests/test_bytetrack_core.py``. Yang berbeda dengan supervision:

* ``update`` mengembalikan id per deteksi masukan (indeks langsung dari asosiasi),
  bukan memetakan ulang lewat IoU 0.5 terhadap kotak Kalman.
* ``max_time_lost`` minimal 1 (supervision bisa 0 pada fps efektif rendah, yang
  membuat track hilang tidak pernah bisa ditemukan kembali).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

_TRACKED, _LOST, _REMOVED = 1, 2, 3
_NO_ID = -1


class _Kalman:
    """Filter Kalman kecepatan konstan, state (cx, cy, aspect, h, vx, vy, va, vh)."""

    def __init__(self) -> None:
        self._f = np.eye(8)
        for i in range(4):
            self._f[i, 4 + i] = 1.0
        self._ft = self._f.T.copy()
        self._w_pos = 1.0 / 20
        self._w_vel = 1.0 / 160

    def initiate(self, xyah: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = xyah[3]
        mean = np.r_[xyah, np.zeros(4)]
        std = np.array([
            2 * self._w_pos * h, 2 * self._w_pos * h, 1e-2, 2 * self._w_pos * h,
            10 * self._w_vel * h, 10 * self._w_vel * h, 1e-5, 10 * self._w_vel * h,
        ])
        return mean, np.diag(std * std)

    def multi_predict(self, mean: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = mean[:, 3]
        std = np.stack([
            self._w_pos * h, self._w_pos * h, np.full_like(h, 1e-2), self._w_pos * h,
            self._w_vel * h, self._w_vel * h, np.full_like(h, 1e-5), self._w_vel * h,
        ], axis=1)
        q = np.zeros((len(mean), 8, 8))
        idx = np.arange(8)
        q[:, idx, idx] = std * std
        return mean @ self._ft, self._f @ cov @ self._ft + q

    def update(
        self, mean: np.ndarray, cov: np.ndarray, xyah: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        h = mean[3]
        r = np.diag(np.square([self._w_pos * h, self._w_pos * h, 1e-1, self._w_pos * h]))
        proj_cov = cov[:4, :4] + r
        gain = np.linalg.solve(proj_cov, cov[:, :4].T).T  # (8, 4)
        new_mean = mean + gain @ (xyah - mean[:4])
        new_cov = cov - gain @ proj_cov @ gain.T
        return new_mean, new_cov


def _tlbr_to_xyah(box: np.ndarray) -> np.ndarray:
    w, h = box[2] - box[0], box[3] - box[1]
    return np.array([box[0] + w / 2, box[1] + h / 2, w / h if h else 0.0, h])


class _Det:
    __slots__ = ("tlbr", "score", "idx")

    def __init__(self, tlbr: np.ndarray, score: float, idx: int) -> None:
        self.tlbr, self.score, self.idx = tlbr, score, idx


class _Track:
    __slots__ = (
        "state", "is_activated", "start_frame", "frame_id", "mean", "cov", "score",
        "tracklet_len", "internal_id", "external_id", "det_idx", "det_frame",
    )

    def __init__(self, det: _Det) -> None:
        self.state = 0
        self.is_activated = False
        self.start_frame = 0
        self.frame_id = 0
        self.mean: np.ndarray | None = None
        self.cov: np.ndarray | None = None
        self.score = det.score
        self.tracklet_len = 0
        self.internal_id = _NO_ID
        self.external_id = _NO_ID
        self.det_idx = det.idx
        self.det_frame = -1

    @property
    def tlbr(self) -> np.ndarray:
        cx, cy, a, h = self.mean[:4]
        w = a * h
        return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0)


def _cost(tracks: list[_Track], dets: list[_Det], fuse: bool) -> np.ndarray:
    if not tracks or not dets:
        return np.zeros((len(tracks), len(dets)))
    iou = _iou_matrix(
        np.stack([t.tlbr for t in tracks]), np.stack([d.tlbr for d in dets])
    )
    if fuse:
        iou = iou * np.array([d.score for d in dets])[None, :]
    return 1.0 - iou


def _assign(cost: np.ndarray, thresh: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    n, m = cost.shape
    if cost.size == 0:
        return [], list(range(n)), list(range(m))
    cost = np.where(cost > thresh, thresh + 1e-4, cost)
    rows, cols = linear_sum_assignment(cost)
    matches = [(int(r), int(c)) for r, c in zip(rows, cols, strict=True) if cost[r, c] <= thresh]
    mr = {r for r, _ in matches}
    mc = {c for _, c in matches}
    return (
        matches,
        [i for i in range(n) if i not in mr],
        [j for j in range(m) if j not in mc],
    )


def _join(a: list[_Track], b: list[_Track]) -> list[_Track]:
    seen: set[int] = set()
    out = []
    for t in a + b:
        if t.internal_id not in seen:
            seen.add(t.internal_id)
            out.append(t)
    return out


def _sub(a: list[_Track], b: list[_Track]) -> list[_Track]:
    drop = {t.internal_id for t in b}
    return [t for t in a if t.internal_id not in drop]


class ByteTrackCore:
    """Satu instance = satu scene (id tidak bertahan melewati potongan scene).

    ``frame_rate`` adalah laju LANGKAH tracker (fps video / frame_stride), bukan
    fps video. ``lost_track_buffer`` dinyatakan dalam langkah pada 30 fps, sehingga
    ``max_time_lost = int(frame_rate / 30 * lost_track_buffer)`` (min. 1 langkah).
    """

    def __init__(
        self,
        track_activation_threshold: float = 0.25,
        lost_track_buffer: int = 30,
        minimum_matching_threshold: float = 0.8,
        frame_rate: float = 30.0,
        minimum_consecutive_frames: int = 1,
    ) -> None:
        self.activation = track_activation_threshold
        self.match_thresh = minimum_matching_threshold
        self.det_thresh = track_activation_threshold + 0.1
        self.max_time_lost = max(1, int(frame_rate / 30.0 * lost_track_buffer))
        self.min_consecutive = minimum_consecutive_frames
        self._kf = _Kalman()
        self.reset()

    def reset(self) -> None:
        self.frame_id = 0
        self._tracked: list[_Track] = []
        self._lost: list[_Track] = []
        self._removed: list[_Track] = []
        self._next_internal = 0
        self._next_external = 1

    # -- track lifecycle ----------------------------------------------------

    def _activate(self, tr: _Track, det: _Det) -> None:
        tr.internal_id = self._next_internal
        self._next_internal += 1
        tr.mean, tr.cov = self._kf.initiate(_tlbr_to_xyah(det.tlbr))
        tr.tracklet_len = 0
        tr.state = _TRACKED
        if self.frame_id == 1:
            tr.is_activated = True
        if self.min_consecutive == 1:
            tr.external_id = self._next_external
            self._next_external += 1
        tr.frame_id = tr.start_frame = self.frame_id
        self._mark(tr, det)

    def _mark(self, tr: _Track, det: _Det) -> None:
        tr.det_idx, tr.det_frame, tr.score = det.idx, self.frame_id, det.score

    def _update(self, tr: _Track, det: _Det) -> None:
        tr.frame_id = self.frame_id
        tr.tracklet_len += 1
        tr.mean, tr.cov = self._kf.update(tr.mean, tr.cov, _tlbr_to_xyah(det.tlbr))
        tr.state = _TRACKED
        if tr.tracklet_len == self.min_consecutive:
            tr.is_activated = True
            if tr.external_id == _NO_ID:
                tr.external_id = self._next_external
                self._next_external += 1
        self._mark(tr, det)

    def _reactivate(self, tr: _Track, det: _Det) -> None:
        tr.mean, tr.cov = self._kf.update(tr.mean, tr.cov, _tlbr_to_xyah(det.tlbr))
        tr.tracklet_len = 0
        tr.state = _TRACKED
        tr.frame_id = self.frame_id
        self._mark(tr, det)

    def _predict(self, pool: list[_Track]) -> None:
        if not pool:
            return
        mean = np.stack([t.mean for t in pool])
        for i, t in enumerate(pool):
            if t.state != _TRACKED:
                mean[i, 7] = 0.0
        cov = np.stack([t.cov for t in pool])
        mean, cov = self._kf.multi_predict(mean, cov)
        for i, t in enumerate(pool):
            t.mean, t.cov = mean[i], cov[i]

    # -- main step ----------------------------------------------------------

    def update(self, xyxy: np.ndarray, scores: np.ndarray) -> np.ndarray:
        """Satu langkah. Mengembalikan id track (>= 1) per deteksi, -1 bila tidak dipancarkan.

        Track yang belum terkonfirmasi (lahir setelah langkah pertama dan belum
        cocok sekali lagi) tidak dipancarkan, sama seperti ByteTrack asli.
        """
        self.frame_id += 1
        xyxy = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        ids = np.full(len(scores), _NO_ID, dtype=np.int64)

        high = scores > self.activation
        second = (scores > 0.1) & (scores < self.activation)
        dets = [_Det(xyxy[i], float(scores[i]), int(i)) for i in np.flatnonzero(high)]
        dets2 = [_Det(xyxy[i], float(scores[i]), int(i)) for i in np.flatnonzero(second)]

        unconfirmed = [t for t in self._tracked if not t.is_activated]
        tracked = [t for t in self._tracked if t.is_activated]
        activated: list[_Track] = []
        refound: list[_Track] = []
        lost: list[_Track] = []
        removed: list[_Track] = []

        pool = _join(tracked, self._lost)
        self._predict(pool)
        matches, u_track, u_det = _assign(_cost(pool, dets, True), self.match_thresh)
        for it, idt in matches:
            tr, det = pool[it], dets[idt]
            if tr.state == _TRACKED:
                self._update(tr, det)
                activated.append(tr)
            else:
                self._reactivate(tr, det)
                refound.append(tr)

        r_tracked = [pool[i] for i in u_track if pool[i].state == _TRACKED]
        matches, u_track2, _ = _assign(_cost(r_tracked, dets2, False), 0.5)
        for it, idt in matches:
            tr, det = r_tracked[it], dets2[idt]
            if tr.state == _TRACKED:
                self._update(tr, det)
                activated.append(tr)
            else:
                self._reactivate(tr, det)
                refound.append(tr)
        for it in u_track2:
            tr = r_tracked[it]
            if tr.state != _LOST:
                tr.state = _LOST
                lost.append(tr)

        rest = [dets[i] for i in u_det]
        matches, u_unc, u_det3 = _assign(_cost(unconfirmed, rest, True), 0.7)
        for it, idt in matches:
            self._update(unconfirmed[it], rest[idt])
            activated.append(unconfirmed[it])
        for it in u_unc:
            unconfirmed[it].state = _REMOVED
            removed.append(unconfirmed[it])

        for i in u_det3:
            det = rest[i]
            if det.score < self.det_thresh:
                continue
            tr = _Track(det)
            self._activate(tr, det)
            activated.append(tr)

        for tr in self._lost:
            if self.frame_id - tr.frame_id > self.max_time_lost:
                tr.state = _REMOVED
                removed.append(tr)

        self._tracked = [t for t in self._tracked if t.state == _TRACKED]
        self._tracked = _join(self._tracked, activated)
        self._tracked = _join(self._tracked, refound)
        self._lost = _sub(self._lost, self._tracked)
        self._lost.extend(lost)
        self._lost = _sub(self._lost, self._removed)
        self._removed = removed
        self._tracked, self._lost = self._dedupe(self._tracked, self._lost)

        for tr in self._tracked:
            if tr.is_activated and tr.det_frame == self.frame_id:
                ids[tr.det_idx] = tr.external_id
        return ids

    @staticmethod
    def _dedupe(a: list[_Track], b: list[_Track]) -> tuple[list[_Track], list[_Track]]:
        if not a or not b:
            return a, b
        dist = 1.0 - _iou_matrix(np.stack([t.tlbr for t in a]), np.stack([t.tlbr for t in b]))
        drop_a: set[int] = set()
        drop_b: set[int] = set()
        for i, j in zip(*np.where(dist < 0.15), strict=True):
            if (a[i].frame_id - a[i].start_frame) > (b[j].frame_id - b[j].start_frame):
                drop_b.add(int(j))
            else:
                drop_a.add(int(i))
        return (
            [t for i, t in enumerate(a) if i not in drop_a],
            [t for j, t in enumerate(b) if j not in drop_b],
        )
