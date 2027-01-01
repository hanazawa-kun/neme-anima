"""Small on-disk JPEG thumbnails for the web UI.

Why this exists
---------------
The grid used to ``<img src=...>`` the *full-size* 1024 px PNG of every frame
(and the reference strip pointed at the original upload). A 500-frame page
then makes the browser decode ~500 large PNGs (roughly 1-2 GB of decoded
bitmaps) on the same GPU that is running the pipeline. That is slow, janky
and one of the heavier things that can push a shared GPU into a driver
timeout. A 256-320 px JPEG is ~15-40 KB instead of ~1.5 MB.

Design rules
------------
* Thumbnails are derived data: always safe to delete, regenerated on demand.
* The cache key contains the source's mtime+size, so editing / re-cropping a
  file invalidates its thumbnail without any bookkeeping.
* Writes are atomic (temp file + replace) so a half-written JPEG is never
  served, even if two requests race for the same thumbnail.
* Failures are never swallowed: :class:`ThumbnailError` carries a readable
  reason that the API turns into a JSON error (the UI shows it on hover).
"""

from __future__ import annotations

import os
import re
import threading
from pathlib import Path

from PIL import Image, ImageOps

from neme_anima.fsutil import atomic_replace, safe_unlink

# Sizes the API accepts. A closed set keeps the cache bounded and stops a
# client from asking for 1x1 or 20000x20000 thumbnails.
ALLOWED_SIZES = (64, 96, 128, 192, 256, 320, 480, 640)
DEFAULT_QUALITY = 84

# Never decode absurd inputs (decompression-bomb guard is also on in PIL).
_MAX_PIXELS = 200_000_000

_locks_guard = threading.Lock()
_locks: dict[str, threading.Lock] = {}


class ThumbnailError(RuntimeError):
    """Thumbnail could not be produced; ``str(e)`` is user-presentable."""


def clamp_size(size: int) -> int:
    """Snap an arbitrary requested size to the nearest allowed bucket."""
    return min(ALLOWED_SIZES, key=lambda s: abs(s - size))


def _lock_for(key: str) -> threading.Lock:
    with _locks_guard:
        lk = _locks.get(key)
        if lk is None:
            if len(_locks) > 4096:  # bound memory on huge datasets
                _locks.clear()
            lk = _locks[key] = threading.Lock()
        return lk


def thumb_path_for(src: Path, cache_dir: Path, size: int) -> Path:
    st = src.stat()
    return cache_dir / f"{src.name}.{size}.{st.st_mtime_ns:x}-{st.st_size:x}.jpg"


def _to_rgb(im: Image.Image, background: tuple[int, int, int]) -> Image.Image:
    """Flatten any mode onto ``background`` and return plain RGB."""
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        base = Image.new("RGB", im.size, background)
        base.paste(im, mask=im.getchannel("A"))
        return base
    if im.mode in ("I;16", "I;16L", "I;16B", "I"):
        im = im.point(lambda v: v / 256).convert("L")  # 16-bit -> 8-bit
    return im.convert("RGB")


def render_thumbnail(
    src: Path, size: int, *, background: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """Decode ``src`` and return an RGB image whose longest side is ``size``."""
    try:
        with Image.open(src) as im:
            if im.width * im.height > _MAX_PIXELS:
                raise ThumbnailError(
                    f"{src.name}: image is {im.width}x{im.height}px, too large to thumbnail"
                )
            # JPEG-only fast path: decode at reduced scale (1/2, 1/4, 1/8).
            if im.format == "JPEG":
                im.draft("RGB", (size, size))
            im = ImageOps.exif_transpose(im) or im
            im.load()
            rgb = _to_rgb(im, background)
    except ThumbnailError:
        raise
    except FileNotFoundError as e:
        raise ThumbnailError(f"{src.name}: file not found") from e
    except PermissionError as e:
        raise ThumbnailError(f"{src.name}: file is locked or not readable ({e})") from e
    except (OSError, ValueError, Image.DecompressionBombError) as e:
        raise ThumbnailError(f"{src.name}: cannot decode image ({type(e).__name__}: {e})") from e
    rgb.thumbnail((size, size), Image.Resampling.LANCZOS, reducing_gap=2.0)
    return rgb


def get_or_create_thumbnail(
    src: Path, cache_dir: Path, size: int, *,
    background: tuple[int, int, int] = (255, 255, 255),
    quality: int = DEFAULT_QUALITY,
) -> Path:
    """Return the cached thumbnail for ``src``, generating it if needed.

    Raises :class:`ThumbnailError` (never returns a bad/empty file).
    """
    size = clamp_size(size)
    try:
        dest = thumb_path_for(src, cache_dir, size)
    except FileNotFoundError as e:
        raise ThumbnailError(f"{src.name}: file not found") from e
    if dest.is_file() and dest.stat().st_size > 0:
        return dest

    with _lock_for(str(dest)):
        if dest.is_file() and dest.stat().st_size > 0:  # another thread won
            return dest
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise ThumbnailError(f"cannot create thumbnail cache {cache_dir}: {e}") from e
        rgb = render_thumbnail(src, size, background=background)
        tmp = dest.with_name(f"{dest.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            rgb.save(tmp, format="JPEG", quality=quality, optimize=False)
            if tmp.stat().st_size == 0:
                raise ThumbnailError(f"{src.name}: encoder produced an empty file")
            atomic_replace(tmp, dest)
        except ThumbnailError:
            safe_unlink(tmp)
            raise
        except OSError as e:
            safe_unlink(tmp)
            raise ThumbnailError(f"{src.name}: cannot write thumbnail ({e})") from e
        _prune_stale(cache_dir, src.name, size, keep=dest)
    return dest


def _prune_stale(cache_dir: Path, source_name: str, size: int, *, keep: Path) -> None:
    """Drop older thumbnails of the same source+size (after an edit/re-crop).

    Best-effort by design: a stale thumbnail is only wasted disk, so a locked
    file here must not fail the request that already has a fresh thumbnail.
    """
    pat = re.compile(
        rf"^{re.escape(source_name)}\.{size}\.[0-9a-f]+-[0-9a-f]+\.jpg$"
    )
    try:
        for p in cache_dir.iterdir():
            if p != keep and pat.match(p.name):
                try:
                    safe_unlink(p)
                except OSError:
                    pass
    except OSError:
        pass
