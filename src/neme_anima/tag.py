"""WD14 (SmilingWolf v3) auto-tagging via imgutils.

Produces kohya-style comma-separated tag strings. Output is written as a sibling
``.txt`` file alongside each ``.png`` (the standard convention for kohya-ss /
OneTrainer / sd-scripts).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from neme_anima.config import TagConfig

logger = logging.getLogger(__name__)

# 8, not 16: the WD14 attention matrix is batch x 16 heads x 1025^2 x 4 B = 67 MB per image, so
# batch 16 asks the ONNX arena for 1.08 GB in one Softmax and failed at the PC target in three
# separate runs (Fase 1.2, 4.1, 5.0) whenever the 6 GiB arena was nearly full; batch 8 (0.54 GB)
# never failed there. Results do not depend on the batch size (tests/test_phase1.py).
DEFAULT_TAG_BATCH = 8

# Largest batch that survived a forward pass, per WD14 model. Lowered when a pass fails
# (arena OOM); shared by all Tagger instances because the pipeline builds a new Tagger
# per episode while the ONNX session (and its arena) lives on. Reset when models are released.
_BATCH_CAPS: dict[str, int] = {}


def reset_batch_caps() -> None:
    _BATCH_CAPS.clear()


def tag_batch_size() -> int:
    """Images per WD14 forward pass (``NEME_TAG_BATCH``, default 8, 1 = v4 behaviour)."""
    try:
        v = int(os.environ.get("NEME_TAG_BATCH", str(DEFAULT_TAG_BATCH)))
    except ValueError:
        v = DEFAULT_TAG_BATCH
    return max(1, min(v, 64))


def _norm_tag(s: str) -> str:
    """Normalize a tag for blacklist matching: underscores->spaces, trimmed, lowercased.

    Danbooru uses ``long_hair`` but our sidecars (and WD14 under
    ``TagConfig.no_underline=True``) use ``long hair``. Matching the blacklist
    underscore/space/case-insensitively keeps it aligned with what is actually
    emitted — mirrors ``tag_vocabulary._norm`` without importing that module.
    """
    return s.replace("_", " ").strip().lower()


@dataclass(frozen=True)
class TagResult:
    rating: dict[str, float]
    general: dict[str, float]
    character: dict[str, float]
    text: str  # comma-separated, ready to write to disk


class Tagger:
    """Holds tagging settings; calling ``tag(image)`` returns a TagResult."""

    def __init__(self, cfg: TagConfig | None = None) -> None:
        self.cfg = cfg or TagConfig()

    def tag(self, image_rgb: np.ndarray) -> TagResult:
        from imgutils.tagging import get_wd14_tags

        pil = Image.fromarray(image_rgb) if not isinstance(image_rgb, Image.Image) else image_rgb
        rating, general, character = get_wd14_tags(
            pil,
            model_name=self.cfg.model_name,
            general_threshold=self.cfg.general_threshold,
            character_threshold=self.cfg.character_threshold,
            no_underline=self.cfg.no_underline,
            drop_overlap=self.cfg.drop_overlap,
        )
        text = self._compose_text(general, character)
        return TagResult(rating=rating, general=general, character=character, text=text)

    def tag_batch(self, images_rgb: list[np.ndarray]) -> list[TagResult]:
        """Tag many images with batched WD14 forward passes; same results as :meth:`tag` each.

        Uses imgutils' own preprocessing and post-processing, only the ONNX call is
        shared. Falls back to :meth:`tag` per image when the model has a fixed batch
        size of 1 or the imgutils internals are not what this code expects. When a
        forward pass fails (e.g. ONNX arena out of memory at batch 16: the attention
        matrix alone is ~1 GiB), the batch is halved and the working size is
        remembered, so the error is not repeated for every following call.
        """
        if len(images_rgb) <= 1:
            return [self.tag(a) for a in images_rgb]
        cap = max(1, min(_BATCH_CAPS.get(self.cfg.model_name, 64), tag_batch_size()))
        out: list[TagResult] = []
        for i in range(0, len(images_rgb), cap):
            out.extend(self._tag_chunk(images_rgb[i:i + cap]))
        return out

    def _tag_chunk(self, images_rgb: list[np.ndarray]) -> list[TagResult]:
        if len(images_rgb) <= 1:
            return [self.tag(a) for a in images_rgb]
        try:
            from imgutils.tagging import wd14 as _w

            model = _w._get_wd14_model(self.cfg.model_name)
            shape = model.get_inputs()[0].shape
            if isinstance(shape[0], int):
                return [self.tag(a) for a in images_rgb]
            target = shape[1]
            batch = np.concatenate([
                _w._prepare_image_for_tagging(Image.fromarray(a), target) for a in images_rgb
            ], axis=0)
            from neme_anima._winenv import batch_bucket, pad_batch

            batch = pad_batch(batch, batch_bucket(len(images_rgb), tag_batch_size()))
            input_name = model.get_inputs()[0].name
            outs = model.get_outputs()
            assert len(outs) == 2
            preds, embs = model.run([outs[0].name, outs[1].name], {input_name: batch})
        except (ImportError, AttributeError, TypeError, KeyError, AssertionError) as exc:
            logger.warning("batched WD14 unavailable (%s: %s); tagging one image per call",
                           type(exc).__name__, exc)
            return [self.tag(a) for a in images_rgb]
        except Exception as exc:  # noqa: BLE001 - e.g. arena OOM or a graph that rejects batch > 1
            half = len(images_rgb) // 2
            _BATCH_CAPS[self.cfg.model_name] = min(
                _BATCH_CAPS.get(self.cfg.model_name, 64), half)
            logger.warning("batched WD14 call failed at batch %d (%s: %s); retrying with batch %d",
                           len(images_rgb), type(exc).__name__, str(exc)[:200], half)
            return self._tag_chunk(images_rgb[:half]) + self._tag_chunk(images_rgb[half:])
        out: list[TagResult] = []
        for i in range(len(images_rgb)):
            rating, general, character = _w._postprocess_embedding(
                pred=preds[i], embedding=embs[i],
                model_name=self.cfg.model_name,
                general_threshold=self.cfg.general_threshold,
                character_threshold=self.cfg.character_threshold,
                no_underline=self.cfg.no_underline,
                drop_overlap=self.cfg.drop_overlap,
            )
            out.append(TagResult(rating=rating, general=general, character=character,
                                 text=self._compose_text(general, character)))
        return out

    def _compose_text(
        self,
        general: dict[str, float],
        character: dict[str, float],
    ) -> str:
        # Sort by descending confidence; character tags first (kohya convention is
        # often "char_name, general_tag, general_tag, ..." for character LoRAs).
        char_tags = [t for t, _ in sorted(character.items(), key=lambda kv: -kv[1])]
        general_tags = [t for t, _ in sorted(general.items(), key=lambda kv: -kv[1])]
        # The blacklist is matched underscore/space/case-insensitively. Danbooru
        # tags are conventionally underscore form (``simple_background``) and the
        # Settings blacklist input accepts them verbatim, but WD14 emits the
        # on-disk space form (``simple background``) under ``no_underline=True``.
        # An exact-string exclusion silently ignored every multi-word blacklist
        # entry; normalizing both sides makes either form the user types match.
        excluded = {_norm_tag(t) for t in self.cfg.exclude_tags}
        all_tags = [t for t in (char_tags + general_tags) if _norm_tag(t) not in excluded]
        return ", ".join(all_tags)


def write_tags_sidecar(image_path: Path, tag_text: str) -> Path:
    """Write tag text to a ``.txt`` file next to the image. Returns the txt path."""
    txt = image_path.with_suffix(".txt")
    txt.write_text(tag_text + "\n", encoding="utf-8", newline="\n")
    return txt


def split_sidecar(text: str) -> tuple[str, str]:
    """Return ``(danbooru_line, llm_description)`` from a sidecar's text.

    The sidecar layout is two-line: comma-separated WD14 tags on row 1, then
    an optional LLM description on row 2. Anything past the second non-empty
    line is preserved into the description so we never silently drop content.
    """
    if not text:
        return "", ""
    # rstrip only the trailing newline(s) — internal blank lines are unusual
    # but we tolerate them by skipping leading blanks before the description.
    lines = text.splitlines()
    danbooru = lines[0].strip() if lines else ""
    rest = lines[1:]
    # Drop a single leading blank between rows so editors that double-newline
    # don't blow up the description with a phantom empty line.
    while rest and not rest[0].strip():
        rest = rest[1:]
    description = "\n".join(rest).rstrip()
    return danbooru, description


def _dedupe_tags(danbooru: str) -> str:
    """Trim, drop blanks, and remove duplicate tags preserving first-occurrence order.

    Centralized in :func:`join_sidecar` so every sidecar write normalizes the
    danbooru line once, regardless of who produced it (auto-tagger, manual
    pill edit, regex replace, LLM retag). Two reasons:

    * The frontend's keyed ``{#each}`` over tag pills uses tag text as the
      key — duplicates collapse the rendered list and the user sees the row
      go blank after committing a repeat.
    * Duplicate tags add no signal for the trainer; they just inflate tokens.
    """
    seen: set[str] = set()
    out: list[str] = []
    for raw in danbooru.split(","):
        t = raw.strip()
        if not t or t in seen:
            continue
        seen.add(t)
        out.append(t)
    return ", ".join(out)


def join_sidecar(danbooru: str, description: str) -> str:
    """Render ``(danbooru, description)`` back into the two-line sidecar form.

    Always trailing-newline terminated for POSIX-friendly diffs. An empty
    description collapses to a single line so files written before LLM
    tagging existed stay byte-identical when round-tripped. The danbooru
    line is also deduped here — it's the single chokepoint every sidecar
    write goes through.
    """
    danbooru = _dedupe_tags(danbooru)
    description = description.strip()
    if description:
        return f"{danbooru}\n{description}\n"
    return f"{danbooru}\n"
