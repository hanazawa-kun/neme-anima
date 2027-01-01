"""Project: a folder of input videos + reference images + extracted output.

Layout under the project root:

    project.json
    refs/                    (link targets; thumbnails cached under .thumbnails/)
    output/
      kept/                  (all kept frames, prefixed with <video_stem>__)
      rejected/
      metadata.jsonl         (each row carries character_slug)
      cache/<video_stem>/    (per-video detection cache, parquet)

Multi-character data model:
    A project owns a list of ``Character`` records. Each character carries
    its own reference images and identity settings. A single-character project
    (the historical shape) auto-migrates to one ``"default"`` character.
    Files on disk stay flat under ``kept/`` — the per-frame metadata row
    carries ``character_slug`` so per-character grouping happens at read time
    (e.g. training dataset assembly) rather than at write time. This keeps
    the existing ``project.kept_dir / filename.png`` lookups intact.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from neme_anima.fsutil import (
    atomic_replace,
    is_windows_reserved_name,
    safe_filename,
    safe_unlink,
    write_text_atomic,
)

VIDEO_EXTENSIONS = frozenset({
    ".mkv", ".mp4", ".webm", ".mov", ".avi", ".m4v", ".ts", ".wmv",
})

# Suffix appended to a kept frame's filename to mark its crop derivative
# (`<filename>_crop.png`). Defined here because the layout is shared by the
# API (which writes/deletes derivatives) and the trainer (which pairs each
# derivative with the original's `.txt` at staging time). There's only ever
# one derivative per original; re-cropping overwrites it.
CROP_SUFFIX = "_crop"


class RefImageError(ValueError):
    """A reference image was rejected; ``str(e)`` says exactly why."""


# Smallest side (px) CCIP can do anything useful with.
MIN_REF_SIDE = 32


def validate_ref_bytes(filename: str, data: bytes) -> tuple[int, int]:
    """Decode ``data`` fully and return ``(width, height)``.

    Raises :class:`RefImageError` with a human-readable reason instead of
    letting a corrupt / non-image / truncated file get stored and explode
    later inside the pipeline (or, worse, show up as a blank thumbnail).
    """
    import io

    from PIL import Image, UnidentifiedImageError

    if not data:
        raise RefImageError(f"{filename}: file is empty")
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()  # verify() misses truncated pixel data; load() does not
            w, h = im.size
    except UnidentifiedImageError as e:
        raise RefImageError(f"{filename}: not a readable image (unknown format)") from e
    except (OSError, ValueError, Image.DecompressionBombError) as e:
        raise RefImageError(f"{filename}: corrupt or truncated image ({e})") from e
    if min(w, h) < MIN_REF_SIDE:
        raise RefImageError(
            f"{filename}: image is only {w}x{h}px; need at least {MIN_REF_SIDE}px per side"
        )
    return w, h


def refs_dir_contains(project_root: Path, candidate: Path) -> bool:
    """True iff ``candidate`` resolves to a file under ``project_root/refs/``."""
    try:
        candidate.resolve().relative_to((project_root / "refs").resolve())
        return True
    except (ValueError, OSError):
        return False


def list_videos(folder: Path) -> list[Path]:
    """Return a sorted list of video files directly under ``folder`` (non-recursive)."""
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )


DEFAULT_CHARACTER_SLUG = "default"


def _slugify_character_name(name: str) -> str:
    """Lower-case, ASCII-safe slug for use as a directory/dict key.

    Mirrors the project-slug convention: only alphanumerics + hyphens, with
    runs of unsafe characters collapsed to a single hyphen. Empty input maps
    to ``"character"`` so callers always get a non-empty slug.
    """
    s = re.sub(r"[^a-zA-Z0-9]+", "-", (name or "")).strip("-").lower()
    if is_windows_reserved_name(s):
        # "con", "nul", "com1"... cannot be a directory name on Windows.
        s = f"{s}-character"
    return s or "character"


@dataclass
class Segment:
    """A time-range [start_seconds, end_seconds) inside a source video that the
    user wants the pipeline to process. Stored in seconds (not frames) so the
    record stays meaningful even if the file is re-encoded with a different
    framerate; pipeline converts to frame indices at extraction time via the
    video's actual fps.
    """
    start_seconds: float
    end_seconds: float


@dataclass
class Source:
    """An input video tracked by the project.

    ``excluded_refs`` is a per-character map: ``{character_slug: [ref_path, ...]}``
    listing the refs to skip for *that* character on this source. Old projects
    persisted a flat list (no character context) — auto-migrated on load to
    ``{"default": [...]}``.

    ``segments`` is an optional list of time-ranges to restrict extraction to.
    Empty list = process the whole video (legacy / default behaviour).
    ``duration_seconds`` / ``fps`` are convenience caches populated on first
    ffprobe so the segment-editor UI doesn't pay the probe cost on every open.
    """
    path: str                         # absolute path to the video file
    added_at: str                     # ISO-8601 UTC
    excluded_refs: dict[str, list[str]] = field(default_factory=dict)
    extraction_runs: list[dict] = field(default_factory=list)
    segments: list[Segment] = field(default_factory=list)
    duration_seconds: float | None = None
    fps: float | None = None
    vcodec: str | None = None         # primary video codec (e.g. "hevc"), cached


@dataclass
class RefImage:
    """A reference image used for character matching."""
    path: str
    added_at: str


@dataclass
class LLMConfig:
    """Optional second-pass image-description tagger using an OpenAI-compatible
    chat-completions endpoint (LMStudio by default).

    ``enabled`` only flips on once the user has both pointed at a reachable
    server and picked a model from its discovery response — see
    :func:`neme_anima.llm.discover_models`. The pipeline treats
    ``enabled=False`` *or* ``model==""`` as off, so the disabled-by-default
    behaviour falls out without an extra check.

    ``api_key`` is empty by default — LMStudio doesn't require auth. Set it
    when targeting providers that gate ``/v1/models`` and ``/v1/chat/completions``
    behind a bearer token (OpenAI, OpenRouter, hosted vLLM, etc.).

    ``disable_thinking`` asks a reasoning model to skip its thinking pass. Off
    by default because it sends a non-universal request field: the knob is
    server-specific and a strict server may reject the whole request, so it is
    opt-in per project rather than something every endpoint pays for.
    """
    enabled: bool = False
    endpoint: str = "http://localhost:1234"
    model: str = ""
    prompt: str = ""  # empty = use llm.DEFAULT_PROMPT
    api_key: str = ""  # empty = no Authorization header (LMStudio default)
    disable_thinking: bool = False


@dataclass
class Character:
    """One character within a project.

    Each character carries its own reference images. The slug is the
    primary key within the project (used in metadata rows and as the
    per-character directory key). The trigger token is the word the user
    puts in their LoRA prompt to invoke this character; it is stored only
    as metadata for use with an external trainer.

    Core-tag pruning fields:
      * ``core_tags`` is a persisted list of tags that the user has
        approved as "implied by the trigger word" (review aid for the tag editor).
      * ``core_tags_freq_threshold`` is the frequency cutoff used by the
        compute-preview step. Defaults to 0.35 — anime2sd's value.
      * ``core_tags_enabled`` is a persisted user toggle for the above.
    """
    slug: str
    name: str
    refs: list[RefImage] = field(default_factory=list)
    trigger_token: str = ""
    core_tags: list[str] = field(default_factory=list)
    core_tags_freq_threshold: float = 0.35
    core_tags_enabled: bool = False


@dataclass
class Project:
    name: str
    slug: str
    root: Path
    created_at: datetime
    sources: list[Source] = field(default_factory=list)
    # Characters in display order. Always non-empty after ``Project.load`` —
    # legacy single-character projects auto-migrate into one default character
    # whose slug is :data:`DEFAULT_CHARACTER_SLUG`.
    characters: list[Character] = field(default_factory=list)
    thresholds_overrides: dict = field(default_factory=dict)
    source_root: str | None = None
    # When True, extract/rerun pipelines pause after writing kept frames to
    # disk and wait for an explicit resume signal before tagging — giving the
    # user a chance to delete unwanted frames so they don't pay the tagging
    # cost on them. False = tag inline like the original pipeline.
    pause_before_tag: bool = True
    # When True, the pipeline deletes every file in ``output/rejected/``
    # matching the current ``<video_stem>__*`` prefix after each video
    # finishes. Off by default so users can audit rejections; flip on
    # once you trust the matching thresholds.
    auto_delete_rejected: bool = False
    # When True (default), the tag editor shows a danbooru autocomplete
    # dropdown. Purely a UI nicety — has no effect on the pipeline.
    tag_autocomplete: bool = True
    llm: LLMConfig = field(default_factory=LLMConfig)
    manual_crop_enabled: bool = False

    # ---------------- factory methods ----------------

    @classmethod
    def create(
        cls, root: Path, *, name: str, thresholds_overrides: dict | None = None,
    ) -> Project:
        root = Path(root)
        if root.exists():
            raise FileExistsError(f"refusing to overwrite existing folder {root}")
        slug = root.name
        now = datetime.now(UTC)
        project = cls(
            name=name,
            slug=slug,
            root=root,
            created_at=now,
            characters=[Character(slug=DEFAULT_CHARACTER_SLUG, name=name)],
            thresholds_overrides=thresholds_overrides or {},
        )
        # Folder skeleton.
        (root / "refs" / ".thumbnails").mkdir(parents=True)
        (root / "output" / "kept").mkdir(parents=True)
        (root / "output" / "rejected").mkdir(parents=True)
        (root / "output" / "cache").mkdir(parents=True)
        project.save()
        return project

    @classmethod
    def load(cls, root: Path) -> Project:
        root = Path(root)
        with open(root / "project.json", encoding="utf-8") as f:
            data = json.load(f)
        llm_raw = data.get("llm") or {}

        characters = cls._load_characters(data)
        sources = cls._load_sources(data, characters)

        return cls(
            name=data["name"],
            slug=data["slug"],
            root=root,
            created_at=datetime.fromisoformat(data["created_at"]),
            sources=sources,
            characters=characters,
            thresholds_overrides=data.get("thresholds_overrides", {}),
            source_root=data.get("source_root"),
            pause_before_tag=bool(data.get("pause_before_tag", True)),
            auto_delete_rejected=bool(data.get("auto_delete_rejected", False)),
            tag_autocomplete=bool(data.get("tag_autocomplete", True)),
            manual_crop_enabled=data.get("manual_crop_enabled") is True,
            llm=LLMConfig(
                enabled=bool(llm_raw.get("enabled", False)),
                endpoint=str(llm_raw.get("endpoint") or "http://localhost:1234"),
                model=str(llm_raw.get("model") or ""),
                prompt=str(llm_raw.get("prompt") or ""),
                api_key=str(llm_raw.get("api_key") or ""),
                disable_thinking=bool(llm_raw.get("disable_thinking", False)),
            ),
        )

    @staticmethod
    def _load_characters(data: dict) -> list[Character]:
        """Build the character list from a parsed project.json.

        Handles three shapes:
          1. New: ``characters: [{slug, name, refs, trigger_token}, ...]``
          2. Old: top-level ``refs: [...]`` (a legacy ``training`` block is ignored) → synthesized
             into one ``"default"`` character. The project's display name is
             used as the character name, since old projects = one character.
          3. Empty: no refs → still emit one default character
             so callers can rely on ``project.characters[0]`` existing.

        Tolerates missing keys throughout so older / partial files keep loading.
        """
        if "characters" in data and data["characters"]:
            chars: list[Character] = []
            for raw in data["characters"]:
                chars.append(Character(
                    slug=str(raw.get("slug") or DEFAULT_CHARACTER_SLUG),
                    name=str(raw.get("name") or raw.get("slug") or "Character"),
                    refs=[RefImage(**r) for r in raw.get("refs", [])],
                    trigger_token=str(raw.get("trigger_token") or ""),
                    # Core-tag fields default-tolerantly so a project saved
                    # before this change loads with sane defaults rather
                    # than crashing on the new keys.
                    core_tags=[str(t) for t in raw.get("core_tags", [])],
                    core_tags_freq_threshold=float(
                        raw.get("core_tags_freq_threshold", 0.35),
                    ),
                    core_tags_enabled=bool(raw.get("core_tags_enabled", False)),
                ))
            return chars
        # Legacy single-character migration.
        return [Character(
            slug=DEFAULT_CHARACTER_SLUG,
            name=str(data.get("name") or "default"),
            refs=[RefImage(**r) for r in data.get("refs", [])],
        )]

    @staticmethod
    def _load_sources(data: dict, characters: list[Character]) -> list[Source]:
        """Load sources, migrating per-source ``excluded_refs`` shape.

        Old shape was a flat list of ref paths; new shape is a dict keyed by
        character slug. A flat list is interpreted as "the default character's
        opt-outs" and lifted into ``{"default": [...]}`` so per-character
        opt-outs work for every character thereafter.
        """
        default_slug = (
            characters[0].slug if characters else DEFAULT_CHARACTER_SLUG
        )
        out: list[Source] = []
        for s in data.get("sources", []):
            excluded = s.get("excluded_refs", {})
            if isinstance(excluded, list):
                excluded = {default_slug: list(excluded)} if excluded else {}
            segments_raw = s.get("segments") or []
            segments: list[Segment] = []
            for seg in segments_raw:
                try:
                    segments.append(Segment(
                        start_seconds=float(seg["start_seconds"]),
                        end_seconds=float(seg["end_seconds"]),
                    ))
                except (KeyError, TypeError, ValueError):
                    # Silently drop malformed rows — the field is optional
                    # and a corrupt entry shouldn't prevent project load.
                    continue
            duration_raw = s.get("duration_seconds")
            fps_raw = s.get("fps")
            out.append(Source(
                path=s["path"],
                added_at=s["added_at"],
                excluded_refs=dict(excluded),
                extraction_runs=s.get("extraction_runs", []),
                segments=segments,
                duration_seconds=(
                    float(duration_raw) if duration_raw is not None else None
                ),
                fps=float(fps_raw) if fps_raw is not None else None,
                vcodec=s.get("vcodec"),
            ))
        return out

    def save(self) -> None:
        out = {
            "name": self.name,
            "slug": self.slug,
            "created_at": self.created_at.isoformat(),
            "sources": [asdict(s) for s in self.sources],
            "characters": [asdict(c) for c in self.characters],
            "thresholds_overrides": self.thresholds_overrides,
            "source_root": self.source_root,
            "pause_before_tag": self.pause_before_tag,
            "auto_delete_rejected": self.auto_delete_rejected,
            "tag_autocomplete": self.tag_autocomplete,
            "manual_crop_enabled": self.manual_crop_enabled,
            "llm": asdict(self.llm),
        }
        write_text_atomic(self.root / "project.json", json.dumps(out, indent=2))

    # ---------------- character helpers ----------------

    @property
    def refs(self) -> list[RefImage]:
        """Backwards-compat alias: refs of the default (first) character.

        Existing API endpoints and the mono-character UI read this. New
        character-aware code should index ``project.characters`` directly.
        """
        return self.characters[0].refs if self.characters else []

    @refs.setter
    def refs(self, value: list[RefImage]) -> None:
        if not self.characters:
            self.characters = [Character(slug=DEFAULT_CHARACTER_SLUG,
                                         name=self.name, refs=list(value))]
        else:
            self.characters[0].refs = list(value)

    def character_by_slug(self, slug: str) -> Character | None:
        for c in self.characters:
            if c.slug == slug:
                return c
        return None

    def add_character(self, *, name: str, slug: str | None = None) -> Character:
        """Append a new character to this project.

        Slug is derived from ``name`` if not given, then made unique within
        the project by appending ``-2``, ``-3``, ... so two characters named
        "Yui" never collide on disk.
        """
        base = _slugify_character_name(slug or name)
        candidate = base
        n = 2
        existing = {c.slug for c in self.characters}
        while candidate in existing:
            candidate = f"{base}-{n}"
            n += 1
        c = Character(slug=candidate, name=name)
        self.characters.append(c)
        self.save()
        return c

    def remove_character(self, slug: str) -> None:
        """Drop a character from the project.

        Refuses to remove the last remaining character — every project must
        carry at least one. Cleans up per-source opt-out maps so dangling
        keys don't accumulate.
        """
        if len(self.characters) <= 1:
            raise ValueError("cannot remove the last character — projects need at least one")
        self.characters = [c for c in self.characters if c.slug != slug]
        for s in self.sources:
            s.excluded_refs.pop(slug, None)
        self.save()

    def _resolve_character(self, slug: str | None) -> Character:
        """Return the named character, or the default (first) one when ``slug``
        is None. Raises ``KeyError`` if a non-None slug doesn't exist — caller
        bugs (e.g. UI hands us a stale slug) shouldn't be silently rerouted to
        the default character.
        """
        if slug is None:
            if not self.characters:
                self.characters = [Character(slug=DEFAULT_CHARACTER_SLUG, name=self.name)]
            return self.characters[0]
        c = self.character_by_slug(slug)
        if c is None:
            raise KeyError(f"unknown character slug: {slug!r}")
        return c

    # ---------------- mutations ----------------

    def add_source(self, video_path: Path) -> Source:
        video_path = Path(video_path).resolve()
        if any(Path(s.path) == video_path for s in self.sources):
            raise ValueError(f"video already in project: {video_path}")
        s = Source(
            path=str(video_path),
            added_at=datetime.now(UTC).isoformat(),
        )
        self.sources.append(s)
        self.save()
        return s

    def add_ref(
        self, ref_path: Path, *, character_slug: str | None = None, validate: bool = False,
    ) -> RefImage:
        """Copy an external image into the project's refs/ folder and track it
        for the given character (default character when ``character_slug`` is
        ``None``)."""
        ref_path = Path(ref_path)
        if not ref_path.is_file():
            raise FileNotFoundError(ref_path)
        return self._ingest_ref(ref_path.name, ref_path.read_bytes(),
                                character_slug=character_slug, validate=validate)

    def add_ref_bytes(
        self, filename: str, data: bytes, *, character_slug: str | None = None,
        validate: bool = False,
    ) -> RefImage:
        """Save uploaded image bytes into the project's refs/ folder and track
        it for the given character (default character when ``character_slug``
        is ``None``)."""
        return self._ingest_ref(filename, data, character_slug=character_slug, validate=validate)

    def _ingest_ref(
        self, filename: str, data: bytes, *, character_slug: str | None = None,
        validate: bool = False,
    ) -> RefImage:
        """``validate=True`` fully decodes the bytes first and raises
        :class:`RefImageError` with the reason. User-facing entry points (web
        API, CLI) always pass True; the default stays False so internal callers
        and unit tests can store placeholder bytes."""
        character = self._resolve_character(character_slug)
        if validate:
            validate_ref_bytes(filename, data)
        refs_dir = self.root / "refs"
        refs_dir.mkdir(parents=True, exist_ok=True)
        dest = self._unique_ref_path(filename)
        # Write-then-rename so a crash/AV scan can never leave a half-written
        # image that later shows as a broken thumbnail.
        tmp = dest.with_name(dest.name + ".part")
        tmp.write_bytes(data)
        try:
            atomic_replace(tmp, dest)
        except BaseException:
            safe_unlink(tmp)
            raise
        r = RefImage(
            path=str(dest.resolve()),
            added_at=datetime.now(UTC).isoformat(),
        )
        character.refs.append(r)
        self.save()
        return r

    def _unique_ref_path(self, filename: str) -> Path:
        """Return a refs/ destination path that doesn't collide with an existing ref."""
        # Sanitize: drop path components, Windows-forbidden characters and
        # reserved device names (``con.png``), keep only a safe basename.
        name = safe_filename(filename, default="ref")
        dest = self.root / "refs" / name
        if not dest.exists():
            return dest
        stem, suffix = dest.stem, dest.suffix
        for n in range(2, 10_000):
            candidate = self.root / "refs" / f"{stem}-{n}{suffix}"
            if not candidate.exists():
                return candidate
        raise RuntimeError(f"too many copies of ref named {name!r}")

    def remove_source(self, source_idx: int) -> None:
        del self.sources[source_idx]
        self.save()

    def remove_ref(self, ref_path: str) -> None:
        """Drop a ref path from every character that owns it.

        We don't require the caller to know which character owned the ref —
        the path is unique inside the project's refs/ folder, so removing it
        means it's gone for *all* characters. The on-disk file is then deleted
        only if no character still references it (defence against future
        sharing semantics) and only if the file lives under the project's own
        refs/ folder.
        """
        ref_path = str(Path(ref_path).resolve())
        deleted_paths: set[str] = set()
        for c in self.characters:
            new_refs: list[RefImage] = []
            for r in c.refs:
                if r.path == ref_path:
                    deleted_paths.add(r.path)
                else:
                    new_refs.append(r)
            c.refs = new_refs
        # Strip dangling opt-outs across every (source, character) pair.
        for s in self.sources:
            for slug, paths in list(s.excluded_refs.items()):
                s.excluded_refs[slug] = [p for p in paths if p != ref_path]
                if not s.excluded_refs[slug]:
                    del s.excluded_refs[slug]
        self.save()
        # Delete the on-disk file only if it's gone from every character now,
        # and only if it lives under our refs/ folder.
        still_referenced = any(
            r.path == ref_path for c in self.characters for r in c.refs
        )
        if still_referenced:
            return
        for d in {Path(p) for p in deleted_paths}:
            try:
                if d.is_file() and refs_dir_contains(self.root, d):
                    safe_unlink(d)
            except OSError:
                pass

    # ---------------- folder-based source import ----------------

    def import_videos_from_folder(
        self, folder: Path, *, set_root: bool = True
    ) -> tuple[list[Source], list[str]]:
        """Add every video file in ``folder`` as a source.

        Returns ``(added, skipped)`` where ``skipped`` contains the resolved paths
        that were already in the project.
        """
        folder = Path(folder)
        added: list[Source] = []
        skipped: list[str] = []
        for vid in list_videos(folder):
            try:
                added.append(self.add_source(vid))
            except ValueError:
                skipped.append(str(vid.resolve()))
        if set_root:
            self.source_root = str(folder.resolve())
            self.save()
        return added, skipped

    def set_excluded_refs(
        self, source_idx: int, excluded: list[str], *, character_slug: str | None = None,
    ) -> None:
        """Replace the opt-out list for ``(source, character)`` with ``excluded``.

        ``character_slug=None`` updates the default (first) character. An empty
        list clears the entry so the underlying dict doesn't accumulate empty
        lists across saves.
        """
        character = self._resolve_character(character_slug)
        normalized = [str(Path(p).resolve()) for p in excluded]
        src = self.sources[source_idx]
        if normalized:
            src.excluded_refs[character.slug] = normalized
        else:
            src.excluded_refs.pop(character.slug, None)
        self.save()

    # ---------------- ref-set + path helpers ----------------

    def effective_refs_for(
        self, source_idx: int, *, character_slug: str | None = None,
    ) -> list[str]:
        """Ref paths for ``(source, character)`` minus per-video opt-outs.

        ``character_slug=None`` returns the default character's effective set,
        which is what every existing call site wants while the UI is still
        single-character.
        """
        character = self._resolve_character(character_slug)
        excluded = set(self.sources[source_idx].excluded_refs.get(character.slug, []))
        return [r.path for r in character.refs if r.path not in excluded]

    def video_stem(self, source_idx: int) -> str:
        return Path(self.sources[source_idx].path).stem

    @property
    def kept_dir(self) -> Path:
        return self.root / "output" / "kept"

    @property
    def rejected_dir(self) -> Path:
        return self.root / "output" / "rejected"

    @property
    def review_dir(self) -> Path:
        return self.root / "output" / "review"

    @property
    def low_quality_dir(self) -> Path:
        return self.review_dir / "low_quality"

    @property
    def full_frames_dir(self) -> Path:
        return self.root / "output" / "full_frames"

    @property
    def db_path(self) -> Path:
        return self.root / "database" / "project.sqlite"

    @property
    def metadata_path(self) -> Path:
        return self.root / "output" / "metadata.jsonl"

    def cache_dir_for(self, video_stem: str) -> Path:
        return self.root / "output" / "cache" / video_stem
