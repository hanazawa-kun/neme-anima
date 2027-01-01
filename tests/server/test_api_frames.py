"""Tests for /api/projects/{slug}/frames routes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image

from neme_anima.server.app import create_app
from neme_anima.storage.metadata import FrameRecord, MetadataLog
from neme_anima.storage.project import Project


@pytest.fixture
def project_with_frames(tmp_path: Path) -> Project:
    p = Project.create(tmp_path / "p", name="p")
    # Two synthetic kept frames so listing has something to return.
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    for stem, fi in [("ep01", 10), ("ep02", 20)]:
        name = f"{stem}__s000_t001_f{fi:06}"
        Image.fromarray(img).save(p.kept_dir / f"{name}.png")
        (p.kept_dir / f"{name}.txt").write_text("1girl, smile\n")
        MetadataLog(p.metadata_path).append(FrameRecord(
            filename=name, kept=True,
            scene_idx=0, tracklet_id=1, frame_idx=fi,
            timestamp_seconds=fi / 24.0,
            bbox=(0, 0, 16, 16),
            ccip_distance=0.1, sharpness=10.0, visibility=1.0, aspect=0.95,
            score=0.9, video_stem=stem,
        ))
    return p


@pytest.fixture
def app(tmp_path: Path, project_with_frames: Project):
    a = create_app(state_dir=tmp_path / "state")
    a.state.registry.register(project_with_frames)
    return a


@pytest.fixture
async def client(app):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.fixture
def manual_crop_enabled(project_with_frames: Project) -> None:
    project_with_frames.manual_crop_enabled = True
    project_with_frames.save()


async def test_list_all_frames(client, project_with_frames: Project):
    resp = await client.get(f"/api/projects/{project_with_frames.slug}/frames")
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 2
    filenames = sorted(f["filename"] for f in body["items"])
    assert filenames[0].startswith("ep01__")
    assert filenames[1].startswith("ep02__")


@pytest.mark.usefixtures("manual_crop_enabled")
async def test_list_hides_crop_derivatives(
    client, project_with_frames: Project,
) -> None:
    """`_crop` derivatives are an internal training-target replacement
    for their original; the frames grid only shows the user-facing rows."""
    name = "ep01__s000_t001_f000010"
    big = np.zeros((100, 200, 3), dtype=np.uint8)
    Image.fromarray(big).save(project_with_frames.kept_dir / f"{name}.png")
    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/{name}/crop",
        json={"x": 10, "y": 20, "width": 80, "height": 60},
    )
    assert resp.status_code == 200
    # Crop appended a `_crop` record + wrote `_crop.png` to disk; the
    # listing must still only return the originals.
    resp = await client.get(f"/api/projects/{project_with_frames.slug}/frames")
    assert resp.status_code == 200
    filenames = [f["filename"] for f in resp.json()["items"]]
    assert all(not f.endswith("_crop") for f in filenames), filenames


async def test_list_filtered_by_source(client, project_with_frames: Project):
    resp = await client.get(
        f"/api/projects/{project_with_frames.slug}/frames",
        params={"source": "ep02"},
    )
    body = resp.json()
    assert body["count"] == 1
    assert body["items"][0]["filename"].startswith("ep02__")


def _append_frame(project: Project, name: str, *, slug: str = "default") -> None:
    """Drop a synthetic 16×16 kept frame on disk + a metadata row for it."""
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    Image.fromarray(img).save(project.kept_dir / f"{name}.png")
    (project.kept_dir / f"{name}.txt").write_text("1girl\n")
    MetadataLog(project.metadata_path).append(FrameRecord(
        filename=name, kept=True, scene_idx=0, tracklet_id=1, frame_idx=99,
        timestamp_seconds=4.0, bbox=(0, 0, 16, 16), ccip_distance=0.1,
        sharpness=10.0, visibility=1.0, aspect=0.95, score=0.9,
        video_stem="ep01", character_slug=slug,
    ))


async def test_list_frames_unsorted_total_counts_orphans(
    client, project_with_frames: Project,
):
    """`unsorted_total` counts kept frames whose slug isn't a current
    character (orphans from a rename/delete) — independent of the active
    character filter so the top bar can decide whether to show the chip."""
    # The two fixture frames are slug 'default' (a real character); add one
    # orphan whose slug is not in the project's character set.
    _append_frame(project_with_frames, "ep01__s000_t001_f000099", slug="ghost")

    resp = await client.get(f"/api/projects/{project_with_frames.slug}/frames")
    assert resp.json()["unsorted_total"] == 1

    # Filtering down to a real character must NOT zero the unsorted total.
    resp = await client.get(
        f"/api/projects/{project_with_frames.slug}/frames",
        params={"character_slug": "default"},
    )
    assert resp.json()["unsorted_total"] == 1


@pytest.mark.usefixtures("manual_crop_enabled")
async def test_list_frames_has_crop_flag(
    client, project_with_frames: Project,
):
    """`has_crop` flips true on the original once a crop derivative exists,
    so the grid can show the cropped pixels in place of the original."""
    name = "ep01__s000_t001_f000010"
    # Before cropping, every row reports has_crop=False.
    resp = await client.get(f"/api/projects/{project_with_frames.slug}/frames")
    by_name = {f["filename"]: f for f in resp.json()["items"]}
    assert by_name[name]["has_crop"] is False

    # Crop needs a bigger source than the 16×16 fixture.
    big = np.zeros((100, 200, 3), dtype=np.uint8)
    Image.fromarray(big).save(project_with_frames.kept_dir / f"{name}.png")
    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/{name}/crop",
        json={"x": 10, "y": 20, "width": 80, "height": 60},
    )
    assert resp.status_code == 200

    resp = await client.get(f"/api/projects/{project_with_frames.slug}/frames")
    by_name = {f["filename"]: f for f in resp.json()["items"]}
    assert by_name[name]["has_crop"] is True


async def test_upload_frames_saves_and_tags(
    client, app, project_with_frames: Project,
):
    """The drag-and-drop upload route shares ``ingest_kept_image`` with the
    capture route: a dropped PNG is stored as a custom_uploads frame, WD14-
    tagged, and shows up in the listing."""
    import io as _io

    class _FakeTagger:
        def tag(self, arr):  # noqa: ANN001, ARG002
            class _R:
                text = "1girl, uploaded"

            return _R()

    app.state._tagger = _FakeTagger()

    buf = _io.BytesIO()
    Image.fromarray(np.full((24, 32, 3), 120, dtype=np.uint8)).save(buf, format="PNG")
    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/upload",
        files=[("files", ("drop.png", buf.getvalue(), "image/png"))],
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["skipped"] == []
    assert body["llm_error"] is None
    assert len(body["added"]) == 1
    fn = body["added"][0]["filename"]
    assert fn.startswith("custom_uploads__")

    txt = (project_with_frames.kept_dir / f"{fn}.txt").read_text(encoding="utf-8")
    assert txt.startswith("1girl, uploaded")

    listing = await client.get(
        f"/api/projects/{project_with_frames.slug}/frames",
        params={"source": "custom_uploads"},
    )
    assert any(f["filename"] == fn for f in listing.json()["items"])


async def test_upload_frames_skips_empty_file(
    client, app, project_with_frames: Project,
):
    """An empty part is reported as skipped, not added — preserved from the
    pre-refactor upload loop."""

    class _FakeTagger:
        def tag(self, arr):  # noqa: ANN001, ARG002
            class _R:
                text = "x"

            return _R()

    app.state._tagger = _FakeTagger()
    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/upload",
        files=[("files", ("empty.png", b"", "image/png"))],
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["added"] == []
    assert body["skipped"] == ["empty.png"]


async def test_get_tags(client, project_with_frames: Project):
    name = "ep01__s000_t001_f000010"
    resp = await client.get(f"/api/projects/{project_with_frames.slug}/frames/{name}/tags")
    assert resp.status_code == 200
    assert resp.json()["text"] == "1girl, smile"


async def test_put_tags_overwrites(client, project_with_frames: Project):
    name = "ep01__s000_t001_f000010"
    resp = await client.put(
        f"/api/projects/{project_with_frames.slug}/frames/{name}/tags",
        json={"text": "1girl, blue_hair"},
    )
    assert resp.status_code == 200
    txt = (project_with_frames.kept_dir / f"{name}.txt").read_text(encoding="utf-8")
    assert txt == "1girl, blue_hair\n"


async def test_put_tags_dedupes_on_save(client, project_with_frames: Project):
    """A duplicate tag from a manual edit broke the keyed tag-pill `each`
    in the frontend (Svelte requires unique keys); the route routes through
    join_sidecar so dedupe is applied on every write."""
    name = "ep01__s000_t001_f000010"
    resp = await client.put(
        f"/api/projects/{project_with_frames.slug}/frames/{name}/tags",
        json={"text": "1girl, smile, 1girl, blue_hair, smile"},
    )
    assert resp.status_code == 200
    # Response reflects the deduped text, no trailing newline.
    assert resp.json()["text"] == "1girl, smile, blue_hair"
    txt = (project_with_frames.kept_dir / f"{name}.txt").read_text(encoding="utf-8")
    assert txt == "1girl, smile, blue_hair\n"


async def test_put_tags_preserves_description_line(client, project_with_frames: Project):
    """A two-line PUT keeps the description intact while still deduping
    the tag line."""
    name = "ep01__s000_t001_f000010"
    resp = await client.put(
        f"/api/projects/{project_with_frames.slug}/frames/{name}/tags",
        json={"text": "1girl, smile, 1girl\nA caption from the LLM."},
    )
    assert resp.status_code == 200
    txt = (project_with_frames.kept_dir / f"{name}.txt").read_text(encoding="utf-8")
    assert txt == "1girl, smile\nA caption from the LLM.\n"


async def test_put_tags_preserves_existing_description_on_single_line_body(
    client, project_with_frames: Project,
):
    """A single-line PUT must NOT clobber the on-disk description.

    The frontend's tag-pill add/remove path can race ahead of its lazy
    hover-fetch of the sidecar — in that window saveTagsLine has nothing
    to send for line 2 and the body arrives single-line. Treating that
    as 'delete the description' would silently destroy LLM captions any
    time the user added or removed a tag before the description had been
    fetched into memory.
    """
    name = "ep01__s000_t001_f000010"
    # Seed both lines so we can verify line 2 survives.
    (project_with_frames.kept_dir / f"{name}.txt").write_text(
        "1girl, smile\nA young woman smiling.\n", encoding="utf-8",
    )
    resp = await client.put(
        f"/api/projects/{project_with_frames.slug}/frames/{name}/tags",
        json={"text": "1girl, smile, blue_hair"},  # single line, no desc
    )
    assert resp.status_code == 200
    txt = (project_with_frames.kept_dir / f"{name}.txt").read_text(encoding="utf-8")
    assert txt == "1girl, smile, blue_hair\nA young woman smiling.\n"
    # Response carries the merged sidecar (post-dedupe, with description).
    assert resp.json()["text"] == "1girl, smile, blue_hair\nA young woman smiling."


async def test_list_frames_filters_by_tag_query(
    client, project_with_frames: Project,
):
    # The fixture seeds two frames with "1girl, smile" sidecars. Rewrite one
    # so we can prove the filter discriminates on tag content.
    a = "ep01__s000_t001_f000010"
    b = "ep02__s000_t001_f000020"
    (project_with_frames.kept_dir / f"{a}.txt").write_text(
        "1girl, smile, red_hair\n", encoding="utf-8",
    )
    (project_with_frames.kept_dir / f"{b}.txt").write_text(
        "1girl, frown, blue_hair\n", encoding="utf-8",
    )
    base = f"/api/projects/{project_with_frames.slug}/frames"

    # Positive substring: only the frame with "red" matches.
    resp = await client.get(base, params={"query": "red"})
    names = sorted(it["filename"] for it in resp.json()["items"])
    assert names == [a]

    # Negation: ~red excludes that frame.
    resp = await client.get(base, params={"query": "~red"})
    names = sorted(it["filename"] for it in resp.json()["items"])
    assert names == [b]

    # AND across tokens: 1girl AND smile → only frame `a`.
    resp = await client.get(base, params={"query": "1girl smile"})
    names = sorted(it["filename"] for it in resp.json()["items"])
    assert names == [a]

    # Mix of positive and negative: matches frame `b` (has 1girl, no red).
    resp = await client.get(base, params={"query": "1girl ~red"})
    names = sorted(it["filename"] for it in resp.json()["items"])
    assert names == [b]

    # Empty / blank query disables the filter — both frames returned.
    resp = await client.get(base, params={"query": "   "})
    assert resp.json()["count"] == 2

    # `total` always reports the unfiltered-by-query count for the current
    # source/kept_only view, so the UI can render "X / Y" without a second
    # listFrames roundtrip.
    resp = await client.get(base, params={"query": "red"})
    body = resp.json()
    assert body["count"] == 1
    assert body["total"] == 2


async def test_delete_frame_removes_png_and_txt(client, project_with_frames: Project):
    name = "ep01__s000_t001_f000010"
    resp = await client.delete(f"/api/projects/{project_with_frames.slug}/frames/{name}")
    assert resp.status_code == 204
    assert not (project_with_frames.kept_dir / f"{name}.png").exists()
    assert not (project_with_frames.kept_dir / f"{name}.txt").exists()


async def test_bulk_delete(client, project_with_frames: Project):
    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/bulk-delete",
        json={"filenames": [
            "ep01__s000_t001_f000010", "ep02__s000_t001_f000020",
        ]},
    )
    assert resp.status_code == 200
    assert resp.json()["deleted"] == 2
    assert sorted(p.name for p in project_with_frames.kept_dir.iterdir()) == []


async def test_bulk_export_zips_image_and_sidecar_pairs(
    client, project_with_frames: Project,
):
    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/bulk-export",
        json={"filenames": [
            "ep01__s000_t001_f000010", "ep02__s000_t001_f000020",
        ]},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/zip"

    import io
    import zipfile

    zf = zipfile.ZipFile(io.BytesIO(resp.content))
    names = sorted(zf.namelist())
    assert names == [
        "ep01__s000_t001_f000010.png", "ep01__s000_t001_f000010.txt",
        "ep02__s000_t001_f000020.png", "ep02__s000_t001_f000020.txt",
    ]
    assert zf.read("ep01__s000_t001_f000010.txt").decode() == "1girl, smile\n"


async def test_bulk_export_prefers_crop_derivative_under_original_name(
    client, project_with_frames: Project,
):
    """The zip must contain the crop's pixels but keep the original's base
    name — matching the retag/review paths' image-resolution rule."""
    name = "ep01__s000_t001_f000010"
    crop = np.full((32, 32, 3), 77, dtype=np.uint8)
    Image.fromarray(crop).save(project_with_frames.kept_dir / f"{name}_crop.png")

    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/bulk-export",
        json={"filenames": [name]},
    )
    assert resp.status_code == 200

    import io
    import zipfile

    zf = zipfile.ZipFile(io.BytesIO(resp.content))
    assert zf.namelist() == [f"{name}.png", f"{name}.txt"]
    img = Image.open(io.BytesIO(zf.read(f"{name}.png")))
    assert np.array(img).mean() > 50  # the crop's pixel value, not the original's


async def test_bulk_export_missing_sidecar_becomes_empty_txt(
    client, project_with_frames: Project,
):
    name = "ep01__s000_t001_f000010"
    (project_with_frames.kept_dir / f"{name}.txt").unlink()

    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/bulk-export",
        json={"filenames": [name]},
    )
    assert resp.status_code == 200

    import io
    import zipfile

    zf = zipfile.ZipFile(io.BytesIO(resp.content))
    assert zf.read(f"{name}.txt") == b""


async def test_bulk_export_skips_frames_missing_on_disk(
    client, project_with_frames: Project,
):
    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/bulk-export",
        json={"filenames": ["ep01__s000_t001_f000010", "does_not_exist"]},
    )
    assert resp.status_code == 200

    import io
    import zipfile

    zf = zipfile.ZipFile(io.BytesIO(resp.content))
    assert zf.namelist() == [
        "ep01__s000_t001_f000010.png", "ep01__s000_t001_f000010.txt",
    ]


async def test_bulk_tags_replace_uses_regex(client, project_with_frames: Project):
    name = "ep01__s000_t001_f000010"
    # Write a known tag set first.
    (project_with_frames.kept_dir / f"{name}.txt").write_text("red_eyes, blue_hair\n")
    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/bulk-tags-replace",
        json={
            "filenames": [name],
            "pattern": r"red_eyes",
            "replacement": "ruby_eyes",
            "case_insensitive": False,
        },
    )
    assert resp.status_code == 200
    assert resp.json()["changed"] >= 1
    text = (project_with_frames.kept_dir / f"{name}.txt").read_text(encoding="utf-8")
    assert "ruby_eyes" in text
    assert "red_eyes" not in text


async def test_bulk_tags_replace_invalid_regex_returns_422(
    client, project_with_frames: Project
):
    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/bulk-tags-replace",
        json={"filenames": [], "pattern": "[unclosed", "replacement": ""},
    )
    assert resp.status_code == 422


async def test_bulk_tags_replace_only_touches_first_line(
    client, project_with_frames: Project,
):
    """The regex must match the danbooru tag line only — the LLM description
    on row two stays byte-identical so users can rewrite tags without losing
    captions written by a separate model."""
    name = "ep01__s000_t001_f000010"
    (project_with_frames.kept_dir / f"{name}.txt").write_text(
        "red_eyes, blue_hair\nA young woman with red eyes stands in a park.\n",
        encoding="utf-8",
    )
    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/bulk-tags-replace",
        json={
            "filenames": [name],
            "pattern": r"red_eyes",
            "replacement": "ruby_eyes",
        },
    )
    assert resp.status_code == 200
    text = (project_with_frames.kept_dir / f"{name}.txt").read_text(encoding="utf-8")
    # Tag line rewritten…
    assert text.startswith("ruby_eyes, blue_hair\n")
    # …description line untouched (still says "red eyes").
    assert "A young woman with red eyes" in text


async def test_bulk_tags_replace_can_prepend_a_tag(
    client, project_with_frames: Project,
):
    """Demonstrates the "how to add tags" answer for the user: anchored
    regexes act as insertion points."""
    name = "ep01__s000_t001_f000010"
    (project_with_frames.kept_dir / f"{name}.txt").write_text(
        "1girl, smile\n", encoding="utf-8",
    )
    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/bulk-tags-replace",
        json={
            "filenames": [name],
            "pattern": r"^",
            "replacement": "masterpiece, ",
        },
    )
    assert resp.status_code == 200
    text = (project_with_frames.kept_dir / f"{name}.txt").read_text(encoding="utf-8")
    assert text == "masterpiece, 1girl, smile\n"


async def test_bulk_retag_llm_422_when_no_model(
    client, project_with_frames: Project,
):
    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/bulk-retag-llm",
        json={"filenames": ["ep01__s000_t001_f000010"]},
    )
    assert resp.status_code == 422


async def test_bulk_retag_danbooru_prefers_crop_derivative(
    client, app, project_with_frames: Project,
):
    """When a `_crop` derivative is on disk for an original, the WD14
    tagger must run on the cropped pixels but write the result to the
    *original's* sidecar — there is only ever one .txt per kept frame and
    training pairs the crop's image with that single sidecar at staging."""
    name = "ep01__s000_t001_f000010"
    # Distinct pixel values so the fake tagger can prove which image it saw.
    original = np.full((128, 128, 3), 200, dtype=np.uint8)
    crop = np.full((64, 64, 3), 50, dtype=np.uint8)
    Image.fromarray(original).save(project_with_frames.kept_dir / f"{name}.png")
    Image.fromarray(crop).save(project_with_frames.kept_dir / f"{name}_crop.png")
    (project_with_frames.kept_dir / f"{name}.txt").write_text(
        "old_orig_tags\nkeep_this_caption\n", encoding="utf-8",
    )

    seen_pixel_means: list[float] = []

    class FakeTagger:
        def tag(self, arr):
            seen_pixel_means.append(float(arr.mean()))

            class Result:
                text = "from_crop_image"

            return Result()

    app.state._tagger = FakeTagger()

    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/bulk-retag-danbooru",
        json={"filenames": [name]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["retagged"] == 1
    # The original's filename is the row the user sees — UI badge updates
    # target it directly (the crop row is filtered out of the grid).
    assert body["effective_filenames"] == [name]

    # The tagger saw the crop's pixels (~50), not the original's (~200).
    assert seen_pixel_means and seen_pixel_means[0] < 100

    # Original sidecar updated; description on row 2 preserved.
    orig_txt = (project_with_frames.kept_dir / f"{name}.txt").read_text(
        encoding="utf-8",
    )
    assert orig_txt.startswith("from_crop_image\n")
    assert "keep_this_caption" in orig_txt

    # No `_crop.txt` is created — the derivative is image-only.
    assert not (project_with_frames.kept_dir / f"{name}_crop.txt").exists()


async def test_bulk_retag_danbooru_uses_original_when_no_crop(
    client, app, project_with_frames: Project,
):
    """Sanity: original-only frames keep the existing single-sidecar
    behavior — the retarget rule only kicks in when a crop sibling exists."""
    name = "ep01__s000_t001_f000010"

    class FakeTagger:
        def tag(self, arr):  # noqa: D401, ARG002
            class Result:
                text = "wd14_only"

            return Result()

    app.state._tagger = FakeTagger()

    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/bulk-retag-danbooru",
        json={"filenames": [name]},
    )
    assert resp.status_code == 200
    assert resp.json()["effective_filenames"] == [name]
    txt = (project_with_frames.kept_dir / f"{name}.txt").read_text(encoding="utf-8")
    assert txt.startswith("wd14_only\n")


def test_tagger_applies_project_blacklist(app, project_with_frames: Project):
    """The WD14 retag path must honor the project's tag blacklist.

    The blacklist is persisted as ``thresholds_overrides["tag"]["exclude_tags"]``
    (Settings → Workflow). The pipeline applies it by building
    ``Tagger(thresholds.tag)``; the server's re-tag path must feed the same
    effective config into its Tagger, otherwise blacklisted tags are never
    stripped on re-tag — the bug this guards against.
    """
    from types import SimpleNamespace

    from neme_anima.server.api.frames import _get_or_make_tagger

    project_with_frames.thresholds_overrides = {
        "tag": {"exclude_tags": ["solo", "simple background"]}
    }
    # No injected app.state._tagger → the real Tagger is built from config.
    tagger = _get_or_make_tagger(SimpleNamespace(app=app), project_with_frames)

    assert tuple(tagger.cfg.exclude_tags) == ("solo", "simple background")
    # The pure composition path proves the exclusion actually fires; no GPU.
    text = tagger._compose_text(
        general={"1girl": 0.9, "solo": 0.8, "simple background": 0.7},
        character={},
    )
    tags = [t for t in text.split(", ") if t]
    assert "1girl" in tags
    assert "solo" not in tags
    assert "simple background" not in tags


def test_tagger_blacklist_matches_underscore_form(app, project_with_frames: Project):
    """Blacklist entries in danbooru underscore form must strip space-form tags.

    Danbooru tags are conventionally written with underscores
    (``simple_background``), and the blacklist input accepts them verbatim. But
    WD14 emits the on-disk space form (``simple background``) because
    ``TagConfig.no_underline=True``. An exact-match exclusion therefore silently
    ignored every multi-word blacklist entry — the blacklist looked completely
    inert because most blacklist-worthy tags are multi-word. The exclusion must
    normalize underscores/case so either form the user types matches what WD14
    produces.
    """
    from types import SimpleNamespace

    from neme_anima.server.api.frames import _get_or_make_tagger

    project_with_frames.thresholds_overrides = {
        "tag": {"exclude_tags": ["Simple_Background", "looking_at_viewer"]}
    }
    tagger = _get_or_make_tagger(SimpleNamespace(app=app), project_with_frames)

    text = tagger._compose_text(
        general={
            "1girl": 0.9,
            "simple background": 0.8,
            "looking at viewer": 0.7,
        },
        character={},
    )
    tags = [t for t in text.split(", ") if t]
    assert "1girl" in tags
    assert "simple background" not in tags
    assert "looking at viewer" not in tags


def test_tagger_honors_injected_tagger(app, project_with_frames: Project):
    """A test/preload-injected ``app.state._tagger`` is returned verbatim so the
    GPU-bypass seam other tests rely on keeps working."""
    from types import SimpleNamespace

    from neme_anima.server.api.frames import _get_or_make_tagger

    sentinel = object()
    app.state._tagger = sentinel
    assert _get_or_make_tagger(SimpleNamespace(app=app), project_with_frames) is sentinel


async def test_bulk_retag_llm_prefers_crop_derivative(
    client, project_with_frames: Project, monkeypatch,
):
    """Same retarget rule for the LLM path: the description is generated
    from the crop's pixels but written to the original's sidecar — the
    crop is image-only and the original `.txt` is the single source of
    truth for tags + caption."""
    name = "ep01__s000_t001_f000010"

    # Configure a model so the route gets past its 422 guard.
    project_with_frames.llm.enabled = True
    project_with_frames.llm.model = "fake-model"
    project_with_frames.llm.endpoint = "http://localhost:1234"
    project_with_frames.save()

    original = np.full((128, 128, 3), 200, dtype=np.uint8)
    crop = np.full((64, 64, 3), 50, dtype=np.uint8)
    Image.fromarray(original).save(project_with_frames.kept_dir / f"{name}.png")
    Image.fromarray(crop).save(project_with_frames.kept_dir / f"{name}_crop.png")
    (project_with_frames.kept_dir / f"{name}.txt").write_text(
        "orig_tags\nold_orig_caption\n", encoding="utf-8",
    )

    seen_image_paths: list[Path] = []
    seen_danbooru: list[str | None] = []

    def fake_describe_image(
        *, endpoint, model, image_path, prompt, danbooru_tags, api_key=None,
        disable_thinking=False,
    ):
        seen_image_paths.append(image_path)
        seen_danbooru.append(danbooru_tags)
        return "Description of the cropped subject."

    monkeypatch.setattr(
        "neme_anima.llm.describe_image", fake_describe_image,
    )

    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/bulk-retag-llm",
        json={"filenames": [name]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["described"] == 1
    assert body["effective_filenames"] == [name]

    # describe_image was passed the crop's PNG path, not the original.
    assert seen_image_paths == [
        project_with_frames.kept_dir / f"{name}_crop.png",
    ]
    # Danbooru hint comes from the original's sidecar (the only one).
    assert seen_danbooru == ["orig_tags"]

    # Original sidecar got the new description; tag line preserved.
    orig_txt = (project_with_frames.kept_dir / f"{name}.txt").read_text(
        encoding="utf-8",
    )
    assert orig_txt.startswith("orig_tags\n")
    assert "Description of the cropped subject." in orig_txt

    # No `_crop.txt` is created — the derivative is image-only.
    assert not (project_with_frames.kept_dir / f"{name}_crop.txt").exists()


async def test_bulk_retag_llm_resolves_crop_filename_to_original(
    client, project_with_frames: Project, monkeypatch,
):
    """If a `_crop` filename is passed directly (legacy callers, manual
    API hits), we treat it as the original it derives from: tag the crop
    image, write to the original's sidecar, and report the original as
    the effective filename. There is no `_crop_crop` ghost."""
    name = "ep01__s000_t001_f000010"
    crop_name = f"{name}_crop"

    project_with_frames.llm.enabled = True
    project_with_frames.llm.model = "fake-model"
    project_with_frames.save()

    original = np.full((64, 64, 3), 200, dtype=np.uint8)
    crop = np.full((64, 64, 3), 80, dtype=np.uint8)
    Image.fromarray(original).save(project_with_frames.kept_dir / f"{name}.png")
    Image.fromarray(crop).save(project_with_frames.kept_dir / f"{crop_name}.png")
    (project_with_frames.kept_dir / f"{name}.txt").write_text(
        "orig_tags\n", encoding="utf-8",
    )

    captured: list[Path] = []

    def fake_describe_image(
        *, endpoint, model, image_path, prompt, danbooru_tags, api_key=None,
        disable_thinking=False,
    ):
        captured.append(image_path)
        return "ok"

    monkeypatch.setattr(
        "neme_anima.llm.describe_image", fake_describe_image,
    )

    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/bulk-retag-llm",
        json={"filenames": [crop_name]},
    )
    assert resp.status_code == 200
    assert resp.json()["effective_filenames"] == [name]
    # Crop pixels are what we asked the LLM to describe.
    assert captured == [project_with_frames.kept_dir / f"{crop_name}.png"]
    # Description landed on the original's sidecar, not a `_crop.txt`.
    orig_txt = (project_with_frames.kept_dir / f"{name}.txt").read_text(
        encoding="utf-8",
    )
    assert "ok" in orig_txt
    assert not (project_with_frames.kept_dir / f"{crop_name}.txt").exists()


# --- LLM tag review --------------------------------------------------------- #

_REVIEW_CSV = (
    'blonde_hair,0,1981860,"yellow_hair"\n'
    "smile,0,1000000,\n"
    "halo,0,414828,\n"
)


def _write_review_vocab(app) -> None:
    """Drop a tiny danbooru CSV into the app's state dir so review can run."""
    (app.state.state_dir / "danbooru-tags.csv").write_text(_REVIEW_CSV, encoding="utf-8")


async def test_review_tags_422_when_no_model(client, project_with_frames: Project):
    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/"
        "ep01__s000_t001_f000010/review-tags",
    )
    assert resp.status_code == 422
    assert "model" in resp.json()["detail"].lower()


async def test_review_tags_422_when_vocab_missing(
    client, project_with_frames: Project,
):
    project_with_frames.llm.model = "fake-model"
    project_with_frames.save()
    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/"
        "ep01__s000_t001_f000010/review-tags",
    )
    assert resp.status_code == 422
    assert "vocabulary" in resp.json()["detail"].lower()


async def test_review_tags_reconciles_model_output(
    client, app, project_with_frames: Project, monkeypatch,
):
    name = "ep01__s000_t001_f000010"
    project_with_frames.llm.model = "fake-model"
    project_with_frames.save()
    _write_review_vocab(app)
    (project_with_frames.kept_dir / f"{name}.txt").write_text(
        "1girl, smile, blonde hair\nA caption to preserve.\n", encoding="utf-8",
    )

    seen_image: list[Path] = []
    seen_existing: list[list[str]] = []

    def fake_review_tags(*, endpoint, model, image_path, existing_tags, search_fn, **kw):
        seen_image.append(image_path)
        seen_existing.append(existing_tags)
        return {
            "keep": ["1girl"],  # ignored — keep is derived
            "remove": [{"tag": "smile", "reason": "not smiling"}],
            "add": [
                {"tag": "halo", "reason": "ring above head"},
                {"tag": "yellow_hair", "reason": "hair"},  # alias of existing -> dropped
                {"tag": "not_a_real_tag", "reason": "bogus"},  # dropped
            ],
        }

    monkeypatch.setattr("neme_anima.llm.review_tags", fake_review_tags)

    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/{name}/review-tags",
    )
    assert resp.status_code == 200
    body = resp.json()

    # The model saw the original tags (the only sidecar) and the original image.
    assert seen_existing == [["1girl", "smile", "blonde hair"]]
    assert seen_image == [project_with_frames.kept_dir / f"{name}.png"]

    assert body["keep"] == ["1girl", "blonde hair"]  # existing minus removed
    assert [r["tag"] for r in body["remove"]] == ["smile"]
    assert [a["tag"] for a in body["add"]] == ["halo"]
    assert body["proposed_final"] == ["1girl", "blonde hair", "halo"]
    assert body["effective_filename"] == name
    # Read-only: the sidecar must be untouched, caption preserved.
    on_disk = (project_with_frames.kept_dir / f"{name}.txt").read_text(encoding="utf-8")
    assert on_disk == "1girl, smile, blonde hair\nA caption to preserve.\n"


async def test_review_tags_prefers_crop_image(
    client, app, project_with_frames: Project, monkeypatch,
):
    """Like the retag paths: review the crop pixels, tags from the original."""
    name = "ep01__s000_t001_f000010"
    project_with_frames.llm.model = "fake-model"
    project_with_frames.save()
    _write_review_vocab(app)
    original = np.full((64, 64, 3), 200, dtype=np.uint8)
    crop = np.full((32, 32, 3), 40, dtype=np.uint8)
    Image.fromarray(original).save(project_with_frames.kept_dir / f"{name}.png")
    Image.fromarray(crop).save(project_with_frames.kept_dir / f"{name}_crop.png")

    seen_image: list[Path] = []

    def fake_review_tags(*, image_path, **kw):
        seen_image.append(image_path)
        return {"keep": [], "remove": [], "add": []}

    monkeypatch.setattr("neme_anima.llm.review_tags", fake_review_tags)

    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/{name}/review-tags",
    )
    assert resp.status_code == 200
    assert seen_image == [project_with_frames.kept_dir / f"{name}_crop.png"]
    assert resp.json()["effective_filename"] == name


async def test_review_tags_surfaces_llm_error(
    client, app, project_with_frames: Project, monkeypatch,
):
    name = "ep01__s000_t001_f000010"
    project_with_frames.llm.model = "fake-model"
    project_with_frames.save()
    _write_review_vocab(app)

    def fake_review_tags(**kw):
        from neme_anima.llm import LLMUnavailable
        raise LLMUnavailable("context window too small")

    monkeypatch.setattr("neme_anima.llm.review_tags", fake_review_tags)

    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/{name}/review-tags",
    )
    assert resp.status_code == 422
    assert "context" in resp.json()["detail"].lower()


async def test_list_frames_has_sidecar_flags(
    client, project_with_frames: Project,
):
    """The grid uses these flags for badges and overwrite warnings.

    They must reflect populated sidecar sections, not just file existence.
    """
    described = "ep01__s000_t001_f000010"
    plain = "ep02__s000_t001_f000020"
    (project_with_frames.kept_dir / f"{described}.txt").write_text(
        "1girl, smile\nA young woman smiling against a wood panel wall.\n",
        encoding="utf-8",
    )
    (project_with_frames.kept_dir / f"{plain}.txt").write_text(
        "1girl, smile\n", encoding="utf-8",
    )
    resp = await client.get(f"/api/projects/{project_with_frames.slug}/frames")
    assert resp.status_code == 200
    by_name = {f["filename"]: f for f in resp.json()["items"]}
    assert by_name[described]["has_description"] is True
    assert by_name[described]["has_tags"] is True
    assert by_name[plain]["has_description"] is False
    assert by_name[plain]["has_tags"] is True

    (project_with_frames.kept_dir / f"{plain}.txt").write_text(
        "\n", encoding="utf-8",
    )
    resp = await client.get(f"/api/projects/{project_with_frames.slug}/frames")
    by_name = {f["filename"]: f for f in resp.json()["items"]}
    assert by_name[plain]["has_tags"] is False


async def test_get_description_returns_only_second_line(
    client, project_with_frames: Project,
):
    name = "ep01__s000_t001_f000010"
    (project_with_frames.kept_dir / f"{name}.txt").write_text(
        "1girl, smile\nA young woman smiling against a wood panel wall.\n",
        encoding="utf-8",
    )
    resp = await client.get(
        f"/api/projects/{project_with_frames.slug}/frames/{name}/description"
    )
    assert resp.status_code == 200
    assert resp.json()["text"] == "A young woman smiling against a wood panel wall."


async def test_put_description_preserves_danbooru_line(
    client, project_with_frames: Project,
):
    name = "ep01__s000_t001_f000010"
    (project_with_frames.kept_dir / f"{name}.txt").write_text(
        "1girl, smile\nold description\n", encoding="utf-8",
    )
    resp = await client.put(
        f"/api/projects/{project_with_frames.slug}/frames/{name}/description",
        json={"text": "brand new caption"},
    )
    assert resp.status_code == 200
    text = (project_with_frames.kept_dir / f"{name}.txt").read_text(encoding="utf-8")
    assert text == "1girl, smile\nbrand new caption\n"


async def test_put_description_empty_collapses_to_one_line(
    client, project_with_frames: Project,
):
    """Clearing the description must round-trip back to the single-line
    sidecar form so files written before LLM tagging stay byte-clean."""
    name = "ep01__s000_t001_f000010"
    (project_with_frames.kept_dir / f"{name}.txt").write_text(
        "1girl, smile\nold description\n", encoding="utf-8",
    )
    resp = await client.put(
        f"/api/projects/{project_with_frames.slug}/frames/{name}/description",
        json={"text": ""},
    )
    assert resp.status_code == 200
    text = (project_with_frames.kept_dir / f"{name}.txt").read_text(encoding="utf-8")
    assert text == "1girl, smile\n"


async def test_get_frame_image(client, project_with_frames: Project):
    name = "ep01__s000_t001_f000010"
    resp = await client.get(f"/api/projects/{project_with_frames.slug}/frames/{name}/image")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("image/png")
    assert len(resp.content) > 0


@pytest.mark.parametrize("legacy", [False, True])
async def test_manual_crop_switch(client, project_with_frames: Project, legacy):
    project = project_with_frames
    if legacy:
        config = project.root / "project.json"
        data = json.loads(config.read_text(encoding="utf-8"))
        del data["manual_crop_enabled"]
        config.write_text(json.dumps(data), encoding="utf-8")

    name = "ep01__s000_t001_f000010"
    project_url = f"/api/projects/{project.slug}"
    crop_url = f"{project_url}/frames/{name}/crop"
    rect = {"x": 0, "y": 0, "width": 10, "height": 10}
    derivative = project.kept_dir / f"{name}_crop.png"
    spec = project.kept_dir / f"{name}.crop.json"
    assert (await client.get(project_url)).json()["manual_crop_enabled"] is False
    assert (await client.post(crop_url, json=rect)).status_code == 409
    assert (await client.patch(project_url, json={"manual_crop_enabled": "false"})).status_code == 422
    assert not derivative.exists()
    assert not spec.exists()

    assert (await client.patch(project_url, json={"manual_crop_enabled": True})).status_code == 200
    assert (await client.get(project_url)).json()["manual_crop_enabled"] is True
    assert (await client.post(crop_url, json=rect)).status_code == 200
    saved = derivative.read_bytes()

    assert (await client.patch(project_url, json={"manual_crop_enabled": False})).status_code == 200
    assert (await client.post(crop_url, json={**rect, "width": 5})).status_code == 409
    assert derivative.read_bytes() == saved
    assert (await client.get(crop_url)).json() == rect


@pytest.mark.usefixtures("manual_crop_enabled")
async def test_crop_creates_image_only_derivative(
    client, project_with_frames: Project, tmp_path: Path,
) -> None:
    """Cropping produces a NEW image-only derivative and leaves the source
    untouched. Tags stay on the original's `<name>.txt` — there is only
    ever one .txt per kept frame, and training pairs the crop with that
    sidecar at staging time."""
    # Replace the 16×16 fixture image with a larger one so we can crop a
    # meaningful sub-rectangle and verify dimensions.
    name = "ep01__s000_t001_f000010"
    big = np.zeros((100, 200, 3), dtype=np.uint8)
    Image.fromarray(big).save(project_with_frames.kept_dir / f"{name}.png")
    orig_txt = project_with_frames.kept_dir / f"{name}.txt"
    orig_text_before = orig_txt.read_text(encoding="utf-8")

    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/{name}/crop",
        json={"x": 10, "y": 20, "width": 80, "height": 60},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["filename"] == f"{name}_crop"
    assert body["video_stem"] == "ep01"

    # Original still on disk.
    assert (project_with_frames.kept_dir / f"{name}.png").exists()
    # New cropped derivative on disk with the right size.
    new_png = project_with_frames.kept_dir / f"{name}_crop.png"
    assert new_png.exists()
    with Image.open(new_png) as im:
        assert im.size == (80, 60)
    # No `_crop.txt` is created — crop is image-only.
    assert not (project_with_frames.kept_dir / f"{name}_crop.txt").exists()
    # Original sidecar untouched.
    assert orig_txt.read_text(encoding="utf-8") == orig_text_before


@pytest.mark.usefixtures("manual_crop_enabled")
async def test_crop_removes_legacy_crop_txt(
    client, project_with_frames: Project,
) -> None:
    """Projects from before the image-only-derivative change may still
    have a `<name>_crop.txt` on disk. Re-cropping must wipe it so the
    trainer-staging step doesn't see a phantom paired sidecar."""
    name = "ep01__s000_t001_f000010"
    big = np.zeros((100, 200, 3), dtype=np.uint8)
    Image.fromarray(big).save(project_with_frames.kept_dir / f"{name}.png")
    legacy = project_with_frames.kept_dir / f"{name}_crop.txt"
    legacy.write_text("stale tags\n", encoding="utf-8")

    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/{name}/crop",
        json={"x": 0, "y": 0, "width": 50, "height": 50},
    )
    assert resp.status_code == 200
    assert not legacy.exists()


@pytest.mark.usefixtures("manual_crop_enabled")
async def test_crop_clamps_oob_rectangle(
    client, project_with_frames: Project,
) -> None:
    name = "ep01__s000_t001_f000010"
    big = np.zeros((100, 100, 3), dtype=np.uint8)
    Image.fromarray(big).save(project_with_frames.kept_dir / f"{name}.png")
    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/{name}/crop",
        json={"x": 90, "y": 90, "width": 999, "height": 999},
    )
    assert resp.status_code == 200
    new_png = project_with_frames.kept_dir / f"{name}_crop.png"
    with Image.open(new_png) as im:
        # Clamped to the bottom-right 10×10 corner.
        assert im.size == (10, 10)


@pytest.mark.usefixtures("manual_crop_enabled")
async def test_crop_404_for_unknown_frame(
    client, project_with_frames: Project,
) -> None:
    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/nope/crop",
        json={"x": 0, "y": 0, "width": 10, "height": 10},
    )
    assert resp.status_code == 404


@pytest.mark.usefixtures("manual_crop_enabled")
async def test_crop_overwrites_previous_derivative(
    client, project_with_frames: Project,
) -> None:
    """Re-cropping the same original must overwrite the derivative (single
    crop per original) and update the .crop.json sidecar — otherwise the
    user would accumulate _crop1/_crop2/... and lose the round-trip."""
    name = "ep01__s000_t001_f000010"
    big = np.zeros((100, 200, 3), dtype=np.uint8)
    Image.fromarray(big).save(project_with_frames.kept_dir / f"{name}.png")
    url = f"/api/projects/{project_with_frames.slug}/frames/{name}/crop"

    r1 = await client.post(url, json={"x": 0, "y": 0, "width": 50, "height": 50})
    assert r1.status_code == 200
    r2 = await client.post(url, json={"x": 10, "y": 20, "width": 80, "height": 60})
    assert r2.status_code == 200

    # Same filename for both responses — we never produce _crop2.
    assert r1.json()["filename"] == r2.json()["filename"] == f"{name}_crop"
    # Derivative reflects the LATEST crop dimensions.
    new_png = project_with_frames.kept_dir / f"{name}_crop.png"
    with Image.open(new_png) as im:
        assert im.size == (80, 60)
    # Sidecar reflects the latest rect.
    spec = project_with_frames.kept_dir / f"{name}.crop.json"
    import json as _json
    assert _json.loads(spec.read_text()) == {
        "x": 10, "y": 20, "width": 80, "height": 60,
    }


@pytest.mark.usefixtures("manual_crop_enabled")
async def test_get_crop_rect_returns_saved_rectangle(
    client, project_with_frames: Project,
) -> None:
    name = "ep01__s000_t001_f000010"
    big = np.zeros((100, 200, 3), dtype=np.uint8)
    Image.fromarray(big).save(project_with_frames.kept_dir / f"{name}.png")
    await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/{name}/crop",
        json={"x": 10, "y": 20, "width": 80, "height": 60},
    )
    resp = await client.get(
        f"/api/projects/{project_with_frames.slug}/frames/{name}/crop"
    )
    assert resp.status_code == 200
    assert resp.json() == {"x": 10, "y": 20, "width": 80, "height": 60}


async def test_get_crop_rect_404_when_no_crop(
    client, project_with_frames: Project,
) -> None:
    """The modal uses the 404 as the "no overlay, start full-image" signal."""
    name = "ep01__s000_t001_f000010"
    resp = await client.get(
        f"/api/projects/{project_with_frames.slug}/frames/{name}/crop"
    )
    assert resp.status_code == 404


@pytest.mark.usefixtures("manual_crop_enabled")
async def test_deleting_original_also_clears_crop_artifacts(
    client, project_with_frames: Project,
) -> None:
    """Otherwise an orphaned sidecar would attach itself to the next frame
    that happens to be added with the same filename."""
    name = "ep01__s000_t001_f000010"
    big = np.zeros((100, 200, 3), dtype=np.uint8)
    Image.fromarray(big).save(project_with_frames.kept_dir / f"{name}.png")
    await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/{name}/crop",
        json={"x": 10, "y": 20, "width": 80, "height": 60},
    )
    deriv = project_with_frames.kept_dir / f"{name}_crop.png"
    spec = project_with_frames.kept_dir / f"{name}.crop.json"
    assert deriv.exists() and spec.exists()

    resp = await client.delete(
        f"/api/projects/{project_with_frames.slug}/frames/{name}"
    )
    assert resp.status_code == 204
    assert not deriv.exists()
    assert not spec.exists()


@pytest.mark.usefixtures("manual_crop_enabled")
async def test_deleting_derivative_clears_only_sidecar(
    client, project_with_frames: Project,
) -> None:
    """Deleting just the derivative must remove the saved rect (so reopening
    the original starts clean) but leave the original alone."""
    name = "ep01__s000_t001_f000010"
    big = np.zeros((100, 200, 3), dtype=np.uint8)
    Image.fromarray(big).save(project_with_frames.kept_dir / f"{name}.png")
    await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/{name}/crop",
        json={"x": 10, "y": 20, "width": 80, "height": 60},
    )
    spec = project_with_frames.kept_dir / f"{name}.crop.json"
    assert spec.exists()

    resp = await client.delete(
        f"/api/projects/{project_with_frames.slug}/frames/{name}_crop"
    )
    assert resp.status_code == 204
    assert not spec.exists()
    # Original untouched.
    assert (project_with_frames.kept_dir / f"{name}.png").exists()


async def test_frame_filename_with_backslash_traversal_is_rejected(
    client, project_with_frames: Project,
):
    """On Windows ``\\`` is a path separator, so a crafted name must not be
    able to walk out of ``kept/``. The check is OS-independent."""
    for bad in ("..%5C..%5Cproject.json", "a%5Cb", "%5C..%5Cx"):
        resp = await client.delete(
            f"/api/projects/{project_with_frames.slug}/frames/{bad}",
        )
        assert resp.status_code == 400, bad
        assert (project_with_frames.root / "project.json").exists()


# ------------------------------------------------- thumbnails + fast export


async def test_frame_thumb_returns_small_cached_jpeg(client, project_with_frames: Project):
    name = "ep01__s000_t001_f000010"
    big = np.random.randint(0, 255, (1024, 768, 3), dtype=np.uint8)
    Image.fromarray(big).save(project_with_frames.kept_dir / f"{name}.png")
    url = f"/api/projects/{project_with_frames.slug}/frames/{name}/thumb?size=256"
    resp = await client.get(url)
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/jpeg"
    import io

    with Image.open(io.BytesIO(resp.content)) as im:
        assert max(im.size) == 256
    assert len(resp.content) < (project_with_frames.kept_dir / f"{name}.png").stat().st_size / 5
    # Second hit is served from the on-disk cache (same bytes).
    assert (await client.get(url)).content == resp.content


async def test_frame_thumb_refreshes_after_recrop(client, project_with_frames: Project):
    name = "ep01__s000_t001_f000010"
    url = f"/api/projects/{project_with_frames.slug}/frames/{name}/thumb?size=64"
    first = (await client.get(url)).content
    Image.fromarray(np.full((16, 16, 3), 255, dtype=np.uint8)).save(
        project_with_frames.kept_dir / f"{name}.png")
    assert (await client.get(url)).content != first


async def test_frame_thumb_unreadable_png_is_a_clear_422(client, project_with_frames: Project):
    name = "ep01__s000_t001_f000010"
    (project_with_frames.kept_dir / f"{name}.png").write_bytes(b"truncated")
    resp = await client.get(
        f"/api/projects/{project_with_frames.slug}/frames/{name}/thumb")
    assert resp.status_code == 422
    assert "thumbnail failed" in resp.json()["detail"]


async def test_frame_thumb_404_and_traversal(client, project_with_frames: Project):
    base = f"/api/projects/{project_with_frames.slug}/frames"
    assert (await client.get(f"{base}/nope/thumb")).status_code == 404
    assert (await client.get(f"{base}/..%5Cproject/thumb")).status_code in (400, 404)


async def test_export_prepare_then_download(client, project_with_frames: Project, tmp_path: Path):
    base = f"/api/projects/{project_with_frames.slug}"
    resp = await client.post(f"{base}/frames/export-prepare", json={"filenames": [
        "ep01__s000_t001_f000010", "ep02__s000_t001_f000020", "ghost",
    ]})
    assert resp.status_code == 200, resp.text
    info = resp.json()
    assert info["count"] == 2 and info["missing"] == ["ghost"] and info["size"] > 0

    dl = await client.get(f"{base}/exports/{info['token']}")
    assert dl.status_code == 200
    assert "attachment" in dl.headers["content-disposition"]
    import io
    import zipfile

    zf = zipfile.ZipFile(io.BytesIO(dl.content))
    assert len(zf.namelist()) == 4
    # PNG is already compressed: storing must not re-deflate it.
    assert all(i.compress_type == zipfile.ZIP_STORED for i in zf.infolist())


async def test_export_prepare_with_nothing_on_disk_is_404(client, project_with_frames: Project):
    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/export-prepare",
        json={"filenames": ["ghost"]})
    assert resp.status_code == 404
    assert "none of the 1" in resp.json()["detail"]


async def test_export_download_rejects_bad_or_expired_token(client, project_with_frames: Project):
    base = f"/api/projects/{project_with_frames.slug}/exports"
    assert (await client.get(f"{base}/..%2Fx")).status_code in (400, 404)
    assert (await client.get(f"{base}/{'a' * 24}")).status_code == 404


async def test_export_dedupes_original_and_crop_names(client, project_with_frames: Project):
    name = "ep01__s000_t001_f000010"
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(
        project_with_frames.kept_dir / f"{name}_crop.png")
    resp = await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/bulk-export",
        json={"filenames": [name, f"{name}_crop"]})
    import io
    import zipfile

    names = zipfile.ZipFile(io.BytesIO(resp.content)).namelist()
    assert sorted(names) == [f"{name}.png", f"{name}.txt"]
    assert resp.headers["x-neme-exported"] == "1"


async def test_bulk_export_leaves_no_temp_files_behind(client, project_with_frames: Project, app):
    await client.post(
        f"/api/projects/{project_with_frames.slug}/frames/bulk-export",
        json={"filenames": ["ep01__s000_t001_f000010"]})
    left = list((app.state.state_dir / "exports").glob("*.zip"))
    assert left == []


async def test_list_frames_survives_torn_metadata_tail(client, project_with_frames: Project):
    with open(project_with_frames.metadata_path, "ab") as f:
        f.write(b'{"filename": "x", "kept": tr\x00\x00')
    resp = await client.get(f"/api/projects/{project_with_frames.slug}/frames")
    assert resp.status_code == 200
    assert resp.json()["count"] == 2


# ---- Fase 6: the SQLite index follows every edit made in the grid -----------------------

async def test_ui_edits_keep_the_sqlite_index_in_step(client, project_with_frames: Project):
    from neme_anima.storage import db

    p = project_with_frames
    db.rebuild_all(p)
    assert db.verify(p) == []
    a, b = "ep01__s000_t001_f000010", "ep02__s000_t001_f000020"
    assert (await client.delete(f"/api/projects/{p.slug}/frames/{a}")).status_code == 204
    with db.connect(p.db_path) as conn:
        assert conn.execute("SELECT 1 FROM detections WHERE filename=?", (a,)).fetchone() is None
    assert db.verify(p) == []  # no db-rebuild needed
    resp = await client.post(f"/api/projects/{p.slug}/frames/bulk-delete", json={"filenames": [b]})
    assert resp.status_code == 200
    with db.connect(p.db_path) as conn:
        assert conn.execute("SELECT 1 FROM detections WHERE filename=?", (b,)).fetchone() is None
    assert db.verify(p) == []


async def test_deleting_rejected_updates_index_and_clusters(client, tmp_path):
    from neme_anima.storage import cluster_store as cs
    from tests.test_phase6 import clustered

    p = clustered(tmp_path / "c")
    client._transport.app.state.registry.register(p)
    assert sum(c["members"] for c in cs.list_clusters(p)) == 8
    resp = await client.delete(f"/api/projects/{p.slug}/output/rejected")
    assert resp.status_code == 200 and resp.json()["deleted"] == 8
    assert cs.list_clusters(p) == []  # their members are gone, so are the empty clusters
