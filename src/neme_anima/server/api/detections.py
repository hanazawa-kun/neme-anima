"""REST routes for /api/projects/{slug}/detections (Fase 6).

The Frames tab used to know only ``kept/``. These routes expose every crop the pipeline
wrote, by category, straight from the SQLite index:

* ``matched``     crops routed to a reference character (``output/kept``)
* ``unmatched``   crops that matched nobody (``output/rejected``); ``discovered`` clusters
                  are groups of these (see ``clusters.py``)
* ``low_quality`` crops the quality gate parked in ``output/review/low_quality``
* ``duplicate``   kept crops the dedup pass demoted

plus the **full frame** a crop was cut from. Files are always resolved from the index and
checked to stay inside the project's ``output`` folder, never from a client-supplied path.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel

from neme_anima.fsutil import safe_unlink
from neme_anima.server.api import deps
from neme_anima.storage import cluster_store as cstore
from neme_anima.storage import db
from neme_anima.storage.project import Project
from neme_anima.thumbs import ThumbnailError, get_or_create_thumbnail

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/projects", tags=["detections"])

STATUSES = ("matched", "unmatched", "low_quality", "duplicate")
# Statuses this router may delete. ``matched`` frames carry tags/crops/sidecars and go
# through the frames API, which knows how to clean those up.
DELETABLE = ("unmatched", "low_quality", "duplicate")
_REVALIDATE = {"Cache-Control": "private, no-cache"}

_COLS = ("d.filename, d.video_stem, d.scene_idx, d.tracklet_id, d.status, d.character_slug, "
         "d.ccip_distance, d.edge_sharpness, d.quality, d.score, d.x1, d.y1, d.x2, d.y2, "
         "f.frame_no, f.frame_idx, f.timestamp_s, f.full_frame_path, m.cluster_id")
_FROM = ("FROM detections d JOIN frames f ON f.frame_uid=d.frame_uid "
         "LEFT JOIN cluster_members m ON m.video_stem=d.video_stem AND m.scene_idx=d.scene_idx "
         "AND m.tracklet_id=d.tracklet_id")


def _item(r) -> dict:
    return {
        "filename": r["filename"], "video_stem": r["video_stem"], "scene_idx": r["scene_idx"],
        "tracklet_id": r["tracklet_id"], "status": r["status"],
        "character_slug": r["character_slug"], "ccip_distance": r["ccip_distance"],
        "edge_sharpness": r["edge_sharpness"], "quality": r["quality"], "score": r["score"],
        "bbox": [r["x1"], r["y1"], r["x2"], r["y2"]], "frame_no": r["frame_no"],
        "frame_idx": r["frame_idx"], "timestamp_seconds": r["timestamp_s"],
        "has_full_frame": bool(r["full_frame_path"]), "cluster_id": r["cluster_id"],
    }


def _ready(project: Project) -> None:
    """Older projects have no index yet; building it is derived data, never destructive."""
    db.ensure_index(project)
    cstore.ensure_imported(project)


def _inside_output(project: Project, rel: str | None) -> Path:
    """``rel`` (from the index) as an absolute path, refusing anything outside ``output/``."""
    if not rel:
        raise HTTPException(status_code=404, detail="file not recorded")
    root = (project.root / "output").resolve()
    p = (project.root / rel).resolve()
    try:
        p.relative_to(root)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="file not found") from exc
    if not p.is_file():
        raise HTTPException(status_code=404, detail="file not found on disk")
    return p


def _row(project: Project, filename: str):
    with db.connect(project.db_path) as conn:
        r = conn.execute(f"SELECT {_COLS} {_FROM} WHERE d.filename=?", (filename,)).fetchone()
    if r is None:
        raise HTTPException(status_code=404, detail=f"unknown crop: {filename}")
    return r


@router.get("/{slug}/detections/summary")
def summary(project: Project = Depends(deps.get_project)) -> dict:  # noqa: B008
    """Counts per category for the Frames tab header (sync: sqlite + disk work)."""
    _ready(project)
    with db.connect(project.db_path) as conn:
        by_status = {r[0]: r[1] for r in conn.execute(
            "SELECT status, COUNT(*) FROM detections GROUP BY status")}
        by_character = {r[0]: r[1] for r in conn.execute(
            "SELECT character_slug, COUNT(*) FROM detections WHERE status='matched' "
            "GROUP BY character_slug")}
        reasons: dict[str, int] = {}
        for (q,) in conn.execute(
                "SELECT quality FROM detections WHERE status='low_quality' AND quality!=''"):
            for part in q.split(","):
                reasons[part] = reasons.get(part, 0) + 1
        full = conn.execute(
            "SELECT COUNT(*), COUNT(full_frame_path) FROM frames").fetchone()
    clusters = cstore.list_clusters(project)
    unclustered = cstore.unclustered_page(project, 0, 1)["total"]
    return {
        "counts": {s: by_status.get(s, 0) for s in STATUSES},
        "matched_by_character": by_character,
        "low_quality_reasons": reasons,
        "clusters": len(clusters),
        "clustered_tracklets": sum(c["members"] for c in clusters),
        "edited_clusters": sum(1 for c in clusters if c["edited"]),
        "unclustered": unclustered,
        "frames": full[0], "full_frames": full[1],
    }


@router.get("/{slug}/detections/index")
def index_status(project: Project = Depends(deps.get_project)) -> dict:  # noqa: B008
    """Is the index in line with metadata.jsonl + disk? (a full check: call on demand)."""
    state = db.index_state(project)
    state["cluster_problems"] = cstore.verify(project)
    return state


@router.post("/{slug}/detections/index/rebuild")
def index_rebuild(project: Project = Depends(deps.get_project)) -> dict:  # noqa: B008
    """Rebuild the derived index (clusters are untouched). Safe to repeat."""
    per_episode = db.rebuild_all(project)
    return {"episodes": len(per_episode), "problems": db.verify(project)}


@router.get("/{slug}/detections")
def list_detections(
    project: Project = Depends(deps.get_project),  # noqa: B008
    status: str = Query("low_quality"),
    video: str | None = Query(None),
    character_slug: str | None = Query(None),
    order: str = Query("name", pattern="^(name|sharpness_asc|sharpness_desc|frame)$"),
    offset: int = Query(0, ge=0),
    limit: int = Query(300, ge=1, le=2000),
) -> dict:
    if status not in STATUSES:
        raise HTTPException(status_code=400, detail=f"status must be one of {STATUSES}")
    _ready(project)
    where, args = ["d.status=?"], [status]
    if video:
        where.append("d.video_stem=?")
        args.append(video)
    if character_slug:
        where.append("d.character_slug=?")
        args.append(character_slug)
    sql_order = {
        "name": "d.filename", "frame": "d.video_stem, f.frame_idx, d.filename",
        "sharpness_asc": "d.edge_sharpness ASC, d.filename",
        "sharpness_desc": "d.edge_sharpness DESC, d.filename",
    }[order]
    clause = " AND ".join(where)
    with db.connect(project.db_path) as conn:
        total = conn.execute(f"SELECT COUNT(*) {_FROM} WHERE {clause}", args).fetchone()[0]
        rows = conn.execute(
            f"SELECT {_COLS} {_FROM} WHERE {clause} ORDER BY {sql_order} LIMIT ? OFFSET ?",
            [*args, limit, offset]).fetchall()
    return {"total": total, "items": [_item(r) for r in rows]}


@router.get("/{slug}/detections/{filename}")
def detection_detail(
    filename: str, project: Project = Depends(deps.get_project),  # noqa: B008
) -> dict:
    """One crop, its source frame and every other box on that frame (for the overlay)."""
    r = _row(project, filename)
    item = _item(r)
    with db.connect(project.db_path) as conn:
        siblings = [
            {"filename": s["filename"], "bbox": [s["x1"], s["y1"], s["x2"], s["y2"]],
             "status": s["status"], "character_slug": s["character_slug"]}
            for s in conn.execute(
                "SELECT filename, x1, y1, x2, y2, status, character_slug FROM detections "
                "WHERE frame_uid=(SELECT frame_uid FROM detections WHERE filename=?) "
                "ORDER BY filename", (filename,))]
    size = None
    if r["full_frame_path"]:
        try:
            from PIL import Image

            with Image.open(_inside_output(project, r["full_frame_path"])) as im:
                size = [im.width, im.height]  # header only, no pixel decode
        except (HTTPException, OSError):
            size = None
    item["full_frame"] = {"available": size is not None, "size": size}
    item["siblings"] = siblings
    return item


@router.get("/{slug}/detections/{filename}/image")
def detection_image(
    filename: str, project: Project = Depends(deps.get_project),  # noqa: B008
) -> FileResponse:
    with db.connect(project.db_path) as conn:
        row = conn.execute("SELECT crop_path FROM detections WHERE filename=?",
                           (filename,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"unknown crop: {filename}")
    return FileResponse(_inside_output(project, row[0]), media_type="image/png",
                        headers=_REVALIDATE)


async def _thumb(project: Project, src: Path, size: int, name: str) -> FileResponse:
    try:
        thumb = await asyncio.to_thread(
            get_or_create_thumbnail, src, project.root / ".thumbs" / name, size,
            background=(0, 0, 0))
    except ThumbnailError as exc:
        logger.warning("thumbnail failed: %s", exc)
        raise HTTPException(status_code=422, detail=f"thumbnail failed: {exc}") from exc
    return FileResponse(thumb, media_type="image/jpeg", headers=_REVALIDATE)


@router.get("/{slug}/detections/{filename}/thumb")
async def detection_thumb(
    filename: str, size: int = Query(256, ge=32, le=1024),
    project: Project = Depends(deps.get_project),  # noqa: B008
) -> FileResponse:
    with db.connect(project.db_path) as conn:
        row = conn.execute("SELECT crop_path FROM detections WHERE filename=?",
                           (filename,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"unknown crop: {filename}")
    return await _thumb(project, _inside_output(project, row[0]), size, "detections")


def _full_frame_path(project: Project, filename: str) -> Path:
    r = _row(project, filename)
    if not r["full_frame_path"]:
        raise HTTPException(
            status_code=404,
            detail=("no full frame was saved for this crop (output.full_frames is off, or the "
                    "episode was extracted before full frames existed); extract it again"))
    return _inside_output(project, r["full_frame_path"])


@router.get("/{slug}/detections/{filename}/full-frame")
def detection_full_frame(
    filename: str, project: Project = Depends(deps.get_project),  # noqa: B008
) -> FileResponse:
    """The whole source frame this crop was cut from (one file shared by all its crops)."""
    return FileResponse(_full_frame_path(project, filename), media_type="image/png",
                        headers=_REVALIDATE)


@router.get("/{slug}/detections/{filename}/full-frame/thumb")
async def detection_full_frame_thumb(
    filename: str, size: int = Query(640, ge=32, le=1024),
    project: Project = Depends(deps.get_project),  # noqa: B008
) -> FileResponse:
    return await _thumb(project, _full_frame_path(project, filename), size, "full_frames")


class BulkDeleteBody(BaseModel):
    filenames: list[str]


@router.post("/{slug}/detections/bulk-delete")
def bulk_delete(
    body: BulkDeleteBody, project: Project = Depends(deps.get_project),  # noqa: B008
) -> dict:
    """Delete unmatched / low_quality / duplicate crops (files, then index, then clusters).

    ``matched`` crops are refused: delete them from the Frames grid, which also removes
    their sidecar and crop derivative. Unknown names are reported, not fatal.
    """
    _ready(project)
    deleted: list[str] = []
    refused: list[str] = []
    unknown: list[str] = []
    for name in dict.fromkeys(body.filenames):
        with db.connect(project.db_path) as conn:
            row = conn.execute("SELECT status, crop_path FROM detections WHERE filename=?",
                               (name,)).fetchone()
        if row is None:
            unknown.append(name)
            continue
        if row["status"] not in DELETABLE:
            refused.append(name)
            continue
        try:
            path = _inside_output(project, row["crop_path"])
        except HTTPException:
            deleted.append(name)  # file already gone: just drop the index row below
        else:
            safe_unlink(path)
            deleted.append(name)
    if deleted:
        db.safe_sync(project, deleted)
        cstore.finish(project)
    return {"deleted": len(deleted), "refused": refused, "unknown": unknown}


@router.delete("/{slug}/detections/low-quality")
def delete_all_low_quality(project: Project = Depends(deps.get_project)) -> dict:  # noqa: B008
    """Delete every crop in ``output/review/low_quality`` (the gate never deletes them itself)."""
    _ready(project)
    with db.connect(project.db_path) as conn:
        names = [r[0] for r in conn.execute(
            "SELECT filename FROM detections WHERE status='low_quality'")]
    return bulk_delete(BulkDeleteBody(filenames=names), project)
