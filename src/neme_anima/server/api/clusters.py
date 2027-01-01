"""REST routes for /api/projects/{slug}/clusters (Fase 6).

Discovered clusters live in SQLite (``storage/cluster_store.py``); these routes are the
only way the UI edits them: list, open, rename, merge, move tracklets, dissolve. Every
edit is one transaction and also rewrites ``database/clusters.json`` and the
``output/discovered`` folders.

Status codes: 404 unknown cluster, 409 name already used / co-occurring tracklets (the
body carries ``conflicts`` so the UI can ask "merge anyway?" and resend with ``force``),
400 any other bad request.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from neme_anima.server.api import deps
from neme_anima.storage import cluster_store as cs
from neme_anima.storage.project import Project

router = APIRouter(prefix="/api/projects", tags=["clusters"])


class RenameBody(BaseModel):
    name: str


class MergeBody(BaseModel):
    ids: list[str] = Field(min_length=2)  # ids[0] survives
    name: str | None = None
    force: bool = False


class TrackletRef(BaseModel):
    video_stem: str
    scene_idx: int
    tracklet_id: int

    def key(self) -> cs.Key:
        return (self.video_stem, self.scene_idx, self.tracklet_id)


class MoveBody(BaseModel):
    tracklets: list[TrackletRef]
    to: str | None = None
    new_name: str | None = None
    force: bool = False


def _fail(exc: cs.ClusterStoreError) -> HTTPException:
    if isinstance(exc, cs.ClusterNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, cs.ClusterConflictError):
        return HTTPException(status_code=409, detail={"message": str(exc),
                                                      "conflicts": exc.conflicts})
    if isinstance(exc, cs.ClusterNameTakenError):
        return HTTPException(status_code=409, detail=str(exc))
    return HTTPException(status_code=400, detail=str(exc))


@router.get("/{slug}/clusters")
def list_clusters(project: Project = Depends(deps.get_project)) -> dict:  # noqa: B008
    try:
        items = cs.list_clusters(project)
        unclustered = cs.unclustered_page(project, 0, 1)["total"]
    except cs.ClusterStoreError as exc:
        raise _fail(exc) from exc
    return {"items": items, "unclustered": unclustered,
            "problems": cs.verify(project), "undo": cs.undo_info(project)}


@router.post("/{slug}/clusters/undo")
def undo(project: Project = Depends(deps.get_project)) -> dict:  # noqa: B008
    try:
        return cs.undo(project)
    except cs.ClusterStoreError as exc:
        raise _fail(exc) from exc


@router.get("/{slug}/clusters/unclustered")
def unclustered(
    project: Project = Depends(deps.get_project),  # noqa: B008
    offset: int = Query(0, ge=0), limit: int = Query(200, ge=1, le=2000),
) -> dict:
    return cs.unclustered_page(project, offset, limit)


@router.post("/{slug}/clusters/merge")
def merge(body: MergeBody, project: Project = Depends(deps.get_project)) -> dict:  # noqa: B008
    try:
        return cs.merge(project, body.ids, name=body.name, force=body.force)
    except cs.ClusterStoreError as exc:
        raise _fail(exc) from exc


@router.post("/{slug}/clusters/move")
def move(body: MoveBody, project: Project = Depends(deps.get_project)) -> dict:  # noqa: B008
    try:
        return cs.move_members(project, [t.key() for t in body.tracklets], to=body.to,
                               new_name=body.new_name, force=body.force)
    except cs.ClusterStoreError as exc:
        raise _fail(exc) from exc


@router.post("/{slug}/clusters/assign")
def assign(body: MoveBody, project: Project = Depends(deps.get_project)) -> dict:  # noqa: B008
    """Put unclustered tracklets into an existing or a new cluster."""
    try:
        return cs.assign(project, [t.key() for t in body.tracklets], to=body.to,
                         new_name=body.new_name)
    except cs.ClusterStoreError as exc:
        raise _fail(exc) from exc


@router.post("/{slug}/clusters/sync-files")
def sync_files(project: Project = Depends(deps.get_project)) -> dict:  # noqa: B008
    """Recreate the ``output/discovered`` folders from the tables."""
    try:
        cs.set_materialize(project, True)
        result = cs.sync_files(project)
        cs.export_json(project)
        return result
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"could not write folders: {exc}") from exc


@router.get("/{slug}/clusters/{cluster_id}")
def get_cluster(
    cluster_id: str, project: Project = Depends(deps.get_project),  # noqa: B008
    offset: int = Query(0, ge=0), limit: int = Query(200, ge=1, le=2000),
) -> dict:
    try:
        return {**cs.get_cluster(project, cluster_id),
                "page": cs.members_page(project, cluster_id, offset, limit)}
    except cs.ClusterStoreError as exc:
        raise _fail(exc) from exc


@router.patch("/{slug}/clusters/{cluster_id}")
def rename(
    cluster_id: str, body: RenameBody,
    project: Project = Depends(deps.get_project),  # noqa: B008
) -> dict:
    try:
        return cs.rename(project, cluster_id, body.name)
    except cs.ClusterStoreError as exc:
        raise _fail(exc) from exc


@router.delete("/{slug}/clusters/{cluster_id}")
def dissolve(
    cluster_id: str, project: Project = Depends(deps.get_project),  # noqa: B008
) -> dict:
    """Dissolve a cluster; its tracklets become unclustered. No crop is deleted."""
    try:
        return {"released": cs.dissolve(project, cluster_id)}
    except cs.ClusterStoreError as exc:
        raise _fail(exc) from exc
