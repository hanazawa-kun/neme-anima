"""REST routes for /api/projects/{slug}/refs."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from neme_anima.server.api import deps
from neme_anima.server.paths import normalize_input_path
from neme_anima.storage.project import Project, RefImageError
from neme_anima.thumbs import ThumbnailError, get_or_create_thumbnail

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/projects", tags=["refs"])

# Media types we serve for the *original* bytes. Never trust the OS registry
# (Windows maps odd types to common extensions); thumbnails are always JPEG.
_MEDIA_TYPES = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".webp": "image/webp", ".gif": "image/gif", ".bmp": "image/bmp",
    ".avif": "image/avif",
}

# Browsers cache by URL; the thumbnail URL embeds no version, so revalidate
# (cheap 304 thanks to ETag/Last-Modified) instead of caching blindly.
_REVALIDATE = {"Cache-Control": "private, no-cache"}


class AddRefsBody(BaseModel):
    paths: list[str]


class RemoveRefBody(BaseModel):
    path: str


@router.post("/{slug}/refs")
async def add_refs(
    body: AddRefsBody,
    character_slug: str | None = None,
    project: Project = Depends(deps.get_project),  # noqa: B008
) -> dict:
    """Add refs by server-side path.

    Response keeps the historical ``added``/``skipped`` lists and adds
    ``errors`` (``[{"path", "reason"}]``) so the UI can say *why* a file was
    refused instead of silently dropping it.
    """
    cslug = deps.optional_character_slug(project, character_slug)
    added: list[str] = []
    skipped: list[str] = []
    errors: list[dict] = []
    for p in body.paths:
        try:
            normalized = normalize_input_path(p)
        except ValueError as e:
            skipped.append(p)
            errors.append({"path": p, "reason": str(e)})
            continue
        try:
            r = await asyncio.to_thread(project.add_ref, normalized, character_slug=cslug, validate=True)
            added.append(r.path)
        except FileNotFoundError:
            skipped.append(str(normalized))
            errors.append({"path": str(normalized), "reason": "file not found"})
        except (RefImageError, ValueError) as e:
            skipped.append(str(normalized))
            errors.append({"path": str(normalized), "reason": str(e)})
        except OSError as e:
            logger.exception("add_ref failed for %s", normalized)
            skipped.append(str(normalized))
            errors.append({"path": str(normalized), "reason": f"{type(e).__name__}: {e}"})
    return {"added": added, "skipped": skipped, "errors": errors}


@router.post("/{slug}/refs/upload")
async def upload_refs(
    files: list[UploadFile],
    character_slug: str | None = None,
    project: Project = Depends(deps.get_project),  # noqa: B008
) -> dict:
    """Accept multipart-uploaded image bytes and store them in the project."""
    cslug = deps.optional_character_slug(project, character_slug)
    added: list[str] = []
    skipped: list[str] = []
    errors: list[dict] = []
    for f in files:
        name = f.filename or "ref"
        try:
            data = await f.read()
            r = await asyncio.to_thread(
                project.add_ref_bytes, name, data, character_slug=cslug, validate=True,
            )
            added.append(r.path)
        except (RefImageError, ValueError) as e:
            skipped.append(name)
            errors.append({"path": name, "reason": str(e)})
        except OSError as e:
            logger.exception("upload_refs failed for %s", name)
            skipped.append(name)
            errors.append({"path": name, "reason": f"{type(e).__name__}: {e}"})
        finally:
            await f.close()
    return {"added": added, "skipped": skipped, "errors": errors}


def _resolve_ref_file(root: Path, name: str) -> Path:
    # A stored ref path on Windows is ``C:\...\refs\name.png``. Older UI builds
    # sent that whole string (split on "/" only), so accept a backslash path by
    # reducing it to its last component. Containment is still enforced below.
    if "\\" in name:
        name = name.rsplit("\\", 1)[-1]
    if "/" in name or name in {"", ".", ".."} or "\x00" in name:
        raise HTTPException(status_code=400, detail="invalid ref name")
    refs_root = (root / "refs").resolve()
    target = (refs_root / name).resolve()
    # Defense in depth — ensure ``name`` didn't escape the refs/ folder.
    try:
        target.relative_to(refs_root)
    except ValueError as e:
        raise HTTPException(status_code=400, detail="invalid ref name") from e
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"ref not found: {name}")
    return target


@router.get("/{slug}/refs/{name}/image")
async def get_ref_image(
    name: str,
    size: int = Query(0, ge=0, le=2048, description="0 = original bytes; else thumbnail size"),
    root: Path = Depends(deps.get_project_root),  # noqa: B008
) -> FileResponse:
    """Serve a reference image stored under ``<project>/refs/``.

    ``?size=96`` returns a small cached JPEG (what the strips and grids use).
    If a thumbnail cannot be generated the response is a JSON 422 that names
    the reason — never an empty body — and the UI falls back to a placeholder
    that shows that reason on hover.
    """
    target = _resolve_ref_file(root, name)
    if size:
        try:
            thumb = await asyncio.to_thread(
                get_or_create_thumbnail,
                target, root / "refs" / ".thumbnails", size,
            )
        except ThumbnailError as e:
            logger.warning("ref thumbnail failed: %s", e)
            raise HTTPException(status_code=422, detail=f"thumbnail failed: {e}") from e
        return FileResponse(thumb, media_type="image/jpeg", headers=_REVALIDATE)
    media = _MEDIA_TYPES.get(target.suffix.lower())
    return FileResponse(target, media_type=media, headers=_REVALIDATE)


@router.delete("/{slug}/refs", status_code=204)
async def remove_ref(body: RemoveRefBody, project: Project = Depends(deps.get_project)) -> Response:  # noqa: B008
    project.remove_ref(body.path)
    return Response(status_code=204)
