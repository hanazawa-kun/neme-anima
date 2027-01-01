"""Typer CLI: project subcommand group + extract/rerun."""

from __future__ import annotations

import logging
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape

from neme_anima._winenv import configure_console
from neme_anima.storage.project import Project

configure_console()

app = typer.Typer(
    name="neme-anima",
    help="Extract anime character crops from video for LoRA training.",
    no_args_is_help=True,
    add_completion=False,
)
project_app = typer.Typer(name="project", help="Manage projects (sources, refs, runs).")
app.add_typer(project_app, name="project")
character_app = typer.Typer(
    name="character", help="Per-character operations.",
)
app.add_typer(character_app, name="character")
tags_app = typer.Typer(name="tags", help="Manage the danbooru tag list used for autocomplete.")
app.add_typer(tags_app, name="tags")
console = Console()

_DECODER_HELP = (
    "Frame decoder: opencv (default), decord, or auto (= default). Overrides NEME_DECODER "
    "for this run; the other decoder takes over with a logged traceback if this one fails "
    "(NEME_DECODER_FALLBACK=0 turns that off)."
)


def _apply_decoder(value: str | None) -> None:
    """``--decoder`` wins over ``NEME_DECODER`` for this process (and the pipeline threads in it)."""
    import os

    from neme_anima.video import DECODER_CHOICES, decoder_policy

    if value is not None:
        choice = value.strip().lower()
        if choice not in (*DECODER_CHOICES, "auto"):
            console.print(
                f"[red]error:[/red] unknown decoder {value!r}; use "
                f"{' | '.join(DECODER_CHOICES)} | auto")
            raise typer.Exit(code=2)
        os.environ["NEME_DECODER"] = choice
    policy = decoder_policy()
    console.print(
        f"decoder: [bold]{policy.primary}[/bold] "
        f"(fallback: {policy.fallback or 'off'}; change with --decoder or NEME_DECODER)")


@character_app.command("copy")
def character_copy(
    src_folder: Path = typer.Argument(..., exists=True, file_okay=False,
                                      help="Source project folder."),
    character_slug: str = typer.Argument(..., help="Slug to copy."),
    dst_folder: Path = typer.Argument(..., exists=True, file_okay=False,
                                      help="Destination project folder."),
    dry_run: bool = typer.Option(False, "--dry-run",
                                 help="Don't write; just report."),
) -> None:
    """Copy a character (refs, sources, frames, sidecars, crops, identity)
    from one project to another. On per-object collisions in the destination,
    the imported object is dropped — see CopyReport for what was added vs
    skipped. Output is JSON on stdout."""
    import json as _json

    from neme_anima.storage.character_copy import copy_character_to_project

    src = Project.load(src_folder)
    dst = Project.load(dst_folder)
    try:
        report = copy_character_to_project(
            src=src, src_character_slug=character_slug,
            dst=dst, dry_run=dry_run,
        )
    except KeyError as e:
        console.print(f"[red]error:[/red] {e}")
        raise typer.Exit(code=2) from e
    except ValueError as e:
        console.print(f"[red]error:[/red] {e}")
        raise typer.Exit(code=3) from e
    print(_json.dumps(report.to_dict(), indent=2))


def _open_registry():
    """The UI's project registry, or None (with a warning) if it cannot be opened.

    A project folder is fully usable without it, so failure to open the
    registry does not block CLI commands.
    """
    from neme_anima.server.registry import default_registry

    try:
        return default_registry()
    except Exception as exc:  # noqa: BLE001 - sqlite/OS errors; never fatal here
        console.print(f"[yellow]warning:[/yellow] could not open the UI project list: {exc}")
        return None


def _slug_conflict(registry, slug: str, folder: Path) -> str | None:
    entry = registry.conflicting_entry(slug, folder) if registry is not None else None
    if entry is None:
        return None
    return (f"the UI already lists a different project with slug '{slug}' ({entry.folder}). "
            "The slug is the folder name: use another folder name")


@project_app.command("create")
def project_create(
    folder: Path = typer.Argument(..., help="Path of the project folder to create."),
    name: str = typer.Option(..., "--name", "-n", help="Display name."),
) -> None:
    """Create a new project folder and add it to the UI's project list."""
    from neme_anima import fsutil

    if fsutil.inside_code_tree(folder):
        console.print(f"[red]error:[/red] {fsutil.IN_CODE_TREE_HELP}")
        raise typer.Exit(code=1)
    registry = _open_registry()
    clash = _slug_conflict(registry, Path(folder).name, folder)
    if clash:
        console.print(f"[red]error:[/red] {clash}")
        raise typer.Exit(code=1)
    defaults = registry.threshold_defaults() if registry is not None else {}
    try:
        p = Project.create(folder, name=name, thresholds_overrides=defaults)
    except FileExistsError as e:
        console.print(f"[red]error:[/red] {e}")
        raise typer.Exit(code=1) from e
    console.print(f"[green]created[/green] {p.root}  name={p.name}  slug={p.slug}")
    if registry is None:
        console.print("[yellow]not added to the UI list;[/yellow] run "
                      f"`neme-anima project register \"{p.root}\"` later")
        return
    try:
        registry.register(p)
    except Exception as exc:  # noqa: BLE001
        console.print("[yellow]warning:[/yellow] project created but not added to the UI "
                      f"list ({exc}); run `neme-anima project register \"{p.root}\"`")
        return
    console.print("[green]listed[/green] in the UI (refresh the page if it is already open)")


@project_app.command("register")
def project_register(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False,
                                       help="Existing project folder (contains project.json)."),
) -> None:
    """Add an existing project folder to the UI's project list.

    Use it for projects created before `project create` did this, or moved folders.
    """
    try:
        p = Project.load(project_dir)
    except FileNotFoundError as e:
        console.print(f"[red]error:[/red] {e}")
        raise typer.Exit(code=1) from e
    registry = _open_registry()
    if registry is None:
        raise typer.Exit(code=1)
    clash = _slug_conflict(registry, p.slug, p.root)
    if clash:
        console.print(f"[red]error:[/red] {clash}")
        raise typer.Exit(code=1)
    registry.register(p)
    console.print(f"[green]registered[/green] {p.root.resolve()}  name={p.name}  slug={p.slug}")
    from neme_anima import fsutil

    if fsutil.inside_code_tree(p.root):
        console.print(f"[yellow]warning:[/yellow] {fsutil.IN_CODE_TREE_HELP}. "
                      f"Move it with `neme-anima project move \"{p.root}\" <new folder>`")


@project_app.command("move")
def project_move(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False,
                                       help="Existing project folder."),
    dest: Path = typer.Argument(..., help="New folder (must not exist)."),
) -> None:
    """Move a project (for example out of the program folder) and fix its saved paths.

    Same drive: the folder is renamed. Other drive: it is copied and the original is left
    for you to delete once you have looked at the result.
    """
    from neme_anima.storage.relocate import RelocateError, move_project

    try:
        result = move_project(project_dir, dest)
    except (RelocateError, FileNotFoundError) as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(f"[green]moved[/green] to {result.dest}  ({result.rewritten} saved path(s) updated)")
    if result.copied:
        console.print(f"[yellow]the original folder was left at {Path(project_dir).resolve()};"
                      "[/yellow] delete it after checking the copy")
    registry = _open_registry()
    if registry is not None:
        moved = Project.load(result.dest)
        registry.register(moved)  # same slug, new folder
        console.print("[green]UI list updated[/green]")


@project_app.command("list")
def project_list() -> None:
    """Show the projects the UI knows about, and whether their folders still exist."""
    from rich.table import Table

    registry = _open_registry()
    if registry is None:
        raise typer.Exit(code=1)
    rows = registry.list()
    if not rows:
        console.print("no projects registered; use `project create` or `project register <folder>`")
        return
    table = Table(title="projects the UI lists")
    for col in ("slug", "name", "folder", "status"):
        table.add_column(col, overflow="fold")
    for r in rows:
        ok = (Path(r.folder) / "project.json").exists()
        table.add_row(r.slug, r.name, r.folder, "ok" if ok else "[red]missing[/red]")
    console.print(table)


@project_app.command("add-video")
def project_add_video(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    video: Path = typer.Argument(..., exists=True, dir_okay=False),
) -> None:
    """Append a video to the project's sources."""
    p = Project.load(project_dir)
    s = p.add_source(video)
    console.print(f"[green]+ source[/green] {Path(s.path).name}")


@project_app.command("add-ref")
def project_add_ref(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    image: Path = typer.Argument(..., exists=True, dir_okay=False),
) -> None:
    """Append a reference image to the project."""
    from neme_anima.storage.project import RefImageError

    p = Project.load(project_dir)
    try:
        r = p.add_ref(image, validate=True)
    except RefImageError as e:
        console.print(f"[red]error:[/red] {e}")
        raise typer.Exit(code=1) from e
    console.print(f"[green]+ ref[/green] {Path(r.path).name}")


@project_app.command("extract")
def project_extract(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    video: str | None = typer.Option(None, "--video", "-v",
                                     help="Video stem to extract; default = all sources sequentially."),
    decoder: str | None = typer.Option(None, "--decoder", help=_DECODER_HELP),
    indices_arg: str | None = typer.Option(None, "--indices", hidden=True),
    state: Path | None = typer.Option(None, "--state", hidden=True),
) -> None:
    """Run extraction on one or all sources in this project."""
    from neme_anima import _winenv, supervise
    from neme_anima.perf import MemoryPressureError

    p = Project.load(project_dir)
    indices = (
        [i for i, s in enumerate(p.sources) if Path(s.path).stem == video]
        if video else list(range(len(p.sources)))
    )
    if indices_arg:
        indices = [int(x) for x in indices_arg.split(",")]
    if not indices:
        console.print("[red]error:[/red] no matching source")
        raise typer.Exit(code=1)
    if state is None and supervise.enabled():
        extra = ["--decoder", decoder] if decoder else []
        code = supervise.run_supervised(
            supervise.child_command("project", "extract", str(project_dir), *extra),
            indices, {i: Path(s.path).name for i, s in enumerate(p.sources)},
            lambda m: console.print(f"[bold red]{m}[/bold red]"))
        if code:
            raise typer.Exit(code=code)
        return

    logs = _winenv.enable_crash_diagnostics()
    if logs:
        console.print(f"logs + crash traces: {logs}")
    _apply_decoder(decoder)
    from neme_anima.pipeline import run_extract

    last = indices[-1]
    finished: list[str] = []
    from neme_anima.scheduler import scene_prefetcher

    done: list[int] = []

    def report(current: int | None, *, clean: bool = False) -> None:
        if state is not None:
            supervise.write_state(state, current=current, done=done, clean=clean)

    report(None)
    try:
        _extract_loop(p, indices, last, finished, run_extract, MemoryPressureError, done, report)
    finally:
        # Runs for success AND Python exceptions; a native crash never gets here.
        report(None, clean=True)
        scene_prefetcher.shutdown()


def _extract_loop(p, indices, last, finished, run_extract, MemoryPressureError,
                  done, report) -> None:
    from neme_anima.video import VideoDecodeError

    failed: list[str] = []
    for pos, i in enumerate(indices):
        nxt = indices[pos + 1] if pos + 1 < len(indices) else None
        report(i)
        try:
            run_extract(project=p, source_idx=i, release_models=(i == last),
                        next_source_idx=nxt)
        except MemoryPressureError as exc:
            # A clean, actionable message instead of a 60-line traceback; the episodes
            # that already finished are complete on disk and are not redone by re-running.
            name = Path(p.sources[i].path).name
            console.print(f"[bold red]memory guard stopped {name}[/bold red]: {exc}")
            if finished:
                console.print(f"finished before the stop: {', '.join(finished)}")
            console.print(
                "Next: send the memory_trace_*.log named above. Quick workarounds: "
                "NEME_DETECT_MEM_GB=4, NEME_DETECT_BATCH=8, NEME_IDENTIFY_WORKERS=2.")
            raise typer.Exit(code=3) from exc
        except VideoDecodeError as exc:
            name = Path(p.sources[i].path).name
            logging.getLogger(__name__).error("decoding %s failed", name, exc_info=exc)
            console.print(f"[bold red]skipping {name}[/bold red]: {escape(str(exc))}")
            failed.append(name)
            report(None)
            continue
        finished.append(Path(p.sources[i].path).name)
        done.append(i)
        report(None)
    if failed:
        console.print(f"[bold red]NOT extracted: {escape(', '.join(failed))}[/bold red]")
        raise typer.Exit(code=4)


@project_app.command("rerun")
def project_rerun(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    video: str = typer.Option(..., "--video", "-v", help="Video stem to rerun."),
    decoder: str | None = typer.Option(None, "--decoder", help=_DECODER_HELP),
) -> None:
    """Re-run with cached detections + current thresholds."""
    from neme_anima import _winenv
    from neme_anima.pipeline import run_rerun

    _winenv.enable_crash_diagnostics()
    _apply_decoder(decoder)

    p = Project.load(project_dir)
    run_rerun(project=p, video_stem=video)


@project_app.command("perf")
def project_perf(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    last: int = typer.Option(0, "--last", help="Only the last N runs of the latest session."),
) -> None:
    """Per-stage timing and CPU/GPU/VRAM summary of the latest profiled session."""
    from rich.table import Table

    from neme_anima.perf import PERF_LOG_NAME, load_runs, select_session, session_summary

    path = project_dir / "output" / PERF_LOG_NAME
    runs = select_session(load_runs(path), last=last)
    if not runs:
        console.print(f"[red]error:[/red] no profiled runs in {path}")
        raise typer.Exit(code=1)
    stage_keys = list(session_summary(runs)["stages"])

    def f(v, nd=1):
        return "-" if v is None else f"{v:.{nd}f}"

    table = Table(title=f"session {runs[-1].get('session')} · {len(runs)} run(s)")
    for col in ("video", "wall", "ref_init", *stage_keys, "untracked", "VRAM MB", "GPU%"):
        table.add_column(col, justify="left" if col == "video" else "right")
    for r in runs:
        total = r.get("total", {})
        status = r.get("status", "")
        label = str(r.get("video_stem")) + ("" if status == "ok" else f" [{status}]")
        table.add_row(
            label, f(r.get("wall_s")), f(r.get("phases", {}).get("ref_init", {}).get("sec")),
            *(f(r.get("stages", {}).get(k, {}).get("sec")) for k in stage_keys),
            f(r.get("untracked_s")), f(total.get("vram_peak_mb"), 0), f(total.get("gpu_util_avg")),
        )
    console.print(table)

    summary = session_summary(runs)
    res = Table(title="per stage (all runs)")
    for col in ("stage", "sec", "it/s", "1st s", "GPU%", "idle", "CPU%", "cores", "VRAM", "RSS"):
        res.add_column(col, justify="left" if col == "stage" else "right")
    for k, v in summary["stages"].items():
        idle = v["gpu_idle_frac"]
        res.add_row(
            k, f(v["sec"]), f(v["items_per_s"], 2), f(v["first_advance_s_avg"]),
            f(v["gpu_util_avg"]), "-" if idle is None else f"{idle * 100:.0f}%",
            f(v["cpu_sys_avg"]), f(v["cpu_proc_cores_avg"], 2),
            f(v["vram_peak_mb"], 0), f(v["rss_peak_mb"], 0),
        )
    console.print(res)
    console.print(
        f"wall {summary['wall_s']:.1f}s · paused {summary['paused_s']:.1f}s · "
        f"ref_init {summary['ref_init_s']:.1f}s · untracked {summary['untracked_s']:.1f}s · "
        f"models released in {summary['models_released_runs']}/{summary['runs']} run(s)"
    )


@project_app.command("db-rebuild")
def project_db_rebuild(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
) -> None:
    """(Re)build the SQLite index from metadata.jsonl + files on disk."""
    from neme_anima.storage.db import rebuild_all, verify

    p = Project.load(project_dir)
    for stem, counts in rebuild_all(p).items():
        console.print(f"{stem}: {counts}")
    problems = verify(p)
    for line in problems:
        console.print(f"[red]{line}[/red]")
    console.print("[red]index inconsistent[/red]" if problems
                  else f"[green]index:[/green] {p.db_path}")
    if problems:
        raise typer.Exit(code=1)


@project_app.command("quality-report")
def project_quality_report(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
) -> None:
    """Distribution of the edge-masked sharpness per status (to calibrate the gate)."""
    from rich.table import Table

    from neme_anima.storage.db import connect

    p = Project.load(project_dir)
    if not p.db_path.is_file():
        console.print("[red]no index yet:[/red] run `neme-anima project db-rebuild` first")
        raise typer.Exit(code=1)
    table = Table(title="edge_sharpness by status (0 = not measured / no edges)")
    for col in ("status", "n", "zero", "p10", "p50", "p90", "reasons"):
        table.add_column(col, justify="left" if col in ("status", "reasons") else "right")
    with connect(p.db_path) as conn:
        for st in [r[0] for r in conn.execute("SELECT DISTINCT status FROM detections ORDER BY 1")]:
            vals = sorted(r[0] for r in conn.execute(
                "SELECT edge_sharpness FROM detections WHERE status=?", (st,)))
            nz = [v for v in vals if v > 0]

            def pick(q: float, nz: list[float] = nz) -> str:
                return f"{nz[min(len(nz) - 1, int(q * len(nz)))]:.1f}" if nz else "-"

            reasons: dict[str, int] = {}
            for (q,) in conn.execute(
                    "SELECT quality FROM detections WHERE status=? AND quality!=''", (st,)):
                for r in q.split(","):
                    reasons[r] = reasons.get(r, 0) + 1
            table.add_row(st, str(len(vals)), str(len(vals) - len(nz)),
                          pick(0.1), pick(0.5), pick(0.9),
                          ", ".join(f"{k}={v}" for k, v in sorted(reasons.items())) or "-")
    console.print(table)


@project_app.command("quality-calibrate")
def project_quality_calibrate(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    per_band: int = typer.Option(12, "--per-band", help="Crops sampled per sharpness band."),
) -> None:
    """Write database/quality_sheet.html: crops by sharpness band, to pick the blur threshold by eye."""
    from neme_anima.quality import calibration_sheet
    from neme_anima.storage.db import ensure_index

    p = Project.load(project_dir)
    ensure_index(p)
    out = p.root / "database" / "quality_sheet.html"
    counts = calibration_sheet(p, out, per_band=per_band)
    console.print(f"[green]wrote[/green] {out}")
    console.print("crops per band: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    console.print("open it in a browser; set quality.min_edge_sharpness to the lower bound of the "
                  "first band that looks unusably soft (0 = keep measuring only)")


@project_app.command("cluster")
def project_cluster(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    threshold: float = typer.Option(
        None, "--threshold", help="Link distance; default = config or the CCIP model threshold."),
    no_files: bool = typer.Option(
        False, "--no-files", help="Write database/clusters.json only; no discovered folders."),
    allow_mixed_decoders: bool = typer.Option(
        False, "--allow-mixed-decoders", help="Cluster episodes made with different decoders."),
    discard_edits: bool = typer.Option(
        False, "--discard-edits",
        help="Replace clusters even if you renamed/merged some in the UI (a backup is written)."),
) -> None:
    """Group unmatched tracklets by identity within and across episodes (needs no references).

    The result is stored in the project database (Web UI: Frames > Discovered). Clustering
    again refuses to overwrite clusters you edited unless --discard-edits is given.
    """
    from neme_anima import cluster as cl
    from neme_anima.pipeline import _resolve_thresholds

    p = Project.load(project_dir)
    cfg = _resolve_thresholds(p).cluster
    metric = cl.ccip_metric(cfg.metric_block)
    try:
        prepared = cl.prepare_project(
            p, metric, allow_mixed_decoders=allow_mixed_decoders, say=console.print)
        result = cl.run_clustering(prepared, cfg, metric, threshold=threshold, say=console.print)
        data = cl.write_result(p, result, prepared, materialize=not no_files,
                               discard_edits=discard_edits)
    except cl.ClusterError as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    for stem, why in prepared.skipped.items():
        console.print(f"[yellow]skipped {stem}:[/yellow] {why}")
    sizes = sorted((len(m) for m in result.clusters), reverse=True)
    console.print(
        f"[green]{len(result.clusters)} clusters[/green] from {sum(sizes)} tracklets "
        f"(largest {sizes[:5]}; singletons {sum(1 for n in sizes if n == 1)}); "
        f"unclustered {len(result.unclustered)}; missing crops {data['missing_crops']}")
    console.print(f"result: {cl.clusters_path(p)}")
    if not no_files:
        console.print(f"folders: {p.root / 'output' / 'discovered'}")


@project_app.command("cluster-sync")
def project_cluster_sync(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
) -> None:
    """Recreate output/discovered from the database (after moving files by hand, or a crash)."""
    from neme_anima.storage import cluster_store as cs

    p = Project.load(project_dir)
    cs.ensure_imported(p)
    cs.set_materialize(p, True)
    r = cs.sync_files(p)
    cs.export_json(p)
    console.print(f"[green]discovered folders in sync:[/green] +{r['added']} -{r['removed']} "
                  f"(source crops missing: {r['missing']})")
    for line in cs.verify(p):
        console.print(f"[yellow]{line}[/yellow]")


@project_app.command("cluster-undo")
def project_cluster_undo(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
) -> None:
    """Undo the last cluster change (run, rename, merge, move, assign, dissolve)."""
    from neme_anima.storage import cluster_store as cs

    try:
        r = cs.undo(Project.load(project_dir))
    except cs.ClusterStoreError as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(f"[green]undone:[/green] {r['label']} ({r['clusters']} cluster(s) now, "
                  f"{r['dropped']} tracklet(s) no longer restorable)")


@project_app.command("cluster-restore")
def project_cluster_restore(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    replace: bool = typer.Option(False, "--replace", help="Overwrite clusters already stored."),
) -> None:
    """Reload clusters (names, members) from database/clusters.json, e.g. after losing the
    database. Run `project db-rebuild` first if the database is gone."""
    from neme_anima.storage import cluster_store as cs

    p = Project.load(project_dir)
    try:
        n = cs.restore_from_json(p, replace=replace)
    except cs.ClusterStoreError as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(f"[green]restored {n} cluster(s)[/green]")


@project_app.command("cluster-eval")
def project_cluster_eval(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    labels: Path = typer.Option(None, "--labels", exists=True, dir_okay=False,
                                help="Labels JSON; sweeps thresholds and scores pairs."),
    from_ui: bool = typer.Option(
        False, "--labels-from-ui",
        help="Use the clusters you curated in the UI (renamed/merged/moved) as the labels."),
    export: Path = typer.Option(None, "--export", help="Write a labels template to fill in."),
    sample: int = typer.Option(300, "--sample", help="Tracklets in the template."),
    seed: int = typer.Option(0, "--seed"),
    thresholds: str = typer.Option("0.10,0.14,0.18,0.22,0.26,0.30", "--thresholds",
                                   help="Comma-separated link distances to sweep."),
    allow_mixed_decoders: bool = typer.Option(False, "--allow-mixed-decoders"),
) -> None:
    """Export a labels template, or score clustering against labels over a threshold sweep."""
    import json as _json

    from rich.table import Table

    from neme_anima import cluster as cl
    from neme_anima.pipeline import _resolve_thresholds

    if sum(bool(x) for x in (labels, export, from_ui)) != 1:
        console.print("[red]error:[/red] pass exactly one of --labels, --labels-from-ui or --export")
        raise typer.Exit(code=1)
    p = Project.load(project_dir)
    cfg = _resolve_thresholds(p).cluster
    metric = cl.ccip_metric(cfg.metric_block)
    try:
        prepared = cl.prepare_project(
            p, metric, allow_mixed_decoders=allow_mixed_decoders, say=console.print)
    except cl.ClusterError as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    if export is not None:
        if export.exists():
            console.print(f"[red]error:[/red] {export} already exists")
            raise typer.Exit(code=1)
        data = cl.export_label_template(prepared, sample, seed)
        export.write_text(_json.dumps(data, indent=1), encoding="utf-8", newline="\n")
        console.print(f"[green]wrote[/green] {export}  tracklets={len(data['labels'])} "
                      "(fill `character`; null = skip; look at the `crop` files)")
        return
    if from_ui:
        truth = cl.labels_from_curated(p)
        console.print(f"labels from {len(set(truth.values()))} curated cluster(s), "
                      f"{len(truth)} tracklets")
    else:
        truth = cl.read_labels(_json.loads(labels.read_text(encoding="utf-8")))
    if len(truth) < 2:
        console.print("[red]error:[/red] fewer than 2 labeled tracklets")
        raise typer.Exit(code=1)
    try:
        values = [float(x) for x in thresholds.split(",") if x.strip()]
    except ValueError as exc:
        console.print("[red]error:[/red] --thresholds must be numbers")
        raise typer.Exit(code=1) from exc
    table = Table(title=f"cluster sweep · labeled={len(truth)} · linkage={cfg.linkage}")
    for col in ("threshold", "clusters", "precision", "recall", "purity", "pieces/char"):
        table.add_column(col, justify="right")
    report = []
    for value in values:
        result = cl.run_clustering(prepared, cfg, metric, threshold=value)
        ev = cl.evaluate_labels(result.assignment_by_stem(), truth)
        report.append({"threshold": value, "clusters": len(result.clusters), **ev})
        fmt = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
        pieces = ev["pieces_per_character"]
        table.add_row(f"{value:.3f}", str(len(result.clusters)), fmt(ev["precision"]),
                      fmt(ev["recall"]), fmt(ev["purity"]),
                      f"{sum(pieces.values()) / max(1, len(pieces)):.1f}")
    console.print(table)
    print(_json.dumps(report))


@project_app.command("golden")
def project_golden(
    project_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    video: str = typer.Option(..., "--video", "-v", help="Video stem to evaluate."),
    labels: Path = typer.Option(None, "--labels", exists=True, dir_okay=False,
                                help="Golden labels JSON to score the current output against."),
    export: Path = typer.Option(None, "--export",
                                help="Write a labels template from the current output."),
) -> None:
    """Export a golden-label template from the output, or score the output against labels."""
    import json as _json

    from rich.table import Table

    from neme_anima.perf import collect_predictions, evaluate_golden, export_golden_template

    if bool(labels) == bool(export):
        console.print("[red]error:[/red] pass exactly one of --labels or --export")
        raise typer.Exit(code=1)
    p = Project.load(project_dir)
    kept, rejected = collect_predictions(p, video)
    if export is not None:
        if export.exists():
            console.print(f"[red]error:[/red] {export} already exists")
            raise typer.Exit(code=1)
        data = export_golden_template(video, kept, rejected)
        export.write_text(_json.dumps(data, indent=1), encoding="utf-8", newline="\n")
        console.print(f"[green]wrote[/green] {export}  labels={len(data['labels'])} "
                      "(fix wrong `character` values, use null for non-reference people)")
        return
    golden = _json.loads(labels.read_text(encoding="utf-8"))
    report = evaluate_golden(golden, kept, rejected)
    table = Table(title=f"golden · {video} · labels={report['labels']} · "
                        f"accuracy={report['accuracy']} · macro F1={report['macro_f1']}")
    for col in ("character", "TP", "FP", "FN", "precision", "recall", "F1"):
        table.add_column(col, justify="left" if col == "character" else "right")
    for slug, c in report["characters"].items():
        scores = ("-" if c[k] is None else f"{c[k]:.3f}" for k in ("precision", "recall", "f1"))
        table.add_row(slug, str(c["tp"]), str(c["fp"]), str(c["fn"]), *scores)
    console.print(table)
    console.print(f"negatives clean: {report['negatives_clean']}/{report['negatives']} · "
                  f"unlabeled kept: {report['unlabeled_kept']} · confusion: {report['confusion']}")
    for row in report["unlabeled_files"]:
        console.print(f"  [yellow]unlabeled[/yellow] {row['filename']}  frame={row['frame']} "
                      f"bbox={row['bbox']} predicted={row['predicted']}  "
                      "(add it to the golden file with the true `character`)")
    print(_json.dumps(report))


@tags_app.command("fetch")
def tags_fetch(
    force: bool = typer.Option(False, "--force", help="Re-download even if present."),
    url: str = typer.Option(None, "--url", help="Override the source URL."),
) -> None:
    """Download the danbooru tag list (for tag autocomplete) into the state dir."""
    from neme_anima.tag_vocabulary import (
        DANBOORU_TAGS_URL,
        default_tag_vocabulary_path,
        fetch_tag_vocabulary,
    )

    dest = default_tag_vocabulary_path()
    if dest.exists() and dest.stat().st_size > 0 and not force:
        console.print(
            f"[green]present[/green] {dest} "
            f"({dest.stat().st_size // 1024} KiB) — use --force to re-download"
        )
        return
    console.print(f"downloading danbooru tag list → {dest} …")
    try:
        fetch_tag_vocabulary(dest, url=url or DANBOORU_TAGS_URL, force=force)
    except Exception as e:  # noqa: BLE001 — surface any network/parse error to the user
        console.print(f"[red]error:[/red] {e}")
        raise typer.Exit(code=1) from e
    console.print(f"[green]done[/green] {dest} ({dest.stat().st_size // 1024} KiB)")


@app.command()
def ui(
    host: str = typer.Option("127.0.0.1", help="Bind address."),
    port: int = typer.Option(9999, help="Port to bind; pass 0 to pick a free one."),
    no_browser: bool = typer.Option(False, "--no-browser",
                                    help="Don't auto-open the browser."),
    dry_run: bool = typer.Option(False, "--dry-run",
                                 help="Construct the app and exit (for tests)."),
    decoder: str | None = typer.Option(None, "--decoder", help=_DECODER_HELP),
) -> None:
    """Start the local web UI server."""
    import os
    import socket
    import threading
    import webbrowser

    import uvicorn

    _apply_decoder(decoder)

    from neme_anima import _winenv
    from neme_anima.server.app import create_app

    logs = _winenv.enable_crash_diagnostics()
    if logs:
        console.print(f"logs + crash traces: {logs}")
    state_dir = os.environ.get("NEME_STATE_DIR")
    create_kwargs = {"state_dir": Path(state_dir)} if state_dir else {}
    fastapi_app = create_app(**create_kwargs)

    if dry_run:
        return

    # Pick a free port if 0.
    bind_port = port
    if bind_port == 0:
        with socket.socket() as s:
            s.bind((host, 0))
            bind_port = s.getsockname()[1]

    url = f"http://{host}:{bind_port}"
    console.print(f"[bold green]neme-anima[/bold green] :: serving on {url}")

    if not no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    uvicorn.run(fastapi_app, host=host, port=bind_port, log_level="info")



@app.command()
def doctor() -> None:
    """Self-test: ONNX Runtime import, CUDA providers, torch CUDA, a real GPU
    inference, and the CPU/worker sizing the pipeline will use."""
    import importlib.metadata as md
    import os
    import platform

    from neme_anima import _winenv
    from neme_anima.config import PerfConfig
    from neme_anima.perf import resolve_workers

    console.print(f"python {platform.python_version()} on {platform.platform()}")
    # Exit codes (the installer reads them): 0 = all good, 2 = a core package is
    # broken (pyarrow/numpy/...), 3 = GPU / ONNX Runtime problem (2 wins if both).
    core_ok = _doctor_check_core()
    gpu_bad = False

    def _finish() -> None:
        code = 0 if (core_ok and not gpu_bad) else (2 if not core_ok else 3)
        if code:
            raise typer.Exit(code=code)

    console.print("onnxruntime dists:", ", ".join(_winenv._onnxruntime_dists()) or "none")
    try:
        providers = _winenv.ensure_onnxruntime()
        console.print(f"[green]onnxruntime OK[/green] providers={list(providers)}")
        if "CUDAExecutionProvider" not in providers:
            console.print("[yellow]CUDAExecutionProvider missing -> everything runs on CPU[/yellow]")
    except _winenv.OnnxRuntimeUnavailable as exc:
        console.print(f"[red]{exc}[/red]")
        gpu_bad = True
        _finish()  # imgutils would try to pip-install a CPU onnxruntime: stop here
        return
    try:
        import torch

        ok = torch.cuda.is_available()
        console.print(f"torch {torch.__version__} cuda={ok}"
                      + (f" device={torch.cuda.get_device_name(0)} "
                         f"arch={torch.cuda.get_arch_list()}" if ok else ""))
    except Exception as exc:  # noqa: BLE001
        console.print(f"[yellow]torch: {exc}[/yellow]")
    try:
        import time

        import numpy as np
        from PIL import Image

        from imgutils.metrics import ccip_difference, ccip_extract_feature

        img = Image.fromarray(np.random.randint(0, 255, (384, 384, 3), dtype=np.uint8))
        ccip_extract_feature(img)  # warm-up / session load
        t = time.perf_counter()
        for _ in range(20):
            ccip_extract_feature(img)
        console.print(f"[green]CCIP inference OK[/green] {(time.perf_counter()-t)/20*1000:.1f} ms/img")
        from neme_anima.identify import min_distances_to_refs

        probe = ccip_batch_extract_features_probe()
        block = min_distances_to_refs(probe[:5], list(probe[5:]))
        pairs = [min(ccip_difference(s_, r_) for r_ in probe[5:]) for s_ in probe[:5]]
        gap = float(np.max(np.abs(block - np.array(pairs))))
        if gap <= 1e-4:
            console.print(f"[green]CCIP batched metric == per-pair[/green] max diff {gap:.2e}")
        else:
            console.print(f"[red]CCIP batched metric differs from per-pair by {gap:.2e}[/red]; "
                          "set NEME_CCIP_PAIRWISE=1 to use the v4 per-pair path and report this")
            gpu_bad = True
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]imgutils/CCIP self-test failed: {type(exc).__name__}: {exc}[/red]")
        gpu_bad = True
        _finish()
        return
    console.print("workers:", resolve_workers(PerfConfig()))
    from neme_anima.detect import detect_batch_size
    from neme_anima.tag import tag_batch_size

    console.print(f"batching: detect={detect_batch_size()} (NEME_DETECT_BATCH) "
                  f"tag={tag_batch_size()} (NEME_TAG_BATCH); 1 = v4 behaviour")
    console.print(
        f"gpu inference concurrency: {_winenv.gpu_concurrency()} "
        f"(NEME_GPU_CONCURRENCY / NEME_SAFE_MODE), VRAM cap per session: "
        f"{_winenv.cuda_provider_options()['gpu_mem_limit'] / 1024 ** 3:.0f} GiB (NEME_GPU_MEM_GB)"
    )
    from neme_anima.perf import (
        gpu_info,
        memory_level,
        memory_report,
        memory_thresholds_mb,
        system_memory,
    )

    budget = _winenv.gpu_budget_gib()
    vram = (gpu_info().get("vram_total_mb") or 0) / 1024
    console.print(
        f"gpu budget: {_winenv.GPU_SESSIONS_ESTIMATE} sessions x cap = {budget:.0f} GiB"
        + (f" of {vram:.0f} GiB VRAM" if vram else "")
    )
    if vram and budget > 0.85 * vram:
        console.print("[red]GPU budget is above 85% of VRAM: lower NEME_GPU_MEM_GB, otherwise "
                      "Windows spills VRAM into system RAM and the pagefile.[/red]")
        gpu_bad = True
    console.print(
        "[dim]NVIDIA Control Panel > Manage 3D settings > CUDA - Sysmem Fallback Policy: set "
        "'Prefer No Sysmem Fallback' so a VRAM overflow becomes an error instead of RAM/SSD "
        "thrashing.[/dim]"
    )
    mem = system_memory()
    if mem:
        hard, soft = memory_thresholds_mb(mem["total_mb"])
        console.print(
            f"memory: {memory_report(mem)}; guard stops the run below {hard / 1024:.1f} GiB free "
            f"(slows down below {soft / 1024:.1f} GiB) [{memory_level(mem, hard, soft)}]"
        )
        from neme_anima.perf import detect_memory_budget_mb

        budget = detect_memory_budget_mb(mem["total_mb"])
        console.print(
            f"decode: decoders are recycled when the process grows more than "
            f"{budget / 1024:.1f} GiB during detect (NEME_DETECT_MEM_GB, 0 = off)"
        )
    if _winenv.GPU_DEGRADED:
        for m in _winenv.GPU_DEGRADED:
            console.print(f"[red]GPU DEGRADED:[/red] {m}")
        gpu_bad = True
    try:
        import torch

        if torch.cuda.is_available():
            arch = torch.cuda.get_arch_list()
            cc = torch.cuda.get_device_capability(0)
            tag = f"sm_{cc[0]}{cc[1]}"
            if tag not in arch and f"compute_{cc[0]}{cc[1]}" not in arch:
                console.print(
                    f"[red]this PyTorch build has no kernels for your GPU ({tag}); "
                    f"build supports {arch}. RTX 50-series needs the CUDA 13 (cu130) build: run "
                    "`uv lock` then `uv sync --group gpu` (the committed uv.lock may be stale).[/red]"
                )
                gpu_bad = True
    except Exception:  # noqa: BLE001
        pass
    from neme_anima.video import decoder_policy, selftest_decoders

    policy = decoder_policy()
    if policy.invalid:
        console.print(
            f"[red]NEME_DECODER={policy.invalid!r} is not valid[/red] (opencv | decord | auto); "
            f"using {policy.primary}")
    console.print(
        f"decoder: [bold]{policy.primary}[/bold] (fallback: {policy.fallback or 'off'}); "
        "switch with --decoder opencv|decord or NEME_DECODER")
    try:
        results = selftest_decoders()
    except Exception:  # noqa: BLE001
        import traceback

        console.print("[yellow]decoder self-test could not run:[/yellow]\n"
                      + traceback.format_exc())
        results = []
    primary_ok = fallback_ok = True
    for r in results:
        if r["ok"]:
            console.print(f"[green]decoder {r['name']} OK[/green] ({r['ms_per_frame']} ms/frame)")
        else:
            console.print(f"[red]decoder {r['name']} FAILED[/red]\n{r['detail']}")
        if r["name"] in (policy.primary, "*") and not r["ok"]:
            primary_ok = False
        if policy.fallback and r["name"] == policy.fallback and not r["ok"]:
            fallback_ok = False
    if not primary_ok and fallback_ok and policy.fallback:
        console.print(f"[yellow]primary decoder {policy.primary} is broken; every video will "
                      f"fall back to {policy.fallback} (logged with a traceback).[/yellow]")
    elif not primary_ok:
        console.print("[red]no working decoder: extraction will fail until this is fixed[/red]")
        gpu_bad = True
    try:
        cv = {n: md.version(n) for n in ("opencv-python", "opencv-python-headless",
                                         "opencv-contrib-python") if _has(n)}
        if len(cv) > 1:
            console.print(f"[yellow]several OpenCV wheels installed {cv}; they share the cv2 "
                          "module (dghs-imgutils needs opencv-contrib-python, the others are "
                          "redundant). Fix: uv pip uninstall opencv-python "
                          "opencv-python-headless && uv pip install --reinstall --no-deps "
                          "opencv-contrib-python; `uv sync` no longer brings them back[/yellow]")
        else:
            console.print(f"[green]OpenCV: one wheel {cv}[/green]")
    except Exception:  # noqa: BLE001
        pass
    _finish()


def ccip_batch_extract_features_probe():
    import numpy as np
    from imgutils.metrics import ccip_batch_extract_features
    from PIL import Image

    rng = np.random.default_rng(0)
    imgs = [Image.fromarray(rng.integers(0, 255, (256, 192, 3), dtype=np.uint8))
            for _ in range(7)]
    return ccip_batch_extract_features(imgs)


def _doctor_check_core() -> bool:
    """Import every runtime dependency and run a real parquet round-trip.

    Reports the *actual* exception for anything that fails (pandas only says
    "Unable to find a usable engine" and hides the real pyarrow error).
    Returns False if a required package is broken.
    """
    import importlib
    import tempfile

    from neme_anima import _winenv

    ok = True
    required = (
        "numpy", "pandas", "pyarrow", "PIL", "cv2", "scenedetect", "fastapi",
        "uvicorn", "multipart", "typer", "rich", "tqdm",
    )
    for mod in required:
        err = _winenv.ensure_pyarrow() if mod == "pyarrow" else None
        if mod != "pyarrow":
            try:
                importlib.import_module(mod)
            except Exception as exc:  # noqa: BLE001
                err = exc
        if err is not None:
            ok = False
            console.print(f"[red]missing/broken: {mod}[/red] -> {type(err).__name__}: {err}")
    if not ok:
        console.print(
            "[red]fix:[/red] uv sync --group gpu --reinstall-package pyarrow "
            "--reinstall-package numpy   (also make sure the Visual C++ runtime is current: "
            "winget install --id Microsoft.VCRedist.2015+.x64 -e)"
        )
        console.print(
            "[yellow]note:[/yellow] 'requires NumPy 2.0 or newer' means pyarrow >= 26 got "
            "installed next to numpy 1.x (dghs-imgutils needs numpy<2). pyproject pins "
            "pyarrow<26; re-run the installer after updating."
        )
        return False
    try:
        import numpy as np

        from neme_anima.bytetrack import ByteTrackCore

        tr = ByteTrackCore(frame_rate=6.0)
        box = np.array([[100.0, 100.0, 180.0, 300.0]])
        last = np.array([-1])
        for k in range(4):
            last = tr.update(box + k * 4, np.array([0.9]))
        if int(last[0]) < 1:
            raise RuntimeError("ByteTrackCore did not keep an id across 4 steps")
        console.print("[green]ByteTrackCore OK (no supervision needed)[/green]")
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]tracker self-test failed: {type(exc).__name__}: {exc}[/red]")
        return False
    try:
        import pandas as pd

        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "t.parquet"
            pd.DataFrame({"a": [1, 2]}).to_parquet(f, index=False)
            assert len(pd.read_parquet(f)) == 2
        import pyarrow

        console.print(f"[green]pyarrow {pyarrow.__version__} / parquet round-trip OK[/green]")
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]parquet round-trip failed: {type(exc).__name__}: {exc}[/red]")
        return False
    return True


def _has(dist: str) -> bool:
    import importlib.metadata as md

    try:
        md.version(dist)
        return True
    except md.PackageNotFoundError:
        return False


if __name__ == "__main__":
    app()
