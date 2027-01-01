# Performance & onnxruntime fix notes

For setup and first-run steps, start with the [README](../README.md). The measurements below describe specific historical runs and hardware. For a current comparison, use the same input, references, segments, decoder, and saved project thresholds. Use **Extract** for scan performance; **Re-process** reuses the scene/tracklet cache.

## onnxruntime "DLL initialization routine failed"
- `_winenv.ensure_onnxruntime()` imports onnxruntime first, on the main thread, uses ORT's own
  `preload_dlls()` and no longer prepends `torch\lib` to PATH. On failure it prints a diagnosis
  (VC++ runtime version, loaded msvcp140.dll path, onnxruntime/onnxruntime-gpu conflict).
- The pipeline calls it before touching imgutils, so imgutils can no longer misread the failure as
  "not installed" and pip-install CPU onnxruntime over the GPU build.
- `uv run neme-anima doctor` runs a real GPU inference self-test.
- Installer now requires VC++ 14.40+ and removes a conflicting CPU onnxruntime.

## Speed
| Stage | Before | Now |
|---|---|---|
| Scene detection | 1 process, full decode | chunks scanned by N processes (`scene_workers`) |
| Person detection | 1 thread, frame by frame | N threads, each with own decoder (`detect_workers`); frames sent to YOLO in batches over ONE shared session (`NEME_DETECT_BATCH`, Phase 1). Before Phase 1 imgutils opened one session per thread |
| Identify/select/save | 1 thread, repeated seeks | N threads, per-tracklet frame cache, ordered metadata (`identify_workers`) |
| Tagging / LLM | 1 image at a time | N threads (`tag_workers`) |
| Dedup | serial PNG decode | decode overlaps GPU |

Worker counts are auto (0) or set via project thresholds `perf.*` or env `NEME_SCENE_WORKERS`,
`NEME_DETECT_WORKERS`, `NEME_IDENTIFY_WORKERS`, `NEME_TAG_WORKERS`.

## Hardening (lihat [catatan roadmap](ANALISIS_DAN_ROADMAP.md))
Worker default kini konservatif (20 thread -> scene 6, detect 4, identify 6, tag 3); inferensi ONNX dibatasi
`NEME_GPU_CONCURRENCY` (default 2); `NEME_SAFE_MODE=1` memaksa semuanya serial. Thumbnail/ekspor/PNG dipercepat
(JPEG cache, ZIP_STORED, PNG compress_level=1).

## Pipeline environment switches (batch size 1 restores the v4 call pattern)
| Env | Default | Effect |
|---|---|---|
| `NEME_DETECT_BATCH` | 16 | Frames per YOLO person forward pass, one shared session. `1` = v4. |
| `NEME_TAG_BATCH` | 8 | Images per WD14 forward pass. `1` = v4. Tagging with LLM captions uses single-image calls. |
| `NEME_CCIP_PAIRWISE` | off | `1` = CCIP metric network per pair as in v4 (the default makes one call per tracklet and character). |
| `NEME_ORT_INTRA_THREADS` | unset | Cap ONNX Runtime CPU threads per GPU session. |
| `NEME_ORT_NO_SPIN` | off | `1` = idle ORT threads sleep instead of busy-waiting. |
| `NEME_DETECT_MEM_GB` | 8 % of RAM, 3-10 GiB | (Phase 1.2) How far the process may grow during detect before the video decoders are recycled. `0` = off. |
| `NEME_DECODER` | opencv | `opencv` (default) / `decord` / `auto` (= default). Also `--decoder` on `project extract`, `rerun`, `ui`. The other decoder takes over, with a logged traceback, if this one fails to open a file or read a frame. |
| `NEME_DECODER_FALLBACK` | 1 | `0` = strict: no switch to the other decoder. |
| `NEME_OVERLAP_EPISODES` | 2 | Active episodes overlapped (max 2; `1` = off). While episode k runs detect/identify, the scenes of episode k+1 are scanned in the background. Same results as without overlap. |
| `NEME_ORT_LOG_LEVEL` | 3 | ONNX Runtime log severity (3 = errors only; `2` shows the batched-shape warnings). |

CLI `project extract` keeps the models loaded between episodes and releases them after the last one.
Batching falls back to one-frame calls (with a log warning) if the model has a fixed batch size or imgutils internals changed.
`neme-anima doctor` prints the effective batch sizes and checks the CCIP batched metric against the per-pair one.

A/B procedure: back up curated output (or use a separate benchmark project), keep the same input and references,
change one variable, run each configuration twice and compare the second runs. `project perf` reports
`detect`/`identify` time, CPU, GPU and VRAM; `project golden` reports TP/FP/FN. `perf_runs.jsonl` records `NEME_*`
environment settings; keep a copy of the project's threshold overrides with the results for reproducibility.

## Memory safety (Phase 1.1)
| Env | Default | Effect |
|---|---|---|
| `NEME_GPU_MEM_GB` | 6 | VRAM cap PER ONNX session. Sessions add up (YOLO, CCIP feature, CCIP metric, WD14); keep 4 x cap below ~75 % of VRAM. |
| `NEME_MEM_GUARD` | on | `0` disables the memory guard. |
| `NEME_MEM_HARD_GB` | 2-4 (4 % of RAM) | Free RAM or free commit below this stops the run with `MemoryPressureError`. |
| `NEME_MEM_SOFT_GB` | 2.5 x hard | Below this, workers wait up to `NEME_MEM_SOFT_WAIT_S` (30) once, then continue. |
| `NEME_MEM_GUARD_INTERVAL` | 0.5 | Seconds between checks. |

Every run writes `~/.neme-anima/logs/memory_trace_<session>.log` (JSON lines, fsynced every 5 s: stage, process RSS/commit, free RAM/commit, VRAM).
It survives a hard crash. Batches are padded to 1/2/4/8/16 so the GPU sees at most 5 input shapes. Set NVIDIA "CUDA - Sysmem Fallback Policy"
to "Prefer No Sysmem Fallback" so a VRAM overflow is an error and not RAM/pagefile thrashing. `neme-anima doctor` prints the GPU budget and memory thresholds.

## Baseline profiling (Phase 0)
Every `run_extract` / `run_rerun` appends one JSON line to `<project>/output/perf_runs.jsonl`.
`NEME_PROFILE=0` turns it off; `NEME_PROFILE_INTERVAL` sets the sampling period (default 1.0 s, min 0.2 s).

Recorded per run: wall time; per stage seconds, items, items/s and seconds until the first item
(model load + warm-up); `ref_init` (CCIP load + reference encoding, runs outside any stage);
`paused_s` (pause-before-tag); `untracked_s` (time outside every stage); per stage and total: system CPU %,
CPU cores used by this process, GPU busy %, share of samples with GPU < 10 % (`gpu_idle_frac`),
VRAM peak, RSS peak; `release_models`, worker counts, `NEME_*` env, GPU name/driver, video / scene /
tracklet / kept counts, `info.gpu_degraded` (non-empty = a model fell back to CPU, discard that baseline).

Read it: `uv run --no-sync neme-anima project perf <project> [--last N]` (latest session = one process; the CLI
loop over 12 videos is one session).

Historical v4 baseline (run on the v4 checkout, same settings for every run; the second run excludes cold disk cache):
1. One episode: `project extract <project> --video <stem>`.
2. Twelve episodes: `project extract <project>` (the CLI reloads models per episode, as in v4).
3. The original tables are in [CHANGELOG.md](../CHANGELOG.md).

Limits of the numbers:
- VRAM comes from `nvidia-smi memory.used` (whole device, other apps included); compare against `vram_start_mb`.
- GPU busy % is the share of the sample window with any kernel running, not SM occupancy.
- Process cores exclude scene-detection worker processes; use system CPU % for that stage.
- No NVIDIA driver / `nvidia-smi` = CPU and RSS only, GPU columns stay `-`.
- Windows counters (psapi, `GetSystemTimes`) were not run on Windows in the sandbox. Check once:
  `uv run python -c "from neme_anima import perf; print(perf._rss_mb(), perf._system_cpu_times(), perf._gpu_sample())"`.

## Golden dataset (accuracy baseline)
1. Pick one episode with its references and run extraction on the version being measured.
2. `project golden <project> --video <stem> --export golden_<stem>.json` writes a label template pre-filled
   with the current result (kept -> its character slug, rejected -> `null`).
3. Correct `character` (true slug, or `null` for non-reference people and false detections). Add entries
   `{"frame": <0-based frame_idx>, "bbox": [x1, y1, x2, y2], "character": ...}` for appearances the
   pipeline missed entirely; the template cannot contain those.
4. Score: `project golden <project> --video <stem> --labels golden_<stem>.json`.

A label matches a prediction when the frames differ by at most `tolerance_frames` (24) and bbox IoU is at
least `min_iou` (0.3). Output: per character TP / FP / FN, precision, recall, F1, macro F1, accuracy,
confusion pairs, `negatives_clean`, `unlabeled_kept`. Keep the labels file outside the repo (video-specific).


## Phase 2 (tracking)
| Env | Default | Effect |
|---|---|---|
| `NEME_TRACK_LEGACY_FPS` | off | `1` = tracker frame rate `round(video fps)` as in v4. Default is `video fps / frame_stride`, which shortens the lost-track memory from ~4 s to ~0.83 s at stride 4 (see CHANGELOG, Fase 2). |

Tracking uses `ByteTrackCore` (`bytetrack.py`, NumPy + SciPy, no `supervision`). It matches `supervision.ByteTrack` 0.27 on a differential test
(24,066 emitted detections, 100 % same identity partition) and is ~2.7x faster; the `track` stage is only ~2 s per episode anyway.
`track_fps` and `track_max_lost_steps` are written to the run info in `perf_runs.jsonl`. The current extraction metadata schema is version 3; older stamps may be marked stale.

WD14 batches that fail with an ONNX arena out-of-memory error are halved (e.g. 8 → 4); the working size is remembered until the models are released.

### Measured on the target PC (RTX 5090, 3 episodes, run 2, Fase 1 + 1.2)
Wall 914.5 s vs 1097 s for v4 (-16.6 %); detect 417 s vs 526 s (63.6 vs 50.5 frames/s); identify 325 s vs 382 s; detect RSS peak 11.3 GB vs 76 GB.
Open issue (Insiden 1.3): process commit grows ~8 GB per episode while models stay loaded (RSS and free RAM stay flat); see CHANGELOG.

## Phase 2 measured (ep01-ep03, RTX 5090) and Phase 3 additions
- ByteTrackCore: `track` stage 6.3 s -> 3.5 s for 3 episodes (1 % of wall). Tracklets 707/475/733 (v4 705/476/729), golden unchanged (TP 8, FP 0, FN 1). Wall 952.7 / 978.1 s over two runs vs 914.5 s in Phase 1.2: the gap is in detect/identify, not in tracking, and is inside the run-to-run noise seen between two Phase 1.2 runs (12 %). Not proven to be a regression.
- RSS at identify is 18-20 GB with 6 workers (about 3 GB per worker), not the ~1 GB per worker estimated earlier.
- `commit_mb - rss_mb - vram_mb` stayed between -0.9 and -0.2 GB in every sample of a 3-episode trace: process commit follows VRAM in use. The check still owed is >= 5 episodes: commit at the start of ep04-ep06 should stay ~16-17 GB.

| Key in `project.json` under `thresholds_overrides` | Default | Effect |
|---|---|---|
| `output.full_frames` | `selected` | `off` / `kept` / `selected`. One PNG per source frame that produced a saved crop. Costs disk and identify-stage CPU (not yet measured). |
| `quality.enabled` | true | `false` = Phase 2 behaviour (every unmatched crop goes to `rejected/`). |
| `quality.min_edge_sharpness` | 0 | 0 = measure only. Pick a value from `project quality-report`; crops below it go to `review/low_quality/`. |


## Fase 6 changes that affect measurement

- **WD14 batch default 8** (was 16). The attention matrix is batch x 16 heads x 1025^2 x 4 B = 67 MB per image, so batch 16 asks the ONNX arena for 1.08 GB in one `Softmax` and failed three times at the target PC; batch 8 asks for 0.54 GB. Results do not depend on the batch size. `NEME_TAG_BATCH=16` restores the old value.
- **Memory trace sees child processes.** Every sample now carries `child_count` and `child_rss_mb` (the scene scanner is a spawned pool, invisible to the main process RSS in Fase 5.0). The Linux branch is tested with a real child process; the Windows branch (ToolHelp32 + `GetProcessMemoryInfo`) has not run on Windows: check that `child_rss_mb` is above 0 while the `scenes` stage runs.
- **Scene boundaries do not depend on the worker count** on a synthetic clip with cuts at and beside the chunk borders (1, 2, 3, 4, 6, 8 workers identical), so `NEME_SCENE_WORKERS=3` is a valid A/B arm; its speed effect is not measured.
- **Prefetch console line** now reads `scenes: prefetched (background scan X s, waited Y s before detect)`. The old "hidden" figure counted background work, not time saved.
- **Synthetic cluster scale** (12 episodes x 400 tracklets, 4-D vectors, so not the real CCIP size): prepare 1.1 s, cluster 0.2 s, write DB + folders + JSON 0.3 s, list 10 ms, rename with folder sync 236 ms, peak RSS 301 MB. Measure the real case with `project cluster` on 12 episodes and the memory trace.
- `project quality-calibrate` writes `database/quality_sheet.html` (crops per sharpness band) to choose `quality.min_edge_sharpness` by eye.
