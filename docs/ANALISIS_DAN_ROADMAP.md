# Analisis, perbaikan, dan roadmap (Windows 11)

## 1. Akar masalah yang terverifikasi di kode

| # | Gejala | Penyebab | Perbaikan |
|---|--------|----------|-----------|
| 1 | Thumbnail referensi kosong | Path ref disimpan native (`C:\...\refs\x.png`), UI memotong dengan `split("/")`, URL berisi seluruh path, server menjawab 400 | `basename()` lintas-OS di UI; server menerima path ber-backslash (traversal tetap ditolak); `?size=` thumbnail ber-cache; placeholder dengan alasan error |
| 2 | Grid lambat/jank | Setiap thumbnail = PNG 1024 px penuh (~1.5 MB) | `/frames/{f}/thumb` (JPEG 256–320 px, cache by mtime+size, atomik) |
| 3 | Ekspor lama | DEFLATE pada PNG, zip di RAM, `async def` memblokir event loop, `Blob` di browser | `ZIP_STORED`, thread, file temp, `export-prepare` + unduh native |
| 4 | Error diam-diam | `except: pass` di scene detection; cancel tak dibaca; 1 tracklet gagal = run batal; ref rusak dibuang tanpa alasan; `metadata.jsonl` terpotong merusak semua listing | Semua dilaporkan: log, `output/errors.log`, ringkasan stage, `errors[]` di API; cancel nyata; metadata tahan crash |
| 5 | Risiko GPU/driver | imgutils membuka sesi ONNX dengan opsi CUDA default (arena kNextPowerOfTwo, cuDNN EXHAUSTIVE, tanpa batas VRAM) dan menambah CPU fallback tanpa peringatan; banyak thread ke satu sesi; decord 0.6.0 per-thread | Opsi konservatif + batas VRAM, semaphore inferensi (`NEME_GPU_CONCURRENCY`, default 2), peringatan keras jika jatuh ke CPU (`NEME_REQUIRE_GPU=1` = error), worker default lebih kecil, `NEME_SAFE_MODE=1`, fallback decoder OpenCV |
| 6 | `uv.lock` usang | Lock: torch 2.6.0+cu124; pyproject: torch>=2.7 cu128 (Blackwell/RTX 5090 butuh cu128) | `doctor` memeriksa arch GPU vs build torch. **Jalankan `uv lock` lalu `uv sync --group gpu`** |
| 7 | Dedup boros memori | `triu_indices(...).tolist()` = O(N²) list Python | Hanya pasangan yang lolos ambang dimaterialisasi; tes setara brute-force |

## 2. Soal BSOD

Proses Python tidak bisa menyebabkan BSOD langsung. Penyebabnya driver (mis. `nvlddmkm.sys`, `VIDEO_TDR_FAILURE`) atau hardware (`WHEA_*`, `MEMORY_MANAGEMENT`). Perubahan di atas mengurangi *pemicu beban* (lonjakan VRAM, benchmark cuDNN, konkurensi tinggi, bitmap besar di browser), tetapi tidak bisa membuktikan penyebabnya.

Cara menentukan penyebab sebenarnya:

1. Baca minidump di `C:\Windows\Minidump` (WinDbg `!analyze -v` atau BlueScreenView) → catat kode bugcheck.
2. Jalankan sekali dengan `set NEME_SAFE_MODE=1`. Jika BSOD hilang → pola paralelisme; naikkan bertahap (`NEME_GPU_CONCURRENCY`, `NEME_*_WORKERS`).
3. Jika tetap BSOD → curigai hardware/driver: matikan XMP/EXPO (4 DIMM DDR5 sering tak stabil di kecepatan XMP), MemTest86, uji stres GPU, cek konektor 12V-2x6/PSU, update BIOS dan driver NVIDIA.
4. Setelah crash, lihat `%USERPROFILE%\.neme-anima\logs\` (`faulthandler.log`, `neme-anima.log`): menunjukkan frame Python terakhir (decoder vs GPU).

## 3. Variabel lingkungan baru

| Variabel | Default | Fungsi |
|----------|---------|--------|
| `NEME_SAFE_MODE` | off | 1 worker di semua stage, inferensi GPU serial |
| `NEME_GPU_CONCURRENCY` | 2 | Jumlah thread yang boleh menjalankan inferensi ONNX bersamaan |
| `NEME_GPU_MEM_GB` | 6 | Batas VRAM per sesi ONNX (sesi dijumlah; lihat Fase 1.1) |
| `NEME_MEM_GUARD` | on | Penjaga RAM/commit; menghentikan run sebelum thrashing (`NEME_MEM_HARD_GB`, `NEME_MEM_SOFT_GB`) |
| `NEME_REQUIRE_GPU` | off | 1 = error (bukan peringatan) bila sesi jatuh ke CPU |
| `NEME_DECODER` | opencv | `opencv` (default sejak Fase 5) / `decord` / `auto` (= default); decoder lain mengambil alih dengan traceback bila gagal; `NEME_DECODER_FALLBACK=0` mematikan |
| `NEME_OVERLAP_EPISODES` | 2 | Tumpang tindih scene episode berikutnya dengan tahap GPU episode berjalan (Fase 5); `1` = mati |
| `NEME_DETECT_MEM_GB` | 8 % RAM, 3-10 GiB | Batas pertumbuhan proses saat detect sebelum decoder didaur ulang; `0` = mati (Fase 1.2) |
| `NEME_ORT_LOG_LEVEL` | 3 | Tingkat log ONNX Runtime (3 = hanya error; `2` menampilkan peringatan bentuk batch) |
| `NEME_DETECT_BATCH` | 16 | Frame per forward YOLO person; `1` = v4 (satu frame per panggilan, satu sesi per thread) |
| `NEME_TAG_BATCH` | 8 | Gambar per forward WD14 (Fase 6: turun dari 16, matriks attention 16 gagal 3x); `16` = perilaku lama; `1` = v4 (otomatis 1 bila LLM caption aktif) |
| `NEME_CCIP_PAIRWISE` | off | `1` = jaringan metrik CCIP per pasangan seperti v4 |
| `NEME_ORT_INTRA_THREADS` | 0 (default ORT) | Batas thread intra-op per sesi GPU |
| `NEME_ORT_NO_SPIN` | off | `1` = thread ORT tidak busy-wait |
| `NEME_PROFILE` | on | `0` mematikan pencatatan `output/perf_runs.jsonl` |
| `NEME_PROFILE_INTERVAL` | 1.0 | Periode sampling CPU/GPU/VRAM (detik, min 0.2) |
| `NEME_ALLOW_PROJECT_IN_CODE` | off | `1` = izinkan proyek di dalam folder program (Fase 6 menolaknya secara bawaan) |
| `NEME_SCENE_WORKERS` | auto | Jumlah proses pemindai scene; hasil identik untuk 1-8 worker pada klip sintetis |

## 4. Kritik dan saran versi berikutnya

- **Bottleneck terbesar adalah GPU yang menganggur, bukan CPU/SSD.** WD14 EVA02-Large dijalankan batch=1; pre-processing + inferensi batch (mis. 16–32) akan jauh lebih berguna daripada menambah thread. Hal yang sama untuk CCIP per tracklet.
- **Jalankan pipeline di subprocess** (bukan thread di server): crash native tidak mematikan UI, cancel = kill proses, VRAM pasti bebas setelah selesai.
- **Checkpoint/resume per stage** supaya BSOD tidak mengulang dari awal (cache parquet sudah ada untuk scene/tracklet; tambahkan untuk identify/tag).
- **Preflight di UI**: tampilkan hasil `doctor` (arch GPU, provider aktif, VC++, lock) sebelum job dimulai.
- **Dedup berbasis jendela**: hitung jarak hanya untuk crop dalam `lookback_frames`, bukan matriks N×N.
- **Cache `Project.load`** (mtime) untuk endpoint non-gambar; pagination listing di sisi server dengan indeks, bukan scan penuh tiap request.
- **Virtualisasi grid** (render hanya yang terlihat) + prefetch thumbnail.
- **CI Windows** + tes dengan path ber-backslash/UNC/Unicode; jaga `uv.lock` sinkron (`uv lock --check` di CI).
- **Fallback decoder yang bisa dipilih di UI**, dan laporan "frame gagal dibaca" per video.
- QoL: drag-drop folder ref, preview crop sebelum menyimpan, undo hapus frame (ke recycle bin), estimasi waktu per stage berdasarkan throughput nyata, tombol "buka folder project" di Explorer.

## 5. Yang belum diverifikasi

- Profiler Fase 0 (`perf.py`) diuji tanpa GPU dan tanpa Windows: jalur `psapi`/`GetSystemTimes`/`nvidia-smi` belum pernah berjalan di PC Anda (perintah cek ada di `docs/PERFORMANCE.md`).
- Perilaku sebenarnya di RTX 5090 + driver Anda (sandbox tidak punya GPU/Windows). Perubahan GPU diuji dengan modul tiruan, bukan CUDA sungguhan.
- Opsi provider CUDA mengikuti dokumentasi ONNX Runtime; jika versi ORT Anda menolak salah satunya, sesi gagal dibuat dengan pesan error eksplisit (bukan diam). Beri tahu saya pesan persisnya.
- 10 tes yang memerlukan bobot model (HuggingFace) tidak bisa dijalankan di sandbox offline; (Fase 2: `supervision` tidak lagi dipakai, jadi `test_track.py` tidak bergantung pada versinya.)

## 6. Roadmap refactor v5: status dan TODO versi berikutnya

Acuan: `master_plan_refactor_workflow_arsitektur_neme_anima_v5_8.md` (Fase 0-6 selesai di kode; verifikasi PC target tersisa). Rincian perubahan: `CHANGELOG.md`.

| Fase | Status |
|------|--------|
| 0 Baseline profiling + golden dataset | Selesai: baseline 1 dan 3 episode + golden ep01 ada di `CHANGELOG.md` |
| 1 Perbaikan cepat + efisiensi GPU | Terukur di PC target (3 ep: 914,5 s vs 1097 s, -16,6 %; detect RSS 11,3 GB). Terbuka: commit naik ~8 GB/episode (Insiden 1.3), golden belum diukur |
| 2 ByteTrack + kalibrasi FPS | Kode + tes selesai (`bytetrack.py`, `effective_track_fps`); pengukuran di PC target belum ada |
| 3 SQLite WAL + output v5 | Selesai, terukur di PC target |
| 4 Re-ID tanpa referensi / lintas episode | Selesai untuk Kasus 3; Kasus 5 dan kemurnian cluster belum terukur (alat: `cluster-eval --labels-from-ui`) |
| 5 Pipeline concurrent bounded-queue | 5.0 selesai dan terukur (manfaat ~3 %); sisa optimasi dikeluarkan dari rencana (Master Plan v5.8 Bagian 7) |
| 6 Integrasi Web UI | Kode + tes selesai di sandbox (kategori, full frame, rename/merge cluster di SQLite); belum diukur di PC target |

Temuan audit kode saat Fase 0 (terverifikasi di kode, bukan asumsi):

- `server/app.py` sudah memakai `queue.is_last_for_folder` sehingga job UI dalam satu folder tidak memuat ulang model. Reload per episode hanya terjadi di CLI `project extract` (`cli.py`, `run_extract` dipanggil tanpa `release_models=False`). Ukur dulu di baseline sebelum menyimpulkan seberapa besar kerugian di jalur UI.
- CCIP diekstrak ulang per karakter referensi: `MultiCharacterRouter.route_tracklet` memanggil `Identifier.score_tracklet` untuk tiap karakter, masing-masing menjalankan `ccip_batch_extract_features` pada crop yang sama (5 karakter = 5x forward).
- `pipeline.py` mengisi `frame_rate=int(round(vid.fps))` tanpa membagi `frame_stride`, jadi `track_buffer` di ByteTrack dihitung pada fps yang salah (default stride 4). (Diperbaiki di Fase 2: `effective_track_fps`.)
- `perf_runs.jsonl` mencatat `ref_init` terpisah dari tahap `detect` karena sesi YOLO dan WD14 baru dimuat saat item pertama (lihat `first_advance_s`).

TODO versi berikutnya:

1. (Selesai) Baseline v4 dan golden ep01 tercatat di `CHANGELOG.md`.
2. (Selesai) Skor golden v4: TP 8, FP 0, FN 1, accuracy 0.9986.
3. (Selesai) Fase 1/1.2 terukur di PC target: 914,5 s vs 1097 s untuk 3 episode, RSS detect 11,3 GB, guard tidak terpicu. Sisa: skor golden dan Insiden 1.3 (commit +8 GB/episode).
4. (Kode selesai) Fase 2: `effective_track_fps`, `ByteTrackCore` internal, `supervision` dicabut. Sisa: ukur di PC target (tracklet, kept, golden; A/B `NEME_TRACK_LEGACY_FPS`).
5. Setelah setiap fase, bandingkan `project perf` dan `project golden` dengan baseline Fase 0.

