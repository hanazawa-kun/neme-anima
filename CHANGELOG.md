# Changelog

Panduan untuk checkout saat ini ada di [README](README.md). Entri fase di bawah mencatat perilaku dan hasil pengujian pada saat masing-masing perubahan dibuat.

## [Belum dirilis] Crop manual, pengaturan, dan panduan pengguna

- **Crop manual** dapat diaktifkan per proyek di **Settings → Workflow**. Default OFF, termasuk untuk proyek lama tanpa nilai tersimpan. Saat OFF, editor dan penyimpanan crop manual dinonaktifkan; crop yang sudah tersimpan tetap dipakai di grid dan ekspor.
- **Use saved thresholds as defaults** menyalin override ambang dan blacklist dari proyek saat ini ke proyek baru yang dibuat melalui UI atau CLI. **Clear custom defaults** mengembalikan default aplikasi untuk proyek berikutnya. Settings menandai perubahan yang belum disimpan dan memperingatkan saat pengguna berpindah konteks. Opsi LLM **Disable model thinking** sekarang ikut dimuat kembali.
- README dan catatan terkait mengikuti alur Sources → Frames → Export, shortcut aktual, dan repo `hanazawa-kun/neme-anima`. Pada checkout ini, modul Training lama belum terhubung ke UI maupun API.
- `uv.lock` dan metadata `package-lock.json` disinkronkan dengan manifest; versi paket tetap mengikuti `pyproject.toml`.

## [Belum dirilis] Fase 6.3: installer Windows berhenti di langkah 5/7

Sumber: keluaran `install_and_run.bat` (Windows build 26100, uv 0.13.5).

### Gejala
`uv.exe : Using Python 3.12.9 environment at: ...` + `NativeCommandError` pada `install_and_run.ps1:241`, kode keluar 1. `uv sync` belum sempat berjalan.

### Akar masalah
- Windows PowerShell 5.1: bila stderr program native dialihkan (`2>$null`) saat `$ErrorActionPreference='Stop'`, baris stderr pertama menjadi error fatal walaupun programnya berhasil.
- Baris 241 menjalankan `uv pip list` sebelum `uv sync`. Tanpa `.venv` (salinan baru), uv memakai Python lain di PC dan memberi tahu lewat stderr.
- Akibat kedua: daftar paket yang dibaca saat itu milik Python lain, bukan milik proyek.
- Baris 268 sudah menangani kasus yang sama secara lokal, tetapi baris 241, 248, 260 tidak.

### Diperbaiki (per berkas)
- `install_and_run.ps1`: ditambah `Invoke-Quiet` (satu-satunya tempat stderr dialihkan) dan `Get-VenvPackages` (kosong bila `.venv` belum ada); semua `uv pip` memakai `--python .venv\Scripts\python.exe`.
- `README.md`: bagian "Installer troubleshooting" (gejala, solusi, aturan saat mengubah installer).
- `tests/test_installer_script.py` (baru): memeriksa kedua aturan dan ASCII di semua OS; di Windows juga menjalankan kedua fungsi itu dengan `uv` tiruan yang menulis ke stderr (ikut berjalan di CI `windows-latest`).

### Verifikasi (sandbox)
- PowerShell 7.4: skrip lolos parse; kedua fungsi benar dengan `uv` tiruan, dengan dan tanpa `.venv`.
- Python: 818 lulus, 5 dilewati (2 di antaranya tes khusus Windows ini), 12 gagal karena unduhan Hugging Face (sama dengan sebelumnya).

### Belum teruji
- Windows PowerShell 5.1 (tidak tersedia di sandbox).

## [Belum dirilis] Fase 6.2: ekstraksi berhenti di akhir episode (`failed on both decoders`)

Sumber: `logs-neme-anima-v6_1.txt`, `neme-anima.log`, `memory_trace_0ac8b394.log`, `faulthandler.log` (10 Desember 2026), `project extract` 9 episode.

### Akar masalah
- Jumlah frame diambil dari `CAP_PROP_FRAME_COUNT` OpenCV. Untuk MKV ini adalah perkiraan (durasi kontainer x fps), bukan hitungan frame. Durasi kontainer mengikuti trek terpanjang (audio/subtitle).
- ep01: dilaporkan 34071 frame; decord menolak indeks 34047 ke atas. Selisih 24 frame = 1,0 detik pada 23,98 fps.
- Angka berlebih itu dipakai sebagai ujung scene terakhir, sehingga detect meminta frame 34047..34069 yang tidak ada. OpenCV gagal, fallback decord juga gagal (`Out of bound indices`), seluruh perintah berhenti pada 17121/17133 dan ep02-ep09 tidak diproses.
- Fallback decoder bukan penyebabnya: kedua decoder benar bahwa frame itu tidak ada.
- Direproduksi dengan MKV sintetis yang audionya lebih panjang dari videonya (504 dilaporkan, 480 nyata), dengan traceback yang sama.

### Diperbaiki (per berkas)
- `src/neme_anima/video.py`: ditambah `_last_decodable_count` dan `_verified_frame_count`; `_OpenCVBackend` memverifikasi jumlah frame saat dibuka. Bila frame terakhir terbaca, biayanya satu seek. Bila tidak, ujung video dicari (mundur berlipat lalu biner), disimpan per (path, ukuran, mtime), dan dicatat sebagai WARNING.
- `src/neme_anima/cli.py`: `_extract_loop` menangkap `VideoDecodeError`, mencatat traceback, melanjutkan ke video berikutnya, lalu mencetak `NOT extracted: ...`. Impor `logging` dan `rich.markup.escape`.
- `tests/server/test_api_refs.py`: backslash di dalam ekspresi f-string adalah `SyntaxError` di Python 3.11 (versi yang dipakai proyek), sehingga pytest berhenti saat koleksi. Dipindah ke variabel.
- `tests/test_phase7_fixes.py`: kode keluar yang diharapkan 1 -> 4.
- `tests/test_frame_count.py`: tes baru.

### Diubah (perubahan perilaku)
- Video yang gagal didekode tidak lagi menghentikan batch; kode keluar akhir 4. Error lain tetap menghentikan seperti sebelumnya.
- Berkas video yang terpotong atau rusak di ujung kini diproses sampai frame terakhir yang terbaca, dengan WARNING, bukan error. Periksa selisih detik pada pesan itu.
- `video: N frames` dan durasinya kini mengikuti frame yang benar-benar terbaca.

### Alasan desain
- Diperbaiki di sumber angka, bukan di fallback: scene, detect, progres, dan identify semuanya memakai `num_frames`.
- Tidak memakai decord atau `ffprobe -count_packets` untuk menghitung, karena keduanya membaca seluruh berkas.

### Temuan dari log lain (bukan penyebab)
- Memori aman: RSS puncak ~3,4 GB, RAM bebas > 70 GB, VRAM ~3,3 GB, `reader_recycles` 0.
- `faulthandler.log` hanya berisi awal sesi: tidak ada crash native.
- `404` pada `model_type.json` tidak menghentikan apa pun.

### Verifikasi (sandbox Linux, tanpa GPU/bobot model)
- Python 3.11: 816 lulus, 3 dilewati, 12 gagal. Ke-12 kegagalan tersisa butuh unduhan Hugging Face (offline) dan sama dengan sebelum perubahan.
- `_detect_parallel` dengan detektor tiruan pada klip reproduksi: semua frame terbaca, tanpa fallback.

### Belum teruji
- Windows, GPU, dan berkas `ep01.mkv` asli.

## [Belum dirilis] Fase 6.1: perbaikan dari laporan pengguna

### Ditambahkan
- UI: tombol `Extract pending`, `Re-process all`, `Extract all from scratch` (`POST /sources/process-all`).
- UI: Extract / Re-process aktif tanpa referensi (dengan konfirmasi).
- Undo cluster (UI + `project cluster-undo`), 20 langkah, `database/cluster_history/`.
- Penanda `run_incomplete.json` / `run_complete.json`; video terputus ditandai `interrupted`.
- `supervise.py`: `project extract` berjalan di proses anak; crash dilaporkan, diulang sekali, lalu dilewati (`NEME_SUPERVISE=0` mematikan).

### Diperbaiki
- Cache dicap setelah tracking, sehingga video yang mati saat identify terlihat "selesai" dan Extract terkunci.
- `start.bat` tidak berhenti pada kode keluar negatif (crash native).
- CLI extract/rerun tidak mengaktifkan faulthandler dan log berkas.

### Belum teruji
- Windows, GPU, tampilan browser. Server UI belum diisolasi dari crash native.

## [Belum dirilis] Fase 6: integrasi Web UI + penutupan masalah bawaan (basis: Fase 5.1; fase terakhir Master Plan v5.8)

Dikerjakan di sandbox (tanpa GPU/Windows/bobot model). Pengukuran di PC target: lihat TODO di bawah dan Master Plan v5.8 Bagian 7.

### Keputusan pemilik
- Status klasifikasi keempat (`uncertain`) **dihapus dari Master Plan dan tidak dikerjakan**. Tidak ada di `src/`, `frontend/src/`, skema, API, UI. Pengecekan margin Top-1/Top-2 yang hanya melayaninya ikut keluar dari rencana. Tes penjaga: `test_nothing_in_the_code_knows_a_fourth_classification_status`. (Item 6 di "Masalah" Fase 5.1 di bawah kini tertutup oleh keputusan ini.)

### Ditambahkan
- **Skema SQLite v2** (`storage/db.py`, aditif; v1 di-upgrade saat dibuka, DB lebih baru ditolak): `clusters`, `cluster_members`, `cluster_files`; `write_tx` (kunci per-database + `BEGIN IMMEDIATE`), `exclusive`, `sync_filenames`/`safe_sync`, `index_state`, `ensure_index`, `prune_cluster_members`.
- **`storage/cluster_store.py`**: cluster sebagai otoritas di SQLite: `replace_auto`, `rename`, `merge`, `move_members`, `assign`, `dissolve`, `sync_files`, `export_json`/`restore_from_json`, `ensure_imported` (hasil Fase 4/5 yang hanya berupa JSON diimpor otomatis), `verify`. Nama unik (tanpa membedakan huruf besar/kecil, maks 64), id stabil dan tidak dipakai ulang, folder `cluster_001` atau `cluster_001__Nama`.
- **API** `server/api/detections.py` (ringkasan, daftar per status, detail + crop saudara, `image`/`thumb`/`full-frame`/`full-frame/thumb`, hapus massal, hapus semua low-quality, status + bangun-ulang indeks) dan `server/api/clusters.py` (daftar, buka, rename, merge, move, assign, dissolve, sync-files; 409 untuk nama kembar dan pasangan Cannot-Link dengan jumlah konflik).
- **UI**: tab kategori Matched / Discovered / Low quality (dengan hitungan); `DiscoveredView` (rename, merge, pindah/assign, dissolve, hapus crop, update folder, "Not clustered"); `LowQualityView` (alasan, urut ketajaman, hapus); `FullFrameModal` (kotak crop + crop saudara; tombol **Full frame** di tile dan di modal ukuran-penuh Matched); tab **Open existing** di dialog proyek; peringatan proyek di dalam folder program; alasan `stale` di tooltip.
- **CLI**: `project move`, `project cluster-sync`, `project cluster-restore`, `project quality-calibrate` (lembar kontak HTML per pita ketajaman), `project cluster --discard-edits`, `project cluster-eval --labels-from-ui`; `project golden` mencetak crop kept tanpa label.
- `storage/relocate.py` (`move_project`, `rewrite_paths`), `fsutil.code_root`/`inside_code_tree`, `extraction_cache.stale_reasons`, `perf.children_mem_mb`, `quality.calibration_sheet`, `cluster.labels_from_curated`.
- Tes: `tests/test_phase6.py` (40), `tests/test_phase6_carryover.py` (19), 2 di `tests/server/test_api_frames.py`, 1 di `tests/test_phase1.py`, `frontend/tests/phase6.test.ts` (12).

### Diubah (perubahan perilaku, butir 14)
- `project cluster` **menolak menimpa** cluster yang direname/digabung dari UI (`--discard-edits` menimpa dan menulis `clusters.<waktu>.bak.json` lebih dulu). Hasil cluster kini ditulis ke SQLite dulu; `database/clusters.json` menjadi jurnal ekspor (format tetap `version: 1`, kunci ditambah `name`, `origin`, `edited`, `materialize`).
- Default `NEME_TAG_BATCH` 16 -> **8** (matriks attention WD14 16 x 16 x 1025^2 x 4 B = 1,08 GB gagal tiga kali di PC target; 8 = 0,54 GB). `NEME_TAG_BATCH=16` mengembalikan perilaku lama; hasil tidak bergantung ukuran batch.
- `pyproject.toml`: `opencv-python` -> `opencv-contrib-python` + `[tool.uv] override-dependencies` agar tidak ada wheel OpenCV kedua; `install_and_run.ps1` memasang ulang contrib setelah sync bila wheel biasa pernah ada; `doctor` memberi perintah perbaikan.
- Pesan konsol scenes: "background scan X s, waited Y s" (bukan "hidden").
- Jejak memori: kolom `child_count`, `child_rss_mb` di setiap sampel.
- UI: daftar frame dikosongkan sinkron saat ganti proyek dan URL thumbnail memakai slug pemilik item (`itemsSlug`); `POST /api/projects` dan `/register` menjaga tabrakan slug (409) dan folder di dalam folder program (400 untuk create; CLI menolak, `NEME_ALLOW_PROJECT_IN_CODE=1` mengizinkan); `DELETE .../output/rejected` dan semua suntingan grid menyinkronkan indeks dan cluster.
- `ProjectView` mendapat `inside_code_folder`; sumber mendapat `extraction_cache_reason`.

### Tidak diubah
- Algoritma deteksi, tracking, identifikasi, clustering; format `metadata.jsonl`; hasil golden; anggaran GPU 24 GiB (tanpa sesi ONNX baru).

### Dikeluarkan dari Master Plan (keputusan tertulis, bukan "belum dikerjakan")
- Mode `output.full_frames = all` (DoD terpenuhi oleh `selected`; frame tanpa crop tidak punya tempat di UI/indeks; ~15 GB per episode, perkiraan). Batching CCIP lintas tracklet dan scene-YOLO dalam satu episode (tidak dapat dibuktikan tanpa GPU; manfaat Fase 5 ~3 %).

### Verifikasi (sandbox)
- Python **800 lulus**, 3 dilewati, 12 gagal: ke-12 mengunduh bobot model dari Hugging Face (offline) dan identik dengan baseline sebelum perubahan (738 lulus + 12 gagal). Frontend **126 lulus** (114 + 12), `svelte-check` 0 galat, `vite build` berhasil.
- **Uji mutasi 12 mutan: 12/12 tertangkap** (satu lolos pada run pertama, tes pemangkasan di `rebuild_episode` ditambah).
- **Race ditemukan dan diperbaiki:** `finish()` (folder + `clusters.json`) di luar kunci penulis membuat dua rename bersamaan gagal `FileNotFoundError` (~2 dari 8 run); setelah `exclusive` 0 dari 40 run.
- **Skala sintetis** (12 ep x 400 tracklet = 4.800, vektor 4-D, bukan Kasus 5): prepare 1,1 s, cluster 0,2 s, tulis DB+folder+JSON 0,3 s, daftar 10 ms, rename+folder 236 ms, RSS puncak 301 MB.
- **Hasil scene identik** untuk 1/2/3/4/6/8 worker pada klip sintetis dengan cut di batas chunk.
- **Akar dua wheel OpenCV terbukti:** `dghs-imgutils` mewajibkan `opencv-contrib-python`; `uv pip compile` dengan override menghasilkan satu wheel.
- Tidak teruji (tidak ada Windows/GPU): cabang Windows `children_mem_mb`, `install_and_run.ps1`, `project move` lintas drive, antrean UI, tampilan pada proyek 12 episode.

### Temuan
- Akar thumbnail 404 lintas proyek: `FrameThumb` membangun URL dari proyek aktif sementara `items` masih milik proyek sebelumnya.
- Dua wheel OpenCV: sumbernya deklarasi `pyproject.toml`, bukan `uv sync` yang rusak.

### Batasan yang diketahui
- Daftar anggota cluster/low-quality menampilkan maks 400/600 item pertama (UI memberi tahu). Tidak ada undo dan tidak ada "jadikan cluster sebagai karakter". Cannot-Link butuh berkas fitur CCIP episode (bila tidak ada, operasi diizinkan). `index_state` membaca seluruh jsonl, hanya dipanggil atas permintaan. Antar-proses (UI + CLI sekaligus) bergantung pada kunci SQLite; sinkron folder tidak dikunci lintas proses.

### TODO (verifikasi di PC target; urutan lengkap di Master Plan v5.8 "TODO final")
1. `install_and_run.bat` -> `doctor` (satu wheel OpenCV). 2. `project move` proyek dari folder kode. 3. Uji UI: kategori, Full frame, rename/merge, hapus `project.sqlite*` lalu buka lagi (nama kembali dari jurnal). 4. Ekstrak 3 video lewat antrean UI; cek tidak ada `Softmax` WD14, `child_rss_mb` > 0. 5. `project quality-calibrate`. 6. `project cluster-eval --labels-from-ui`. 7. Label 2 crop kept lalu golden. 8. Kasus 5 (12 episode) dengan jejak memori. 9. Opsional A/B `NEME_SCENE_WORKERS=3`.

## [Belum dirilis] Fase 5.1: hasil uji PC target Fase 5.0 (basis: Fase 5.0; tanpa perubahan kode)

Sumber: `logs-fase5.zip` (7 Desember 2026): `logs-doctor.txt`, `logs-fase5.txt` (tumpang tindih nyala, sesi `6c387401`), `logs-AB-fase5.txt` (`NEME_OVERLAP_EPISODES=1`, sesi `454dd08f`), dua `memory_trace_*.log`, `neme-anima.log`. `perf_runs.jsonl` tidak dikirim, sehingga `scene_prefetch*` tidak terbaca. Ep01-ep03, 1 referensi, opencv, satu run per lengan (nyala dulu, mati kemudian). Rincian dan label ada di Master Plan v5.7 Bagian 7.

### Hasil (terbukti dari berkas)
- **Kebenaran:** tracklet 710/479/735, kept 10/64/70, dedup 1/52/44 dan indeks (`unmatched 685/470/694`, `matched 10/64/70`, `low_quality 18/6/28`, `frames = full_frames 471/422/562`) identik antara nyala dan mati, dan identik dengan run opencv 6 episode v5.3. Golden ep01 TP 8 / FP 0 / FN 1, negatif 697/697, `unlabeled kept` 2 (sama dengan Fase 4.1). Golden hanya dijalankan setelah run nyala; kesamaan run mati diperiksa pada tingkat hitungan.
- **Memori:** RSS proses utama detect/identify 4.338/4.637 MB (nyala), 4.207/4.461 MB (mati); commit puncak 19.296/17.162 MB; VRAM puncak 14.796/14.343 MB; RAM bebas minimum 67.863/68.251 MB; `commit - rss - vram` -0,42..+0,17 GB; `reader_recycles` 0; tanpa `decoder_downgrade`/`governor_gave_up`; MemoryGuard tidak terpicu. Prefetch ~1,8-2,1 GB di tingkat sistem (inferensi dari selisih `ram_free_mb`; jejak tidak melihat proses anak).
- **Kecepatan (detik):** wall 740,9 (301,9/222,4/216,6) vs 793,9 (263,1/248,1/282,7) = -53,0 (-6,7 %). Urai: scenes -91,4; detect +67,7; identify -30,5; ref_init +2,6. Kontrol: ep03 (tanpa prefetch) detect 103,9 vs 103,2 s; ep01/ep02 (berbarengan prefetch) 137,0 vs 106,3 dan 132,6 vs 96,3 s. Pemindaian latar 72,7/76,9 s vs 47-56 s sendirian. Vs v4 1.097 s: -32,5 %; vs Fase 3 923,3 s: -19,8 % (campuran decoder dan tumpang tindih).
- `doctor` OK; opencv 4,16 ms/frame, decord 5,86 ms/frame; anggaran GPU 24 GiB (75 %).

### Kesimpulan yang diberi label
- *Terbukti:* tumpang tindih scene bekerja (`scenes` 0,0 s ep02/ep03) dan tidak mengubah hasil; memori jauh di bawah batas; masalah decord (RSS 77 GB, governor ke opencv di ep01) tidak muncul dengan opencv.
- *Terbukti:* pesan konsol "hidden" menghitung durasi pekerjaan latar (`compute_s - wait_s`), bukan waktu hemat; detect yang berbarengan melambat +29-38 %.
- *Dugaan, belum terbukti:* penyebab kelambatan = kontensi CPU (prefetch 6 proses + detect 4 thread + decode); manfaat bersih ~24 s (~3 %). Selisih 53 s berada di bawah variansi antar-run ~12 %, jadi hanya arah yang didukung.
- *Tidak tercapai:* harapan <= ~16 % wall.

### Masalah
1. WD14 batch 16 gagal lagi di ep02 (run nyala saja): `Softmax`, tersedia 226.115.840 B vs diminta 1.075.840.000 B (= 16x16x1025x1025x4). Pulih di batch 8, 64/64; tidak muncul di run mati, jadi intermiten. Pesan ORT merusak progress bar. Kali ketiga (Fase 1.2, 4.1, 5.0).
2. Jalur antrean UI belum teruji: semua run CLI; `neme-anima.log` terakhir 6 Des 23:35 dan hanya memuat entri lama (pyarrow 16 Nov, `supervision.ByteTrack` v3 16 Nov, `pipeline.cancelled`, satu `WinError 10054` asyncio).
3. Jejak memori tidak mencakup proses anak (pemindai scene).
4. `doctor`: `opencv-python` dan `opencv-contrib-python` terpasang bersamaan (berbagi `cv2`); `pyproject.toml` hanya mendeklarasikan `opencv-python`.
5. Masih terjadi dari fase lama: proyek di dalam folder kode (`knsbfase05`), `unlabeled kept: 2`, GPU menganggur (detect 16,9 %, identify 8,3 %), variansi antar-run ~12 %.
6. Status `uncertain` yang diminta DoD Fase 6 tidak ada di `src/` (0 kemunculan). **Ditutup di Fase 6:** dihapus dari rencana atas keputusan pemilik.

### Diubah (dokumentasi saja)
- Master Plan v5.7; Daftar Periksa butir 25 (telemetri proses anak) dan 26 (manfaat konkurensi dibaca dari wall total + kontrol).
- Anggaran memori Fase 5.0 di bawah: perkiraan prefetch 2,5-5 GB dikoreksi menjadi ~1,8-2,1 GB (inferensi).

### Belum dilakukan
Perbaikan pesan "hidden"; RSS proses anak di jejak; WD14 mulai batch 8; A/B worker prefetch 2-3; smoke test antrean UI; `project cluster` pada data opencv; keputusan `uncertain`. Tes sandbox tidak dijalankan ulang untuk revisi ini (hanya dokumen yang berubah).

## [Belum dirilis] Fase 5.0: decoder default opencv + tumpang tindih scene lintas episode (basis: Fase 4.1)

Permintaan pemilik: lanjut Fase 5; default decoder = opencv (lebih cepat, memenuhi kriteria golden), mudah diganti, fallback jelas dengan log/traceback lengkap.
**Status: kode + tes di sandbox; terukur di PC target pada Fase 5.1 (di atas).**

### Keputusan decoder (menutup prasyarat Fase 4a; keputusan pemilik)
- Dasar: golden opencv ep01 TP 8 / FP 0 / FN 1, negatif 697/697; 2 kept tambahan belum berlabel (dicatat di Fase 4.1, tidak diselesaikan). Detect 1:45 vs 2:31; RSS jauh lebih kecil (satu run per konfigurasi, bukan A/B bersih).
- **Perubahan perilaku:** default decoder `decord` -> `opencv`. `NEME_DECODER=auto` kini berarti opencv (dulu decord). Semua cache berlabel decord terbaca `stale`; ekstrak ulang. Satu proyek satu decoder.
- Saklar kembali: `NEME_DECODER=decord` atau `--decoder decord`.

### Ditambahkan
- `video.decoder_policy()` (primary, fallback, nilai tidak valid), `selftest_decoders()`; `--decoder` pada `project extract|rerun|ui`; `NEME_DECODER_FALLBACK=0` = ketat.
- Fallback buka: primary gagal -> WARNING + traceback pertama -> decoder lain; keduanya gagal -> satu `VideoDecodeError` memuat kedua sebab.
- Fallback baca (`Video._guarded`): gagal baca -> WARNING + traceback, reader pindah ke decoder lain sekali (lengket, tanpa ping-pong), baca diulang; gagal lagi -> satu error memuat kedua sebab. Label meta menjadi campuran (`opencv+decord`) sehingga cache terbaca `stale` (jujur: hasil bisa berbeda).
- `doctor`: tes decode klip sintetis per decoder (ms/frame atau traceback), menandai `NEME_DECODER` tidak valid.
- `scheduler.py`: `ScenePrefetcher` (satu pemindaian latar, terbatas; hasil dipakai hanya bila kunci parameter cocok persis; hasil basi dibuang), `scene_key`, `overlap_limit` (`NEME_OVERLAP_EPISODES`, `PerfConfig.overlap_episodes`, maks 2).
- `run_extract(next_source_idx=...)`: setelah scene episode k selesai, scene episode k+1 dipindai di latar selama detect/identify k. CLI mengisinya dari urutan episode; UI dari `JobQueue.next_pending_extract_source`. Telemetri: `scene_prefetch` (hit/none/stale/failed), `scene_prefetch_compute_s`, `scene_prefetch_wait_s`, `scene_overlap_s`.
- `detect_scenes(cancel_check=...)`, `SceneScanCancelled`.
- 15 tes baru (`tests/test_phase5.py`), tes decoder baru di `test_video.py`, tes penjaga cluster di `test_phase4.py`.

### Diubah
- Governor memori: bila decoder aktif opencv dan daur ulang tidak membebaskan memori, governor berhenti sendiri (tidak pindah ke decord) dan MemoryGuard tetap menjadi batas akhir; peristiwa `governor_gave_up` memuat `reason`.
- Pembukaan decoder tidak lagi menelan `MemoryError` (Daftar Periksa butir 4); pemindaian scene paralel memakai `shutdown(cancel_futures=True)` pada jalur gagal dan menutup reader probe (butir 3, 6); kegagalan paralel mencatat traceback.
- `project cluster`: penjaga decoder membandingkan gabungan decoder identify (berkas fitur) dan detect (meta cache); menutup temuan 2 Fase 4.1.
- Peringatan memory guard tidak lagi menyarankan `NEME_DECODER=opencv` (sudah default); kini `NEME_IDENTIFY_WORKERS=2`.

### Anggaran memori (butir 1)
- GPU: tidak ada sesi ONNX baru; tetap 4 x 6 = 24 GiB (75 %).
- RAM: prefetch menjalankan proses pemindai scene (jumlah = `scene` workers, spawn) di luar RSS proses utama; perkiraan 2,5-5 GB total; Fase 5.1: ~1,8-2,1 GB (inferensi tak langsung). Prefetch dilewati bila `memory_is_low()`. Maksimum 2 episode aktif, 1 pemindaian latar.
- Hasil scene identik dengan jalur lama (parameter dan jumlah worker sama, diuji paralel vs serial pada klip sintetis: 12 scene sama).

### Verifikasi (sandbox)
- Seluruh suite root + server: tidak ada kegagalan baru dibanding Fase 4.1; sisa 12 kegagalan root yang sama butuh bobot/jaringan HuggingFace.
- Pemindaian paralel dan pembatalan dijalankan sungguhan pada klip sintetis.
- Uji mutasi untuk kode baru **belum dilakukan**.

### Belum dilakukan / ditunda (alasan)
1. **Terukur di PC target:** waktu wall 3-6 episode vs Fase 4.1 (`scene_overlap_s`, `scene_prefetch_wait_s` di `perf_runs.jsonl`), RSS/commit/RAM bebas selama prefetch, kontensi CPU terhadap identify. Harapan <= tahap scenes (~16 % wall) per episode ke-2+; **belum terbukti**. A/B: `NEME_OVERLAP_EPISODES=1`. Karena decoder berubah, ekstrak ulang dulu lalu jalankan `project golden`.
2. Tumpang tindih scene dan YOLO di dalam satu episode: butuh grid frame global (mengubah frame sampel) -> perlu A/B golden. Ditunda.
3. Mode `all detected frames`, thread penulis SQLite khusus, batching CCIP lintas tracklet, tinjau pembagian worker asimetris (`IDENTIFY_WORKERS=2`): ditunda, tanpa data pendukung.
4. DoD Fase 5 "RAM < 28 GB, VRAM < 24 GB dengan 2 video aktif" belum bisa dinilai: hanya scene (CPU) yang tumpang tindih; tahap GPU tetap satu episode.

## [Belum dirilis] Fase 4.1: hasil uji PC target Fase 4 + perbaikan daftar proyek UI (basis: Fase 4)

Bahan: `logs-fase4.zip` (transkrip instalasi, doctor, pytest, opencv, extract 6 episode, Kasus 3, clustering; delapan `memory_trace_*.log`, `neme-anima.log`,
`faulthandler.log`), `logs-claude.txt` (panduan uji) dan zip kode Fase 4. Pemilik menyatakan puas dengan keluaran clustering dan **melewati `cluster-eval`**
(keputusan pemilik, bukan kegagalan; lihat "Belum dilakukan").

### Bug: proyek yang dibuat lewat CLI tidak muncul di UI (DIPERBAIKI)

- **Gejala:** `project create C:\Users\Kei\Downloads\neme-anima\fase4-tanpa-ref` berhasil dan berkasnya ada, tetapi UI tidak menampilkannya.
- **Akar masalah (terbukti dari kode, direproduksi di sandbox):** UI hanya membaca daftar proyek dari registry SQLite `~\.neme-anima\db.sqlite` (`GET /api/projects` -> `registry.list()`).
  Registry hanya ditulis oleh endpoint UI (`POST /api/projects`, `/register`); `project create` di CLI cuma memanggil `Project.create`, jadi registry tidak pernah tahu.
  `project.json` ada di folder yang benar (seperti yang Anda periksa), tetapi UI tidak mencari folder: ia hanya mengikuti penunjuk di registry. Bug ini bukan dari Fase 4 (kode `create` tidak berubah);
  kemungkinan tidak ketahuan karena proyek lama dibuat lewat UI (asal proyek lama tidak terlihat di log).
- **Perbaikan:**
  1. `project create` kini mendaftarkan proyek ke registry yang sama dengan UI. Gagal mendaftar hanya peringatan (folder tetap dibuat; registry cuma penunjuk), dengan petunjuk perintah `register`.
  2. Perintah baru `project register <folder>`: mendaftarkan proyek yang sudah ada (milik Anda: `fase4-tanpa-ref`, dan proyek lama yang dibuat CLI) atau yang foldernya dipindah. Idempoten.
  3. Perintah baru `project list`: tabel slug/nama/folder/status (`ok` atau `missing`), untuk memeriksa apa yang UI lihat tanpa membuka UI.
  4. `default_state_dir()` kini satu definisi (`server/registry.py`) dan menghormati `NEME_STATE_DIR`; `server/app.py` memakainya. Sebelumnya `create_app()` tanpa argumen mengabaikan variabel itu,
     jadi CLI dan UI bisa memakai registry berbeda bila variabel diset.
  5. **Penjaga tabrakan slug.** Slug = nama folder, dan `register` meng-upsert per slug. Dua proyek bernama sama di induk berbeda (`D:\a\megumin` dan `D:\b\megumin`) akan membuat yang kedua diam-diam
     menimpa penunjuk yang pertama. `create` dan `register` kini menolak (kode keluar 1, tidak ada folder dibuat) bila slug dimiliki folder lain yang masih berisi `project.json`.
     Entri yang foldernya sudah hilang tidak dihitung bentrok.
- **Yang Anda perlu lakukan sekali:** `uv run --no-sync neme-anima project register "C:\Users\Kei\Downloads\neme-anima\fase4-tanpa-ref"`, lalu muat ulang halaman UI (daftar dibaca tiap permintaan; tidak perlu restart server).
  Periksa dengan `uv run --no-sync neme-anima project list`. UI harus berjalan dengan pengguna Windows dan `NEME_STATE_DIR` yang sama dengan CLI.
- **Diperiksa di sandbox:** proyek 0 referensi dengan 3 sumber, `database/features/`, `database/clusters.json` dan `output/discovered/` dibuka lewat API (`/api/projects`, `/{slug}`, `/frames`, `/characters`): semua 200, `refs: []`.
  Tampilan UI sebenarnya **tidak diuji** (tidak ada browser/frontend di sandbox).
- **Tes:** `tests/test_cli_registry.py` (11 tes, termasuk ujung ke ujung `project create` -> `GET /api/projects`) dan `tests/conftest.py` (tiap tes memakai `NEME_STATE_DIR` sendiri; tanpa ini tes `project create`
  yang sudah ada akan menulis ke `~\.neme-anima` pengembang). **Uji mutasi:** pemanggilan `register` di `create` dimatikan -> 6 dari 11 tes gagal; dipulihkan -> 11 lulus.
- **Belum diperbaiki (dicatat):** endpoint UI `POST /api/projects` dan `/register` masih meng-upsert tanpa penjaga tabrakan slug yang sama. UI belum punya tombol "buka proyek yang sudah ada" (`registerProject` ada di `frontend/src/lib/api.ts`
  tetapi tidak dipanggil di mana pun); jalurnya sekarang `project register`.

### Perbaikan kecil: label decoder di jejak memori

- `memory_trace_*.log` menulis `decoder: "auto"` meskipun `NEME_DECODER=opencv`; run opencv (`memory_trace_810b9b46`, RSS puncak 3,9 GB) tampak sama dengan run default di kolom itu.
  Kini label = pengganti eksplisit governor, atau `NEME_DECODER`, atau `auto` (`ReaderMemoryGovernor._decoder_label`). Hanya telemetri; hasil ekstraksi tidak berubah. 1 tes baru (`tests/test_phase12_memory.py`).

### Hasil uji PC target Fase 4 (dibaca dari log; angka bertanda *terbukti* langsung dari berkas)

| Pemeriksaan | Hasil | Label |
|---|---|---|
| `doctor` | semua OK; RTX 5090; CCIP 13,5 ms/img; metrik batch == per-pasang (selisih maks 0,00e+00); anggaran GPU 4 x 6 = 24 GiB dari 32 GiB; RAM bebas 70,4 GiB | terbukti |
| `pytest tests/test_phase4.py` | **75 passed** (4,92 s) | terbukti |
| Ekstrak ulang `knsbfase3`, decord, 6 episode | tracklet 707/475/733/700/695/846, kept **8/59/68/102/62/46**: identik dengan baseline decord Fase 3 | terbukti |
| `project golden` ep01 (decord) | TP 8 / FP 0 / FN 1, negatif 697/697 bersih, `unlabeled kept: 0` | terbukti |
| `project perf` (6 episode, satu sesi) | wall 1.919,6 s (rata-rata 320 s/ep; Fase 3: 308 s/ep); identify ep01-03 = 367,3 s (Fase 3: 357,9 s; +2,6 %, dalam variasi antar-run); RSS puncak detect 11.863 MB (batas ~12 GB: lulus tipis); RSS puncak identify 24.047 MB (Fase 3: 22,6 GB; +~1,4 GB, satu sampel); VRAM puncak 14.077 MB | terbukti |
| Jejak memori `08ef7da3` (6 ep) | RSS puncak 23,7 GB, commit puncak 35,4 GB, RAM bebas minimum 53,1 GB, commit bebas minimum 42,3 GB (penjaga berhenti di 3,8 GB), 32 daur ulang reader semuanya efektif, tanpa `recycle_ineffective`/`decoder_downgrade` | terbukti |
| Kasus 3 (3 episode, 0 referensi) | tanpa traceback; pesan kuning 0-referensi muncul; tracklet 709/475/733, unmatched 691/469/705, low_quality 18/6/28 (low_quality sama persis dengan run berreferensi) | terbukti |
| `project cluster --no-files` | **7,16 s** (`TotalSeconds`, termasuk memuat model); 111 cluster dari 1.865 tracklet, terbesar [362, 341, 114, 107, 65], singleton 18, tak terklaster 0, crop hilang 0; ambang 0,1785 (`ccip_default_threshold`), average linkage | terbukti |
| `project cluster` penuh | selesai, folder `output\discovered` dibuat (waktu tidak diukur) | terbukti |
| Kualitas cluster | pemilik menilai hasil sesuai harapan setelah pemeriksaan visual | **laporan pemilik, tidak ada label/angka presisi** |

**Anggaran vs ukuran.** Dugaan CHANGELOG Fase 4 "waktu cluster tidak diukur / RAM <= ~0,9 GB" kini punya satu angka waktu (7,2 s untuk 3 episode). RAM `project cluster` **belum diukur** (tidak ada jejak memori untuk proses ini;
`project cluster` tidak menjalankan `MemoryGuard`). Ekstrapolasi ke 12 episode tidak dilakukan: kompleksitas tingkat 2 bergantung pada jumlah cluster, bukan hanya episode.

**Keputusan decoder (prasyarat a), kini ada datanya:** ep01 `knsbfase3` dengan `NEME_DECODER=opencv`: tracklet 710, kept 10, **golden TP 8 / FP 0 / FN 1** (sama dengan decord), negatif 697/697 bersih, `unlabeled kept: 2`.
Kriteria tertulis (FP tetap 0, TP >= 8) **terpenuhi secara formal**. Tetapi: 2 kept tambahan itu tidak punya label (golden ep01 hanya 706 dari 710 tracklet), jadi benar-tidaknya belum diketahui; kriteria hanya menilai 9 positif.
Tambahan keunggulan opencv di ep01: detect 1:45 vs 2:31 (run ep01 terpisah vs run 6 episode), RSS puncak run opencv 3,9 GB vs 23,7 GB pada run decord 6 episode (bukan pembanding satu-ke-satu). **Default TIDAK diubah**: hasilnya berbeda dari decord (710 vs 707 tracklet) dan mengganti default membuat semua cache decord `stale`;
ini keputusan pemilik. Bila diputuskan, ubah `requested_decoder()`/`_make_backend` dan ekstrak ulang semuanya (satu proyek wajib satu decoder).

### Temuan dari log (belum diperbaiki kecuali disebut di atas)

1. **Pada Kasus 3 ep01, governor memindahkan decoding ke opencv di tengah detect** (konsol: `recycling the video readers did not release memory (process +8.0 GiB); switching decoding to opencv`; ep02-ep03 tanpa pesan itu).
   Pada `knsbfase3` (6 episode, decord) governor tidak pernah berpindah. *Terbukti:* pesan dan hasil tracklet ep01 709, di antara 707 (decord murni) dan 710 (opencv murni), konsisten dengan decoding campuran.
   *Belum terbukti:* penyebab beda perilaku antar-proyek (ep01 hanya 3-episode-pertama dengan model dingin? 0 referensi?); jejak memori Kasus 3 **tidak ada di `logs-fase4.zip`** (tidak ada trace dengan tiga run bertanda `decoder_downgrade`;
   enam trace lain dipetakan ke Fase 3/A-B/Fase 4 lain), jadi angka +8,0 GiB hanya dari konsol.
2. **Penjaga "decoder berbeda" di `project cluster` tidak melihat decoder tahap detect.** Ia membandingkan label dari berkas fitur (`identify_decoder`, satu proses baca-ulang, semuanya decord), sedangkan tracklet ditentukan decoder tahap detect.
   Akibatnya ep01 Kasus 3 (detect campuran `decord+opencv`) lolos tanpa peringatan. *Terbukti dari kode* (`pipeline.py` baris 687 vs `stamp_meta(... detect_decoder)`); label ep01 di berkas fitur/meta **tidak diperiksa langsung** (berkasnya tidak dikirim).
   Dampak praktis kecil (beda 3 tracklet), tetapi penjaga memberi rasa aman yang tidak penuh. Perbaikan yang diusulkan (tidak dikerjakan, ubah perilaku): `prepare_project` ikut membandingkan decoder meta cache tiap episode.
3. **Konsekuensi di UI:** meta cache ep01 `fase4-tanpa-ref` kemungkinan berlabel `decord+opencv`, dan label campuran selalu dibaca `stale` (`extraction_cache.py` baris 111). Tab Sources akan menandai ep01 `stale` meski tidak ada yang salah.
   Hilang bila ep01 diekstrak ulang tanpa governor berpindah (atau dengan `NEME_DECODER=opencv` untuk seluruh episode proyek itu).
4. **`project cluster` pertama kali mengunduh `metrics.json` dari Hugging Face** (bar 147/147 di run `--no-files`; run kedua tidak). Run pertama di mesin tanpa internet/tanpa cache akan gagal; setelah itu offline aman. *Terbukti* dari transkrip; sumber persisnya tidak diperiksa.
5. **WD14 batch 16 gagal sekali (ep03 `knsbfase3`)**: `FusedMatMul ... Non-zero status code`, jatuh ke batch 8 dan selesai (68/68 ter-tag; ep04-06 tanpa pesan). Fallback yang dirancang bekerja.
   Penyebab **belum terbukti** (pesan terpotong di transkrip; dugaan: arena GPU, tidak diverifikasi). Bila berulang, kirim `neme-anima.log` penuh pada saat kejadian.
6. **Opencv golden: 2 kept tanpa label** (lihat Keputusan decoder). Menyelesaikannya butuh melabeli 4 tracklet ep01 yang belum berlabel.
7. **Proyek dan video di dalam folder kode** (`...\Downloads\neme-anima\fase4-tanpa-ref`, `...\neme-anima\konosuba`): menimpa/menghapus folder kode saat memperbarui (`Replace`, atau mengganti folder) berisiko ikut menyentuh proyek dan video.
   Saran: proyek di luar folder kode (mis. `D:\neme-projects`). Bukan bug; hanya risiko operasional.
8. `neme-anima.log` yang dikirim berisi riwayat 16 Nov (Fase 3 / `v3`, kegagalan `sv.ByteTrack` yang sudah ditutup di Fase 2) dan tidak memuat apa pun dari sesi Fase 4; bukan sumber untuk bug UI.

### Belum dilakukan

1. **`cluster-eval` dengan label** (dilewati oleh pemilik): ambang tetap `ccip_default_threshold` 0,1785 (label sumbernya tercatat di `clusters.json`); presisi/recall cluster **tidak terukur**. Daftar Periksa butir 23 ("sebelum dipercaya: `cluster-eval` dengan label") ditandai *dilewati*, bukan *lulus*.
2. Kasus 5 (12 video, 0 referensi) tidak dijalankan; yang terbukti: 3 episode.
3. Memori/waktu `project cluster` untuk jumlah episode lebih besar; waktu `project cluster` penuh (dengan folder) tidak diukur.
4. Keputusan decoder (di atas) dan perbaikan penjaga decoder (temuan 2).

## [Belum dirilis] Fase 4: fitur CCIP persisten, clustering tanpa referensi dan lintas episode (basis: Fase 3)

Tujuan (DoD Master Plan v5.3): Kasus 3 (1 video, 0 referensi) dan Kasus 5 (12 video, 0 referensi) berjalan tanpa error; karakter yang
sama di EP01 dan EP12 tergabung ke satu cluster; *Cannot-Link* frame berfungsi. Kode + 75 tes di sandbox tanpa GPU/bobot selesai;
**belum terukur di PC target** (lihat "Belum dilakukan"). `logs.zip` yang dikirim bersama permintaan ini adalah arsip Fase 3 yang sama
dengan yang sudah dibaca di bagian Fase 3 (transkrip `logs-fase3.log`, tujuh `memory_trace_*.log`, tiga transkrip A/B); tidak ada jejak baru.

### Keputusan yang tidak bisa diambil dari log (dan apa yang dilakukan sebagai gantinya)

1. **Keputusan decoder (prasyarat a) TIDAK diputuskan.** Di `logs.zip` tidak ada satu pun `project golden` yang dijalankan dengan `NEME_DECODER=opencv`
   (satu-satunya golden adalah run default/decord: TP 8, FP 0, FN 1). Kriteria Master Plan (FP tetap 0 dan TP >= 8) tidak bisa dinilai, jadi default
   tetap `auto` (decord). Yang dikerjakan: decoder **tercatat** di meta cache dan di berkas fitur, dan cache lama dibaca `stale` (butir di bawah).
   Prosedur ukur ada di "Belum dilakukan" butir 1.
2. **Ambang cluster default = ambang resmi model CCIP, bukan ambang hasil kalibrasi.** `cluster.link_distance = 0` dipecahkan saat jalan menjadi
   `ccip_default_threshold()` (nilai yang dipublikasikan pembuat model; contoh dokumentasi imgutils 0,178) dan dicatat bersama sumbernya di
   `database/clusters.json`. Ini **belum terbukti** cocok untuk data Anda (Daftar Periksa butir 18). Yang menjaga agar ambang ini tidak diam-diam merusak:
   hasilnya hanya folder turunan `output/discovered/` (bisa dibuat ulang, tidak menyentuh `kept/`/`rejected/`), dan `project cluster-eval` menyapu ambang
   terhadap label Anda sebelum angka itu dipercaya.
3. **Himpunan berlabel (prasyarat c) tidak bisa dibuat dari sandbox** (tidak ada crop nyata). Disediakan alatnya: `project cluster-eval --export` menulis templat
   berisi sampel tracklet (berbiji, bisa diulang) dengan jalur crop; Anda mengisi `character`; `--labels` menghitung presisi/recall berpasangan, kemurnian,
   dan jumlah potongan per karakter pada tiap ambang.

### Keputusan desain

1. **Satuan cluster = tracklet.** Tracklet tidak cocok (`status = unmatched` di indeks SQLite) masuk; `matched` tidak (sudah punya karakter) dan `low_quality`
   tidak (karantina; crop blur mengotori cluster, Master Plan butir 5 prasyarat).
2. **Jarak.** CCIP adalah jaringan metrik berpasangan, bukan cosine. Matriks jarak antar-*sampel* (<= 5 per tracklet) dihitung dengan `ccip_batch_differences`
   per ubin (`cluster.metric_block`, default 96 per sisi, ditumpuk jadi satu panggilan dan diambil blok `a x b`; kebenaran blok-vs-pasangan sudah diperiksa `doctor`
   Anda: "CCIP batched metric == per-pair max diff 0.00e+00"). Jarak tracklet-ke-tracklet = **median** atas pasangan sampel (min akan menyambung dua tracklet hanya karena satu pose
   kebetulan mirip). Simetri matriks dipakai untuk menghemat setengah ubin; ini diambil dari contoh dokumentasi imgutils dan **belum diuji pada data Anda**.
3. **Tingkat 1 (dalam episode):** aglomeratif *average linkage* dengan **Cannot-Link**: dua tracklet yang punya `frame_idx` sama tidak pernah digabung, dan larangan itu
   menjalar lewat gabungan (jarak cluster ke tetangga terlarang tetap tak hingga). Implementasi sendiri (NumPy, ~O(n^2) dengan cache minimum baris), diuji diferensial
   terhadap `scipy.cluster.hierarchy` (average dan complete, 12 benih x 4 ambang, partisi identik) dan terhadap larangan acak. Pilihan `average` lebih konservatif daripada `single` (tidak berantai).
4. **Tingkat 2 (lintas episode):** tiap cluster tingkat 1 diwakili `cluster.reps_per_cluster` (default 3) sampel paling sentral (rata-rata jarak terkecil ke sampel lain di cluster itu);
   jarak antar-cluster = median atas pasangan wakil; **dua cluster dari episode yang sama tidak pernah digabung di tingkat 2** (tingkat 1 sudah memutuskan keduanya berbeda pada ambang yang sama).
   Konsekuensi yang diterima: satu karakter yang terpecah di tingkat 1 (misal dua kostum) tetap bisa berupa beberapa cluster global.
5. **Pemisahan tanpa dugaan.** Penomoran `cluster_001..` diurutkan menurut jumlah tracklet terbesar lalu posisi; **tidak stabil** bila episode ditambah (Master Plan tidak menjanjikan stabilitas).
6. **Folder `output/discovered/cluster_NNN/<EPxxx|Vxxx>/`** berisi *hardlink* NTFS ke crop di `rejected/` (salinan bila hardlink gagal). Subfolder memakai nomor episode terurai bila unik,
   selain itu `V<posisi sumber>`; nama stem penuh (>80 karakter pada rilis VCB-Studio) di subfolder akan menembus MAX_PATH 260. Yang dibuat dicatat di `clusters.json` (`materialized`) dan hanya itu yang dihapus saat dibuat ulang;
   berkas Anda sendiri di dalamnya tidak disentuh.
7. **Pengguna harus menjalankan `project cluster` sendiri** setelah semua episode selesai (lintas episode butuh semuanya); tidak dipanggil otomatis dari `extract` supaya tidak ada sesi model tambahan di tengah antrean dan agar A/B bisa dilakukan.
8. **Hasil turunan hanya JSON** (`database/clusters.json`), bukan tabel SQLite: skema v1 tidak diubah, jadi `db-rebuild` tetap menjadi indeks murni dan tidak menghapus cluster. Pindah ke tabel di Fase 6 bersama UI.

### Ditambahkan
- `cluster.py`: `agglomerate`, `conflict_matrix`, `group_distance`, `ccip_metric` (ubin, halving saat gagal, `MemoryError` tidak ditelan), `prepare_project`, `run_clustering`, `write_result`, `evaluate_labels`, templat label.
- `storage/features.py`: `database/features/<stem>_ccip.npy` (float32 [baris, dim]) + `<stem>_ccip.json` (indeks tracklet, frame tiap tracklet untuk Cannot-Link, frame sampel, decoder, model CCIP). Tulis atomik (`.tmp` + `atomic_replace`), JSON terakhir;
  pembaca memeriksa bentuk array vs indeks dan menolak pasangan yang robek. Penulisan kosong menghapus berkas basi.
- CLI: `project cluster` (`--threshold`, `--no-files`, `--allow-mixed-decoders`), `project cluster-eval` (`--export`/`--labels`, `--sample`, `--seed`, `--thresholds`).
- `config.ClusterConfig` (`link_distance`, `linkage`, `metric_block`, `reps_per_cluster`); tidak ikut stempel cache (tidak mengubah hasil ekstraksi).
- `video.requested_decoder()`, `video.decoder_label()`, `VideoReaders.decoders()`; telemetri `detect_decoder` di jejak memori.
- `tests/test_phase4.py`: 75 tes.

### Diubah
- **Perubahan perilaku (sengaja):** penjaga 0-referensi di `run_extract` dan `run_rerun` dihapus. Tanpa referensi semua tracklet menjadi `unmatched` (atau `low_quality` bila gagal gerbang); konsol mencetak petunjuk menjalankan `project cluster`
  dan memperingatkan bila `auto_delete_rejected` aktif (crop tak cocok akan terhapus sehingga cluster tanpa gambar). Dengan referensi, perilaku tidak berubah.
- `MultiCharacterRouter.route_tracklet` selalu mengekstrak fitur CCIP (sebelumnya dilewati bila tidak ada referensi) dan mengembalikannya di `RoutedTrackletScore.features`. Satu ekstraksi per tracklet tetap berlaku (Fase 1).
- `_identify_parallel` mengumpulkan fitur di thread koordinator dan menulisnya sekali di akhir; kegagalan menulis hanya peringatan (`MemoryError` diteruskan). Tracklet yang gagal tidak punya fitur dan dilaporkan `project cluster` sebagai tak terklaster.
- **Meta cache v3** mencatat `decoder` efektif tahap detect (`decord`, `opencv`, atau `decord+opencv` bila governor pindah di tengah). `cache_state` membandingkannya dengan `NEME_DECODER` saat ini; `unknown` dan campuran selalu `stale`.
  **Akibat bagi Anda: seluruh cache v2 (`knsbfase3`) terbaca `stale`** dan perlu `project extract` penuh (Daftar Periksa butir 21: decoder mengubah tracklet dan kept; cache lama tidak bisa dibuktikan berasal dari decoder yang mana).
- Perbaikan yang ditemukan sambil bekerja: `ccip_distance` tak hingga (crop < 8 px) ditulis ke `metadata.jsonl` sebagai `Infinity` (bukan JSON valid; `JSONResponse` FastAPI menolaknya). Kini 0,0, konvensi yang sama dengan penanda "tidak berlaku" di `frames.py`/`dedup.py`.
  Tanpa perbaikan ini setiap crop pada run tanpa referensi akan membawa `Infinity` ke UI.
- Tes lama disesuaikan: `test_extraction_cache.py` dan dua tes server memberi `decoder="decord"` pada `stamp_meta`; `test_run_extract_respects_excluded_refs` (menguji penjaga yang sengaja dihapus) diganti.

### Tidak diubah (sengaja)
- Decoder default (`auto` = decord), jumlah sesi ONNX (empat), worker, batch, antrean, skema SQLite v1, nama file crop, struktur `kept/`/`rejected/`/`review/`, UI/API.
- Tidak ada gerbang atau ambang baru yang mengubah crop matched; golden hanya bergantung pada kode lama.

### Anggaran memori / disk / CPU (Daftar Periksa butir 1)
- GPU: **tidak ada sesi ONNX baru**; sesi metrik CCIP yang ada dipakai ulang, anggaran tetap 4 x 6 GiB = 24 GiB (75,4 %). Ubin 96 per sisi = 192 vektor ditumpuk per panggilan (tumpukan 192^2 pasangan); tidak diukur. Bila arena penuh, ubin dibelah dua sampai 8, lalu `ClusterError`.
- RAM `project cluster` (perkiraan, **tidak diukur**): per episode matriks sampel float32 `S^2 x 4 B` dengan `S` <= 5 x tracklet (~700-850) <= ~4.250, jadi <= ~72 MB; 12 episode ditahan di memori untuk tingkat 2 (+ penyapuan) <= ~0,9 GB;
  matriks tracklet (float64) ~6 MB per episode; tingkat 2 `N^2 x 4 B` dengan `N` = cluster x 3 wakil (perkiraan 6.000 -> ~144 MB). Jauh di bawah anggaran 96 GB. `group_distance` memotong kerja per ~16 MB.
- Disk: berkas fitur ~`rows x dim x 4 B` per episode; Master Plan memperkirakan ~150 MB untuk 12 episode (**belum diukur**; dimensi fitur tidak terbaca di sandbox). `discovered/` = hardlink, nol byte tambahan di NTFS satu volume.
- CPU/waktu: aglomerasi ~O(n^2) per episode (n ~ 800); jumlah panggilan metrik tingkat 1 ~ `(S/96)^2 / 2` ~ 1.000 per episode. **Waktu `project cluster` belum diukur** dan menjadi angka pertama yang perlu dikirim balik.

### Verifikasi (sandbox, tanpa GPU/bobot)
- 75 tes baru lulus (`tests/test_phase4.py`), termasuk: diferensial vs scipy, larangan acak, penjalaran Cannot-Link, determinisme saat seri, perebutan format berkas fitur (pasangan robek, versi salah, tulis gagal tidak merusak berkas lama), halving ubin, `MemoryError` tidak ditelan, jalur identify 0-referensi (fitur ikut tertulis, `ccip_distance` finite), decoder di meta, CLI ujung ke ujung.
- Uji mutasi: 9 mutasi, **9 tertangkap** (Cannot-Link dimatikan, larangan tingkat 2 dimatikan, median -> min, fitur tidak dikumpulkan, pembanding decoder dimatikan, pembersihan `discovered` dimatikan, pemeriksaan bentuk dimatikan, campuran decoder tidak ditolak, `Infinity` kembali).
- Regresi: seluruh suite (root + `tests/server`) dijalankan di venv dengan `numpy<2` dan `dghs-imgutils`. Kegagalan sisa **identik dengan kode asli Fase 3** (sebagian besar butuh bobot HuggingFace/jaringan, satu butuh `pyarrow` yang cocok, dua server butuh metadata paket terpasang). Tidak ada regresi baru.
- ruff: temuan baru hanya B008 `typer.Argument`/`typer.Option` pada dua perintah CLI baru (gaya yang sama dengan temuan yang sudah ada); modul baru bersih.

### Belum dilakukan (butuh PC target)
1. **Keputusan decoder:** `NEME_DECODER=opencv` untuk ep01 (`project extract ... --video ep01`), lalu `project golden ... --video ep01 --labels D:\golden_ep01.json`. FP tetap 0 dan TP >= 8 -> jadikan opencv default (ubah `_make_backend`/dokumentasi, meta sudah mencatatnya);
   FP > 0 -> tetap decord (opsi `NEME_IDENTIFY_WORKERS=2`). Lakukan **sebelum** mengekstrak ulang semua episode untuk clustering, supaya hasil tidak perlu diulang dua kali.
2. **Ekstrak ulang** `knsbfase3` (cache v2 sekarang `stale`), pertama dengan referensi (Kasus 4) untuk memeriksa tidak ada regresi (kept 8/59/68 bila decord), lalu satu proyek tanpa referensi (Kasus 5) dengan >= 3 episode.
   Daftar Periksa butir 8: baca `commit_mb` per episode; fitur ditulis di thread koordinator jadi tidak diperkirakan menambah commit.
3. `project cluster <proyek> --no-files` dahulu (cepat dilihat), kirim: waktu, jumlah cluster/singleton, `database/clusters.json` (tanpa gambar), jejak memori.
4. **Himpunan berlabel:** `project cluster-eval <proyek> --export D:\cluster_labels.json --sample 300`, isi `character` (null = lewati), lalu `--labels`; pilih ambang dari tabel (presisi dulu: dua karakter yang tergabung lebih merugikan dataset LoRA daripada satu karakter yang terpecah),
   tulis ke `thresholds.json` (`cluster.link_distance`). Periksa juga bahwa matriks CCIP simetris pada data Anda (selisih `D - D.T` mendekati 0) bila hasil tampak aneh.
5. Kalibrasi `quality.min_edge_sharpness` (tertunda dari Fase 3) sebaiknya sebelum menilai kualitas cluster; UI belum menampilkan `discovered/` (Fase 6).

### Batasan yang diketahui
- Frontend dapat memblokir tombol Extract tanpa referensi; **tidak diuji di sini** (tidak ada penjaga serupa di sisi server Python, tetapi kode frontend tidak dibaca). Jalur CLI sudah bebas penjaga.
- Dua deteksi ganda untuk satu orang (kotak tumpang tindih) akan saling terlarang (Cannot-Link) dan menghasilkan dua cluster; ini arah galat yang aman (memecah, bukan menggabung).
- `rejected/` yang dihapus UI tidak membebaskan ruang selama hardlink `discovered/` ada.

## [Belum dirilis] Fase 3: indeks SQLite (WAL), full frame unik, Universal Quality Gate (basis: Fase 2)

Tujuan (DoD Master Plan): (a) skema SQLite WAL dengan penulis tunggal, (b) full frame ditulis sekali per frame sumber,
(c) crop yang tidak cocok dipilah ke `low_quality/` tanpa menghapus data. Kode + 39 tes baru selesai di sandbox;
**terukur di PC target** (lihat "Hasil uji PC target Fase 3"; sisa pekerjaan di "Belum dilakukan").

### Keputusan desain (dan di mana ini menyimpang dari Master Plan v5.1)

1. **SQLite adalah indeks turunan, bukan sumber kebenaran.** `metadata.jsonl` + file di disk tetap otoritatif sampai UI dipindah (Fase 6),
   karena `server/api/frames.py` (54 KB) masih menulis ke jsonl dan memindah file. Indeks dibangun ulang per episode di akhir tiap
   `extract`/`rerun` (satu transaksi) dan lewat `project db-rebuild`. Konsekuensi: **suntingan UI baru tampak di database setelah rebuild**
   (`project db-rebuild`, atau `extract`/`rerun` berikutnya). Keuntungan: tidak ada dua sumber kebenaran yang bisa menyimpang lebih lama dari satu run,
   dan database yang rusak/terhapus tidak merugikan apa pun. Master Plan menulis "database operasional"; itu baru benar setelah Fase 6.
2. **Penulis tunggal = satu pemanggil, bukan thread khusus.** Penulisan hanya terjadi di `rebuild_episode`, dipanggil dari thread koordinator setelah
   identify/dedup/tag selesai. Pembaca (UI/CLI) memakai koneksi sendiri; WAL membiarkan mereka membaca saat penulisan (ada tes). Thread penulis khusus
   baru berguna bila Fase 5 menulis dari banyak tahap sekaligus.
3. **Nama crop tidak diubah** (`ep01__s003_t012_f000847`): UI, golden, dedup, dan metadata memakainya sebagai kunci. Nama `EP001__F...` dari Master Plan
   **tidak dipakai** karena bertabrakan antar-musim (`S01E01` dan `S02E01` sama-sama `EP001`) dan preflight konfirmasi nama ambigu yang dijanjikan rencana belum ada.
   Full frame: `output/full_frames/<video_stem>/<video_stem>__F<frame 1-based, 8 digit>.png`. Nomor episode hasil parsing (`S01E05`, `ep01`, `Episode 3`, angka tunggal;
   `None` bila ambigu) disimpan sebagai kolom `episodes.episode_no`.
4. **Folder per-karakter (`matched/`, `discovered/`) belum dibuat.** Itu butuh clustering (Fase 4) dan UI (Fase 6). Tata letak `kept/` + `rejected/` utuh; yang baru hanya
   `review/low_quality/`, `full_frames/`, `database/`.
5. **Ambang ketajaman TIDAK dikirim terkalibrasi.** Saya tidak punya crop nyata di sandbox, jadi nilai ambang blur apa pun akan tebakan. Default: `min_edge_sharpness = 0`
   (hanya mengukur dan menyimpan). Yang menolak secara default hanya cek objektif dari Master Plan (lebar/tinggi bbox < 96 px, rasio lebar:tinggi di luar 0,2-4,0).
   Kalibrasi memakai `project quality-report` (persentil p10/p50/p90 per status) pada data Anda.
6. **Crop yang cocok (matched) hanya diukur, tidak digerbang**, supaya TP golden tidak bisa bergeser karena fase ini.
7. **`all detected frames` tidak diimplementasikan.** Itu butuh kait di tahap detect (loop decode yang sensitif memori, Fase 5). Mode yang ada: `off` / `kept` / `selected` (default).

### Ditambahkan
- `storage/db.py`: skema v1 (`meta`, `episodes`, `frames` [PK `frame_uid` = `<stem>:<frame_idx>`, `frame_no` 1-based, `full_frame_path`], `detections` [status `matched|unmatched|low_quality|duplicate`,
  slug, bbox, metrik kualitas, `crop_path`]), WAL + `synchronous=NORMAL` + `busy_timeout`, `rebuild_episode`, `rebuild_all`, `verify`, `summary`, `parse_episode_number`.
  Status ditentukan dari **lokasi file di disk** (dedup dan UI memindah file tanpa selalu menulis ulang record); record hanya melengkapi.
- `quality.py`: `edge_masked_sharpness` (varians Laplacian hanya di piksel dekat tepi Canny pada ukuran kanonik 256 px), `assess_crop` -> `QualityVerdict` (alasan: `too_small`, `bad_aspect`, `empty_box`, `blurry`, `flat`).
- `config.py`: `QualityConfig` (`enabled`, `min_width/height` 96, `min_aspect/max_aspect` 0,2/4,0, `canonical_side` 256, `min_edge_sharpness` 0, `min_edge_pixels` 0), `OutputConfig.full_frames`. JSON lama tanpa bagian ini tetap terbaca.
- `FrameRecord`: field opsional `status`, `edge_sharpness`, `quality` (baris lama tanpa field ini tetap terbaca).
- `OutputWriter.save_full_frame` (klaim per `frame_idx` di bawah lock: satu PNG per frame walau 8 thread berebut; file yang sudah ada tidak ditulis ulang), `save_low_quality_image`.
- CLI: `project db-rebuild` (rebuild + verifikasi, kode keluar 1 bila tidak konsisten), `project quality-report`.
- `Project`: `review_dir`, `low_quality_dir`, `full_frames_dir`, `db_path` (`<project>/database/project.sqlite`).
- `tests/test_phase3.py`: 39 tes (gate, konfigurasi, parsing episode, full frame di bawah perebutan thread, indeks, rollback, pembaca-saat-penulisan, tahap identify dengan GPU di-stub, wipe, golden).

### Diubah
- **Perubahan perilaku (sengaja):** tracklet yang tidak cocok referensi kini dinilai gerbang kualitas pada frame tengahnya (frame yang sama seperti v4, jadi nama file dan golden tetap stabil).
  Gagal -> `output/review/low_quality/` (record `kept=False`, `status=low_quality`); lolos -> `rejected/` seperti sebelumnya (`status=unmatched`). Tidak ada yang dihapus.
  Saklar kembali: `quality.enabled=false` di thresholds.json = perilaku Fase 2.
- Full frame default `selected`: satu PNG per frame sumber yang menghasilkan crop tersimpan (matched, unmatched, atau low_quality). Saklar: `output.full_frames` = `off`/`kept`/`selected`.
- `_wipe_outputs_for_stem`: ikut membersihkan `review/low_quality/` (selalu, sampel diagnostik) dan `full_frames/<stem>/` **hanya bila tidak ada crop curated yang dipertahankan** (crop itu masih merujuknya).
- `auto_delete_rejected` kini juga menghapus `low_quality/` video itu (saklar eksplisit pengguna mencakup semua penolakan).
- `perf.collect_predictions`: crop `low_quality` dihitung sebagai prediksi ditolak (golden tetap sebanding).
- Akhir `extract` dan `rerun` memanggil `_index_episode`: kegagalan indeks hanya peringatan, tidak menggagalkan ekstraksi (`MemoryError` tetap diteruskan).

- `server/api/sources.py` (pratinjau wipe): `rejected_samples` ikut menghitung `low_quality/` supaya pratinjau sama dengan yang benar-benar dihapus.

### Batasan yang diketahui (diserahkan ke Fase 6, bukan kejutan)
- Crop `low_quality` tidak tampil di UI. Tombol "hapus rejected" di UI (`DELETE /output/rejected`) dan penghitung rejected hanya menyentuh `rejected/`; `low_quality/` hanya dibersihkan oleh re-run video itu atau `auto_delete_rejected`.
- Hapus sumber video di UI tidak membersihkan `full_frames/<stem>/` (perilaku yang sama dengan file lain di luar `kept/`).
- Database hanya mencerminkan suntingan UI setelah `project db-rebuild` atau run berikutnya.

### Tidak diubah (sengaja)
- Nama file crop, struktur `kept/` `rejected/`, API/UI, `metadata.jsonl` (hanya field opsional baru), clustering, jumlah model/sesi/worker/antrean.
- `PNG_COMPRESS_LEVEL = 1` **sudah ada** sejak sebelum fase ini; butir DoD itu tidak memerlukan perubahan.

### Anggaran memori / disk (Daftar Periksa butir 1)
- RAM/VRAM: tidak ada model, worker, antrean, atau sesi baru; anggaran GPU tetap 4 x 6 GB = 24 GB (75,4 %). Tambahan per worker identify: buffer encode PNG 1080p sementara (puluhan MB sebagai batas atas, **tidak diukur**).
  Gerbang memakai frame yang sudah ada di `CachedVideo` (tanpa decode tambahan).
- Disk: **tambahan nyata dan belum diukur.** Karena hampir semua tracklet tidak cocok (ep01: 700 dari 708), mode `selected` hampir menulis satu full frame per tracklet, bukan hanya per crop terpilih. Ukur dengan `du` pada
  `output/full_frames` setelah 3 episode, lalu kalikan; bila terlalu besar pakai `output.full_frames=kept`. Indeks SQLite: ribuan baris, ukuran KB-MB (tidak signifikan).
- CPU: encode PNG level 1 dan perhitungan Canny/Laplacian ditambahkan di tahap identify (yang sudah CPU-bound, 6 worker). **Dampak waktu belum diukur.**

### Verifikasi (sandbox, tanpa GPU/bobot)
- 39 tes baru lulus. Uji mutasi: 8 mutasi, **7 tertangkap**: dedup full frame dimatikan, gerbang tidak pernah merutekan, frame matched tidak diekspor, mask tepi dilepas,
  status dari lokasi yang salah, wipe mengabaikan crop yang dipertahankan, WAL dimatikan. Satu mutan **selamat dan ternyata ekuivalen**: menghapus `DELETE FROM frames` eksplisit tidak mengubah hasil karena
  `INSERT OR REPLACE` pada `episodes` sudah men-cascade penghapusan anak; `DELETE` eksplisit dipertahankan.
- Regresi: 623 lulus, 3 dilewati, 7 gagal pada berkas root + `tests/server` yang saya jalankan per berkas. Keenam di `test_frame_select`/`test_identify` butuh bobot HuggingFace; satu di `server/test_app` butuh metadata paket terpasang.
  Saya menjalankan ulang ketiga berkas itu pada kode asli: gagal identik (6 + 1). `test_pipeline_e2e` ditandai gpu dan tidak terkumpul.
- ruff: 2 temuan B008 baru (`typer.Argument` di dua perintah CLI baru), gaya yang sama dengan 13 temuan B008 yang sudah ada di `cli.py`; modul baru (`storage/db.py`, `quality.py`) bersih.

### Hasil uji PC target Fase 3 (dibaca dari `logs.zip`, 5 Desember 2026)

Sumber: transkrip PowerShell `logs-fase3.log`; `memory_trace_*.log` (7 berkas); `trace_opencv.log`, `trace_identify2.log`, `trace_batch1.log`; `faulthandler.log`; `log-instalasi.log`.
`perf_runs.jsonl` tidak dikirim, sehingga tabel `project perf` dari transkrip dipakai. `neme-anima.log` di zip bertanggal 16 November (arsip lama, sebelum Fase 1), bukan dari sesi ini.
Lingkungan: Windows 11, RTX 5090, 96 GB RAM, onnxruntime-gpu 1.32.0, torch 2.14.1+cu130, `doctor` lulus (anggaran GPU 4 x 6 GiB = 24 GiB dari 32 GiB).

**Perilaku (3 episode, run ke-2; konfigurasi default):**

| Ukuran | Fase 2 / target | Fase 3 |
|---|---|---|
| Tracklet ep01/02/03 | 707 / 475 / 733 | 707 / 475 / 733 (identik) |
| Kept | 8 / 59 / 68 | 8 / 59 / 68 (identik) |
| Golden ep01 | TP 8, FP 0, FN 1; negatif 697/697 | TP 8, FP 0, FN 1; accuracy 0,9986; macro F1 0,9412; negatif 697/697 |
| Wall 3 episode | 952,7 s dan 978,1 s (Fase 1.2: 914,5 s) | 923,3 s (326,5 / 278,5 / 318,2) |
| Tahap identify (3 episode) | 364,7 s | 357,9 s |
| RSS puncak identify | ~20 GB | 22,6 GB (naik ~2,6 GB; satu sampel, tidak dijelaskan) |
| RSS puncak detect | < ~12 GB (Fase 1.2) | 9,9 GB |
| VRAM puncak | < 85 % dari 32,6 GB | 14,3 GB (~44 %) |
| MemoryGuard | tidak boleh terpicu | tidak terpicu di semua 7 jejak |

Kesimpulan: gerbang kualitas, penulisan full frame, dan indeks SQLite tidak menambah biaya waktu yang terbaca, dan tidak mengubah hasil identifikasi.

**Keluaran dan indeks (`project db-rebuild`):**

| Episode | unmatched | matched (kept) | low_quality | frames | full_frames |
|---|---|---|---|---|---|
| ep01 | 683 | 8 | 18 | 468 | 468 |
| ep02 | 470 | 59 | 6 | 419 | 419 |
| ep03 | 692 | 68 | 28 | 561 | 561 |

- `unmatched + low_quality` sama dengan jumlah `rejected` yang dicetak CLI (701 / 476 / 720); `frames` sama dengan `full_frames` di tiap episode, jadi satu frame sumber ditulis satu kali. `db-rebuild` tidak mencetak pesan inkonsisten.
- Disk: `output\full_frames` = 4,03 GiB untuk 1.448 file (~2,85 MiB per file, ~1,34 GiB per episode; ekstrapolasi kasar ~16 GiB untuk 12 episode). Jumlah file `output\review\low_quality` = 52 (= 18 + 6 + 28).
- `quality-report` (edge_sharpness; 0 = tidak terukur / tanpa tepi):

| status | n | zero | p10 | p50 | p90 | alasan |
|---|---|---|---|---|---|---|
| low_quality | 52 | 2 | 59,2 | 146,1 | 810,0 | too_small = 52 |
| matched | 135 | 1 | 1.187,9 | 1.997,8 | 2.837,0 | - |
| unmatched | 1.845 | 101 | 458,6 | 1.867,2 | 3.362,0 | - |

  Semua penolakan berasal dari cek objektif ukuran (< 96 px). Alasan `blurry`/`flat` tidak pernah terpicu karena `min_edge_sharpness = 0` (sesuai rancangan). 101 dari 1.845 crop unmatched (5,5 %) bernilai 0.

**Eksperimen 6 episode (tiga run, satu variabel per run; model tetap termuat; semua selesai tanpa guard):**

| Ukuran | opencv | `IDENTIFY_WORKERS=2` | `DETECT_BATCH=1`, `TAG_BATCH=1` | default (3 ep, untuk pembanding) |
|---|---|---|---|---|
| Wall total | 1.569,0 s | 1.903,4 s | 2.023,8 s | 923,3 s |
| Rata-rata per episode | 261 s | 317 s | 337 s | 308 s |
| RSS puncak detect | 4,6 GB | 12,3 GB | 22,5 GB | 9,9 GB |
| RSS puncak identify | 4,7 GB | 6,5 GB | 21,8 GB | 22,6 GB |
| Daur ulang reader | 0 | 27 (ep01) + 1-2 per episode lain | 20-37 per episode | 26 / 2 / 1 |
| Puncak commit per episode | <= 19,6 GB | 11,6 -> 25,2 GB | 17,6 -> 34,9 GB | 18,5 -> 33,5 GB |

- *Terbukti (A/B satu variabel):* decord cukup untuk menimbulkan RSS besar dan daur ulang reader; dengan opencv RSS ~4,6 GB dan tidak ada daur ulang. *Belum terbukti:* mekanisme di dalam decord.
- *Terbukti (satu run):* opencv ~15-20 % lebih cepat per episode daripada tiga run decoder default (261 s vs 308-337 s). Satu run per konfigurasi; variasi antar-run sebelumnya sampai ~12 %, jadi angka ini bukan bukti kuat besarnya selisih.
- `IDENTIFY_WORKERS=2`: RSS identify 22 -> 6,5 GB; waktu identify ep01-03 366 s vs 357 s (+2,5 %, dalam variasi). Satu run.
- **Hasil opencv BERBEDA dari decord** (decoder default identik di kedua run 6 episode dan di run 3 episode, jadi selisih murni dari decoder):

| | ep01 | ep02 | ep03 | ep04 | ep05 | ep06 |
|---|---|---|---|---|---|---|
| tracklet, opencv | 710 | 479 | 735 | 702 | 696 | 848 |
| tracklet, decord | 707 | 475 | 733 | 700 | 695 | 846 |
| kept, opencv | 10 | 64 | 70 | 105 | 62 | 50 |
| kept, decord | 8 | 59 | 68 | 102 | 62 | 46 |

  **Belum diketahui** apakah kept tambahan itu TP atau FP: golden belum dijalankan dengan opencv. `ExtractionCacheMeta` tidak mencatat decoder, jadi pergantian decoder tidak membuat cache `stale`.
  Keputusan decoder harus diambil **sebelum Fase 4** (Fase 4 menyimpan embedding dan cluster; hasil lama dan baru tidak sebanding tanpa penanda).
- Kegagalan batch WD14 (arena 6 GiB tidak muat; "batched WD14 call failed at batch 16/8") muncul di sebagian episode tiap run; fallback bagi-dua dan memori batch bekerja, hasil tag sama. Tahap tag hanya 1-2 s per episode, jadi tanpa dampak waktu. Pesan galat ORT masih mengganggu progress bar (kosmetik).
- `decoder_downgrade` hanya muncul di `memory_trace_b4a1740e.log` (run legacy Fase 2, ep01); tidak muncul di satu pun run Fase 3.

**UI (hanya diamati dari log):** sesi `neme-anima ui` hanya membuka proyek `naruto-boruto` dan `megumin` (data lama); tidak ada permintaan POST dan proyek `knsbfase3` tidak dibuka. Dari 1.694 permintaan GET, 753 mengembalikan 404, semuanya `.../frames/*/thumb`:
UI meminta thumbnail frame proyek lain saat berpindah proyek (stem Boruto ke proyek `megumin`, stem Konosuba ke `naruto-boruto`). Frontend dan `frames.py` tidak berubah sejak November, jadi ini **bukan** dari Fase 3; dicatat untuk Fase 6.
Tidak ada respons 5xx dan tidak ada traceback.

**Status DoD Fase 3: lulus.** Cakupan yang masih sengaja tidak ada: kalibrasi ambang ketajaman, folder `matched/`/`discovered/` (Fase 4/6), mode `all detected frames` (Fase 5), `low_quality` di UI (Fase 6).

### Belum dilakukan (butuh PC target)
1. **Keputusan decoder:** `NEME_DECODER=opencv` untuk ep01, lalu `project golden ... --video ep01`. Bila FP tetap 0 dan TP >= 8, jadikan opencv default dan catat decoder di meta cache/indeks; bila FP > 0, tetap decord dengan `NEME_IDENTIFY_WORKERS=2` (usulan, belum diuji sebagai pasangan).
2. **UI:** buka `knsbfase3` dan konfirmasi tab Frames/Rejected tidak berubah (crop `low_quality` sengaja tidak tampil); idealnya satu ekstraksi video pendek lewat antrean UI, karena `neme-anima.log` tidak memuat satu pun job dengan kode Fase 3.
3. **Kalibrasi `min_edge_sharpness`:** lihat sampel crop di pita edge_sharpness 0-~450 (p10 unmatched 458,6) dan pilih ambang dari data; hanya setelah itu ambang boleh > 0.
4. **Opsional:** satu run default (decord, 6 worker, batch 16) >= 5 episode untuk menutup caveat Insiden 1.3.
5. **Himpunan berlabel untuk clustering** (prasyarat Fase 4, butir 18): karakter utama lintas ep01-ep06 dari `knsbfase3`; golden ep01 hanya 9 positif Megumin.


## [Belum dirilis] Fase 2: ByteTrack internal bebas supervision + kalibrasi FPS (basis: Fase 1.2)

Tujuan: (a) memperbaiki `frame_rate` ByteTrack yang salah skala, (b) melepas proyek dari `supervision<0.31`
(peringatan `FutureWarning`, pin versi) tanpa memasang paket `trackers` yang bentrok dengan `numpy<2`.

### Hasil uji PC target untuk Fase 1 / 1.1 / 1.2 (dibaca dari log yang Anda kirim)

Sumber: `run-kedua-extract-ep01-ep03.txt`, `perf_runs.jsonl` (2 sesi x 3 episode), `memory_trace_b12e857f.log`.
Run kedua (sesi `b12e857f`) dipakai sebagai angka resmi; run pertama (`0c76598d`) hanya pembanding.
Konfigurasi: RTX 5090 (32.607 MB, driver 610.88), 20 thread, 1 karakter referensi, stride 4, worker scene 6 / detect 4 / identify 6 / tag 3.

| Ukuran | Baseline v4 (Fase 0) | Run 1 | **Run 2** | Run 2 vs v4 |
|---|---|---|---|---|
| Wall 3 episode | 1.097 s | 1.026 s | **914,5 s** | **-16,6 %** |
| Wall ep01 | 353 s | 388,8 s | 324,8 s | -8,0 % |
| scenes (3 ep) | 158 s | - | 150,0 s | -5 % |
| detect (3 ep) | 526 s (50,5 fr/s) | - | 417,4 s (**63,6 fr/s**) | -20,6 % / +26 % throughput |
| identify (3 ep) | 382 s (5,0 trk/s) | - | 325,4 s (**5,87 trk/s**) | -14,8 % / +17 % |
| tag + dedup + track (3 ep) | ~31 s | - | 15,2 s | - |
| RSS puncak detect | 35.096 / 76.169 MB | 11.218 MB | **11.261 MB** (ep02) | **-6,8x** pada 3 ep |
| MemoryGuard terpicu | ya (ep02, Fase 1.1/1.2) | tidak | **tidak** | lulus |
| `models released in` | 3/3 | 1/3 | **1/3** | lulus |

Tracklet 705 / 476 / 729 dan kept 8 / 60 / 68 **identik** antara run 1 dan run 2 (deterministik walau batching aktif).

**Status DoD:**

| DoD | Hasil | Status |
|---|---|---|
| Fase 1: model dimuat 1x lintas episode | `release_models` False, False, True | lulus |
| Fase 1: anggaran GPU total < 85 % VRAM | 4 sesi x 6 GB = 24 GB (75,4 % dari 32,6 GB); VRAM puncak terukur 14.551 MB (44,6 %), datar sejak ep02 | lulus |
| Fase 1: penjaga tidak terpicu pada 3 episode | `tripped: None` di 6 run | lulus |
| Fase 1.2: `rss_mb` detect < ~12.000 dan tanpa guard | 8.947 / 11.261 / 10.754 MB (perf), maks 9.962 MB (jejak, sampling 5 dtk) | lulus, **margin tipis (ep02 11.261)** |
| Fase 1.2: tanpa `decoder_downgrade` / `governor_gave_up` | 0 / 0 | lulus |
| Daftar Periksa Bagian 8 butir 8: `commit_mb` datar antar-episode | **tidak datar**: +8 GB per episode (lihat Insiden 1.3) | **GAGAL** |
| Fase 1: skor golden ulang | belum dikirim | **belum diuji** |

**Cara membaca jejak Fase 1.2 (sesuai CHANGELOG Fase 1.2):** 27 `reader_recycle` (ep01: 24, ep02: 1, ep03: 2), 24 `recycle_effective`
(memori commit turun ~11 GB -> ~4,7 GB tiap daur ulang), 3 `recycle_ineffective` (semuanya ep01, t=89/106/147 dtk, masing-masing
diikuti daur ulang efektif, jadi tidak ada dua tidak-efektif berturut-turut dan tidak ada `decoder_downgrade`). Pola ini sesuai skenario
"penyebab = reader decoder (decord Windows)" di CHANGELOG Fase 1.2: memori kembali ke OS setiap reader ditutup. Itu memperkuat diagnosis, tetapi
**mekanisme di dalam decord Windows tetap tidak terbukti**. Yang belum dijelaskan: ep01 butuh 24 daur ulang, ep02/ep03 hanya 1-2 untuk jumlah frame yang
sama (8.4-9.1 rb frame). Tidak ada hipotesis yang diuji untuk ini.

**Temuan kecil A, kegagalan batch WD14 di ep02 dan ep03 (bukan di ep01).** Log: `Available memory of 530874368 is smaller than requested bytes of 1075840000`
pada `FusedMatMul ... blocks.0/attn/MatMul`. Angka 1.075.840.000 = 16 (batch) x 16 (head) x 1025 x 1025 (token) x 4 byte, tepat matriks attention float32
batch 16 EVA02-Large; ep01 hanya 8 gambar sehingga batch 8 (538 MB) lolos. Fallback Fase 1 bekerja (hasil benar, 60 dan 68 gambar dalam ~1 dtk) tetapi turun ke 1 gambar
per panggilan dan mencetak galat ONNX merah di progress bar tiap episode. Akar: arena sesi WD14 (batas `NEME_GPU_MEM_GB=6`) hanya menyisakan 506 MiB saat itu.
Perbaikan di bawah.

**Temuan kecil B, tahap `scenes` 100 % idle GPU dan 16 % wall** (150 dari 914 s, CPU 72 %): sasaran Fase 5, tidak ditangani di sini.

### Insiden 1.3 (DITUTUP di Fase 3: lihat "Penutupan Insiden 1.3" di bawah): `commit_mb` naik ~8 GB per episode selama model tetap termuat

Dari `memory_trace_b12e857f.log` (run 2), nilai `commit_mb` di awal tiap episode (setelah tahap `tag` episode sebelumnya):

| Titik | commit_mb | rss_mb | ram_free_mb | vram_mb |
|---|---|---|---|---|
| awal ep01 | 732 | 309 | 75.652 | 1.104 |
| awal ep02 (= akhir ep01) | **8.847** | 2.155 | 73.574 | 6.947 |
| awal ep03 (= akhir ep02) | **16.777** | 2.450 | 73.285 | 14.551 |
| akhir ep03 (setelah model dilepas) | **3.352** | 1.813 | 74.039 | 1.545 |

Puncak commit per episode: 14.585 -> 24.539 -> 31.874 MB (perf: `process_commit_peak_mb` 14.889 / 24.539 / 32.295). Run 1 sama polanya (18.392 / 24.682 / 34.380).

- *Terbukti dari jejak:* RSS dan RAM bebas datar antar-episode (2,2 -> 2,5 GB; 73,6 -> 73,3 GB), VRAM datar sejak ep02, tetapi **commit (memori ter-commit proses) naik ~8 GB per episode**
  dan turun ke 3,4 GB begitu model dilepas di akhir ep03. Jadi yang tertahan terikat pada siklus hidup model/sesi, bukan pada episode.
- *Belum terbukti:* penyebabnya (kandidat: arena CPU/pinned-host sesi ONNX, reader decode yang belum dilepas ke OS, tahap `identify` yang menambah ~7 GB commit per episode: ep02 track 8.862 -> identify 15.929). Tidak ada eksperimen yang membedakan.
- *Ekstrapolasi, bukan fakta:* bila linear, baseline commit episode ke-k ~ 8,8 + 8,0 x (k-1) GB dan puncaknya +10-15 GB; batas commit mesin ini sekitar 93 GB
  (`commit_free_mb` 92.346 saat idle). Untuk Kasus 4 dan 5 (12 episode) `MemoryGuard` bisa berhenti sekitar episode 8-10 (kode keluar 3, episode selesai tetap tersimpan).
- Daftar Periksa Bagian 8 butir 8 mensyaratkan commit datar; **Fase 1 belum boleh disebut selesai penuh sebelum ini dijelaskan**. Perbaikan sengaja TIDAK ditebak di Fase 2.
- Uji A/B (butuh PC target, 3 episode, satu variabel per run, baca `commit_mb` pada rekaman `start` tiap episode di jejak): (1) `NEME_DECODER=opencv`; (2) `NEME_IDENTIFY_WORKERS=2`;
  (3) `NEME_DETECT_BATCH=1` dan `NEME_TAG_BATCH=1`. Satu run 3 episode ~15 menit.
  Catatan koreksi: memanggil `project extract --video epXX` satu per satu BUKAN pembanding "lepas model tiap episode" yang valid, karena tiap panggilan membuat proses baru
  dan commit otomatis mulai dari nol. Bukti bahwa melepas model membebaskan commit sudah ada (ep03 akhir: 3.352 MB). Bila ketiga A/B tidak menolong, mitigasi kandidat adalah
  melepas model tiap N episode di dalam satu proses (butuh perubahan kode kecil di CLI; biaya ~7 s per pelepasan, ~2 %).

### Penutupan Insiden 1.3 (dibaca dari tiga run 6 episode, 5 Desember 2026)

Uji yang dijanjikan di atas (A/B satu variabel) dijalankan pada **6 episode**, bukan 3, dengan model tetap termuat sepanjang run. Sumber: `memory_trace_3b45cf29.log`
(`NEME_DECODER=opencv`), `memory_trace_2433fb25.log` (`NEME_IDENTIFY_WORKERS=2`), `memory_trace_1b92fa08.log` (`NEME_DETECT_BATCH=1`, `NEME_TAG_BATCH=1`).
Kriteria yang ditulis sebelum uji: `commit_mb` di awal ep04-ep06 harus ~16-17 GB; 24-40 GB berarti dugaan driver salah.

`commit_mb` di awal tiap episode (GB), dibaca dari rekaman `start`; VRAM puncak per run:

| Run | ep2 | ep3 | ep4 | ep5 | ep6 | VRAM puncak (GB) |
|---|---|---|---|---|---|---|
| `NEME_DECODER=opencv` | 10,3 | 17,1 | 17,2 | 17,2 | 17,2 | 14,8 (datar sejak ep2) |
| `NEME_IDENTIFY_WORKERS=2` | 8,8 | 15,7 | 17,0 | 17,0 | 17,0 | 14,6 (datar sejak ep3) |
| `DETECT_BATCH=1`, `TAG_BATCH=1` | 8,1 | 14,4 | 15,9 | 17,3 | 18,6 | 11,8 -> 13,0 -> 14,5 -> 15,3 -> 16,4 (naik) |
| default, 3 episode (`memory_trace_653196e8.log`) | 8,8 | 16,7 | - | - | - | 14,3 |

- *Terbukti dari jejak:* commit mendatar di ~17 GB pada dua run, memenuhi kriteria. Pada `batch=1` commit naik ~1,4 GB per episode, dan VRAM naik dengan besaran yang sama (bentuk input beragam membuat arena ORT terus tumbuh).
- *Terbukti dari seluruh sampel (butir 20):* di lima jejak terbaru (~1.970 sampel) `commit_mb - rss_mb - vram_mb` selalu antara -0,43 dan +0,48 GB. Di awal tiap episode `commit` = RSS + VRAM dalam ~0,1 GB (contoh opencv ep3: 17.146 vs 2.432 + 14.816).
- *Dibantah:* ekstrapolasi linear "+8 GB per episode, MemoryGuard berhenti di ep 8-10". Pada konfigurasi yang diuji, baseline mendatar sekitar 17 GB.
- *Belum terbukti:* mekanisme (driver Windows membebankan alokasi GPU ke commit proses). Korelasinya kuat, tetapi tidak ada uji yang memisahkan penyebab dari korelasi.
- *Batasan uji:* konfigurasi default persis (decord, 6 worker identify, batch 16) tidak pernah dijalankan >= 5 episode; tiap run mengubah satu variabel. Kesimpulan "default juga mendatar" adalah **inferensi**
  (commit awal = RSS + VRAM, dan VRAM default mendatar di 14,3-15,0 GB pada 3 episode). Puncak commit run `batch=1` di ep4-ep6 adalah 33,1-34,9 GB (RSS identify ~21,8 GB, setara default), jauh di bawah batas commit 101,5 GB.
- Daftar Periksa Bagian 8 butir 8 dan 16 terpenuhi. **Insiden 1.3 ditutup; Fase 1 lulus penuh** (skor golden sudah identik di Fase 2 dan Fase 3).

### Hasil uji PC target Fase 2 (dibaca dari `log_fase2.zip` dan `log_semua_tahap_kecuali_tahap_7.txt`)

Sesi default: `f025dfee` (run 1) dan `d37e13ad` (run 2, resmi). Pembanding: sesi `b12e857f` (Fase 1.2, run 2), v4. Satu sesi lagi (`NEME_TRACK_LEGACY_FPS=1`) hanya punya keluaran konsol: `perf_runs.jsonl` dan jejak memorinya **tidak ikut terkirim**.
Satu record `status=failed` (`bf8f9147`, ep01, 0,53 s) ada di `perf_runs.jsonl`; tidak berisi pesan galat, penyebabnya tidak diketahui (kemungkinan percobaan yang dibatalkan sebelum mulai; tidak ada bukti).

| Ukuran | v4 | Fase 1.2 run 2 | Fase 2 run 1 | **Fase 2 run 2** |
|---|---|---|---|---|
| Wall 3 episode | 1.097 s | 914,5 s | 952,7 s | **978,1 s** |
| scenes | 158 s | 150,0 s | 149,3 s | 150,4 s |
| detect | 526 s | 417,4 s | 440,0 s | 444,7 s (59,7 fr/s) |
| track | - | 6,3 s | 3,7 s | **3,5 s** |
| identify | 382 s | 325,4 s | 344,6 s | 364,7 s |
| Tracklet ep01/02/03 | 705/476/729 | 705/476/729 | 707/475/733 | 707/475/733 |
| Kept ep01/02/03 | - (tidak tercatat) | 8/60/68 | 8/59/68 | 8/59/68 |
| RSS puncak detect (perf, per ep) | 35.096 / 76.169 (1 / 3 ep) | 8.947 / 11.261 / 10.754 | 9.681 / 9.912 / **12.002** | 9.275 / 10.087 / 10.628 |
| RSS puncak identify (perf, per ep) | - | 10.857 / 17.884 / 17.394 | 14.975 / 20.103 / 17.890 | 18.474 / 20.514 / 19.338 |
| MemoryGuard terpicu | ya | tidak | tidak | tidak |

**Fakta:**
- Dua run default identik secara deterministik (tracklet dan kept sama persis).
- `track` turun 6,3 -> 3,5 s (-44 %), konsisten dengan klaim 2,7x. Itu **1 % dari wall**: Fase 2 tidak bisa mempercepat apa pun yang terasa.
- **Golden tidak berubah:** default dan legacy sama-sama TP 8, FP 0, FN 1, accuracy 0,9986, macro F1 0,9412, negatif bersih 697/697, `default->none` 1. Selisih satu-satunya: `rejected` 700 (default) vs 699 (legacy).
- Efek perubahan perilaku "memori track hilang 4 dtk -> 0,83 dtk" pada data ini **sangat kecil**: tracklet 707/475/733 vs legacy 706/476/730 (total 1.915 vs 1.912, +0,16 %), kept ep02 59 vs 60. Dugaan Fase 2 ("tracklet lebih banyak/pendek")
  **tidak terbukti bermakna** pada tiga episode ini. `track_buffer` tidak perlu dinaikkan.
- Wall Fase 2 lebih lambat 4-7 % dari Fase 1.2 run 2 (914,5 s). Selisih ada di detect (+23-27 s) dan identify (+19-39 s), bukan di `track` (-2,8 s). Run 1 dan run 2 Fase 1.2 sendiri berbeda 12 % (1.025,8 vs 914,5 s), sepengetahuan saya pada kode yang sama.
  **Belum terbukti** bahwa Fase 2 memperlambat; dengan n = 1-2 run per kondisi selisih ini tidak bisa dibedakan dari derau antar-sesi. `doctor` mencatat RAM bebas 52,5 GB dari 95,5 GB (jejak run: 70 GB), yaitu ada ~18 GB lain yang berubah antar sesi di mesin yang dipakai harian.
- **Hal yang tidak "lancar" pada run legacy:** konsol ep01 mencetak `recycling the video readers did not release memory (process +7.8 GiB); switching decoding to opencv`. Ini pertama kalinya `decoder_downgrade` teramati.
  Run default tidak pernah mengalaminya (23 daur ulang semuanya efektif). Akibatnya perbandingan legacy vs default **tercampur dengan perubahan decoder** (ep01 memakai OpenCV), jadi A/B itu tidak mengisolasi satu variabel (Daftar Periksa butir 14). Tracklet legacy yang beda 1-4 dari default tidak bisa dipastikan berasal dari fps atau dari decoder.
  Jejak memori run itu tidak ada, jadi penyebabnya tidak diketahui. Jangan menaikkan `NEME_DETECT_MEM_GB` untuk menutupinya (aturan Fase 1.2).
- RSS identify 18-20 GB (enam worker) jauh di atas perkiraan lama "~1,1 GB per worker" (6,6 GB) di bagian Fase 1.1. Perkiraan itu **terbantah**; yang benar sekitar 3 GB per worker. Masih dalam kapasitas mesin ini (RAM bebas minimum 48,6 GB), tetapi anggaran harus memakai angka terukur.
- Batch WD14 16 masih gagal di ep02 (alokasi 1.075.840.000 B vs sisa arena 530-195 MB) lalu pulih lewat pembelahan ke 8 (dan 4). Hasil tetap benar. Ini hanya peringatan berisik di konsol.

**DoD Fase 2:** `FutureWarning` hilang, `ByteTrackCore OK` di `doctor`, tracklet/kept/golden diukur dan **tidak berubah secara bermakna**: Fase 2 **lulus**. Satu kekecewaan yang jujur: perbaikan ini tidak menaikkan akurasi atau kecepatan pada data ini; nilainya adalah
bebas dari `supervision<0.31` dan perilaku fps yang benar.

#### Pembaruan Insiden 1.3 dari jejak `memory_trace_d37e13ad.log` (3 episode, 191 sampel)

Pola yang sama muncul lagi: `commit_mb` di awal episode 0,8 -> 8,9 -> 16,8 GB (run 2 Fase 1.2: 0,7 -> 8,8 -> 16,8). Hubungan baru yang **terukur** (dihitung dari semua sampel jejak):
`commit_mb - rss_mb - vram_mb` selalu berada di antara **-0,9 dan -0,2 GB** (nilai khas -0,4 s.d. -0,6), pada tiga episode dan semua tahap.

| Titik | commit - rss (GB) | vram (GB) |
|---|---|---|
| ep01 scenes | 0,5 | 1,4 |
| ep01 detect (YOLO termuat) | 2,7-3,1 | 3,4 |
| ep01 identify (+CCIP) | 3,6-3,8 | 4,2 |
| akhir ep01 / awal ep02 (setelah WD14) | 6,7 | 7,3 |
| ep02 detect-identify | 6,7-7,2 | 7,3 |
| akhir ep02 / awal ep03 (WD14 membesar) | 14,3 | 14,9 |
| **ep03 seluruh tahap** | **14,3-14,6** | **14,9 (datar)** |
| akhir ep03 (model dilepas) | 1,5 | 1,9 |

- *Terbukti (korelasi, bukan mekanisme):* commit proses mengikuti VRAM terpakai, bukan jumlah episode. Saat VRAM datar di ep03 (14.934 -> 14.941 MB), commit di luar RSS juga datar (14,3 -> 14,6 GB). Jatuh bersamaan saat model dilepas.
- *Dugaan, belum terbukti:* driver Windows (WDDM) membebankan alokasi memori GPU ke commit proses. Dugaan lama yang tersisa (arena pinned ONNX di CPU, reader decode, "identify menambah 7 GB per episode") **melemah**: ep03 identify tidak menambah residu.
- *Yang berubah pada ekstrapolasi:* proyeksi "naik linear 8 GB per episode, guard berhenti sekitar ep 8-10" **tidak didukung** data ini. Bila dugaan benar, baseline commit mendatar di ~15-17 GB (arena ORT mencapai batasnya), dan puncak per episode ~ 14,5 + RSS puncak ~19 = ~34 GB,
  jauh di bawah batas commit yang terlihat di run ini (76 GB; `commit_free_mb` minimum 40,6 GB).
- *Prediksi yang bisa gagal:* pada run >= 5 episode, `commit_mb` di awal ep04-ep06 ~ 16-17 GB (bukan 24-40 GB). Itu satu-satunya uji yang diperlukan; A/B decoder/worker/batch dari daftar lama tidak perlu dijalankan bila prediksi ini lolos.
  Butir 8 Daftar Periksa tetap **belum lulus secara formal** sampai uji >= 5 episode itu ada. Catatan: bukti datar hanya dari satu episode (ep03).

### Ditambahkan

`src/neme_anima/bytetrack.py` (baru, ~330 baris, hanya NumPy + SciPy): `ByteTrackCore`, filter Kalman kecepatan konstan, asosiasi Hungarian, tiga tahap ByteTrack (skor tinggi, skor rendah, belum terkonfirmasi).
- Mengikuti logika `supervision.ByteTrack` 0.27 supaya hasil setara, kecuali dua hal yang disengaja: (1) `update()` mengembalikan id per deteksi langsung dari asosiasi
  (supervision memetakan ulang lewat IoU >= 0,5 terhadap kotak Kalman, yang bisa menjatuhkan deteksi bergerak cepat); (2) `max_time_lost` minimal 1 langkah
  (supervision bisa 0 pada fps efektif rendah, sehingga track hilang tidak pernah bisa ditemukan lagi).
- Setara dengan `sv.ByteTrack` pada uji diferensial (lihat Verifikasi); 2,7x lebih cepat (1,74 s vs 4,72 s per 8.000 langkah). Tahap `track` hanya ~2 s per episode, jadi ini bukan alasan perubahan.

`src/neme_anima/track.py`: `effective_track_fps(video_fps, stride)`, `make_tracker(config)`; `track_scene` memakai id langsung (tanpa pemetaan IoU O(n x m) per frame).
Saklar `NEME_TRACK_LEGACY_FPS=1` mengembalikan `frame_rate = round(fps)` seperti v4 (untuk A/B).

`tag.py`: `reset_batch_caps()`, `_BATCH_CAPS` (per nama model).

Telemetri jejak/perf: `track_fps` dan `track_max_lost_steps` dicatat lewat `note()` di tahap track.

Tes baru: `tests/test_bytetrack_core.py` (12 tes, termasuk kesetaraan dengan supervision, dilewati bila supervision tidak terpasang), 5 tes di `tests/test_track.py`, 1 tes di `tests/test_phase1.py`.

### Diubah

- `pipeline.py`: `frame_rate = effective_track_fps(vid.fps, stride)` (v4: `round(vid.fps)`).
  **Perubahan perilaku yang disengaja.** Tracker hanya melihat tiap frame ke-`stride`, tetapi v4 menghitung `max_time_lost = int(frame_rate/30 x track_buffer)` dengan fps video:
  `int(24/30 x 30) = 24` langkah = 96 frame = **~4 dtk** tracklet hilang masih disambung ulang. Nilai yang dimaksud (`track_buffer = 30` pada 30 fps) = 1 dtk. Kini
  `int(5,994/30 x 30) = 5` langkah = 20 frame = **~0,83 dtk**.
  *Dampak yang diperkirakan (belum diukur, dugaan):* tracklet lebih banyak dan lebih pendek (v4: 705 / 476 / 729), lebih sedikit sambungan palsu antar-orang yang
  lewat di posisi sama dalam jeda panjang, sedikit lebih banyak kerja `identify`. **Wajib dibandingkan di PC target** (lihat Belum dilakukan).
  Untuk mendekati buffer v4 tanpa saklar env: `track.track_buffer = 120` (-> 23 langkah).
- `config.py`: `TrackConfig.frame_rate` jadi `float` (default 30,0); di pipeline tetap ditimpa per video. JSON lama (`30`) tetap terbaca.
- `extraction_cache.py`: `_META_VERSION` 1 -> 2. Tracklet cache buatan v4 (supervision, fps salah skala) dianggap **stale**; UI mengarahkan ke Extract ulang. Tes versi diperbarui.
- `cli.py doctor`: tes mandiri tracker kini menjalankan `ByteTrackCore` ("ByteTrackCore OK (no supervision needed)"), tidak lagi mengimpor supervision.
- `pyproject.toml`: `supervision>=0.24,<0.31` DIHAPUS dari grup `gpu`; `scipy>=1.11` ditambahkan eksplisit ke dependensi inti (sudah ikut lewat dghs-imgutils; kini dipakai langsung). Versi proyek tetap 1.4.0.
  `uv.lock` belum ada di zip, dibuat oleh `uv sync` pertama. **Jalankan `uv sync --group gpu` agar supervision tercabut dari venv** (tidak wajib; tidak dipakai lagi).
- `tag.py`: batch WD14 yang gagal kini DIBELAH dua (16 -> 8 -> 4 ...) dan ukuran yang berhasil diingat per model sampai model dilepas (Fase 1: langsung 1 gambar per panggilan, galat ONNX berulang tiap episode).
  Turun ke 1 gambar hanya bila batch 2 pun gagal. Hasil tag tetap identik per gambar (tes).
- `pipeline._release_pipeline_models` memanggil `reset_batch_caps()` (arena baru setelah sesi dibuat ulang).
- Tes lama yang bergantung pada supervision diganti: `test_missing_bytetrack_gives_actionable_error` (test_track.py) dan `test_bytetrack_futurewarning_is_silenced` (test_phase12_memory.py).

### Tidak diubah (sengaja)

- Parameter ByteTrack (`track_thresh` 0,25, `match_thresh` 0,8, `track_buffer` 30, `min_tracklet_len` 3), stride, dan batas scene. Hanya skala fps yang berubah.
- Tracklet tidak dipancarkan pada langkah kelahirannya (kecuali langkah pertama scene), sama seperti ByteTrack asli dan supervision; frame lahir itu hilang dari tracklet.
- `NEME_TAG_BATCH` default tetap 16 (pembelahan otomatis cukup; menurunkannya akan memperlambat model lain tanpa bukti).
- `NEME_GPU_MEM_GB` tetap 6 (Daftar Periksa butir 2).
- Struktur output, `rejected/`, PNG level, worker: tidak disentuh (Fase 3 dan 5).

### Anggaran memori (Daftar Periksa Bagian 8 butir 1)

Fase 2 tidak menambah model, worker, batch GPU, antrean, atau sesi ONNX. Tracker: vektor 8x8 per track aktif per scene (KB) dan tanpa buffer frame; RAM/VRAM tambahan ~0.
Anggaran GPU tidak berubah: 4 sesi x 6 GB = 24 GB (75,4 % dari 32,6 GB, < 85 %).

### Verifikasi

Sandbox Linux (Python 3.12, numpy 1.26.4, scipy 1.17, supervision 0.27 hanya sebagai pembanding, imgutils 0.19 asli; tanpa GPU/bobot):
- Suite: **589 lulus, 12 gagal** (baseline zip: 571 lulus, 12 gagal). 12 yang gagal identik dengan baseline dan semuanya butuh bobot HuggingFace/jaringan
  (`test_crop`, `test_detect`, `test_frame_select` x2, `test_identify` x4, `test_phase1::test_ccip_metric_block...`, `test_pipeline_e2e` x2, `test_tag_runs_end_to_end`).
- `ruff`: 83 temuan sebelum dan sesudah (tidak ada temuan baru; file baru bersih).
- **Uji diferensial `ByteTrackCore` vs `sv.ByteTrack` 0.27:** 60 seed x 4 laju (24; 6; 5,994; 30), 60 frame, 4 objek + gangguan skor rendah, 12 % frame tanpa deteksi:
  24.066 deteksi dipancarkan keduanya, **24.066 (100 %) berpetakan id yang sama**, 0 salah id; 4 hanya di supervision dan 4 hanya di core (0,017 %, sesuai tebakan
  pemetaan ulang IoU supervision; tidak dibuktikan satu per satu). Tes `test_matches_supervision_bytetrack` (25 seed x 3 laju) mengulang ini.
- Uji mutasi: mengubah ambang tahap belum-terkonfirmasi 0,7 -> 0,5, masa hilang x2, atau bobot kecepatan Kalman x2 membuat tes kesetaraan GAGAL (3 dari 3 tertangkap).
- `test_lost_buffer_depends_on_effective_fps`: jeda 12 langkah menyatu pada `frame_rate=24` (v4) dan terpecah dua pada 5,994; jeda 3 langkah tetap menyatu.
- **Tidak diuji di sini (butuh PC target):** pelacakan pada deteksi YOLO nyata, jumlah tracklet baru, kept/rejected, golden.

### Belum dilakukan (butuh PC target)

1. `uv sync --group gpu`, lalu `uv run neme-anima doctor`: harus muncul `ByteTrackCore OK (no supervision needed)` dan tanpa `FutureWarning`.
2. Ulangi 3 episode (`project extract`, jalankan dua kali, ambil yang kedua), lalu `project perf`. Cek: kolom `track` (harus ~2 dtk), jumlah `tracklets:` di konsol
   dibanding 705 / 476 / 729, jumlah `kept`, waktu `identify` (tracklet lebih banyak = sedikit lebih lama).
3. `project golden <project> --video ep01 --labels golden_ep01.json` dan bandingkan dengan baseline (TP 8, FP 0, FN 1, accuracy 0,9986). **Satu miss = recall -11 poin; baca TP/FP/FN.**
   Ini juga skor golden Fase 1 yang masih tertunda.
4. A/B tracker: `NEME_TRACK_LEGACY_FPS=1` (perilaku v4) vs default pada run yang sama; bandingkan tracklet, kept, golden. Bila FN naik, coba `track.track_buffer` 60 atau 120.
5. Uji A/B Insiden 1.3 (daftar di atas) dan kirim `memory_trace_*.log` per run.
6. Kirim juga `~/.neme-anima/logs/neme-anima.log` (belum ada di paket log ini).


## [Belum dirilis] Fase 1.2: RAM tahap detect membengkak sampai 77 GB (koreksi diagnosis Fase 1.1)

### Gejala (dari `memory_trace_099e9384.log`, `logs-ep02.txt`, `logs-doctor.txt`)

- `project extract` 3 episode: ep01 selesai; ep02 dihentikan MemoryGuard di tahap detect pada 3.010 / 8.635 frame
  (`RAM free 6.0 GiB; this process RSS 75.7 GiB, commit 82.5 GiB`). ep03 tidak sempat jalan. Guard bekerja seperti dirancang;
  yang salah adalah proses itu sendiri memakai 75 GB di tahap yang seharusnya butuh ~2 GB.

### Bukti dari jejak (ini mengoreksi dugaan poin 3 Fase 1.1)

| Pengamatan | Angka | Artinya |
|---|---|---|
| VRAM selama detect (ep02) | 7.095 - 7.131 MB, datar, dari total 32 GB | VRAM TIDAK tumpah ke RAM: dugaan "Sysmem Fallback" dibantah. Pengaturan NVIDIA tetap dianjurkan, tetapi bukan penyebab. |
| RSS proses selama detect (ep02) | 2.296 MB -> 77.490 MB, naik ~1 GB/detik, linear | Pertumbuhan ada di sisi host (proses sendiri), bukan sistem lain. |
| Pertumbuhan per frame sampel | (77.490 - 2.296) / 3.010 = **24,98 MB** per frame | 4 x 1920 x 1080 x 3 byte = 24,88 MB: sama dengan `frame_stride` (4) x satu frame 1080p. Konsisten dengan frame hasil decode (termasuk yang dilewati stride) yang ditahan decoder, tetapi ini kecocokan angka, bukan bukti langsung. |
| RSS saat tahap detect berakhir | 34 GB -> 2 GB di awal `track` (ep01, sesi model tetap termuat, VRAM tidak turun); 66 GB -> 2,2 GB saat dibatalkan (ep02) | Memori terikat ke objek tahap detect (reader decoder per thread dan pool-nya), bukan ke sesi ONNX. Ia kembali ke OS begitu reader ditutup. |
| Baseline v4 di `CHANGELOG.md` (Fase 0) | kolom RSS detect: **35.096 MB** (1 ep) dan **76.169 MB** (3 ep) | Masalah ini SUDAH ADA di v4 dan tidak terbaca karena tabel dibaca per kolom waktu, bukan RSS. Plateau 35 GB di ep01 trace ini sama dengan baseline v4. Fase 1 menambah ~2 GB model yang tertahan antar-episode (RSS awal ep02 2,3 GB vs 0,3 GB) dan guard memakai ambang yang lebih ketat; baseline v4 pun sudah mencapai 76 GB di 96 GB RAM, jadi marginnya memang nyaris nol. |

Kesimpulan: ini bukan regresi batching Fase 1 dan bukan VRAM. Ini kebocoran/penimbunan memori native di jalur decode tahap detect yang
sudah ada sejak v4. Catatan Fase 1.1 butir 3 ("VRAM tumpah ke RAM") dan "Dikesampingkan: decord tidak bocor" harus dibaca ulang:
uji decord di Linux memang datar (lihat Verifikasi), tetapi build decord Windows yang dipakai PC target menunjukkan sebaliknya.
Penyebab persis di dalam decord Windows TIDAK dapat direproduksi di sandbox Linux dan tidak diklaim di sini; perbaikan di bawah
dirancang agar benar apa pun penyebab di dalam decoder, dan memberi telemetri yang menunjukkan apakah dugaan reader-terikat benar.

### Ditambahkan

`src/neme_anima/perf.py`
- `ReaderMemoryGovernor`: dipanggil tiap tugas detect selesai. Bila proses tumbuh lebih dari `NEME_DETECT_MEM_GB` (default 8 % RAM,
  3-10 GiB; 7,7 GiB di 96 GB) di atas titik awal tahap, ATAU guard meminta relief, semua reader decoder ditutup (memori kembali ke OS)
  dan dibuka lagi saat dibaca berikutnya. Tangga keputusan:
  1. daur ulang (maks. 1x per 2 detik) dan nilai efektivitasnya 1,5 detik kemudian (memori harus turun >= 30 % dari kelebihan);
  2. dua daur ulang berturut-turut tidak efektif -> pertumbuhan BUKAN milik decoder-nya: decode pindah ke OpenCV (`decoder_downgrade`);
  3. empat tidak efektif setelah itu -> governor berhenti (`governor_gave_up`), MemoryGuard tetap batas keras terakhir.
- `MemoryGuard.add_relief/remove_relief`: callback relief dipanggil di tekanan lunak (tiap 2 detik selama masih lunak). Sebelumnya tekanan lunak
  hanya menunda worker 30 detik, yang tidak mungkin membebaskan memori yang bocor.
- `MemoryGuard.note(**field)` / `event(nama, **field)`: jejak kini memuat `frames_done`, `reader_recycles`, `decoder`, dan kejadian
  `reader_recycle`, `recycle_effective`, `recycle_ineffective`, `decoder_downgrade`, `governor_gave_up`. Satu baris jejak kini cukup untuk
  menghitung MB/frame dan melihat apakah daur ulang memulihkan memori.
- `VideoReaders.recycle()`, `.set_backend()`, `.recycles`; `GuardedProgress.memory_guard`; `detect_memory_budget_mb()`.

`src/neme_anima/video.py`
- `Video` membuka decoder secara malas dan punya `recycle(backend=None)` yang aman dipanggil dari thread lain (menunggu pembacaan yang
  sedang berjalan, lalu pembacaan berikutnya membuka ulang). `Video.close()` bersifat final. `_make_backend(path, threads, backend)`.
- `timecode_frames()`: `frame_num` bila ada, `get_frames()` untuk scenedetect lama (versi baru memperingatkan di setiap panggilan).

`src/neme_anima/bounded.py` (baru): `iter_bounded(pool, fn, items, window, ordered)`: submit berjendela, membatalkan antrean saat gagal.

### Diubah (kesalahan lain yang belum ada di Master Plan)

- `pipeline.py` identify dan tag masih memakai `[pool.submit(...) for ...]` untuk SEMUA tugas, melanggar Daftar Periksa Bagian 8 butir 3 padahal
  CHANGELOG Fase 1.1 menyatakannya beres. Kini keduanya memakai `iter_bounded` (jendela `2 x worker`; identify tetap berurutan agar log metadata deterministik).
- `track.py`: filter peringatan hanya mengecualikan `DeprecationWarning`, sedangkan supervision 0.28-0.30 memakai `FutureWarning`, jadi peringatan
  "ByteTrack was deprecated ..." muncul di setiap episode dan di `doctor`. Kini keduanya disaring. Perilaku pelacakan TIDAK diubah.
- `_winenv.py`: sesi ONNX memakai `log_severity_level=3` (`NEME_ORT_LOG_LEVEL`). Peringatan `VerifyOutputSizes ... {1,1024} vs {8,1024}` dari WD14 batch
  (grafik model mendeklarasikan batch 1; hasil benar) dicetak ke stderr dan merobek progress bar tahap tag.
- `cli.py`: `project extract` menangkap `MemoryPressureError`, mencetak pesan ringkas + episode yang sudah selesai + langkah berikutnya, keluar dengan kode 3
  (sebelumnya traceback Rich 60 baris). `doctor` mencetak anggaran decode dan decoder aktif.

### Tidak diubah (sengaja)

- Default decoder tetap `auto` (decord). Pindah ke OpenCV hanya otomatis bila terbukti perlu; frame OpenCV identik dengan decord pada uji (lihat Verifikasi).
- `frame_rate` ByteTrack (`round(fps)` tanpa dibagi `frame_stride`) tidak disentuh: itu Fase 2 dan mengubah hasil pelacakan.
- Jalur `rejected/` yang menyimpan satu frame per tracklet tak cocok (699 PNG di ep01) tidak disentuh: itu Fase 3.

### Anggaran memori (Daftar Periksa Bagian 8 butir 1)

- Detect: pertumbuhan di atas awal tahap dibatasi ~`NEME_DETECT_MEM_GB` + beberapa chunk di antara dua tick (jendela 2 x worker x 142 MiB = ~1,1 GiB).
  RAM total detect ~ 2,3 GiB (model) + 7,7 + 1,1 ~ 11 GiB, bukan 35-77 GiB. VRAM tidak berubah (4 sesi x 6 GiB = 24 GiB).
- Identify: RSS baseline 9-11 GB (6 worker); tidak diubah di sini, dibatasi oleh jendela baru `2 x worker`.

### Verifikasi

Sandbox Linux (tanpa GPU/bobot model, decord 0.6.0 asli):
- Suite: 546 lulus (525 sebelum + 21 tes baru di `tests/test_phase12_memory.py`); 10 gagal + 19 error yang tersisa identik dengan zip asli
  (butuh `imgutils`/`supervision`). Peringatan: 9 -> 1.
- Tes integrasi `test_detect_parallel_stays_bounded_when_the_decoder_leaks` mensimulasikan decoder yang menahan 25 MB/frame: puncak 1.200 frame
  tetap < 5 GB (tanpa governor 30.000 MB); diuji dengan mutasi (governor dimatikan -> tes gagal).
- decord asli: frame sebelum/sesudah `recycle()` identik; 4 worker tetap berjalan tanpa error selama `recycle()` dipanggil terus dari thread lain;
  daur ulang mengembalikan ~0,5 GB RSS pada 4 reader.
- OpenCV vs decord pada 24 frame sampel 1080p: selisih piksel maksimum 0 (identik); 0,97 dtk vs 0,73 dtk per tugas.
- Pola decord Linux (8-bit/10-bit, B-frame, 4 thread, stride 4): RSS datar 1,3-2,1 GB. Jadi pertumbuhan hanya terlihat di build Windows;
  ini sebabnya efektivitas di PC target HARUS dikonfirmasi dengan jejak.

### Belum dilakukan (butuh PC target)

1. Jalankan `neme-anima doctor` (baris `decode:` baru), lalu ulangi 3 episode yang sama dengan `project extract`.
2. Kirim `memory_trace_*.log`, `neme-anima.log`, `output/perf_runs.jsonl`. Cara membaca jejak baru:
   - `recycle_effective` berulang dan `rss_mb` turun setelah tiap `reader_recycle`: penyebab = decoder (decord Windows) dikonfirmasi; DoD terpenuhi bila
     `rss_mb` tahap detect < ~12.000 dan datar antar-episode.
   - `recycle_ineffective` lalu `decoder_downgrade`: bukan decoder; kirim jejaknya, jangan naikkan batas.
   - `governor_gave_up` atau guard terpicu: akar masalah lain; jejak (`frames_done` vs `rss_mb`) menunjukkan MB/frame-nya.
3. Ukur biaya daur ulang: bandingkan `detect` detik di `project perf` dengan baseline v4 (153-223 dtk). Bila daur ulang sering (tiap ~7 dtk) dan terasa
   lambat, coba `NEME_DECODER=opencv` sebagai A/B.
4. Cadangan manual bila perlu: `NEME_DETECT_MEM_GB=4`, atau `NEME_DECODER=opencv`.

## [Belum dirilis] Fase 1.1: Insiden kehabisan memori (RAM 94 GB, SSD 1 GB/s, crash) dan pencegahannya

### Gejala (dari `neme-anima_fase_1_logs.txt`, PC Windows 11, 96 GB RAM, RTX 5090)

- ep01 selesai normal: detect 9.231 frame dalam 2:33 (~60 frame/s), identify 705 tracklet, tag 8 frame.
- ep02 melambat saat detect (21 frame/s), lalu gagal di 4.761/8.635 frame setelah 3:45 dengan `MemoryError: Unable to allocate 142. MiB`
  di `decord ... asnumpy()` (24 frame 1080p, frame 18960-19052). Di Task Manager RAM ~94 GB dan tulisan SSD ~1 GB/s tanpa henti.
- Alokasi yang gagal hanya 142 MiB. Itu berarti seluruh commit sistem (RAM + pagefile) habis, bukan satu alokasi besar.
  Tulisan SSD 1 GB/s adalah pagefile yang menampung halaman memori yang terdesak; kecepatan yang turun dari 60 ke 21 frame/s adalah thrashing.
- Kerusakan berulang: hanya ep02 yang gagal setelah ep01 selesai, jadi memori yang tidak kembali menumpuk lintas episode (model dibiarkan
  termuat antar episode sejak Fase 1).

### Yang terbukti, yang dikesampingkan, yang masih dugaan

Terbukti dari kode dan log:
1. Fase 1 tidak punya batas apa pun untuk memori total. Pipeline berjalan sampai Windows thrashing; tidak ada telemetri yang tertulis
   ke disk sebelum crash (profiler hanya menulis `perf_runs.jsonl` di akhir run).
2. Memori yang sah itu kecil: 4 worker detect memegang kira-kira 1,2 GB (batch decord 142 MiB + float32 batch YOLO ~160 MiB per worker),
   identify 6 worker ~1,1 GB. Angka 94 GB tidak datang dari desain, jadi ada pertumbuhan yang tidak terkendali.
3. Cacat nyata yang memperparah dan sekaligus menutupi kegagalan:
   - `except Exception` per tracklet/gambar di identify dan tag menelan `MemoryError` sebagai "tracklet gagal" lalu terus berjalan saat sistem sudah kehabisan memori.
     `Video.get_batch` juga membungkus `MemoryError` menjadi `VideoDecodeError`.
   - Semua tugas detect/identify/tag di-submit sekaligus; saat satu tugas gagal, blok `with ThreadPoolExecutor` menunggu SELURUH antrean selesai
     (`shutdown(wait=True)` tanpa `cancel_futures`), jadi crash tidak menghentikan kerja.
   - Pembaca decord per thread baru ditutup lewat siklus hidup thread, tidak eksplisit.
   - Batch YOLO/WD14 memakai ukuran variabel (1..16): satu bentuk input berbeda per ukuran, sesi GPU dengan `enable_mem_pattern` aktif dan arena
     `kSameAsRequested` menyimpan alokasi per bentuk. v4 selalu 1 bentuk.
   - `NEME_GPU_MEM_GB` adalah batas PER SESI (YOLO, CCIP fitur, CCIP metrik, WD14). 4 sesi x 12 GiB = 48 GiB > 32 GiB VRAM RTX 5090.
     DoD Fase 1 lama bahkan meminta menaikkan ke 20-24 GiB per sesi (80-96 GiB total): itu salah desain, dicabut.
   - Windows (WDDM) dengan "CUDA - Sysmem Fallback Policy" bawaan mengalihkan alokasi CUDA yang melebihi VRAM ke RAM sistem lalu ke pagefile,
     tanpa error. Itu cocok dengan "RAM penuh + SSD 1 GB/s + tanpa pesan GPU".

Dikesampingkan lewat uji di sandbox Linux (skrip uji ada di bagian Verifikasi):
- decord tidak bocor pada pola yang dipakai pipeline (reader per thread, ThreadPool 4 worker, `get_batch` 24 indeks stride 4): RSS stabil <= ~0,8 GB
  selama 3-4 putaran penuh, baik H.264 8-bit maupun 10-bit, 1080p. (Build decord Windows tidak bisa diuji di sini.)
- Tidak ada struktur Python yang menahan frame: `FrameDetections` tidak memuat frame, tidak ada cache global frame di identify/frame_select/crop/dedup/tag.
- onnxruntime CPU: memori mengikuti puncak batch, tidak tumbuh tanpa batas karena bentuk bervariasi.

Masih dugaan (tidak bisa dibuktikan tanpa PC target): pertumbuhan terbesar kemungkinan di sisi CUDA/ONNX (arena + bentuk variabel + banyak sesi
melebihi VRAM lalu tumpah ke RAM). Perubahan di bawah menutup jalur itu DAN menambah telemetri supaya run berikutnya menunjukkan sumbernya,
bukan menebak lagi.

### Ditambahkan

`src/neme_anima/perf.py`
- `MemoryGuard`: thread penjaga (default aktif, interval 0,5 s) yang membaca RAM kosong dan commit kosong sistem (`GlobalMemoryStatusEx`).
  - Di bawah ambang lunak (2,5x ambang keras): worker menunggu di `raise_if_cancelled()` hingga maksimal `NEME_MEM_SOFT_WAIT_S` (30 s) sekali per episode, lalu lanjut.
  - Di bawah ambang keras (`NEME_MEM_HARD_GB`, default 4 GB untuk 96 GB RAM; 2-4 GB tergantung total RAM): run dihentikan dengan `MemoryPressureError`
    berisi tahap, angka RAM/commit, dan petunjuk, SEBELUM Windows thrashing. Model dilepas lewat blok `finally` yang sudah ada.
  - `NEME_MEM_GUARD=0` mematikan; `NEME_MEM_SOFT_GB`, `NEME_MEM_GUARD_INTERVAL` mengatur ambang/interval.
- Jejak memori ke disk: `~/.neme-anima/logs/memory_trace_<sesi>.log` (JSON per baris, flush + fsync tiap 5 s dan tiap kejadian; 8 file terakhir disimpan).
  Isi: tahap, RSS dan commit proses, RAM/commit bebas sistem, VRAM. Tetap terbaca walau Windows crash.
- `perf_runs.jsonl` mendapat `commit_peak_mb`, `ram_free_min_mb`, dan `info.memory_guard` per run.
- `GuardedProgress` (membungkus progress di `profile_run`), `memory_is_low()`, `memory_report()`, `system_memory()`.
- `VideoReaders.close()` menutup semua reader decord dari semua thread; `Video.close()` baru.

`src/neme_anima/pipeline.py`
- `_detect_parallel`: antrean dibatasi `2 x worker`; saat gagal, `pool.shutdown(cancel_futures=True)`; reader ditutup di `finally`.
- `_identify_parallel`, tag: saat gagal, antrean dibatalkan; `MemoryError` tidak lagi diisolasi sebagai kegagalan per item, melainkan menghentikan run.
- `run_extract`/`run_rerun`: `MemoryError` diubah menjadi `MemoryPressureError` dengan laporan memori.
- Awal setiap episode: bila memori sudah rendah, model yang termuat dilepas dulu; `gc.collect()` di akhir episode bila model dipertahankan.

`src/neme_anima/_winenv.py`
- `enable_mem_pattern=False` pada semua sesi ONNX (aman untuk bentuk dinamis).
- `batch_bucket()` dan `pad_batch()`: batch dipadatkan ke ukuran 1, 2, 4, 8, 16 (maksimal 5 bentuk, bukan 16).
- `gpu_budget_gib()` untuk `doctor`.

`src/neme_anima/detect.py`, `tag.py`
- Batch YOLO dan WD14 diisi langsung ke array berukuran bucket (tanpa `np.stack` + `astype` yang membuat dua salinan 78 MiB); baris padding dibuang dari hasil.

`src/neme_anima/video.py`
- `MemoryError` tidak lagi dibungkus `VideoDecodeError`.

`src/neme_anima/cli.py` (`doctor`)
- Mencetak anggaran GPU (sesi x cap vs VRAM, merah bila > 85 %), memori sistem, ambang penjaga, dan pengingat mengatur Sysmem Fallback.

### Diubah

- Default `NEME_GPU_MEM_GB` 12 -> 6 (per sesi; 4 sesi = 24 GiB di RTX 5090 32 GiB). Bila batch YOLO tidak muat, ORT gagal dan detect otomatis turun ke satu frame per panggilan dengan peringatan.
- DoD Fase 1 "stabil di 20-24 GB per sesi" dicabut dan diganti anggaran total (lihat Master Plan Bagian 6 dan 8).
- Langkah "naikkan `NEME_GPU_MEM_GB` 12 -> 20 -> 24" di bagian Belum dilakukan Fase 1 TIDAK boleh dijalankan lagi.

### Verifikasi

- Seluruh tes lulus di sandbox Linux tanpa GPU dan tanpa bobot model, selain tes yang butuh unduhan Hugging Face (gagal sama di versi sebelum perubahan).
  Tes baru di `tests/test_perf.py`: bucket/pad, penjaga memori (RAM rendah, commit habis, tekanan lunak sekali, jejak ke disk, `GuardedProgress`),
  `VideoReaders.close`, antrean `_detect_parallel` terbatas dan dibatalkan saat gagal. Tes `test_phase1.py` disesuaikan (ukuran batch ber-bucket, toleransi skor 1e-5).
- Uji pola decord (Linux, 1080p): 4 putaran, RSS 0,3-0,8 GB tanpa tren naik, 8-bit dan 10-bit.

### Belum dilakukan (butuh PC target)

1. NVIDIA Control Panel > Manage 3D settings > Global > "CUDA - Sysmem Fallback Policy" = "Prefer No Sysmem Fallback". Dengan ini kelebihan VRAM
   menjadi error yang jelas, bukan RAM/SSD thrashing.
2. `neme-anima doctor` (cek anggaran GPU dan ambang memori), lalu ulangi 3 episode yang sama dengan `project extract`.
3. Kirim `~/.neme-anima/logs/memory_trace_*.log`, `neme-anima.log`, dan `output/perf_runs.jsonl`. Cara membaca jejak:
   - `commit_mb` proses naik linear terhadap jumlah frame di satu tahap dan `vram_mb` jauh di bawah total: kebocoran sisi host di tahap itu.
   - `vram_mb` mendekati total VRAM sementara `ram_free_mb` turun: VRAM tumpah ke RAM; turunkan `NEME_GPU_MEM_GB` atau `NEME_DETECT_BATCH`.
   - `commit_mb` turun kembali setelah awal episode berikutnya: model yang dilepas mengembalikan memori; arena sesi adalah sumbernya.
4. Bila penjaga menghentikan run, jangan naikkan ambang; kirim jejaknya.
5. Pengujian ulang Fase 1 (angka `project perf`, golden) baru sah setelah 3 episode selesai tanpa penjaga terpicu.

## [Belum dirilis] Fase 1: Perbaikan Cepat & Efisiensi GPU (basis: Fase 0)

Tujuan: menutup kebocoran performa yang terbaca dari baseline v4 tanpa mengubah arsitektur tahap.
Setiap perubahan punya saklar env sendiri supaya bisa di-A/B dengan `project perf`; nilai `1`/kosong = perilaku v4.

### Dasar keputusan (dari baseline di bawah, ep01-ep03, 1 karakter referensi)

| Tahap | Detik (3 ep) | Porsi | GPU busy | GPU idle | Core proses |
|---|---|---|---|---|---|
| scenes | 158 | 14 % | 0.2 % | 100 % | (proses anak) |
| detect | 526 | 48 % | 19.4 % | 19 % | 13.7 |
| identify | 382 | 35 % | 7.8 % | 64 % | 9.6 |
| track, tag, dedup, setup, ref_init | ~31 | 3 % | - | - | - |

- Rata-rata 366 s/episode; `models released in 3/3 runs` = model dimuat ulang tiap episode (CLI).
- Biaya muat ulang model per episode hanya `ref_init` ~0.7 s + `first_advance_s` ~2 s x 3 tahap = ~7 s (~2 %). Memperbaikinya
  benar tetapi kecil: ~77 s dari ~4400 s untuk 12 episode. Bagian besar ada di detect dan identify, yang CPU-bound
  (GPU hanya 8-19 % sibuk, 10-14 core terpakai).
- VRAM peak ep01 6.3 GB, ep02/ep03 10.7 GB (angka seluruh perangkat dari `nvidia-smi`). Dugaan, belum diuji: VRAM episode sebelumnya belum sepenuhnya kembali saat model "dilepas".
- Golden ep01: 706 label, hanya 9 positif (8 TP, 1 FN, 0 FP). Satu miss = recall turun 11 poin. Bandingkan TP/FP/FN, bukan hanya F1.

### Ditambahkan

`src/neme_anima/detect.py`
- `Detector.detect_frames(items)` / `detect_persons_batch(frames)`: YOLO person untuk banyak frame dalam satu panggilan ONNX.
  Preprocessing (resize PIL, `rgb_encode`), NMS, `iou=0.5` dan ambang skor memakai fungsi imgutils sendiri; yang berubah hanya
  `session.run` dengan tumpukan frame. Saklar: `NEME_DETECT_BATCH` (default 16, `1` = jalur v4 satu frame per panggilan, maks 64).
- Satu sesi YOLO dipakai bersama semua thread detect (`_get_shared`). imgutils 0.19 membuka sesi per thread
  (kunci cache memuat `threading.get_ident()`), jadi v4 dengan 4 worker detect memegang 4 sesi YOLO.
- Pengaman: model dengan dimensi batch tetap (1) dijalankan per frame; panggilan batch yang gagal diulang per frame;
  internal imgutils yang hilang (`ImportError`/`AttributeError`/`TypeError`/`KeyError`) mematikan batching dengan peringatan, run lanjut di jalur v4.
- `release_shared_sessions()`, dipanggil oleh `_release_pipeline_models`.
- Jalur wajah (`detect_faces`, default mati) tidak di-batch.

`src/neme_anima/identify.py`
- `extract_tracklet_features` + `TrackletFeatures`: decode frame sampel dan backbone CCIP dijalankan 1x per tracklet, dipakai semua karakter
  (v4: 1x per karakter). `Identifier.score_features` menghitung skor dari fitur itu; `score_tracklet(tracklet, video)` tetap ada sebagai pembungkus.
- `min_distances_to_refs`: satu panggilan jaringan metrik pada `[sampel..., referensi...]`, lalu baca blok sampel x referensi
  (v4: `ccip_difference` per pasangan = sampel x referensi panggilan kecil ke GPU). Urutan pasangan (sampel dulu, referensi kedua) sama dengan v4.
  Katup: `NEME_CCIP_PAIRWISE=1` kembali ke per-pasangan.
- `sample_positions`: indeks sampel yang sama dengan v4, dipakai bersama oleh pipeline.

`src/neme_anima/tag.py`
- `Tagger.tag_batch(images)`: satu forward WD14 untuk banyak gambar, memakai `_prepare_image_for_tagging` dan `_postprocess_embedding` imgutils.
  Saklar: `NEME_TAG_BATCH` (default 16, `1` = v4). Fallback per gambar bila model batch-tetap atau panggilan gagal.

`src/neme_anima/_winenv.py`
- `apply_ort_thread_env`: `NEME_ORT_INTRA_THREADS=N` membatasi pool thread intra-op tiap sesi GPU, `NEME_ORT_NO_SPIN=1` mematikan busy-wait.
  Mati secara default. Hipotesis, belum terbukti: detect memakai 13.7 core untuk ~50 frame/s karena beberapa sesi ORT masing-masing memutar thread.
  Hanya mengubah beban CPU, bukan hasil.

`cli.py`: `doctor` mencetak ukuran batch efektif dan memeriksa bahwa blok metrik CCIP sama dengan per-pasangan pada fitur acak (selisih maks <= 1e-4).

`tests/test_phase1.py` (23 tes, tanpa bobot/jaringan/GPU, 1 tes `gpu`): flag `release_models` CLI; CCIP 1x per tracklet dan skor sama dengan algoritma v4;
batch YOLO sama dengan per-frame (urutan, jumlah panggilan, 1 sesi untuk 4 thread, fallback batch-tetap/gagal/internal hilang);
batch WD14 sama dengan per-gambar; `_tag_parallel` (chunk, fallback, LLM aktif = 1 gambar per tugas, gambar rusak terisolasi); saklar env.

### Diubah

- `cli.py project extract`: `release_models=(i == episode terakhir)`. Satu `--video` tetap melepas model.
- `pipeline.py`: `_detect_parallel` memanggil `detector.detect_frames` per chunk (24 frame default, dipecah sesuai `NEME_DETECT_BATCH`).
  `_identify_parallel` melakukan prefetch frame sampel + frame tengah dalam satu `get_batch` (v4: frame tengah tracklet yang ditolak = seek tambahan).
  `_tag_parallel` memproses chunk; dengan LLM caption aktif chunk = 1 gambar agar panggilan LLM tetap paralel seperti v4.
  `_release_pipeline_models` juga melepas sesi YOLO bersama.
- `tests/test_identify_router.py`: tes memakai stub CCIP (tanpa bobot) dan menambal `score_features`/`extract_tracklet_features`
  (kontrak router berubah). Empat tes ini sekarang juga jalan tanpa jaringan.

### Tidak diubah (disengaja)

- (DIKOREKSI di Fase 1.1) `NEME_GPU_MEM_GB` adalah batas per sesi dan sesi bertambah; default sekarang 6. DoD 20-24 GB dicabut karena menembus VRAM total.
  Peak VRAM v4 10.7 GB di perangkat 32 GB: batas 12 GB belum terbukti menjadi penghambat.
- Tidak ada batching CCIP lintas tracklet. Alasan dari baseline: GPU 7.8 % sibuk di identify, jadi menggabungkan tracklet menambah kompleksitas
  tanpa menyentuh bottleneck (decode + preprocessing CPU). Layak dipertimbangkan lagi di Fase 5 bersama scheduler GPU pusat.
- Preprocessing YOLO tetap resize PIL (bukan `cv2.resize`): hasil piksel identik dengan v4. Kandidat percobaan terpisah bila detect masih CPU-bound.
- Worker, stride, ambang, ByteTrack, PNG level, struktur output, `pyproject.toml` (versi 1.4.0), dependensi: tidak berubah.

### Verifikasi

- Sandbox Linux tanpa GPU, Python 3.12, imgutils 0.19.0 asli (sesi ONNX diganti fake deterministik): `pytest` 543 lulus, 12 gagal.
  Semua 12 butuh bobot HuggingFace (11 sudah ada di baseline Fase 0 + `test_ccip_metric_block_equals_pairwise_calls` yang bertanda `gpu`).
- `ruff`: tidak ada temuan baru dibanding sebelum perubahan.
- Belum dijalankan di Windows/RTX 5090: semua yang menyentuh ONNX Runtime nyata. Khususnya dua asumsi tentang bobot asli:
  (1) ONNX YOLO person dan WD14 menerima batch > 1 (bila tidak, fallback otomatis dan Anda hanya tidak mendapat percepatan),
  (2) jaringan metrik CCIP menghitung tiap pasangan secara independen terhadap isi batch (dicek oleh `doctor` dan tes `gpu`).
- Batching bisa menggeser skor YOLO di digit ke-4 (kernel berbeda untuk batch > 1), sehingga deteksi sangat dekat ambang dapat berubah.
  Jangan berharap hasil bit-identik; yang dinilai adalah TP/FP/FN golden dan jumlah kept/rejected.

### Belum dilakukan (butuh PC target)

1. `uv run neme-anima doctor`: harus muncul `CCIP batched metric == per-pair` dan `batching: detect=16 tag=16`. Lalu `uv run pytest -m gpu tests/test_phase1.py`.
2. Ulangi 3 episode yang sama (`project extract <project>`), jalankan dua kali dan ambil yang kedua. Tempel `project perf` di sini.
   Harus terbaca `models released in 1/3 run(s)`.
3. `project golden <project> --video ep01 --labels golden_ep01.json`; bandingkan dengan baseline (TP 8, FP 0, FN 1, accuracy 0.9986).
4. A/B per saklar, satu per satu, dengan `project perf` (env tercatat di `perf_runs.jsonl`): `NEME_DETECT_BATCH` = 1, 8, 16, 32;
   `NEME_TAG_BATCH` = 1 vs 16; `NEME_ORT_INTRA_THREADS=2` dengan `NEME_ORT_NO_SPIN=1`. Yang dibaca: detik `detect`, `cores`, `GPU%`, VRAM.
5. (DICABUT di Fase 1.1) Jangan menaikkan `NEME_GPU_MEM_GB`; ia per sesi dan 4 sesi dikali nilainya harus jauh di bawah VRAM.

### TODO berikutnya

- Bila `detect` masih CPU-bound setelah A/B: percobaan `cv2.resize` untuk preprocessing YOLO (uji dengan golden), dan scene detection paralel dengan detect (Fase 5).
- Fase 2: `frame_rate = fps / frame_stride` (dengan tes), lalu ganti `sv.ByteTrack`. Jangan pasang paket `trackers`.

## [Belum dirilis] Fase 0: Baseline Profiling & Golden Dataset (basis: v4)

Tujuan: mengukur v4 apa adanya (waktu per tahap, CPU/GPU/VRAM, akurasi) sebelum Fase 1 mengubah perilaku.
Tidak ada perubahan hasil ekstraksi, urutan tahap, ambang, atau struktur output.

### Ditambahkan

`src/neme_anima/perf.py`
- `RunProfiler` + `ResourceSampler`: satu record JSON per run ke `<project>/output/perf_runs.jsonl`.
  Isi: wall, detik/items/items-per-detik/`first_advance_s` per tahap, `ref_init`, `paused_s`, `untracked_s`,
  CPU sistem %, core terpakai proses, GPU busy %, `gpu_idle_frac` (sampel < 10 %), VRAM peak, RSS peak,
  `release_models`, worker, env `NEME_*`, GPU/driver, jumlah scene/tracklet/kept/rejected, `gpu_degraded`.
- `ProfilingProgress`: pembungkus `PipelineProgress`. Batas tahap diambil dari panggilan `stage_*` yang sudah ada,
  jadi kode tahap tidak disentuh dan semua panggilan diteruskan ke progress asli (UI/WebSocket tetap jalan).
- `profile_run`, `phase`, `note`: context manager dan helper. `phase`/`note` no-op bila profiling mati atau progress bukan pembungkus.
- Sensor tanpa dependensi baru: `ctypes` (psapi, `GetSystemTimes`) di Windows, `/proc` di Linux, `nvidia-smi` lewat subprocess
  (tanpa jendela). `psutil` dan `torch.cuda.mem_get_info` sengaja tidak dipakai: yang pertama dependensi baru, yang kedua
  membuat konteks CUDA di proses ini dan ikut menggeser angka VRAM.
- `load_runs`, `select_session`, `session_summary`: agregasi sesi (satu proses = satu sesi; rata-rata berbobot durasi tahap).
- Benchmark golden: `collect_predictions` (kept = file ada di `kept/`, rejected = file ada di `rejected/`, sama seperti listing UI),
  `export_golden_template`, `evaluate_golden`. Kecocokan label: selisih frame <= `tolerance_frames` (24) dan IoU bbox >= `min_iou` (0.3).
  Metrik: TP/FP/FN, precision, recall, F1 per karakter, macro F1, accuracy, confusion, `negatives_clean`, `unlabeled_kept`.
- Env baru: `NEME_PROFILE` (`0` = mati), `NEME_PROFILE_INTERVAL` (default 1.0 s, min 0.2 s).

`src/neme_anima/cli.py`
- `project perf <dir> [--last N]`: tabel per run dan per tahap untuk sesi terakhir.
- `project golden <dir> --video <stem> (--export out.json | --labels in.json)`: ekspor template label atau hitung skor.

`tests/test_perf.py` (9 tes baru, file lama diperluas): profiler (tahap, fase, status ok/failed/cancelled, pause, flag mati),
agregasi sesi, metrik golden, round-trip template, `collect_predictions`, CLI `perf` dan `golden`,
`run_extract` tetap memanggil `stage_fail` pada progress asli saat gagal.

### Diubah

`src/neme_anima/pipeline.py` (hanya instrumentasi)
- `run_extract` dan `run_rerun` dibungkus `profile_run`; alur `try/except` dan `stage_fail` tetap sama.
- `note(...)` di `_run_extract_inner`/`_run_rerun_inner`: video_stem, worker, frame/fps video, jumlah scene, stride, frame dipindai, tracklet, refs.
  `video_stem` dicatat lewat `note` (bukan argumen) agar `source_idx` tidak valid tetap gagal di tempat dan cara yang sama seperti sebelumnya.
- `phase(progress, "ref_init")` membungkus pembuatan `MultiCharacterRouter` (muat CCIP + encode referensi), yang sebelumnya tidak masuk tahap mana pun.
- `_gpu_warnings` mencatat `gpu_degraded`.

Dokumen: `README.md` (perintah dan `perf_runs.jsonl`), `docs/PERFORMANCE.md` (prosedur baseline dan golden, batas angka),
`docs/ANALISIS_DAN_ROADMAP.md` (env, status fase, TODO).

### Tidak diubah (disengaja)

- `release_models`, jumlah worker, stride, `NEME_GPU_MEM_GB`, ByteTrack, PNG level: baseline harus mencerminkan v4.
- Tidak ada dependensi baru, tidak ada file atau folder baru di repo selain file ini. `pyproject.toml` tidak diubah (versi tetap 1.4.0).
- Komentar kode tidak ditambahkan.

### Verifikasi

- Sandbox Linux tanpa GPU: `pytest` 509 lulus. 19 gagal + 1 error sama persis dengan sebelum perubahan
  (`imgutils`/`supervision` tidak terpasang di sandbox, bukan terkait perubahan ini).
- `ruff`: tidak ada temuan baru selain `B008` pada perintah Typer baru (gaya yang sama dengan perintah lama).
- Belum dijalankan di Windows/RTX 5090: jalur `psapi`, `GetSystemTimes`, dan `nvidia-smi`. Cek sekali:
  `uv run python -c "from neme_anima import perf; print(perf._rss_mb(), perf._system_cpu_times(), perf._gpu_sample())"`
  (ketiganya harus bukan 0/None).

### Temuan audit kode (mengoreksi sebagian master plan)

1. Master plan menyebut model dimuat ulang 12 kali karena `release_models=False` tidak dipakai. Benar hanya untuk CLI `project extract`.
   `server/app.py` sudah memakai `queue.is_last_for_folder`, jadi job UI dalam satu folder tidak memuat ulang model. Besarnya masalah
   di jalur UI harus dibaca dari baseline (VRAM turun antar run = model dilepas), bukan diasumsikan.
2. Klaim CCIP diulang per karakter terbukti: `route_tracklet` memanggil `score_tracklet` per karakter, tiap kali menjalankan
   `ccip_batch_extract_features` pada crop yang sama.
3. `frame_rate` ByteTrack = `round(vid.fps)` tanpa dibagi `frame_stride` (default 4): `track_buffer` terhitung 4x terlalu panjang.
4. YOLO dimuat saat chunk pertama tahap `detect` dan WD14 saat frame pertama tahap `tag`; biayanya terbaca di `first_advance_s`, CCIP di `ref_init`.

### Belum dilakukan (butuh PC target)

- Angka baseline v4: 1 episode dan 12 episode (tempel dua tabel `project perf` di sini). Terisi di bawah: 1 episode (ep01) dan 3 episode (ep01-ep03),
  bukan 12; 3 episode dianggap cukup mewakili kasus multi-episode.
                                            session 3abfb17e · 1 run(s)
┏━━━━━━━┳━━━━━━━┳━━━━━━━━━━┳━━━━━━━┳━━━━━━━━┳━━━━━━━━┳━━━━━━━┳━━━━━━━━━━┳━━━━━━━┳━━━━━┳━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━┓
┃ video ┃  wall ┃ ref_init ┃ setup ┃ scenes ┃ detect ┃ track ┃ identify ┃ dedup ┃ tag ┃ untracked ┃ VRAM MB ┃ GPU% ┃
┡━━━━━━━╇━━━━━━━╇━━━━━━━━━━╇━━━━━━━╇━━━━━━━━╇━━━━━━━━╇━━━━━━━╇━━━━━━━━━━╇━━━━━━━╇━━━━━╇━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━┩
│ ep01  │ 353.4 │      5.6 │   0.4 │   55.4 │  170.5 │   3.1 │    115.8 │   0.1 │ 2.3 │       0.3 │    6616 │ 12.9 │
└───────┴───────┴──────────┴───────┴────────┴────────┴───────┴──────────┴───────┴─────┴───────────┴─────────┴──────┘
                              per stage (all runs)
┏━━━━━━━━━━┳━━━━━━━┳━━━━━━━┳━━━━━━━┳━━━━━━┳━━━━━━┳━━━━━━┳━━━━━━━┳━━━━━━┳━━━━━━━┓
┃ stage    ┃   sec ┃  it/s ┃ 1st s ┃ GPU% ┃ idle ┃ CPU% ┃ cores ┃ VRAM ┃   RSS ┃
┡━━━━━━━━━━╇━━━━━━━╇━━━━━━━╇━━━━━━━╇━━━━━━╇━━━━━━╇━━━━━━╇━━━━━━━╇━━━━━━╇━━━━━━━┩
│ setup    │   0.4 │     - │     - │    - │    - │    - │     - │    - │     - │
│ scenes   │  55.4 │     - │     - │  0.2 │ 100% │ 73.5 │  0.02 │ 1157 │   330 │
│ detect   │ 170.5 │ 54.15 │   2.3 │ 21.4 │   9% │ 74.9 │ 12.71 │ 3384 │ 35096 │
│ track    │   3.1 │     - │     - │  0.0 │ 100% │ 13.8 │  1.01 │ 3384 │  2039 │
│ identify │ 115.8 │  6.09 │   1.9 │  7.6 │  64% │ 63.5 │ 10.60 │ 4608 │  9285 │
│ dedup    │   0.1 │ 64.29 │   0.1 │    - │    - │    - │     - │    - │     - │
│ tag      │   2.3 │  3.49 │   2.1 │  0.3 │ 100% │ 29.7 │  3.99 │ 6616 │  3376 │
└──────────┴───────┴───────┴───────┴──────┴──────┴──────┴───────┴──────┴───────┘
wall 353.4s · paused 0.0s · ref_init 5.6s · untracked 0.3s · models released in 1/1 run(s)
                                            session 8b8c3f38 · 3 run(s)
┏━━━━━━━┳━━━━━━━┳━━━━━━━━━━┳━━━━━━━┳━━━━━━━━┳━━━━━━━━┳━━━━━━━┳━━━━━━━━━━┳━━━━━━━┳━━━━━┳━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━┓
┃ video ┃  wall ┃ ref_init ┃ setup ┃ scenes ┃ detect ┃ track ┃ identify ┃ dedup ┃ tag ┃ untracked ┃ VRAM MB ┃ GPU% ┃
┡━━━━━━━╇━━━━━━━╇━━━━━━━━━━╇━━━━━━━╇━━━━━━━━╇━━━━━━━━╇━━━━━━━╇━━━━━━━━━━╇━━━━━━━╇━━━━━╇━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━┩
│ ep01  │ 344.3 │      4.8 │   0.3 │   54.6 │  153.7 │   2.9 │    125.0 │   0.1 │ 2.5 │       0.3 │    6258 │ 13.6 │
│ ep02  │ 402.4 │      0.7 │   0.5 │   51.6 │  223.1 │   3.0 │    117.3 │   1.5 │ 2.8 │       1.8 │   10729 │ 11.3 │
│ ep03  │ 350.8 │      0.8 │   0.6 │   52.2 │  149.2 │   3.1 │    140.0 │   1.5 │ 3.0 │       0.5 │   10749 │ 12.6 │
└───────┴───────┴──────────┴───────┴────────┴────────┴───────┴──────────┴───────┴─────┴───────────┴─────────┴──────┘
                              per stage (all runs)
┏━━━━━━━━━━┳━━━━━━━┳━━━━━━━┳━━━━━━━┳━━━━━━┳━━━━━━┳━━━━━━┳━━━━━━━┳━━━━━━━┳━━━━━━━┓
┃ stage    ┃   sec ┃  it/s ┃ 1st s ┃ GPU% ┃ idle ┃ CPU% ┃ cores ┃  VRAM ┃   RSS ┃
┡━━━━━━━━━━╇━━━━━━━╇━━━━━━━╇━━━━━━━╇━━━━━━╇━━━━━━╇━━━━━━╇━━━━━━━╇━━━━━━━╇━━━━━━━┩
│ setup    │   1.4 │     - │     - │    - │    - │    - │     - │     - │     - │
│ scenes   │ 158.4 │     - │     - │  0.2 │ 100% │ 70.9 │  0.02 │  1430 │  1898 │
│ detect   │ 526.0 │ 50.45 │   1.9 │ 19.4 │  19% │ 81.4 │ 13.68 │  3194 │ 76169 │
│ track    │   9.1 │     - │     - │  0.3 │ 100% │ 15.8 │  0.98 │  3176 │  2034 │
│ identify │ 382.4 │  5.00 │   2.5 │  7.8 │  64% │ 57.6 │  9.60 │  4400 │ 11056 │
│ dedup    │   3.1 │ 74.84 │   1.0 │ 99.5 │   0% │ 25.1 │  3.08 │  8737 │  1274 │
│ tag      │   8.3 │ 16.35 │   1.8 │ 24.9 │  62% │ 25.4 │  3.20 │ 10749 │  3369 │
└──────────┴───────┴───────┴───────┴──────┴──────┴──────┴───────┴───────┴───────┘
wall 1097.5s · paused 0.0s · ref_init 6.3s · untracked 2.6s · models released in 3/3 run(s)
- 1 episode berlabel (golden) dan skor v4. Definition of Done Fase 0 baru terpenuhi setelah dua hal ini ada.
  golden · ep01 · labels=706 · accuracy=0.9986 · macro
                        F1=0.9412
┏━━━━━━━━━━━┳━━━━┳━━━━┳━━━━┳━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━┓
┃ character ┃ TP ┃ FP ┃ FN ┃ precision ┃ recall ┃    F1 ┃
┡━━━━━━━━━━━╇━━━━╇━━━━╇━━━━╇━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━┩
│ default   │  8 │  0 │  1 │     1.000 │  0.889 │ 0.941 │
└───────────┴────┴────┴────┴───────────┴────────┴───────┘
negatives clean: 697/697 · unlabeled kept: 0 · confusion: {'default->none': 1}
{"video_stem": "ep01", "labels": 706, "accuracy": 0.9986, "negatives": 697, "negatives_clean": 697, "macro_f1": 0.9412, "characters": {"default": {"tp": 8, "fp": 0, "fn": 1, "precision": 1.0, "recall": 0.8888888888888888, "f1": 0.9411764705882353}}, "confusion": {"default->none": 1}, "unlabeled_kept": 0, "kept": 8, "rejected": 698}
- Catatan: template golden hanya berisi hasil v4, jadi kemunculan yang terlewat sepenuhnya harus ditambahkan manual.

### TODO versi berikutnya

1. Baseline dan golden di atas.
2. Fase 1: `release_models=False` kecuali episode terakhir di CLI; CCIP satu kali per crop untuk semua karakter; batching YOLO/CCIP/WD14;
   `NEME_GPU_MEM_GB` dinaikkan bertahap sambil memantau VRAM peak.
3. Fase 2: `frame_rate = fps / frame_stride` (dengan tes), lalu ganti wrapper `sv.ByteTrack`. Jangan pasang paket `trackers` (butuh numpy>=2, bentrok dengan `dghs-imgutils`).
4. Fase 3 sampai 6 sesuai master plan; tiap fase dibandingkan dengan baseline memakai `project perf` dan `project golden`.
