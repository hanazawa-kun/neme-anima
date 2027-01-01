# Neme-Anima

Neme-Anima membantu menyiapkan dataset gambar karakter anime untuk pelatihan LoRA. Masukkan video dan gambar referensi, ekstrak potongan gambar karakter, periksa hasilnya di browser, lalu unduh pasangan gambar dan caption untuk trainer eksternal seperti kohya-ss, OneTrainer, atau sd-scripts.

Repo: [hanazawa-kun/neme-anima](https://github.com/hanazawa-kun/neme-anima) · [Laporkan masalah](https://github.com/hanazawa-kun/neme-anima/issues) · [Riwayat perubahan](CHANGELOG.md)

Tab yang aktif pada checkout ini adalah **Sources**, **Frames**, dan **Settings**. Beberapa berkas Training lama masih ada di repo, tetapi tab dan API Training tidak diaktifkan. Gunakan **Export** untuk membawa dataset ke trainer eksternal.

<p align="center"><img src="docs/chie.png" alt="Contoh hasil LoRA karakter Chie pada Anima" width="50%"></p>

## Isi panduan

1. [Instal dan jalankan](#instal-dan-jalankan)
2. [Proyek pertama](#proyek-pertama)
3. [Crop manual](#crop-manual)
4. [Pengaturan proyek dan default](#pengaturan-proyek-dan-default)
5. [Lokasi data](#lokasi-data)
6. [Perintah terminal](#perintah-terminal)
7. [Pemecahan masalah](#pemecahan-masalah)
8. [Pengembangan dan pengujian](#pengembangan-dan-pengujian)

## Instal dan jalankan

### Windows: cara yang disarankan

- Gunakan Windows 64-bit, Git, koneksi internet, dan `winget` (dari **App Installer**) jika tool pendukung belum terpasang. Installer memasang Visual C++ Redistributable x64, `uv`, Node.js LTS, dan FFmpeg.
- Untuk ekstraksi dan tagging, siapkan GPU NVIDIA dengan driver yang mendukung **CUDA 13** (installer memeriksa seri driver 580 atau lebih baru). PyTorch dan ONNX Runtime GPU dipasang lewat `uv`; CUDA Toolkit terpisah tidak diperlukan untuk instalasi ini.
- Repo menggunakan Python 3.11 melalui `.python-version` dan menerima Python 3.11–3.12. Siapkan ruang untuk paket GPU, bobot model yang diunduh saat diperlukan, dan hasil ekstraksi. Hasil PNG full frame bisa jauh lebih besar daripada crop.

Buka **PowerShell** atau **Command Prompt** di folder tempat Anda menyimpan aplikasi:

```powershell
git clone https://github.com/hanazawa-kun/neme-anima.git
cd neme-anima
.\install_and_run.bat
```

Anda juga bisa mengunduh ZIP dari GitHub, mengekstraknya, lalu menjalankan `install_and_run.bat` dari Explorer. Jika path terlalu panjang, pindahkan folder aplikasi ke lokasi pendek seperti `C:\neme-anima`.

Installer menyiapkan `.venv`, menjalankan pemeriksaan `doctor`, membangun antarmuka web, dan mengunduh daftar tag untuk autocomplete. Saat selesai, antarmuka dibuka di **http://127.0.0.1:9999**. Biarkan terminal terbuka selama memakai aplikasi. Pada pemakaian berikutnya jalankan `.\start.bat`. Untuk memperbarui clone Git, hentikan server, jalankan `git pull`, lalu jalankan installer lagi agar dependensi dan antarmuka ikut diperbarui.

Jika hanya ingin memasang aplikasi, pakai `.\install_and_run.bat -NoLaunch`. Tambahkan `-SkipTags` untuk melewati unduhan daftar tag; daftar ini bisa diunduh kemudian dengan `uv run --no-sync neme-anima tags fetch`.

### Instalasi manual

Jika `uv`, Node.js/npm, FFmpeg (`ffmpeg` dan `ffprobe`), dan driver NVIDIA sudah tersedia, jalankan dari root repo:

```powershell
uv sync --locked --group gpu
cd frontend
npm.cmd ci
npm.cmd run build
cd ..
uv run --no-sync neme-anima doctor
uv run --no-sync neme-anima tags fetch
uv run --no-sync neme-anima ui
```

Di Bash, ganti `npm.cmd` dengan `npm`. Build menulis aset ke `src/neme_anima/server/static/`, yang disajikan oleh FastAPI. Jika menggunakan Linux, instalasi manual menghindari langkah lama di [`install_and_run.sh`](install_and_run.sh), yang juga menyiapkan diffusion-pipe dan bobot Training walaupun Training tidak aktif di aplikasi ini.

## Proyek pertama

### 1. Buat proyek dan tambahkan sumber

1. Klik **+ → New project**. Masukkan nama dan path absolut ke **folder yang belum ada**, misalnya `D:\neme-projects\megumin`, di luar folder aplikasi. **Open existing** dipakai untuk membuka folder yang sudah memiliki `project.json`.
2. Buka **Sources → Add videos from folder…** dan tempel path folder video. Berkas seperti MKV, MP4, dan WebM dibaca dari lokasi asalnya. Untuk menambahkan video yang baru masuk ke folder yang sama, klik **Reimport**. Pakai nama dasar yang berbeda untuk setiap video dalam satu proyek, karena cache dan hasil menggunakan nama video tanpa ekstensi.
3. Pilih karakter, lalu unggah gambar melalui **Drop reference images here**. Referensi dipakai sebagai contoh identitas karakter dan disalin ke dalam proyek. Untuk proyek multi-karakter, pilih masing-masing karakter sebelum mengunggah referensinya. Referensi dapat dikecualikan per video.
4. Opsional: buka editor segmen dari baris video jika hanya ingin memproses rentang waktu tertentu. Tanpa segmen khusus, seluruh video diproses.

![Tab Sources](docs/neme-anima_extract.png)

### 2. Ekstrak dan periksa hasil

Klik **Extract** pada satu video pendek dulu. Pipeline mencari batas adegan (PySceneDetect), mendeteksi orang (YOLO), menghubungkan deteksi antar-frame menjadi *tracklet* (ByteTrack), lalu mencocokkannya dengan referensi (CCIP). Pipeline memilih frame, membuat crop otomatis dengan latar asli (sisi terpanjang 1024 piksel secara bawaan), lalu menyaring duplikat yang berdekatan sebelum tagging WD14.

Dengan **Pause before tagging** (bawaan: ON), antrean web berhenti setelah hasil tersimpan. Buka **Frames**, buang gambar yang tidak diperlukan, lalu klik tombol kuning **Paused — resume** pada panel progres video. Tanpa referensi aktif, hasil tidak masuk ke **Matched**; deteksi yang lolos pemeriksaan kualitas dapat dipakai untuk pengelompokan karakter lewat `project cluster`. Biarkan **Auto-delete rejected frames** OFF jika hasil tak cocok itu masih ingin diperiksa atau dikelompokkan.

| Tombol | Kapan dipakai |
| --- | --- |
| **Extract** | Pemindaian pertama, run terputus, atau setelah mengubah segmen, decoder, atau pengaturan Scene/Detection/Tracking. Ini membangun ulang cache pemindaian. |
| **Re-process** | Setelah mengubah referensi, ambang identifikasi, pemilihan frame, crop otomatis, dedup, atau tagging. Ini memakai ulang hasil pemindaian. Jika cache berstatus *stale*, jalankan **Extract** agar perubahan yang memengaruhi pemindaian ikut diterapkan. |
| **Extract pending** | Memproses batch video baru, belum tuntas, atau perlu pemindaian ulang. **Re-process all** memakai cache video yang sudah diproses. **Extract all from scratch** memindai ulang semua video yang memenuhi syarat. |

**Perhatian:** Extract dan Re-process dapat menghapus dan membangun ulang frame terpilih beserta caption atau crop manual dari run sebelumnya. Baca konfirmasi pada Web UI dan ekspor hasil yang sudah dikurasi sebelum menjalankan ulang.

### 3. Kurasi dan ekspor

| Tampilan | Isi dan tindakan |
| --- | --- |
| **Matched** | Frame yang cocok dengan karakter referensi, serta gambar yang ditambahkan ke dataset. Gunakan filter karakter, sumber, atau tag. Buka gambar untuk mengedit tag dan deskripsi, atau seret gambar dari komputer untuk menambahkannya. Frame dapat dipindahkan atau ditambahkan ke karakter lain. |
| **Discovered** | Deteksi tak cocok yang dikelompokkan oleh `project cluster`. Tinjau **Not clustered**, beri nama, gabungkan, atau pindahkan anggota cluster. |
| **Low quality** | Deteksi tak cocok yang gagal pemeriksaan kualitas, misalnya kotaknya terlalu kecil atau rasio gambarnya terlalu ekstrem. Tinjau hasil sebelum menghapusnya. |

- **Full frame** memperlihatkan frame video asal dan kotak deteksinya jika gambar utuh tersedia. Tombol ini tersedia pada pratinjau dan bukan mode crop manual.
- Di grid **Matched**, klik gambar untuk membuka pratinjau; gunakan Shift-klik untuk rentang, Ctrl-klik untuk memilih beberapa, `A` untuk semua, dan `Esc` untuk membatalkan pilihan. **`D` meminta konfirmasi penghapusan**. Tekan `?` untuk melihat pintasan.
- **Tag** menjalankan WD14 pada pilihan. **Describe** membuat ulang deskripsi jika model LLM sudah dipilih. Gunakan **Regex** untuk ganti tag massal dengan pratinjau.
- Pilih gambar, lalu klik **Export** untuk mengunduh ZIP. Setiap contoh berisi `.png` dan `.txt` dengan nama dasar sama. Baris pertama `.txt` berisi tag Danbooru dipisahkan koma; baris kedua, jika ada, berisi deskripsi. Ekstrak ZIP dan arahkan trainer eksternal ke folder hasilnya.

![Tab Frames](docs/neme-anima_frames.png)

## Crop manual

**Default: OFF**, termasuk untuk proyek lama yang belum pernah menyimpan opsi ini.

1. Buka **Settings → Workflow → Manual crop**, nyalakan sakelar, lalu klik **Save**.
2. Di **Frames → Matched**, buka gambar. Geser kotak atau tarik pegangannya. Agar dapat disimpan dari UI, sisi terpendek harus minimal 512 piksel dan rasio lebar:tinggi harus 0,5–2,0.
3. Setelah kotak berubah, klik tombol **Save crop** (ikon centang) atau tekan `Enter`. Crop disimpan sebagai `<nama>_crop.png` dengan koordinat di `<nama>.crop.json`. Crop ulang mengganti hasil untuk gambar itu. PNG dasar dan caption tetap disimpan; grid dan ekspor memakai piksel crop bila hasilnya tersedia.

Matikan sakelar dan klik **Save** untuk menonaktifkan editor serta penyimpanan crop baru. Crop lama tetap tersedia. Sakelar ini mengatur **crop manual**; ukuran dan padding crop otomatis saat ekstraksi tetap diatur di bagian **Crop** pada Settings.

## Pengaturan proyek dan default

### Menyimpan pengaturan proyek yang sedang dibuka

Ubah nilai di **Settings**, lalu klik **Save** sampai status berubah dari **Unsaved changes** menjadi **All changes saved**. Nilai tersimpan di `project.json` dan dimuat kembali setelah aplikasi dimulai ulang. Aplikasi meminta konfirmasi jika Anda mencoba berpindah tab atau proyek dengan perubahan yang belum disimpan.

Field ambang yang kosong memakai nilai bawaan aplikasi, yang ditampilkan sebagai teks petunjuk. **Reset** mengosongkan override untuk satu bagian; **Reset thresholds** mengosongkan semua override di proyek ini. Klik **Save** agar reset berlaku. Untuk melihat nilai bawaan lengkap, buka [`config.py`](src/neme_anima/config.py).

### Memakai pengaturan yang sama di proyek baru

1. Dari proyek yang parameternya sudah cocok, klik **Save**.
2. Klik **Use saved thresholds as defaults** pada bagian **Threshold defaults for new projects**.
3. Proyek baru yang dibuat lewat UI atau `project create` akan menerima salinan override ambang dan blacklist tag. Salinan berlaku pada instalasi yang memakai direktori state yang sama. Nama, sumber, referensi, sakelar Workflow, dan konfigurasi LLM tetap per proyek.
4. **Clear custom defaults** membuat proyek berikutnya kembali memakai nilai bawaan. Proyek yang sudah dibuat atau didaftarkan lewat **Open existing** tetap memakai pengaturannya sendiri.

Pengaturan yang ditetapkan sebagai default ikut disalin apa adanya. Contohnya, menonaktifkan `dedup.move_to_rejected` berarti duplikat dapat langsung dihapus pada proyek baru juga. Uji nilai ambang pada satu video terlebih dahulu sebelum menggunakannya sebagai default.

### Opsi lain di Settings

- **Pause before tagging** (ON): beri waktu untuk meninjau frame sebelum WD14 pada antrean web.
- **Auto-delete rejected frames** (OFF): hapus hasil di `output/rejected/` setelah video selesai; `review/low_quality/` terpisah.
- **Tag autocomplete** (ON): saran dari daftar Danbooru. **Blacklist tags** menyaring tag yang ditulis pada tagging berikutnya. Caption lama tidak diedit otomatis.
- **LLM image description** (OFF): masukkan URL server visi kompatibel OpenAI, misalnya `http://localhost:1234` untuk LM Studio. Klik **Discover models**, pilih model visi, aktifkan **Enable LLM tagging**, lalu **Save**. Jika memakai endpoint jarak jauh, gambar dikirim ke layanan tersebut. API key disimpan di `project.json`; jangan sertakan berkas itu tanpa menghapus kredensial saat berbagi proyek.

## Lokasi data

```text
megumin/
├── project.json                # video, referensi, karakter, dan pengaturan yang disimpan
├── refs/                       # salinan gambar referensi untuk proyek
├── database/
│   ├── project.sqlite          # indeks frame/deteksi dan data kurasi cluster
│   ├── clusters.json           # jurnal cluster; dipakai oleh cluster-restore
│   └── features/               # fitur CCIP per video jika tersedia
└── output/
    ├── kept/                   # frame dataset, caption .txt, dan crop manual jika ada
    ├── rejected/               # deteksi tak cocok dan duplikat yang dipertahankan
    ├── review/low_quality/     # deteksi tak cocok yang gagal pemeriksaan kualitas
    ├── full_frames/<video>/    # frame video utuh yang disimpan
    ├── discovered/             # hasil pengelompokan yang ditulis ke folder
    ├── cache/<video>/          # hasil scan dan penanda status ekstraksi
    ├── metadata.jsonl          # metadata hasil pemrosesan
    └── perf_runs.jsonl         # pengukuran performa per run
```

Subfolder tertentu baru dibuat setelah fiturnya digunakan. Untuk mengatur penyimpanan frame utuh, ubah `thresholds_overrides.output.full_frames` di `project.json` saat proyek tidak sedang diproses: `selected` (bawaan) menyimpan frame utuh untuk hasil terpilih, `kept` hanya untuk hasil yang cocok, dan `off` mematikan ekspor frame utuh. Untuk cadangan, simpan folder proyek dan video sumber yang masih diperlukan.

State lokal berada di `%USERPROFILE%\.neme-anima\` pada Windows atau `~/.neme-anima/` pada Linux. Di sana ada `db.sqlite` (daftar proyek dan default ambang untuk proyek baru), daftar tag, serta `logs/`. `NEME_STATE_DIR` mengubah lokasi state; gunakan nilai yang sama untuk CLI dan server agar keduanya melihat proyek dan default yang sama.

## Perintah terminal

Jalankan dari root repo setelah instalasi. Path di bawah hanya contoh; sesuaikan dengan komputer Anda.

```powershell
uv run --no-sync neme-anima project create "D:\neme-projects\megumin" --name "Megumin"
uv run --no-sync neme-anima project add-ref "D:\neme-projects\megumin" "D:\refs\portrait.png"
uv run --no-sync neme-anima project add-video "D:\neme-projects\megumin" "D:\videos\ep01.mkv"
uv run --no-sync neme-anima project extract "D:\neme-projects\megumin" --video ep01
uv run --no-sync neme-anima project rerun "D:\neme-projects\megumin" --video ep01
```

`--video` memakai nama berkas tanpa ekstensi. `extract` tanpa `--video` memproses semua sumber; `rerun` membutuhkan `--video` dan cache. CLI tidak menunggu tombol **Paused — resume** dari Web UI.

| Perintah setelah `neme-anima` | Kegunaan |
| --- | --- |
| `project list` / `project register <folder>` | Lihat daftar proyek lokal atau daftarkan folder dengan `project.json`. Nama folder menjadi slug; dua folder yang masih aktif tidak boleh memiliki slug yang sama. |
| `project move <folder-lama> <folder-baru>` | Pindah proyek dan perbarui path internal. Dalam satu drive folder dipindahkan; lintas drive folder disalin dan folder asli dipertahankan. |
| `project cluster <folder>` | Usulkan kelompok dari deteksi tak cocok. Untuk menimpa kelompok yang telah diberi nama atau digabung, gunakan `--discard-edits`; cadangan dibuat sebelum perubahan. |
| `project cluster-sync`, `cluster-restore`, `cluster-undo` | Sinkronkan folder hasil, pulihkan jurnal `clusters.json`, atau batalkan edit cluster. Masing-masing menerima path folder proyek. |
| `project db-rebuild`, `quality-report`, `quality-calibrate` | Bangun ulang indeks, lihat distribusi ketajaman, atau buat lembar kontak HTML. Masing-masing menerima path folder proyek. |
| `project perf`, `project golden` | Baca profil performa dan bandingkan akurasi dengan label manual. Contohnya ada di [panduan performa](docs/PERFORMANCE.md). |

Gunakan `uv run --no-sync neme-anima --help`, `project --help`, atau `project <perintah> --help` untuk melihat argumen lengkap. Analisis debug dan pengukuran fase lama tersedia di [catatan roadmap](docs/ANALISIS_DAN_ROADMAP.md).

## Pemecahan masalah

| Gejala | Langkah awal |
| --- | --- |
| Browser tidak terbuka atau port 9999 dipakai | Buka `http://127.0.0.1:9999` secara manual, atau jalankan `.\start.bat --port 10000` dan buka port tersebut. |
| Halaman kosong atau UI lama masih tampil | Hentikan server, jalankan ulang installer atau `npm.cmd run build` dari `frontend/`, lalu mulai server dan muat ulang halaman. |
| `ffmpeg` tidak ditemukan atau video dengan spasi sulit ditambahkan | Untuk FFmpeg, buka terminal baru atau atur `NEME_FFMPEG_DIR` ke folder kedua executable. Untuk video, tempel path filesystem seperti `D:\Videos\Episode 01.mkv` daripada URL `file://`. |
| Error CUDA, ONNX Runtime, atau PyArrow | Jalankan `.\doctor.bat`. Cek diagnosis driver, VC++ runtime, provider CUDA, dan NumPy/PyArrow. Installer Windows mencoba memperbaiki runtime CUDA dan konflik dependensi yang dikenali. |
| Job lama berhenti atau batch tidak lanjut | Periksa tombol **Paused — resume** dan status antrean. Untuk job gagal, lihat terminal dan `logs/neme-anima.log` di direktori state. Status *interrupted* menandai run yang belum selesai. |
| Daftar tag kosong | Jalankan `uv run --no-sync neme-anima tags fetch`, lalu muat ulang halaman. |

Decoder bawaan adalah **OpenCV**. Untuk menguji Decord, jalankan `uv run --no-sync neme-anima project extract <folder> --decoder decord` (`rerun` dan `ui` juga mendukung opsi ini). Untuk satu sesi PowerShell, gunakan `$env:NEME_DECODER = "decord"`. Bila decoder gagal membuka video atau membaca frame, aplikasi mencoba decoder lain sekali dan mencatatnya ke log. `NEME_DECODER_FALLBACK=0` menonaktifkan fallback. Setelah mengganti decoder, gunakan **Extract** untuk membuat ulang cache pemindaian.

## Pengembangan dan pengujian

Pemeriksaan terfokus di bawah bisa dijalankan tanpa bobot model atau GPU:

```powershell
uv sync --locked --group dev
uv run --no-sync pytest tests/server/test_api_projects.py tests/server/test_api_frames.py tests/test_cli_registry.py
cd frontend
npm.cmd ci
npm.cmd test
npm.cmd run build
```

Konfigurasi CI ada di [`.github/workflows/ci.yml`](.github/workflows/ci.yml). Suite Python penuh dan `npx.cmd svelte-check --tsconfig ./tsconfig.json` masih melaporkan kegagalan dari kode/tes Training lama; beberapa pengujian ekstraksi juga memerlukan dependensi grup `gpu` dan bobot model.

Lisensi: [MIT](LICENSE).
