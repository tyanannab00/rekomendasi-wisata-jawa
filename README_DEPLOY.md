# Deploy gratis ke Streamlit Community Cloud

Hasil: URL tetap seperti https://nama-pilihanmu.streamlit.app (tidak berubah-ubah seperti ngrok).
Folder ini sudah diuji: 56 unit test lulus, aplikasi jalan dengan struktur folder ini, dan bila model embedding gagal diunduh aplikasi tetap jalan (pencocokan kata kunci saja).

## Isi folder
- app/ : kode aplikasi (tanpa .env, tanpa venv, tanpa folder backup, tanpa model)
- dataset primer/, dataset osm/ : data yang dibaca aplikasi
- app/.streamlit/secrets.toml.example : template secrets (isi key asli hanya di dashboard Streamlit)
- Model embedding (135 MB) tidak ikut karena GitHub membatasi 100 MB per file. Model diunduh otomatis saat server pertama kali jalan.

## Langkah
1. Buat repo baru di GitHub, misalnya `rekomendasi-wisata-jawa` (public paling mudah, private juga bisa).
2. Dari terminal Mac:
   ```
   cd "~/Documents/Paper Tugas Akhir/deploy_streamlit"
   git init && git add . && git commit -m "deploy streamlit"
   git branch -M main
   git remote add origin https://github.com/USERNAME/rekomendasi-wisata-jawa.git
   git push -u origin main
   ```
   Sebelum push, cek `git status` tidak memuat .env atau secrets.toml.
3. Buka https://share.streamlit.io, login dengan GitHub, klik Create app, pilih "Deploy a public app from GitHub".
4. Isi: Repository = repo tadi, Branch = main, Main file path = `app/streamlit_app.py`, App URL = nama pilihanmu.
5. Klik Advanced settings: Python 3.11. Di kolom Secrets, tempel isi secrets.toml.example lalu ganti dengan key asli dari .env.
6. Klik Deploy. Start pertama sekitar 3 sampai 5 menit (install library + unduh model).

## Catatan
- Aplikasi tidur bila tidak dibuka beberapa jam. Pengunjung cukup klik tombol bangunkan, tunggu sekitar 1 menit.
- Groq free tier punya batas permintaan. Kalau banyak responden UAT bersamaan, narasi bisa jatuh ke template (fitur fallback). Jadwalkan responden bergantian.
- PostgreSQL tidak dipakai di cloud (DATABASE_URL kosong). Log UAT tetap tersimpan lewat Google Form.
- Kalau kode di folder app berubah, salin ulang ke folder ini lalu `git push`. Streamlit akan deploy ulang otomatis.
