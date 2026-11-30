"""Download model embedding untuk semantic retrieval (sekali saja, ~135 MB) lalu hitung vektor semua destinasi.

Model: Xenova/multilingual-e5-small (ONNX terkuantisasi dari intfloat/multilingual-e5-small, lisensi MIT).
Disimpan ke app/models/multilingual-e5-small/. Tanpa model ini aplikasi tetap jalan (kata kunci saja).

Jalankan dari folder app/:  python -m scripts.download_model
"""
from __future__ import annotations

import hashlib
import sys
import time
import urllib.request

from src import semantic

BASE = f"https://huggingface.co/{semantic.MODEL_REPO}/resolve/main/"
# sha256 file yang dipakai saat pengembangan & evaluasi (scripts/eval_retrieval.py), untuk memastikan model sama
EXPECTED_SHA256 = {
    "model_quantized.onnx": "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193",
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    semantic.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for local, remote in semantic.MODEL_FILES.items():
        dst = semantic.MODEL_DIR / local
        if not dst.exists():
            print(f"Download {remote} ...", flush=True)
            tmp = dst.with_suffix(dst.suffix + ".part")
            req = urllib.request.Request(BASE + remote, headers={"User-Agent": "TA-UPH-RekomendasiWisata/0.4"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.rename(dst)
        digest = sha256(dst)
        same = digest == EXPECTED_SHA256.get(local)
        print(f"  {local}: {dst.stat().st_size / 1e6:.1f} MB, sha256 {digest[:12]}... "
              f"{'sama dengan versi evaluasi' if same else 'BERBEDA dari versi evaluasi (hasil bisa sedikit beda)'}")
    if not semantic.available():
        sys.exit("Model belum lengkap.")
    from src.data_prep import prepare

    t = time.time()
    d = prepare().destinations
    v = semantic.destination_vectors(d)
    print(f"Vektor {v.shape[0]} destinasi selesai dalam {time.time() - t:.1f} detik, cache: {semantic.CACHE_FILE}")
    s = semantic.similarity(d[d["City"] == "Bandung"], "tempat romantis buat pacaran")
    top = d.loc[s.sort_values(ascending=False).index[:3], "Place_Name"].tolist()
    print(f"Tes: 'tempat romantis buat pacaran' di Bandung -> {top}")


if __name__ == "__main__":
    main()
