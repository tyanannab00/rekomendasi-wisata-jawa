"""Entry point aplikasi. Jalankan: streamlit run streamlit_app.py

- Cari Wisata  : Mode Wisatawan (prompt bebas -> destinasi + itinerary)
- Mode Analisis: dashboard peneliti (peta klaster, metrik DBSCAN, AHP/CR, perbandingan, token)
"""
import streamlit as st

st.set_page_config(page_title="Rekomendasi Wisata Pulau Jawa", page_icon="🧭", layout="wide")


@st.cache_resource(show_spinner="Menyiapkan model embedding, hanya saat server pertama kali jalan...")
def _siapkan_model() -> bool:
    """Model ONNX (~135 MB) tidak disimpan di GitHub (batas 100 MB per file), jadi diunduh saat server start."""
    from src import semantic
    if not semantic.available():
        try:
            from scripts import download_model
            download_model.main()
        except BaseException as e:  # tanpa model, aplikasi tetap jalan dengan kata kunci saja
            print("Gagal mengunduh model embedding:", e)
    return semantic.available()


_siapkan_model()
# Mode Analisis hanya untuk peneliti. Di server publik set SHOW_ANALISIS=0 (secrets),
# peneliti tetap bisa membukanya lewat URL ...?peneliti=1
import os

def _flag_analisis():
    try:
        v = st.secrets.get("SHOW_ANALISIS", None)
    except Exception:
        v = None
    if v is None:
        v = os.getenv("SHOW_ANALISIS", "0")  # default deploy: disembunyikan
    return str(v).strip().strip('"') == "1"

# Akses peneliti disimpan di session_state karena Streamlit menghapus query param saat pindah halaman.
# Halaman Mode Analisis selalu terdaftar (supaya tautannya tidak dilempar ke beranda), tetapi
# menu navigasinya disembunyikan dan halamannya dikunci untuk pengguna tanpa akses peneliti.
if st.query_params.get("peneliti") == "1":
    st.session_state["peneliti"] = True
_peneliti = _flag_analisis() or st.session_state.get("peneliti", False)
if _peneliti:
    st.query_params["peneliti"] = "1"  # tetap di URL agar reload/bagikan tautan tidak kehilangan akses
_wisata = st.Page("views/wisatawan.py", title="Cari Wisata", icon=":material/travel_explore:", default=True)
_analisis = st.Page("views/analisis.py", title="Mode Analisis", icon=":material/analytics:", url_path="analisis")
nav = st.navigation([_wisata, _analisis], position="top" if _peneliti else "hidden")
if nav.url_path == "analisis" and not _peneliti:
    st.switch_page(_wisata)
nav.run()

