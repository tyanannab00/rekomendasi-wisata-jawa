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

_show_analisis = _flag_analisis() or st.query_params.get("peneliti") == "1"
_pages = [st.Page("views/wisatawan.py", title="Cari Wisata", icon=":material/travel_explore:", default=True)]
if _show_analisis:
    _pages.append(st.Page("views/analisis.py", title="Mode Analisis", icon=":material/analytics:"))
nav = st.navigation(_pages, position="top" if len(_pages) > 1 else "hidden")
nav.run()

