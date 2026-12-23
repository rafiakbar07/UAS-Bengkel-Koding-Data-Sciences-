import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

BASE = Path(__file__).parent

st.set_page_config(page_title="Prediksi Keinginan Pindah Kerja", page_icon="💼", layout="wide")

# ----------------------------------------------------------------------------------
# Pemuatan model & metadata
# ----------------------------------------------------------------------------------
@st.cache_resource
def muat_model():
    return joblib.load(BASE / "model_terbaik.joblib")


@st.cache_data
def muat_opsi():
    with open(BASE / "opsi_fitur.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def muat_csv(nama):
    p = BASE / nama
    return pd.read_csv(p) if p.exists() else None


try:
    opsi = muat_opsi()
except Exception as e:
    st.error("File `opsi_fitur.json` tidak ditemukan. Jalankan sel terakhir notebook "
             "(bagian Deployment) agar file ini dibuat, lalu taruh di folder yang sama dengan app.py.")
    st.exception(e)
    st.stop()

try:
    model = muat_model()
except Exception as e:
    versi_latih = opsi.get("meta", {}).get("versi_sklearn", "tidak diketahui")
    st.error(
        f"Model gagal dimuat. Model dilatih dengan scikit-learn **{versi_latih}**, sedangkan Python "
        f"yang menjalankan aplikasi ini memakai scikit-learn **{sklearn.__version__}** "
        f"(`{sys.executable}`). Jalankan Streamlit dengan Python yang sama dengan kernel notebook, "
        "atau samakan versi library lewat requirements.txt."
    )
    st.exception(e)
    st.stop()

FITUR = opsi["fitur"]
KATEGORI = opsi["kategori"]
NUMERIK = opsi["numerik"]
META = opsi.get("meta", {})

# ----------------------------------------------------------------------------------
# Keterangan fitur
# ----------------------------------------------------------------------------------
KETERANGAN = {
    "indeks_pembangunan_kota": "Indeks pembangunan kota tempat tinggal peserta (skala 0–1).",
    "jenis_kelamin": "Jenis kelamin peserta.",
    "pengalaman_relevan": "Apakah peserta memiliki pengalaman yang relevan.",
    "status_kuliah": "Status perkuliahan peserta saat ini.",
    "pendidikan": "Jenjang pendidikan peserta.",
    "jurusan": "Bidang jurusan pendidikan.",
    "lama_pengalaman_thn": "Total lama pengalaman kerja (tahun). <1 dihitung 0,5 dan >20 dihitung 21.",
    "ukuran_perusahaan": "Jumlah karyawan di perusahaan tempat bekerja saat ini.",
    "tipe_perusahaan": "Jenis perusahaan tempat bekerja saat ini.",
    "jeda_pindah_kerja_thn": "Selisih tahun antara pekerjaan sebelumnya dan pekerjaan saat ini (0 = belum pernah pindah).",
    "jam_pelatihan": "Jumlah jam pelatihan yang telah diselesaikan.",
    "skor_tes_awal": "Skor tes awal peserta (0–100).",
    "jumlah_modul_selesai": "Jumlah modul pelatihan yang diselesaikan.",
    "skor_kepuasan_kerja": "Skor kepuasan peserta terhadap pekerjaannya saat ini.",
    "persentase_kenaikan_gaji": "Persentase kenaikan gaji yang diterima peserta.",
    "jarak_rumah_ke_kantor_km": "Jarak rumah ke tempat kerja (km).",
    "akses_lamaran_linkedin": "Seberapa sering peserta membuka lowongan kerja di LinkedIn.",
    "estimasi_gaji_bulanan_juta": "Estimasi gaji bulanan (juta Rupiah).",
    "sertifikasi_it": "Sertifikasi IT yang dimiliki peserta.",
}

URUTAN_UKURAN = ["<10", "10-49", "50-99", "100-500", "500-999", "1000-4999", "5000-9999", "10000+"]
TIDAK_TAHU = "(tidak diketahui)"


def urutkan(kolom, nilai):
    if kolom == "ukuran_perusahaan":
        return sorted(nilai, key=lambda v: URUTAN_UKURAN.index(v) if v in URUTAN_UKURAN else 99)
    if kolom == "akses_lamaran_linkedin":
        urut = ["tidak pernah", "kadang", "sering"]
        return sorted(nilai, key=lambda v: urut.index(v) if v in urut else 99)
    return sorted(nilai)


def label(kolom):
    return kolom.replace("_", " ").capitalize()


# ----------------------------------------------------------------------------------
# Tampilan
# ----------------------------------------------------------------------------------
st.title("💼 Prediksi Keinginan Peserta Pindah Kerja")
st.caption(
    f"Model: **{META.get('nama_model', 'Random Forest')}** "
    f"({META.get('skenario', 'Hyperparameter Tuning')}) · "
    f"F1-score data uji: **{META.get('f1', float('nan')):.3f}** · "
    "UAS Bengkel Koding Data Science"
)

tab_pred, tab_fitur, tab_model, tab_tentang = st.tabs(
    ["🔮 Prediksi", "📖 Penjelasan Fitur", "📊 Performa Model", "ℹ️ Tentang"]
)

# ---------------------------- TAB PREDIKSI -----------------------------------------
with tab_pred:
    st.subheader("Masukkan data peserta")
    st.write("Isi form di bawah, lalu klik **Prediksi**. Pilih *(tidak diketahui)* bila data tidak tersedia.")

    with st.form("form_prediksi"):
        masukan = {}
        kolom_ui = st.columns(3)
        for i, fitur in enumerate(FITUR):
            with kolom_ui[i % 3]:
                if fitur in KATEGORI:
                    pilihan = [TIDAK_TAHU] + urutkan(fitur, KATEGORI[fitur])
                    masukan[fitur] = st.selectbox(
                        label(fitur), pilihan, index=1 if len(pilihan) > 1 else 0,
                        format_func=lambda v: v if v == TIDAK_TAHU else str(v).capitalize(),
                        help=KETERANGAN.get(fitur),
                    )
                else:
                    info = NUMERIK[fitur]
                    adalah_int = info.get("integer", False)
                    lo, hi, med = info["min"], info["max"], info["median"]
                    if adalah_int:
                        masukan[fitur] = st.number_input(
                            label(fitur), min_value=int(lo), max_value=int(hi),
                            value=int(round(med)), step=1, help=KETERANGAN.get(fitur))
                    else:
                        masukan[fitur] = st.number_input(
                            label(fitur), min_value=float(lo), max_value=float(hi),
                            value=float(med), step=float(info.get("step", 0.1)),
                            help=KETERANGAN.get(fitur))
        kirim = st.form_submit_button("🔮 Prediksi", type="primary")

    if kirim:
        baris = {k: (np.nan if v == TIDAK_TAHU else v) for k, v in masukan.items()}
        data_baru = pd.DataFrame([baris], columns=FITUR)

        try:
            proba = float(model.predict_proba(data_baru)[0, 1])
        except Exception as e:
            st.error("Prediksi gagal diproses.")
            st.exception(e)
            st.stop()

        pred = int(proba >= 0.5)
        st.divider()
        st.subheader("Hasil prediksi")
        c1, c2 = st.columns([1, 2])
        with c1:
            st.metric("Probabilitas ingin pindah kerja", f"{proba * 100:.1f}%")
            st.progress(min(max(proba, 0.0), 1.0))
        with c2:
            if pred == 1:
                st.warning("**Berpotensi INGIN pindah kerja** (kelas 1). "
                           "Peserta ini kemungkinan sedang mencari pekerjaan baru di tempat lain.")
            else:
                st.success("**Cenderung TIDAK ingin pindah kerja** (kelas 0). "
                           "Peserta ini kemungkinan berminat bekerja di perusahaan setelah pelatihan.")
            st.caption("Ambang keputusan 50%. Hasil ini adalah estimasi statistik, bukan keputusan final.")

        with st.expander("Lihat data yang dimasukkan"):
            st.dataframe(data_baru.T.rename(columns={0: "nilai"}).astype(str))

# ---------------------------- TAB FITUR --------------------------------------------
with tab_fitur:
    st.subheader("Penjelasan fitur yang dipakai model")
    df_fitur = pd.DataFrame({"Fitur": FITUR, "Keterangan": [KETERANGAN[f] for f in FITUR]})
    imp = muat_csv("feature_importance.csv")
    if imp is not None:
        imp = imp.rename(columns={imp.columns[0]: "Fitur", imp.columns[1]: "Penurunan F1 saat diacak"})
        df_fitur = df_fitur.merge(imp, on="Fitur", how="left").sort_values(
            "Penurunan F1 saat diacak", ascending=False)
    st.dataframe(df_fitur, hide_index=True)

    if imp is not None:
        st.subheader("Faktor yang paling mempengaruhi prediksi")
        st.caption("Permutation importance pada data uji: semakin besar penurunan F1 saat fitur diacak, "
                   "semakin penting fitur tersebut.")
        st.bar_chart(imp.set_index("Fitur")["Penurunan F1 saat diacak"].sort_values(), horizontal=True)

# ---------------------------- TAB PERFORMA -----------------------------------------
with tab_model:
    st.subheader("Perbandingan 9 model (3 kategori × 3 skenario)")
    hasil = muat_csv("hasil_9_model.csv")
    if hasil is None:
        st.info("File hasil_9_model.csv belum tersedia.")
    else:
        st.dataframe(hasil.round(4), hide_index=True)
        pivot = hasil.pivot(index="Model", columns="Skenario", values="F1-Score")
        st.caption("F1-score (kelas 1 = ingin pindah kerja) per model dan skenario")
        st.bar_chart(pivot)
        st.info(
            "Skenario *Direct* tampak tertinggi karena masih memuat fitur yang mengandung data leakage "
            "(`sudah_ajukan_resign`) dan ID peserta, sehingga tidak dipilih. Model terbaik dipilih dari "
            "skenario Preprocessing dan Tuning berdasarkan F1-score."
        )

# ---------------------------- TAB TENTANG ------------------------------------------
with tab_tentang:
    st.subheader("Tentang aplikasi")
    SEMUA = ["indeks_pembangunan_kota", "jenis_kelamin", "pengalaman_relevan", "status_kuliah", "pendidikan",
             "jurusan", "lama_pengalaman_thn", "ukuran_perusahaan", "tipe_perusahaan", "jeda_pindah_kerja_thn",
             "jam_pelatihan", "skor_tes_awal", "jumlah_modul_selesai", "skor_kepuasan_kerja",
             "persentase_kenaikan_gaji", "jarak_rumah_ke_kantor_km", "akses_lamaran_linkedin",
             "estimasi_gaji_bulanan_juta", "sertifikasi_it"]
    TIDAK_RELEVAN = ["id_peserta", "kode_departemen_asal", "tanggal_daftar",
                     "kegiatan_ekstrakurikuler", "sumber_info", "kode_kota"]
    LEMAH = [c for c in SEMUA if c not in FITUR]
    st.markdown(
        f"""
Aplikasi ini memprediksi apakah peserta pelatihan **ingin pindah kerja** (1) atau **tidak** (0)
berdasarkan **{len(FITUR)} fitur** demografi, pendidikan, pengalaman, kondisi perusahaan, dan kepuasan kerja.

**Model:** {META.get('nama_model', '-')} (skenario {META.get('skenario', '-')}), dipilih berdasarkan F1-score
tertinggi pada data uji.

**Alur:** pembersihan data → imputasi (median untuk angka, "tidak diketahui" untuk kategori) →
`RobustScaler` → One-Hot Encoding → model. Ketidakseimbangan kelas ditangani dengan **pembobotan kelas**
(`class_weight='balanced'`), bukan oversampling. Seluruh tahap tersimpan dalam satu *Pipeline*, sehingga
data baru diproses dengan cara yang sama seperti saat training.

**Fitur yang dibuang:**
- Tidak relevan, berupa ID, atau redundan: `{'`, `'.join(TIDAK_RELEVAN)}`
- Data leakage: `sudah_ajukan_resign`
- Hubungan dengan target sangat lemah dan tidak menambah kemampuan model: {', '.join('`' + c + '`' for c in LEMAH) if LEMAH else '-'}
        """
    )
