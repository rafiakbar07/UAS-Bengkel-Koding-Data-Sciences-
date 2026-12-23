# Prediksi Keinginan Peserta Pelatihan untuk Pindah Kerja

**UAS Bengkel Koding Data Science, Universitas Dian Nuswantoro**
Nama: Muhammad Rafi Akbar Hakim · NIM: A11.2023.14917

Proyek ini memprediksi apakah peserta pelatihan **ingin pindah kerja** (1) atau **tidak** (0)
berdasarkan data demografi, pendidikan, pengalaman kerja, kondisi perusahaan, dan aktivitas pelatihan.
Model terbaik dideploy sebagai aplikasi **Streamlit**.

- Dataset: [Prediksi Pindah Kerja (Kaggle)](https://www.kaggle.com/datasets/muhaldo/prediksi-pindah-kerja), 25.000 baris, 27 kolom
- Link aplikasi: https://rafiakbar07-uas-bengkel-koding-data-sciences--app-vkbgjv.streamlit.app

## Isi repositori

| File | Keterangan |
|---|---|
| `UAS_Bengkel_Koding.ipynb` | Notebook lengkap: EDA, Direct Modeling, Preprocessing, Hyperparameter Tuning, Perbandingan 9 model, Feature Importance, penyimpanan model |
| `UAS_DS_BENGKOD.csv` | Dataset |
| `app.py` | Aplikasi Streamlit |
| `model_terbaik.joblib` | Pipeline model terbaik (preprocessing + model dalam satu file) |
| `opsi_fitur.json` | Daftar fitur dan pilihan input untuk form aplikasi |
| `hasil_9_model.csv`, `feature_importance.csv` | Data pendukung tab Performa Model dan Penjelasan Fitur |
| `requirements.txt` | Dependensi (dibuat otomatis oleh notebook) |

`model_terbaik.joblib`, `opsi_fitur.json`, `hasil_9_model.csv`, `feature_importance.csv`, dan `requirements.txt`
dihasilkan oleh sel terakhir notebook (bagian **6. Deployment**).

## Ringkasan metode

1. **EDA**: ringkasan data, missing value, masalah kualitas data, distribusi target, korelasi.
2. **Direct Modeling**: Decision Tree, Random Forest, dan Voting (LR + KNN + DT) tanpa preprocessing lanjutan.
3. **Preprocessing**: pembuangan duplikat, perapian penulisan kategori, placeholder dan nilai tidak wajar menjadi NaN, lalu
   Pipeline berisi imputasi median/konstan, `RobustScaler`, dan One-Hot Encoding. Ketidakseimbangan kelas ditangani
   dengan **pembobotan kelas** (`class_weight='balanced'`), bukan oversampling.
   Seleksi fitur (14 fitur dipakai dari 27 kolom):
   - `id_peserta`, `kode_departemen_asal`, `tanggal_daftar`, `kegiatan_ekstrakurikuler`, `sumber_info`, `kode_kota`
     dibuang karena tidak relevan, berupa ID, atau redundan.
   - `sudah_ajukan_resign` dibuang karena **data leakage**.
   - `sertifikasi_it`, `skor_tes_awal`, `jam_pelatihan`, `jarak_rumah_ke_kantor_km`, `jumlah_modul_selesai` dibuang karena
     hubungannya dengan target sangat lemah (kekuatan < 0,03) dan tidak menambah kemampuan model
     (permutation importance pada data validasi dari data latih mendekati nol).
4. **Hyperparameter Tuning**: `RandomizedSearchCV` dengan `StratifiedKFold` dan scoring F1.
5. **Perbandingan 9 model** (3 kategori × 3 skenario). Model terbaik dipilih dari skenario Preprocessing dan Tuning
   berdasarkan F1-score pada data uji (skenario Direct tidak dipilih karena masih memuat fitur leakage dan ID).

Semua langkah preprocessing berada di dalam satu Pipeline, sehingga data baru di aplikasi diproses dengan cara
yang sama seperti saat training dan tidak terjadi kebocoran data dari data uji.

## Menjalankan di komputer sendiri

1. Install library (satu kali):
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn scipy ipykernel joblib streamlit
   ```
2. Buka `UAS_Bengkel_Koding.ipynb`, pilih kernel Python, lalu **Run All**.
   Setelah selesai, file model dan file pendukung muncul di folder yang sama.
3. Jalankan aplikasi:
   ```bash
   python -m streamlit run app.py
   ```
4. Buka `http://localhost:8501`.

> **Penting:** jalankan Streamlit dengan **Python yang sama** dengan kernel notebook. Model disimpan dengan versi
> scikit-learn tertentu, dan Python/versi yang berbeda akan membuat model gagal dimuat. Jika memakai Anaconda,
> jalankan perintah di **Anaconda Prompt**.

## Deployment ke Streamlit Cloud

1. Unggah seluruh isi folder ke repositori GitHub (pastikan `model_terbaik.joblib`, `opsi_fitur.json`,
   `hasil_9_model.csv`, `feature_importance.csv`, dan `requirements.txt` ikut terunggah).
2. Buka [share.streamlit.io](https://share.streamlit.io), pilih **Create app**, lalu pilih repositori, branch `main`,
   dan file `app.py`.
3. Klik **Deploy**.

> Versi library di `requirements.txt` harus sama dengan versi saat model dilatih (dibuat otomatis oleh notebook).
> Jika Python di Streamlit Cloud berbeda dari Python lokal sehingga paket gagal dipasang, latih ulang model dengan
> Python yang sama dengan server, lalu push ulang `model_terbaik.joblib` dan `requirements.txt`.
