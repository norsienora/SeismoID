# SeismoID — Simulator Gempa Susulan

**SeismoID** adalah aplikasi web interaktif untuk mensimulasikan potensi gempa susulan (**M ≥ 4,5 dalam 7 hari**) setelah gempa utama (**M ≥ 5,5**) di wilayah Indonesia menggunakan model **Gradient Boosting**.

> **Catatan Etika & Batas Penggunaan:** Proyek ini dikembangkan untuk keperluan edukasi dan simulasi akademik oleh tim **Polisi Suki Liar** (DATASCAPE Academy 2026), bukan sebagai sistem peringatan dini gempa bumi resmi. Untuk informasi dan arahan keselamatan resmi, selalu rujuk [BMKG](https://www.bmkg.go.id/).

---

## Arsitektur & Cara Kerja

Aplikasi dirancang agar ringan dan responsif dengan memisahkan proses pelatihan model dari antarmuka simulasi:

1. **Pelatihan & Validasi Model (`notebooks/` & `export_model.py`)**
   - Data katalog USGS disaring menjadi **1.721 kejadian gempa utama Indonesia** (M ≥ 5,5, tanpa gempa lebih besar dalam 30 hari sebelumnya, serta pengamatan 7 hari lengkap).
   - Pembagian data dilakukan secara **kronologis** (`train`: 1990–2018 sebanyak 1.376 kejadian; `test`: 2018–2026 sebanyak 345 kejadian) dengan **jeda (*embargo*) 7 hari** untuk mencegah *data leakage*.
   - Fitur utama: `latitude`, `longitude`, `depth_km`, `SeismicEnergyLog` ($4.8 + 1.5 \times M$), `ShallowQuakeIndex` ($M / (\text{depth\_km} + 1)$), dan indikator provinsi (*one-hot encoding*).
   - Pohon keputusan `GradientBoostingClassifier` beserta parameter `RobustScaler` diekspor menjadi aset statis ke `web/data.js`.

2. **Antarmuka Web & Host Streamlit (`web/` & `app.py`)**
   - Seluruh inferensi (`score()`) dan peta episentrum berbasis HTML5 Canvas (`web/map.js`, garis pantai Natural Earth 1:10m & label kota GeoNames) berjalan langsung di browser tanpa latensi backend.
   - `app.py` bertugas merakit aset dari folder `web/` dan menampilkannya melalui `st.iframe`.

---

## Ringkasan Evaluasi Model

Pemilihan model dilakukan melalui `TimeSeriesSplit` 4 putaran dengan jeda 7 hari pada data latih (`F1` rata-rata validasi: Gradient Boosting `0,6501` vs Random Forest `0,6382`).

Evaluasi pada **345 kejadian data uji (2018–2026)**:

| Konfigurasi Model | Ambang Batas | Brier Score | ROC-AUC | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting (Aktif)** | **0,40** | **0,1947** | **0,7724** | **0,8136** | **0,7254** |
| Gradient Boosting (Default) | 0,50 | 0,1947 | 0,7724 | 0,6836 | 0,6856 |
| Random Forest | 0,50 | — | 0,7692 | 0,6989 | 0,7029 |

- **Kalibrasi Probabilitas:** Probabilitas mentah Gradient Boosting telah diuji dengan kurva kalibrasi (*Brier Score* `0,1947` pada data uji, lebih baik dibandingkan *Platt Scaling* `0,1954`).
- **Penyesuaian Ambang Batas:** Penurunan ambang dari `0,50` ke `0,40` menurunkan jumlah kejadian susulan yang terlewat (*False Negative*) dari **56** menjadi **33** kasus.

---

## Struktur Repositori

```text
SeismoID/
├── app.py                     # Entry point Streamlit (membaca aset dari web/)
├── export_model.py            # Skrip latih, ekspor web/data.js, & uji kesamaan Python-JS
├── requirements.txt           # Dependensi runtime Streamlit
├── requirements-export.txt    # Dependensi pelatihan & ekspor model
├── README.md                  # Dokumentasi proyek
├── notebooks/                 # Tempat menyimpan notebook eksperimen (.ipynb)
└── web/
    ├── index.html             # Antarmuka simulator, fungsi score(), & panduan kesiapsiagaan
    ├── data.js                # Bobot 120 pohon Gradient Boosting & 1.721 data historis
    ├── map.js                 # Data garis pantai Natural Earth & kota GeoNames
    ├── font.ttf               # Font Plus Jakarta Sans
    ├── OFL.txt                # Lisensi font
    └── README.txt             # Catatan penggunaan aset statis
```

---

## Cara Menjalankan Secara Lokal

### 1. Menjalankan Aplikasi Web (Streamlit)
```bash
pip install -r requirements.txt
streamlit run app.py
```

*(Opsional: karena aplikasi berjalan penuh di browser, folder `web/` juga bisa langsung dibuka secara statis atau di-deploy ke GitHub Pages / Vercel.)*

### 2. Melatih Ulang & Mengekspor Model ke `web/data.js`
Siapkan arsip dataset `archive.zip` (atau file `aftershock_sequences.csv`), lalu jalankan:
```bash
pip install -r requirements-export.txt
python export_model.py --input archive.zip --output web/data.js
```
Skrip akan otomatis memverifikasi bahwa hasil prediksi fungsi JavaScript identik dengan `predict_proba` di Python (`max_abs_diff < 1e-6`).

---

## Tim & Sumber Data

- **Tim Polisi Suki Liar (DATASCAPE Academy 2026):** Naura Ivana Ramadani (Ketua), Muhammad Kafka Rahfi Gifassya, Satria Bisma Bagaskara, dan Fahrel Nurzazidhan.
- **Dataset:** [Indonesia Earthquakes (USGS Daily) di Kaggle](https://www.kaggle.com/datasets/danielaijdkx/indonesia-earthquakes-usgs-daily)
- **Peta & Kota:** [Natural Earth](https://www.naturalearthdata.com/) & [GeoNames](https://www.geonames.org/) (CC BY 4.0)
