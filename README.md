# COSRX Feedback Pulse — Real-Time Product Weakness Monitor (ABSA + Spike Detection)

Proyek portofolio *end-to-end* untuk memetakan kelemahan produk skincare **COSRX** secara objektif dari ulasan pelanggan di Sociolla menggunakan **Aspect-Based Sentiment Analysis (ABSA)**, **Hidden Complaint Mining**, dan **Rolling Spike Detection**.

**Live Demo:** [cosrx-feedback-marketing4.streamlit.app](https://cosrx-feedback-marketing4.streamlit.app/)

---

## 1. Produk yang Dianalisis
Analisis berfokus pada **2 produk unggulan (SKU) COSRX** yang memiliki karakteristik kemasan, fungsi, dan segmen harga berbeda:

| `product_id` | Nama Produk | Kategori | Kemasan | Harga Katalog | Jumlah Ulasan Bersih |
|---:|---|---|---|---|---:|
| `6383` | **COSRX Advanced Snail 92 All In One Cream** | Face Cream & Lotion | *Jar* | Rp 329.000 | **3.311** |
| `19048` | **COSRX Aloe Soothing Sun Cream SPF 50+ PA+++** | Sunscreen | *Tube* | Rp 199.900 | **5.005** |

---

## 2. Sumber Data & Struktur Tabel Dataset
- **Sumber Data:** Kaggle — [COSRX Products Catalog and Reviews](https://www.kaggle.com/datasets/ibrahimhafizhan/cosrx-products-catalog-and-reviews)
- **Rentang Waktu Ulasan:** `2018-05-19` s/d `2023-10-20`

### File Dataset Mentah (`data/raw/`)
| File | Dimensi | Fungsi | Kolom Utama |
|---|---:|---|---|
| `products_558_cosrx.csv` | 94 × 19 | Katalog produk COSRX | `product_id`, `product_name`, `default_category`, `price_range`, `average_rating`, `total_reviews` |
| `review_6383_...snail-92...csv` | 3.311 × 21 | Ulasan *Advanced Snail 92* | `user_id`, `skin_types`, `duration_of_used`, `is_recommended`, `is_repurchase`, `star_effectiveness`, `star_packaging`, `star_texture`, `star_value_for_money`, `details`, `created_at` |
| `review_19048_...aloe-sun...csv` | 5.010 × 21 | Ulasan *Aloe Sun Cream* | Sama dengan di atas |

### Dataset Hasil Pengolahan (`data/processed/`)
- **`cosrx_reviews_clean.csv`** (`8.316` baris × `49` kolom): gabungan kedua file ulasan yang telah di-*join* dengan katalog produk, dibersihkan, serta dilengkapi 16 kolom biner `skin_*`, `primary_skin_type`, `star_avg`, dan kolom bantu waktu.
- **`complaint_phrases.csv`** (`102` baris): daftar frasa keluhan (*unigram/bigram*) dominan per SKU dan aspek untuk ulasan ≤2 bintang (`72` baris) serta *hidden complaints* (`30` baris).

---

## 3. 4 Pertanyaan Bisnis Prioritas
1. **Kelemahan per Aspek Rating:** Di antara 4 aspek penilaian (`effectiveness`, `packaging`, `texture`, `value_for_money`), aspek mana yang paling sering mendapat skor rendah (≤2 bintang) pada masing-masing produk?
2. **Pengaruh Profil & Lama Pemakaian:** Bagaimana pola skor aspek berbeda berdasarkan jenis kulit utama (`primary_skin_type`) dan lama pemakaian (`duration_of_used`)?
3. **Keluhan Tersembunyi (*Hidden Complaints*):** Seberapa banyak ulasan yang secara rating bernilai positif (semua aspek ≥4 bintang dan `is_recommended = yes`), namun menyelipkan keluhan nyata di dalam teksnya?
4. **Lonjakan Keluhan (*Issue Spike*, 2018–2023):** Kapan terjadi lonjakan rasio keluhan secara historis sebagai dasar sistem peringatan dini (*early warning*)?

---

## 4. Alur Proses (*End-to-End Pipeline*)

1. **Data Preparation ([01_data_prep.ipynb](notebooks/01_data_prep.ipynb)):**
   - Menggabungkan kedua file ulasan (`concat`) lalu *left join* dengan `products_558_cosrx.csv` via `product_id`.
   - Menghapus **5 duplikat** (`product_id + user_id + details`) pada *Aloe Sun Cream* (`8.321` → `8.316` baris).
   - Menyeragamkan `is_recommended` (`Yes Absolutely !`, `No`, `yes`, `no` → biner `yes`/`no`) dan menormalisasi en-dash pada `duration_of_used`.
   - Mengaudit **41 baris kosong** pada `star_effectiveness` & `star_texture` di *Aloe Sun Cream*—keputusan: **dipertahankan (0 di-drop)** karena teks ulasan dan 2 aspek lainnya lengkap.
   - Memecah `skin_types` multi-label (pemisah `;`) menjadi 16 kolom biner `skin_*` + `primary_skin_type`.

2. **Exploratory Data Analysis ([02_eda_weakness.ipynb](notebooks/02_eda_weakness.ipynb)):**
   - Membandingkan rata-rata skor dan persentase ulasan ≤2 bintang di 4 aspek antar 2 SKU.
   - Memetakan perbedaan skor berdasarkan tipe kulit dan durasi pemakaian dengan *heatmap*.
   - Mengidentifikasi *hidden complaints* menggunakan **3 syarat ketat**: (1) seluruh aspek ≥4 bintang & `is_recommended == 'yes'`, (2) memuat sinyal kontras + kata masalah skincare konkret, serta (3) *negation guard* untuk menyaring frasa pujian seperti *"tidak white cast"* atau keterangan waktu *"kurang dari seminggu"*.

3. **Text Preprocessing & Complaint Mining ([src/preprocess.py](src/preprocess.py), [03_nlp_absa_spike.ipynb](notebooks/03_nlp_absa_spike.ipynb)):**
   - `clean_text()` melakukan *lowercase*, hapus URL/simbol berlebih, pangkas huruf berulang ≥3 kali, dan normalisasi slang Indonesia (`yg`, `ga`/`gak`, `tp`, `bgt`, `klo`, dll.).
   - Tidak menggunakan *library stopword* standar agar kata negasi (`tidak`, `kurang`) tidak terhapus dan istilah skincare Inggris (`white cast`, `breakout`, `sticky`, `jar`, `pilling`, `repurchase`) tetap utuh.

4. **ABSA Modeling & Spike Detection ([src/absa.py](src/absa.py), [src/spike.py](src/spike.py), [src/insights.py](src/insights.py)):**
   - Melatih 4 model biner (`TF-IDF 1-2 gram` + `LogisticRegression(class_weight="balanced")`) dengan skema **`<= 3` bintang (`Perlu Perhatian`) vs `>= 4` bintang (`Positif`)**.
   - Mengevaluasi model secara jujur menggunakan **Macro F1**, **Recall**, **F2-Score**, dan **PR-AUC** (disimpan ke `models/metrics.json`).
   - Membangun deteksi lonjakan bulanan berbasis *rolling baseline* 6 bulan dan *z-score* dengan status **`🟢 Aman`**, **`🟡 Waspada`**, dan **`🔴 Lonjakan`**.

5. **Dashboard Interaktif & Pengujian ([app/dashboard.py](app/dashboard.py), [tests/test_pipeline.py](tests/test_pipeline.py)):**
   - Dashboard Streamlit **Monitoring Ulasan COSRX** dengan 3 tab (**Weakness Matrix**, **Live Replay Monitor** dengan `@st.fragment`, dan **Review Analyzer**) bertema COSRX (`.streamlit/config.toml`).
   - Seluruh metrik dibaca dinamis dari `models/metrics.json` dan diuji dengan `pytest` + Streamlit `AppTest` (**9/9 passed**).

---

## 5. Hasil Utama & Evaluasi Model

### Temuan Bisnis Utama
- **Aspek Terlemah:**
  - *Advanced Snail 92*: **`packaging`** (rata-rata `4,411`; `1,99%` ≤2 bintang — keluhan kemasan *jar* tanpa spatula/kurang higienis) dan **`value_for_money`** (rata-rata `4,422`; `2,08%` ≤2 bintang).
  - *Aloe Soothing Sun Cream*: **`value_for_money`** (rata-rata `4,422`; `1,38%` ≤2 bintang), sementara `packaging` sangat kuat (`4,783`; `0,10%` ≤2 bintang).
- **Tipe Kulit & Durasi Pemakaian:** Pengguna **>1 tahun** memberi skor tertinggi di semua aspek; ketidakpuasan lebih sering muncul pada pengguna baru (**<3 bulan**) serta pada *Kulit Sensitif/Berminyak*.
- **Hidden Complaints Tervalidasi:** **`30,97%`** (754 dari 2.435 ulasan positif ketat) pada *Advanced Snail 92* dan **`26,83%`** (1.127 dari 4.200 ulasan positif ketat) pada *Aloe Sun Cream* menyelipkan kata masalah nyata (`berminyak`, `lengket`, `whitecast`/`white cast`, `mahal`/`pricey`, `jar`, `higienis`).
- **Lonjakan Historis (`🔴 Lonjakan`):** Terdeteksi lonjakan tajam pada `packaging` *Advanced Snail 92* di **Maret 2020 (`27,27%`)** dan **Juli 2020 (`14,29%`)**, serta `texture` *Aloe Sun Cream* di **Februari 2021 (`5,21%`)**.

### Evaluasi Model ABSA Biner (`models/metrics.json`)
| Aspek | Macro F1 | Recall (`<=3`) | Precision (`<=3`) | F2-Score | PR-AUC |
|---|---:|---:|---:|---:|---:|
| `effectiveness` | 0,7164 | 0,4819 | 0,4444 | 0,4739 | 0,4425 |
| `packaging` | 0,6392 | 0,4696 | 0,2741 | 0,4110 | 0,3393 |
| `texture` | 0,6043 | 0,3905 | 0,2169 | 0,3366 | 0,2429 |
| `value_for_money` | 0,5802 | 0,3696 | 0,2282 | 0,3288 | 0,2258 |

---

## 6. Instalasi & Cara Menjalankan Lokal
- **`requirements.txt`** (*Production / Streamlit Cloud*): dependensi minimal untuk menjalankan dashboard (`streamlit`, `pandas`, `numpy`, `plotly`, `scikit-learn`, `scipy`).
- **`requirements-dev.txt`** (*Development / Riset & Testing*): dependensi lengkap termasuk `jupyter`, `matplotlib`, `seaborn`, `pytest`, `Sastrawi`, `nltk`.

```bash
# 1. Install dependensi development
pip install -r requirements-dev.txt

# 2. Jalankan seluruh unit test & AppTest (9 tests)
python -m pytest -v

# 3. Jalankan dashboard Streamlit
streamlit run app/dashboard.py
```
