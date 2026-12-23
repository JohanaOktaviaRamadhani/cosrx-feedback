# TODO — COSRX Feedback Pulse (ABSA + Spike Detection)

Target: ~14 jam (3 hari × 5 jam/hari)
Dataset:
- `products_558_cosrx.csv` (94 baris, 19 kolom)
- `review_6383_10276-advanced-snail-92-all-in-one-cream.csv` (3.311 baris, 21 kolom)
- `review_19048_12094-aloe-soothing-sun-cream-spf-50-pa.csv` (5.010 baris, 21 kolom)

## 4 Pertanyaan Prioritas
1. **Keluhan konkret per aspek terlemah:** Apa masalah spesifik di balik rating rendah pada `packaging` (4,41; 66 ulasan ≤2 bintang) & `value_for_money` (4,42; 69 ulasan ≤2 bintang) di *Advanced Snail 92*, serta `value_for_money` (4,42; 69 ulasan ≤2 bintang) di *Aloe Soothing Sun Cream*?
2. **Perbedaan per tipe kulit & durasi pakai:** Bagaimana pola keluhan berbeda berdasarkan `skin_types` dan `duration_of_used`?
3. **Hidden complaints:** Seberapa banyak ulasan bintang 4–5 (atau `is_recommended = yes` tapi `is_repurchase = maybe/no`) yang menyelipkan keluhan kecil (kata kontras: `tapi`, `minus`, `sayang`, `agak`, `kurang`)?
4. **Issue spike (2018–2023):** Kapan terjadi lonjakan rasio ulasan ≤2 bintang pada tiap aspek sebagai dasar simulasi *real-time alert*?

---

## Hari 1 — Setup, Data Prep, EDA & Awal Preprocessing (~5 jam)
### Phase 1: Setup & Data Preparation (~2 jam)
- [x] Buat struktur folder, `.gitignore`, `requirements.txt`, dan `requirements-dev.txt`.
- [x] Letakkan 3 file CSV asli di `data/raw/`.
- [x] `01_data_prep.ipynb`:
  - [x] Gabungkan kedua file ulasan (`6383` & `19048`), lalu *join* dengan `products_558_cosrx.csv` via `product_id`.
  - [x] Hapus **5 duplikat** (`user_id + details`) pada *Aloe Soothing Sun Cream*.
  - [x] Standarkan `is_recommended` (`yes`, `no`, `No`, `Yes Absolutely !` → `yes`/`no`).
  - [x] Tangani **41 baris kosong** pada `star_effectiveness` & `star_texture` di *Aloe Soothing Sun Cream* (dipertahankan dengan `star_avg` menggunakan `skipna=True`).
  - [x] Pecah kolom multi-label `skin_types` (dipisah `;`) menjadi 16 kolom biner `skin_*` + `primary_skin_type`.
  - [x] Konversi `created_at` ke datetime & simpan ke `data/processed/cosrx_reviews_clean.csv` (8.316 baris × 49 kolom).

### Phase 2: EDA & Weakness Discovery (~2 jam)
- [x] `02_eda_weakness.ipynb`:
  - [x] Jawab **Pertanyaan 1**: perbandingan rata-rata & jumlah ulasan ≤2 bintang di 4 aspek antar 2 SKU.
  - [x] Jawab **Pertanyaan 2**: distribusi keluhan berdasarkan `skin_types` dan `duration_of_used`.
  - [x] Jawab **Pertanyaan 3**: deteksi & hitung *hidden complaints* dengan 3 syarat ketat (semua aspek ≥4 bintang & `is_recommended = yes`, sinyal kontras + kata masalah skincare konkret, serta *negation guard* + audit sampel acak).
  - [x] Jawab **Pertanyaan 4**: cek tren volume ulasan dan proporsi rating ≤2 per bulan/kuartal (2018–2023).
  - [ ] *(Opsional jika cepat)*: cek perbedaan pola ulasan `is_expert_reviewer` atau `age_range`.

### Awal Phase 3: Preprocessing (~1 jam)
- [x] Buat `src/preprocess.py`: lowercase, bersihkan URL/simbol, normalisasi slang Indo ringan (`yg`, `ga`/`gak`, `tp`, `bgt`, `klo`), dan pertahankan istilah skincare Inggris (`white cast`, `breakout`, `sticky`, `jar`, `pilling`, `repurchase`). (Terverifikasi dengan `tests/test_preprocess.py`, 3/3 passed).

---

## Hari 2 — Complaint Mining, ABSA, Spike Alert & Rangka Dashboard (~5 jam)
### Sisa Phase 3: Complaint Mining (~1,5 jam)
- [x] `03_nlp_absa_spike.ipynb`: ekstrak *keyword/n-gram* keluhan dominan per aspek, per SKU, dan pada *hidden complaints*.
- [x] Simpan hasil ekstraksi frasa keluhan ke `data/processed/complaint_phrases.csv` (`102` baris).

### Phase 4: ABSA Modeling & Spike Detection (~2,5 jam)
- [x] Bangun `src/absa.py`:
  - [x] Latih model ringan (`TF-IDF` + `Logistic Regression` dengan `class_weight="balanced"`) dengan skema biner (`<=3` bintang = `Perlu Perhatian` vs `>=4` bintang = `Positif`).
  - [x] Evaluasi dengan metrik yang jujur (`Macro F1`, `Recall`, `F2-Score`, `PR-AUC`, bukan sekadar akurasi).
  - [x] Simpan artefak model (`models/absa_*.joblib`) & metrik evaluasi (`models/metrics.json`) ke `models/`.
- [x] Bangun `src/spike.py`:
  - [x] Logika deteksi lonjakan keluhan berbasis *rolling window* & ambang *baseline* per aspek dan per SKU.
  - [x] Output: status (`🟢 Aman` / `🟡 Waspada` / `🔴 Lonjakan`), aspek pemicu, rasio keluhan, dan contoh ulasan bukti.
- [x] Bangun `src/insights.py` untuk agregasi *Weakness Matrix*, breakdown `skin_types`/`duration_of_used`, *hidden complaints*, & rekomendasi prioritas.

### Awal Phase 5: Rangka Dashboard (~1 jam)
- [x] Buat struktur layout `app/dashboard.py` dengan navigasi 3 tab & pemuatan data/model ter-*cache* (`@st.cache_data` / `@st.cache_resource`) serta metrik dinamis dari `models/metrics.json`.

---

## Hari 3 — Finalisasi Dashboard, Testing, Dokumentasi & Deploy (~4 jam)
### Sisa Phase 5: Streamlit Dashboard (~2 jam)
- [x] Buat `.streamlit/config.toml` dengan palet warna **COSRX Streamlit Theme Palette**.
- [x] **Tab 1 — Weakness Matrix:** Perbandingan 2 SKU di 4 aspek, filter `skin_types` & `duration_of_used`, daftar *hidden complaints*, dan kartu rekomendasi prioritas.
- [x] **Tab 2 — Live Replay Monitor:** Simulasi *streaming* ulasan berdasarkan `created_at` dengan `@st.fragment(run_every=...)`, grafik tren waktu, dan **Issue Spike Alert** (`🟢 Aman` / `🟡 Waspada` / `🔴 Lonjakan`) + contoh ulasan pemicu.
- [x] **Tab 3 — Review Analyzer:** Input 1 ulasan baru (atau upload CSV kecil) untuk prediksi aspek & sentimen secara langsung.
- [x] Pastikan label grafik ramah bisnis dan seluruh angka metrik dibaca dinamis dari `models/metrics.json`.

### Phase 6: Testing, Dokumentasi & Deploy (~2 jam)
- [x] Tulis `tests/test_pipeline.py` & pastikan `pytest -v` lolos semua (cleaning, `is_recommended`, parsing `skin_types`, input kosong/`NaN`, prediksi `src/absa.py`, dan trigger `src/spike.py`).
- [x] Uji dashboard dengan `AppTest` (`9/9 passed`).
- [ ] Ambil screenshot `assets/tab1.png`, `assets/tab2.png`, `assets/tab3.png`.
- [x] Tulis `README.md` (masalah bisnis, dataset, 4 pertanyaan prioritas, hasil metrik, cara run lokal, tautan Live Demo).
- [x] Push ke GitHub (`JohanaOktaviaRamadhani/cosrx-feedback`) & deploy ke Streamlit Community Cloud (`https://cosrx-feedback-marketing4.streamlit.app/`), lalu cek akhir di mode Incognito.
