# ReviewSense Analytics — Scalable Product Review Sentiment & Buying Intelligence

**Course:** `23RAI351` – Big Data Analytics (End-Semester Project)  
**Department:** Department of Mechanical Engineering  
**Faculty Guide:** Dr. Ravi Kumar V.  
**Team No. 1:** K. Sai Sreenidhi (`BL.EN.U4RAE24028`) & Lakshya Yarlagadda (`BL.EN.U4RAE24063`)  
**Repository:** [Lakshya-dot/Product-Review-BigData-Analytics](https://github.com/Lakshya-dot/Product-Review-BigData-Analytics)  

---

## Overview

**ReviewSense Analytics** is an end-to-end Big Data NLP lakehouse and real-time consumer buying intelligence platform built on **1,140,000 genuine Amazon Reviews 2023 records** (**1,139,264** after Spark/Polars cleaning & deduplication) spanning **543,496 unique evaluated products** (`543,748` raw catalog entries keyed by `parent_asin`) across **6 product categories** and **4 yearly cohorts (`2023–2026`)**.

The repository includes the **complete lossless raw sampled dataset (`raw_data/`)**, **Databricks Unity Catalog & PySpark notebooks (`Data_Bricks(files)/`)**, **real-time 4-page Databricks AI/BI Dashboard + Genie AI Space (`08_lakeview_dashboard.json`)**, **local data engineering & Gold build scripts (`scripts/`)**, **trained ML models (`models/`)**, **exported benchmark CSVs (`results/`)**, **Gold Parquet tables (`data/gold/`)**, and a **6-view Streamlit web platform (`dashboard/`)**:

1. **Complete Raw Dataset Archive (`raw_data/`):** All `1,140,000` raw sampled reviews split cleanly into 24 labeled category-year `zstd` Parquet files (`10.73–30.36 MB` each) plus 6 sharded product catalog Parquet files (`543,748` products, `25.15–29.21 MB` each) — documented in [raw_data/README.md](raw_data/README.md).
2. **Databricks Unity Catalog, Delta Lake & PySpark (`Data_Bricks(files)/`):** Executes Notebooks `01`–`09` on Databricks Serverless compute inside `workspace.review_analytics` — Bronze ingestion, Silver cleaning with negation preservation, distributed PySpark MLlib training (`LogisticRegression`, `NaiveBayes`, `RandomForestClassifier`), Gold aggregations, 7-factor `BUY`/`DON'T BUY` scoring, real-time Spark Structured Streaming (`06` + `09_realtime_stream_producer.py`), and `scalability_benchmark`.
3. **Real-Time 4-Page Databricks AI/BI Dashboard + Linked Genie Space (`08_lakeview_dashboard.json`):** Production Lakeview dashboard (`24` live SQL datasets, `4` interactive pages + Global Filter bar, `AI_FORECAST`, fast pre-aggregated Delta helpers `dashboard_product_stars` & `dashboard_review_quotes`, and **Ask Genie** natural-language SQL assistant) featuring a **Category Catalog Browser**, **50+ Reviews Product Dropdown**, **Side-by-Side 4-Year Analysis**, **Head-to-Head Product Comparison**, and **Live Stream Integration**.
4. **6-View Interactive Web Application (`dashboard/`):** Midnight Carbon Streamlit + Plotly web application with optional live Databricks SQL Warehouse connectivity (`DATABRICKS_HOST`, `DATABRICKS_HTTP_PATH`, `DATABRICKS_TOKEN`) and automatic local Gold Parquet fallback.

---

## End-to-End Architecture

```mermaid
flowchart LR
    A["Raw Amazon Reviews 2023<br/>JSONL + Meta Catalog"] --> B["Stage A: Python & Polars<br/>Reservoir Sampling & +3Y Mapping<br/>raw_data/ (1,140,000 Reviews / 543,748 Products)"]
    B --> C["Stage B: Databricks Unity Catalog<br/>Volume: /Volumes/workspace/review_analytics/raw_files<br/>Bronze & Silver Delta: reviews_clean (1,139,264)"]
    C --> D["Stage C: Distributed NLP & ML<br/>PySpark MLlib + Scikit-Learn TF-IDF<br/>Selected: Logistic Regression (82.53% Acc)"]
    D --> E["Stage D: Gold Tables & Streaming<br/>agg_*, BUY/DON'T BUY (543,496), scalability_benchmark (16),<br/>dashboard_product_stars/quotes & stream_scored (06 + 09)"]
    E --> F1["Databricks AI/BI Lakeview Dashboard (08)<br/>Category Browser, Product Dropdown, Head-to-Head,<br/>AI_FORECAST, Scalability Heatmap & Ask Genie"]
    E --> F2["Databricks Notebook Dashboard (07)<br/>dbutils.widgets + Matplotlib Focus View"]
    E --> F3["ReviewSense Web Platform (dashboard/)<br/>6-View Streamlit + Plotly App<br/>(Optional Databricks SQL Connector)"]
```

---

## Dataset Design & Provenance

- **Source:** [McAuley Lab Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) (`raw/review_categories/` + `raw/meta_categories/`).
- **6 Categories:** `Electronics`, `Home and Kitchen`, `Health and Household`, `Beauty and Personal Care`, `Sports and Outdoors`, and `Books`.
- **Temporal Prototype Mapping (`+3 Year Shift`):** Because Amazon Reviews 2023 ends around September 2023, genuine 2020–2023 reviews were shifted forward by exactly 3 years (`2020 → 2023`, `2021 → 2024`, `2022 → 2025`, `2023 → 2026`), preserving genuine text, star ratings, seasonal patterns, `original_timestamp`, `date_shifted = True`, and **`is_synthetic = False`** (0% synthetic records).
- **Rating-Derived Sentiment Labels:** `1–2 Stars → Negative (0)`, `3 Stars → Neutral (1)`, `4–5 Stars → Positive (2)`.
- **Variant Grouping:** Products are grouped strictly by Amazon `parent_asin` so color/size variations stay consolidated under one canonical product entry.

### Yearly Cohort & Category Breakdown (`raw_data/` & `agg_year_summary`)

| Category | 2023 (Src 2020) | 2024 (Src 2021) | 2025 (Src 2022) | 2026 (Src 2023 Jan–Sep) | Raw Total |
|---|---:|---:|---:|---:|---:|
| **Electronics** | 48,400 | 52,000 | 58,900 | 63,000 | 222,300 |
| **Home and Kitchen** | 44,000 | 54,600 | 62,000 | 66,500 | 227,100 |
| **Health and Household** | 35,200 | 44,200 | 58,900 | 73,500 | 211,800 |
| **Beauty and Personal Care** | 37,400 | 46,800 | 58,900 | 70,000 | 213,100 |
| **Sports and Outdoors** | 28,600 | 36,400 | 43,400 | 49,000 | 157,400 |
| **Books** | 26,400 | 26,000 | 27,900 | 28,000 | 108,300 |
| **Raw Sampled Total** | **220,000** | **260,000** | **310,000** | **350,000** | **1,140,000** |
| **After Spark Cleaning (`reviews_clean`)** | **219,790** | **259,807** | **309,846** | **349,821** | **1,139,264** |

### Yearly Sentiment & Rating Metrics (`results/year_summary.csv` & `agg_year_summary`)

| Year | Cleaned Reviews | Positive % | Neutral % | Negative % | Avg Rating |
|---|---:|---:|---:|---:|---:|
| **2023** | 219,790 | 79.20% | 6.41% | 14.39% | 4.24 |
| **2024** | 259,807 | 76.00% | 6.93% | 17.07% | 4.13 |
| **2025** | 309,846 | 74.34% | 7.22% | 18.44% | 4.07 |
| **2026** | 349,821 | 75.59% | 6.97% | 17.45% | 4.10 |
| **All** | **1,139,264** | **76.04%** | **6.92%** | **17.04%** | **4.12** |

---

## 5-Stage / 15-Phase Execution & Team Ownership

| Stage | Phases | Owner | Scope & Deliverables | Key Files |
|---|---|---|---|---|
| **A. Data Engineering** | 1–4 | K. Sai Sreenidhi | Inspect multi-GB JSONL logs, reservoir-sample 4 yearly datasets, join `meta_*.jsonl` catalog details, validate schema/integrity rules, package `raw_data/` | `scripts/inspect_dataset.py`, `build_yearly_datasets.py`, `add_product_info.py`, `validate_datasets.py`, `raw_data/*` |
| **B. Databricks Lakehouse** | 5–6 | K. Sai Sreenidhi | Upload Parquet datasets to Unity Catalog Volumes, create Bronze Delta tables (`reviews_all`, `products`), clean text & label (`reviews_clean`) | `Data_Bricks(files)/01_setup_and_load.ipynb`, `02_clean_and_label.ipynb` |
| **C. Distributed NLP & ML** | 7–8 | K. Sai Sreenidhi | Deterministic 80/20 `review_id` split, negation-preserving tokenization (`not`, `no`, `never`), TF-IDF vectorization, Logistic Regression vs. Naive Bayes vs. Random Forest | `Data_Bricks(files)/03_train_models.py`, `scripts/build_local_gold.py` |
| **D. Gold Analytics, Advisor & Streaming** | 9–12 | Lakshya Yarlagadda | Batch Gold tables (`reviews_scored`, `agg_*`), lift (`> 1.3`) keywords, 9 complaint themes, 7-factor `BUY`/`DON'T BUY` advisor (`543,496` products), Spark Structured Streaming (`stream_scored`) + live event producer | `Data_Bricks(files)/04_historical_analytics.py`, `05_search_and_recommend.py`, `06_streaming_reviews.py`, `09_realtime_stream_producer.py` |
| **E. Real-Time Dashboards, Genie AI & Scaling** | 13–15 | Lakshya Yarlagadda | **4-Page Real-Time Databricks AI/BI Dashboard** (`08_lakeview_dashboard.json`) + linked **Genie Space** (`ReviewSense AI Advisor`), Notebook Dashboard (`07`), 6-view **Streamlit App** (`dashboard/*`), 16-run scalability Delta table & docs | `Data_Bricks(files)/07_databricks_dashboard.py`, `08_databricks_sql_queries.sql`, `08_lakeview_dashboard.json`, `dashboard/*` |

---

## Complete Repository File Reference (Every File Labeled in Detail)

### 1. Root Files
| File | Purpose / Detailed Description |
|---|---|
| `README.md` | Master technical documentation, architecture, benchmarks, schemas, and full file catalog |
| `VIVA_PREPARATION_GUIDE.md` | 4-minute end-semester live demo script, memorized KPI cheat-sheet, and 10 anticipated viva Q&A answers |
| `requirements.txt` | Python dependencies for local execution and Streamlit Community Cloud (`streamlit`, `plotly`, `pandas`, `pyarrow`, `scikit-learn`, `joblib`, `databricks-sql-connector`) |
| `requirements_dashboard.txt` | Dashboard-focused Python package requirements list |
| `run_dashboard.bat` | Windows Command Prompt launcher that starts `dashboard/app.py` on `0.0.0.0:8501` |
| `run_dashboard.ps1` | Windows PowerShell launcher with network IP printout for same-Wi-Fi demo sharing |
| `share_public_link.bat` | Launches Streamlit alongside a Cloudflare quick tunnel (`https://*.trycloudflare.com`) for public sharing |
| `.gitignore` | Excludes large unsharded `data/processed/*.parquet` (>100 MB), duplicate `data/2023–2026/`, `data/gold/product_recommendations.parquet`, `tools/`, and Python caches |
| `.streamlit/config.toml` | Streamlit Midnight Carbon dark theme configuration (`#090b10` background, `#818cf8` primary accent) |

### 2. `raw_data/` — Complete Lossless Raw Sampled Dataset (`30` Parquet Files + Manifest)
> **Full row-by-row inventory & Python/PySpark load snippets:** see [raw_data/README.md](raw_data/README.md). Every file is `zstd`-compressed (`10.73–30.36 MB`, well under GitHub's `100 MB` limit).

- **`raw_data/README.md`** — Detailed data dictionary, schema specification (`26` review columns, `9` product columns), and exact sizes/row counts for all 30 files.
- **`raw_data/2023/` (`220,000` rows, `84.30 MB`):**
  - `raw_reviews_2023_beauty.parquet` (`37,400` rows, `12.83 MB`)
  - `raw_reviews_2023_books.parquet` (`26,400` rows, `12.19 MB`)
  - `raw_reviews_2023_electronics.parquet` (`48,400` rows, `18.72 MB`)
  - `raw_reviews_2023_health_household.parquet` (`35,200` rows, `12.66 MB`)
  - `raw_reviews_2023_home_kitchen.parquet` (`44,000` rows, `17.17 MB`)
  - `raw_reviews_2023_sports.parquet` (`28,600` rows, `10.73 MB`)
- **`raw_data/2024/` (`260,000` rows, `103.47 MB`):**
  - `raw_reviews_2024_beauty.parquet` (`46,800` rows, `16.79 MB`)
  - `raw_reviews_2024_books.parquet` (`26,000` rows, `12.46 MB`)
  - `raw_reviews_2024_electronics.parquet` (`52,000` rows, `20.99 MB`)
  - `raw_reviews_2024_health_household.parquet` (`44,200` rows, `16.66 MB`)
  - `raw_reviews_2024_home_kitchen.parquet` (`54,600` rows, `22.30 MB`)
  - `raw_reviews_2024_sports.parquet` (`36,400` rows, `14.27 MB`)
- **`raw_data/2025/` (`310,000` rows, `130.88 MB`):**
  - `raw_reviews_2025_beauty.parquet` (`58,900` rows, `22.56 MB`)
  - `raw_reviews_2025_books.parquet` (`27,900` rows, `13.49 MB`)
  - `raw_reviews_2025_electronics.parquet` (`58,900` rows, `25.70 MB`)
  - `raw_reviews_2025_health_household.parquet` (`58,900` rows, `23.55 MB`)
  - `raw_reviews_2025_home_kitchen.parquet` (`62,000` rows, `27.33 MB`)
  - `raw_reviews_2025_sports.parquet` (`43,400` rows, `18.25 MB`)
- **`raw_data/2026/` (`350,000` rows, `150.40 MB`):**
  - `raw_reviews_2026_beauty.parquet` (`70,000` rows, `27.41 MB`)
  - `raw_reviews_2026_books.parquet` (`28,000` rows, `13.27 MB`)
  - `raw_reviews_2026_electronics.parquet` (`63,000` rows, `28.22 MB`)
  - `raw_reviews_2026_health_household.parquet` (`73,500` rows, `30.08 MB`)
  - `raw_reviews_2026_home_kitchen.parquet` (`66,500` rows, `30.36 MB`)
  - `raw_reviews_2026_sports.parquet` (`49,000` rows, `21.06 MB`)
- **`raw_data/products_catalog/` (`543,748` unique products, `162.52 MB`):**
  - `raw_products_catalog_part_01.parquet` through `raw_products_catalog_part_06.parquet` (`90,623–90,625` rows each, `25.15–29.21 MB` each) — lossless `zstd`-sharded copy of `products.parquet` (`meta_*.jsonl` catalog attributes keyed by `parent_asin`).

### 3. `Data_Bricks(files)/` — Databricks Notebooks, SQL & Real-Time Lakeview Dashboard (`11` Files)
| File | Detailed Description |
|---|---|
| `01_setup_and_load.ipynb` | Creates `workspace.review_analytics` and UC volume `/Volumes/workspace/review_analytics/raw_files`; loads Parquet inputs into Bronze Delta tables `reviews_2023`–`reviews_2026`, `reviews_all` (`1.14M`), and `products` (`543,748`) |
| `02_clean_and_label.ipynb` | Silver ETL: strips HTML/URLs, expands `n't → not` to preserve negation, deduplicates, drops empty/link-only text (`736` rows), and derives proxy sentiment labels into `reviews_clean` (`1,139,264` rows) |
| `03_train_models.py` | Distributed PySpark MLlib training (`RegexTokenizer` → negation-preserving `StopWordsRemover` → `HashingTF` (262,144 features) → `IDF`) on deterministic 80/20 `review_id` split (`912,260` train rows); compares Logistic Regression, Naive Bayes, and Random Forest; persists `best_sentiment_model` & `model_metrics` |
| `04_historical_analytics.py` | Batch-scores all `1,139,264` reviews (`reviews_scored`) and materializes Gold summary Delta tables: `agg_year_summary`, `agg_year_category`, `agg_monthly`, `agg_brand`, `agg_product_year`, `agg_top_words` (`lift > 1.3`), and `agg_complaints` |
| `05_search_and_recommend.py` | Computes per-product stats, 8-aspect sentiment (`product_aspect_sentiment`), 9 complaint themes (`product_complaints`), and 7-factor `0–100` BUY scores across `543,496` products (`product_recommendations`) |
| `06_streaming_reviews.py` | Spark Structured Streaming micro-batch simulator: writes 1,000 JSON events across 5 files into `stream_input`, transforms via `best_sentiment_model`, and appends scored records + `is_negative_alert` to `stream_scored` |
| `07_databricks_dashboard.py` | Interactive 13-cell Databricks Notebook Dashboard using `dbutils.widgets`, Midnight Carbon Matplotlib PNG visuals, and `display()` Delta grids for Focus/Present mode |
| `08_databricks_sql_queries.sql` | 9 standalone Spark SQL queries for Databricks SQL Editor / ad-hoc exploration over `workspace.review_analytics` |
| `08_lakeview_dashboard.json` | Complete **4-Page Real-Time Databricks AI/BI (Lakeview) Dashboard** spec (`24` live SQL datasets, Global Filters, `AI_FORECAST`, Category Catalog Browser, 50+ Reviews Product Dropdown, Head-to-Head Compare, Scalability Heatmap, and linked Genie Space `01f1f0c9819b12798bf8495b2f254473`) |
| `09_realtime_stream_producer.py` | Interactive live-stream event producer notebook with widgets (`parent_asin`, `rating`, `review_title`, `review_text`, `mode`) that emits new JSON events into `live_input` and streams them via `best_sentiment_model` into `stream_scored` |
| `DATABRICKS_DASHBOARD_GUIDE.md` | Step-by-step execution, Lakeview demo walkthrough, Genie integration guide, and SQL Warehouse connector setup |

### 4. `scripts/` — Local Python Big Data Engineering Pipeline (`6` Files)
| File | Detailed Description |
|---|---|
| `inspect_dataset.py` | Streaming line-by-line inspector for multi-GB `.jsonl`/`.gz`/`.parquet` files reporting schemas, yearly counts, and rating distributions |
| `build_yearly_datasets.py` | Memory-safe reservoir sampler (`seed = 42`) that extracts `1,140,000` reviews across 2020–2023, applies the `+3 Year Shift`, and writes `data/<year>/<cat>/reviews.parquet` + `data/processed/reviews_<year>.parquet` |
| `add_product_info.py` | Streams `meta_*.jsonl` files, keeps only matched `parent_asin` entries (`543,748`), joins `product_title`, `brand`, `price`, ratings, and features onto every review, and saves `products.parquet` |
| `validate_datasets.py` | Automated integrity checker verifying row counts, non-null schemas, rating bounds (`1–5`), `+3Y` shifts, and `is_synthetic = False` |
| `split_large_files.py` | Utility to split `>4 GB` `.jsonl` files into `3.5 GB` parts on line boundaries for FAT32 drives |
| `build_local_gold.py` | Builds all local Gold Parquet tables (`data/gold/*`), trains local TF-IDF (`80,000` features) Logistic Regression & Naive Bayes models (`models/*.joblib`), runs the 16-run partition scalability benchmark, and exports `results/*.csv` |

### 5. `data/gold/`, `models/`, `results/`, and `dashboard/`
| Folder / File | Detailed Description |
|---|---|
| **`data/gold/` (`16` Parquet files + `4` shards)** | Pre-computed Gold analytics powering instant Streamlit rendering: `agg_year_summary.parquet`, `agg_year_category.parquet`, `agg_monthly.parquet`, `agg_brand.parquet`, `agg_top_words.parquet`, `agg_complaints.parquet`, `agg_rating_dist.parquet`, `product_aspect_sentiment.parquet`, `product_complaints.parquet`, `product_sample_reviews.parquet`, `stream_sample_pool.parquet`, `model_metrics.parquet`, `confusion_matrices.parquet`, `top_lr_features.parquet`, `scalability_results.parquet`, and `product_recommendations_shards/part_1..4.parquet` (`<49 MB` each, `543,496` products) |
| **`models/` (`3` `.joblib` files)** | `tfidf_vectorizer.joblib` (`0.94 MB`), `sentiment_lr.joblib` (`0.86 MB`), `sentiment_nb.joblib` (`3.37 MB`) for instant token-level edge inference in the Streamlit UI |
| **`results/` (`8` CSV exports)** | Report-ready tables: `dataset_summary.csv`, `reviews_per_category_year.csv`, `year_summary.csv`, `year_category_sentiment.csv`, `rating_distribution.csv`, `complaint_themes.csv`, `model_metrics.csv`, `scalability_benchmark_16_runs.csv` |
| **`dashboard/app.py` & `utils.py`** | Streamlit top-navbar router (`st.navigation`), Midnight Carbon CSS, lazy zstd shard loader, live ML helpers, and optional Databricks SQL Warehouse connector |
| **`dashboard/views/` (`6` interactive pages)** | `home.py` (overview & quick search), `historical.py` (4-year market & complaint heatmaps), `search.py` (Buying Advisor + 6-axis comparison radar), `ml_models.py` (model comparison + live token checker + batch CSV scorer), `streaming.py` (5,000-review stream simulator), `scalability.py` (16-run benchmark + academic scope) |

---

## Databricks Lakehouse Execution (`workspace.review_analytics`)

All notebooks `01`–`07` + `09` and the Lakeview AI/BI Dashboard run on **Databricks Free Edition Serverless compute** (`Serverless Starter Warehouse`, ID `02043dcc3e2554c8`).

### Verified Unity Catalog Delta Tables (`14` Tables)

| Delta Table | Row Count | Stage / Purpose |
|---|---:|---|
| `reviews_2023` / `2024` / `2025` / `2026` | 220K / 260K / 310K / 350K | Raw yearly Bronze Delta ingestion from `/Volumes/workspace/review_analytics/raw_files` |
| `reviews_all` / `products` | 1,140,000 / 543,748 | Combined Bronze review log & product catalog |
| `reviews_clean` / `reviews_scored` | 1,139,264 / 1,139,264 | Cleaned, deduplicated & ML-scored Silver/Gold reviews |
| `agg_year_summary` / `agg_year_category` | 5 / 24 | Executive KPI rollups by year and category |
| `agg_monthly` / `agg_brand` / `agg_product_year` | 258 / 3,955 / 709,300 | Time-series trends, brand scorecards & annual product rollups |
| `agg_top_words` / `agg_complaints` / `model_metrics` | 750 / 216 / 3 | Distinctive words (`lift > 1.3`), complaint themes & MLlib evaluation log |
| `product_aspect_sentiment` / `product_complaints` | 685,699 / 197,911 | Per-product aspect sentiment (`8` aspects) & complaint drivers (`9` themes) |
| `product_recommendations` | 543,496 | Explainable verdicts (`BUY`: `3,074`, `DON'T BUY`: `1,220`, `INSUFFICIENT DATA`: `539,202` in Databricks) |
| `stream_scored` | 999+ | Spark Structured Streaming micro-batch output + negative alerts (grows live via `09_realtime_stream_producer.py`) |
| `scalability_benchmark` | 16 | 4 dataset scales (`10K`–`500K`) × 4 Spark partition counts (`2`–`16`) benchmark table |
| `dashboard_product_stars` | 699,091 | Pre-aggregated 1–5 star counts per product for sub-second dashboard rendering |
| `dashboard_review_quotes` | 947,051 | Slimmed top-8 customer review quotes per product (eliminates full-text table scans in UI) |

---

## ML Model Benchmarks & Explainable BUY Formula

### 1. Databricks Distributed PySpark MLlib (`03_train_models.py` — `912,260` Train / `227,004` Test Rows)

| Model | Status | Accuracy | Macro F1 | Weighted F1 | Neg Recall | Neu Recall | Pos Recall | Train Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`logistic_regression`** | **Selected Best** | **82.53%** | **0.6644** | **0.8466** | **74.64%** | 51.40% | **87.12%** | 27.71s |
| `naive_bayes` | Baseline | 77.69% | 0.6174 | 0.8051 | 74.44% | 47.57% | 81.15% | 14.3s |
| `random_forest` | Baseline | 75.46% | 0.5866 | 0.7821 | 67.14% | 42.14% | 80.33% | 42.4s |

### 2. Local Edge Inference Benchmark (`results/model_metrics.csv` — `911,272` Train / `227,992` Test Rows)

| Model | Status | Accuracy | Macro F1 | Weighted F1 | Neg Recall | Neu Recall | Pos Recall | Train Rows |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | **Selected** | 79.97% | **0.6601** | 0.8323 | **74.34%** | 61.49% | 82.93% | 911,272 |
| **Naive Bayes** | Baseline | **80.05%** | 0.6597 | **0.8335** | 73.87% | **62.73%** | **83.02%** | 911,272 |
| **Random Forest** | Baseline | 77.28% | 0.6025 | 0.7965 | 67.78% | 42.52% | 82.59% | 150,000 |

### 3. Explainable BUY / DON'T BUY Scoring (`0–100`)
- **20%** Rating-based Positive % (`4–5` stars) + **20%** Scaled Avg Rating (`(avg_rating - 1) / 4 * 100`)
- **15%** ML-Predicted Positive % + **15%** Recent-Year Positive %
- **10%** Multi-Year Trend + **10%** Cross-Year Consistency + **10%** Complaint Inversion (`100 - negative_pct`)
- **Rules:** `< 20` reviews → **`INSUFFICIENT DATA`** (`539,202`); `>= 20` & score `>= 65` → **`BUY`** (`3,074` Databricks); `>= 20` & score `< 65` → **`DON'T BUY`** (`1,220` Databricks).

### 4. 16-Run Scalability Benchmark (`scalability_benchmark`)
- **500,000 reviews:** `2` parts = `77.68s` (`6,436.3 rev/s`), `4` parts = `70.04s` (`7,139.2 rev/s`), `8` parts = `81.32s` (`6,148.3 rev/s`), **`16` parts = `55.44s` (`9,019.1 rev/s`)**.
- **Peak Overall Throughput:** **`9,039.9 rev/s`** (`10,000` reviews @ `2` partitions in `1.106s`).

---

## Real-Time Databricks AI/BI Dashboard & Genie AI (`08_lakeview_dashboard.json`)

Deployed as **`ReviewSense AI — Real-Time 4-Year Buying Advisor`** (`24` SQL datasets, Global Filters, and linked **Genie Space `ReviewSense AI Advisor`**):

1. **Page 1 — `Real-Time Product Advisor`:**
   - Inline top controls: `1. Choose Category`, `2. Select Product (50+ Reviews Dropdown)` (cascades cleanly across all `842` high-volume products), `3. Search Any Product / Brand / ASIN` (searches all `543,496` products), and `4. Verdict Filter` (`BUY`, `DON'T BUY`, `INSUFFICIENT DATA`), plus Global `Confidence` & `4-Yr Review Count` range slider.
   - **Side-by-Side Layout:** Left panel lists **all dataset products in the selected Category** (`Products in Selected Category`); Right panels render that product's **4-Year Reviews (`2023–2026 + Stream`)** and **4-Year Positive % Trajectory** immediately beside the list, followed by the **7-Factor BUY Score Breakdown**, **1–5 Star Distribution** (`dashboard_product_stars`), **Aspect Strengths**, **Top Complaints**, **Verdict Mix**, **Full Decision Summary**, and **Live Stream & Review Quotes** (`dashboard_review_quotes`).
2. **Page 2 — `Head-to-Head Compare`:**
   - Independent **Product A vs. Product B** dropdowns, keyword searches, KPIs, 4-year positive % trend lines, aspect strength comparisons, and buying scorecards.
3. **Page 3 — `4-Year & Live Stream`:**
   - Macro 4-year KPIs, 100%-stacked sentiment composition, category × year grouped comparison, **6-month `AI_FORECAST` monthly review volume** (excluding partial `2026-09` with `2026 Surge` annotation), **Monthly Sentiment Trajectory**, and live `stream_scored` negative alert feed (`17.1%` alert rate).
4. **Page 4 — `NLP, ML & Scalability`:**
   - `16`-run Spark partition runtime curves, **Throughput Heatmap**, **16-Partition Stage Breakdown**, **Top 8 Positive & Top 8 Negative Distinctive NLP Tokens** (`"not"` at `221,170` mentions / `2.09x` lift), **MLlib Classifier Benchmark**, **Category Complaints**, and **Top Brands Scorecard**.

---

## Quick Start

### 1. Deploy / Update the Real-Time Databricks AI/BI Dashboard (CLI)
```bash
databricks auth login --host https://<your-workspace-host> --profile reviewsense

databricks lakeview create \
  --display-name "ReviewSense AI — Real-Time 4-Year Buying Advisor" \
  --warehouse-id "<your-sql-warehouse-id>" \
  --dataset-catalog workspace \
  --dataset-schema review_analytics \
  --serialized-dashboard "$(cat 'Data_Bricks(files)/08_lakeview_dashboard.json')" \
  --profile reviewsense
```
Run **`Data_Bricks(files)/09_realtime_stream_producer.py`** in Databricks to push live review events through Spark Structured Streaming into `stream_scored` and watch the dashboard recalculate `live_buy_score` and 4-year trends live.

### 2. Run Locally (Streamlit Website)
```bash
git clone https://github.com/Lakshya-dot/Product-Review-BigData-Analytics.git
cd Product-Review-BigData-Analytics
pip install -r requirements.txt
streamlit run dashboard/app.py
```
On Windows: double-click `run_dashboard.bat` (`http://localhost:8501`) or `share_public_link.bat` for an instant Cloudflare tunnel URL.

### 3. Deploy 24/7 on Streamlit Community Cloud
1. Open **[share.streamlit.io](https://share.streamlit.io)** and select **`Lakshya-dot/Product-Review-BigData-Analytics`**, branch **`main`**, entry file **`dashboard/app.py`**.
2. Click **Deploy** — all Gold tables, sharded product recommendations, and fitted ML models are committed cleanly.

---

## Limitations & Future Enhancements

- **Proxy Labels:** Labels are derived from 1–5 star ratings rather than manual sentiment annotation.
- **Sarcasm & Long-Range Context:** Bag-of-words TF-IDF struggles with subtle sarcasm; upgrading to fine-tuned transformers (**DistilBERT / RoBERTa**) via serverless GPU (`databricks-ai-runtime`) or Databricks SQL `ai_query()` is the natural next step.
- **Incremental Gold Pipelines:** Converting batch Gold tables (`product_recommendations`, `agg_product_year`, `product_aspect_sentiment`) to **Lakeflow Spark Declarative Pipelines (Streaming Tables + Materialized Views)** with continuous Kafka ingestion and automated Lakeview refresh schedules.
- **Fake / Bot Review Anomaly Detection:** Weighting verified-purchase status and reviewer burst anomalies inside the 7-factor BUY score.
