# Databricks Execution & Dashboard Guide (`workspace.review_analytics`)

This guide documents the complete Databricks workflow for **Team No. 1** (`23RAI351` Big Data Analytics), including all **10 Databricks assets**, verified execution outputs on **Databricks Free Edition Serverless compute**, the **4-Page Real-Time AI/BI Dashboard + Genie AI Space**, live streaming demo steps, and optional SQL Warehouse streaming into the Streamlit website.

---

## 1. Completed Databricks Pipeline (`01` through `09`)

All notebooks & dashboards reside under `/Users/lakshyayarlagadda2008@gmail.com/Review_Sentiment_BigData` and operate on Unity Catalog schema **`workspace.review_analytics`**:

1. **`01_setup_and_load.ipynb` (Phase 5 — Bronze Ingestion)**
   - Creates `workspace.review_analytics` and volume `/Volumes/workspace/review_analytics/raw_files`.
   - Loads uploaded Parquet files into Delta tables: `reviews_2023` (`220,000`), `reviews_2024` (`260,000`), `reviews_2025` (`310,000`), `reviews_2026` (`350,000`), `reviews_all` (`1,140,000`), and `products` (`543,748`).
2. **`02_clean_and_label.ipynb` (Phase 6 — Silver ETL)**
   - Cleans review text, normalizes fields, deduplicates, and derives sentiment proxy labels (`1–2` Neg, `3` Neu, `4–5` Pos) -> `reviews_clean` (`1,139,264` rows).
3. **`03_train_models.py` (Phases 7–8 — Distributed PySpark MLlib)**
   - Deterministic `review_id` split (`912,260` train rows); trains balanced TF-IDF (`HashingTF` + `IDF`) classifiers:
     - **`logistic_regression` (Best):** `82.53%` accuracy, `0.6644` Macro F1, `0.8466` Weighted F1 (`27.71s`).
     - **`naive_bayes`:** `77.69%` accuracy, `0.6174` Macro F1.
     - **`random_forest`:** `75.46%` accuracy, `0.5866` Macro F1.
   - Persists best pipeline to `/Volumes/workspace/review_analytics/models/best_sentiment_model` and metrics to `workspace.review_analytics.model_metrics`.
4. **`04_historical_analytics.py` (Phase 9 — Gold Summary Tables)**
   - Scores all `1,139,264` reviews (`reviews_scored`) and builds `agg_year_summary` (`5`), `agg_year_category` (`24`), `agg_monthly` (`258`), `agg_brand` (`3,955`), `agg_product_year` (`709,300`), `agg_top_words` (`750`), and `agg_complaints` (`216`).
5. **`05_search_and_recommend.py` (Phases 10–11 — BUY / DON'T BUY Advisor)**
   - Joins aspect sentiment and complaints with weighted 7-factor scoring across `543,496` products into `product_recommendations` (`BUY`: `3,074`, `DON'T BUY`: `1,220`, `INSUFFICIENT DATA`: `539,202`).
6. **`06_streaming_reviews.py` (Phase 12 — Spark Structured Streaming)**
   - Simulates micro-batch ingestion over 2026 JSON batches using the saved PySpark MLlib model, writing `999` scored records and negative review alerts into `stream_scored`.
7. **`07_databricks_dashboard.py` (Phases 13–14 — Interactive Databricks Notebook Dashboard)**
   - Interactive 13-cell notebook dashboard with 4 live filter widgets (`1. Year`, `2. Category`, `3. Product Search`, `4. Verdict Filter`), 8 Midnight Carbon Matplotlib PNG visuals, and 4 `display()` Delta grids for **Focus/Present** mode.
8. **`08_databricks_sql_queries.sql` (AI/BI SQL Reference Queries)**
   - 9 ready-to-paste Spark SQL queries targeting `workspace.review_analytics.*` for Databricks SQL Editor.
9. **`08_lakeview_dashboard.json` (Production 4-Page Real-Time Databricks AI/BI Dashboard + Genie AI Space)**
   - Full Lakeview serialized dashboard (`20` live SQL datasets, Global `Category` filter bar, and linked **Ask Genie** Space `ReviewSense AI Advisor`) covering:
     - **Page 1 (`Real-Time Product Advisor`):** Live `Product Input (Name / Brand / ASIN)`, `Exact Parent ASIN`, `Verdict`, `Confidence`, and `4-Yr Review Count` range slider; merges 4-year tables with unarchived `stream_scored` events in real time to recompute `live_buy_score`, `live_recommendation`, 4-year volume & trajectory, 7-factor breakdown, 1–5 star distribution, aspects, complaints, and review feed.
     - **Page 2 (`Head-to-Head Compare`):** Side-by-side Product A vs. Product B inputs, KPIs, 4-year trajectories, and scorecards.
     - **Page 3 (`4-Year & Live Stream`):** Macro KPIs, 100%-stacked yearly sentiment, category comparison, 6-month `AI_FORECAST`, and `stream_scored` alerts.
     - **Page 4 (`NLP, ML & Scalability`):** 16-run `scalability_benchmark` Delta table (`line` + `heatmap` + stage breakdown), negation-preserving `agg_top_words`, MLlib benchmark, category complaints, and top brands.
10. **`09_realtime_stream_producer.py` (Interactive Live Stream Producer)**
    - Accepts widget inputs (`parent_asin`, `rating`, `review_title`, `review_text`, or `Simulate 10 Random Live Events`), writes JSON events to `/Volumes/workspace/review_analytics/live_input`, scores them with `best_sentiment_model` via Spark Structured Streaming, and appends to `stream_scored` so the AI/BI Dashboard updates live.

---

## 2. How to Demo the Real-Time Databricks AI/BI Dashboard

1. Open **Analytics → Dashboards → `ReviewSense AI — Real-Time 4-Year Buying Advisor`** (or your published `/sql/dashboardsv3/<dashboard_id>/published` URL).
2. On **Page 1 (`Real-Time Product Advisor`)**:
   - Type any product keyword (e.g., `echo dot`, `anker`, `yoga mat`) into **`1. Product Input (Name / Brand / ASIN)`** and press **Enter** — all KPIs, 4-year charts (`2023–2026`), 7-factor breakdown, 1–5 star distribution, scorecard table, aspects, complaints, and review feed update live.
   - Copy any `Parent ASIN` (e.g., `B07H65KP63`) into **`2. Exact Parent ASIN`** to isolate a single product.
3. Switch to **Page 2 (`Head-to-Head Compare`)** to compare two products side-by-side, **Page 3 (`4-Year & Live Stream`)** for `AI_FORECAST` & live stream alerts, and **Page 4 (`NLP, ML & Scalability`)** for the 16-run Spark partition scalability heatmap and `agg_top_words` lift table.
4. Click **Ask Genie** at the top of the dashboard to query Unity Catalog tables in plain English (e.g., *"Should I buy Echo Dot B07H65KP63?"*).
5. *(Live Streaming Demo)* Open **`09_realtime_stream_producer`**, enter a `parent_asin` and custom review text, click **Run all**, and click **Refresh** in the dashboard to watch `New Stream`, review count, and `Live BUY Score` update in real time.

---

## 3. Optional: Connect the Streamlit Website to Live Databricks SQL Warehouse

Your Streamlit app (`dashboard/app.py`) reads local Gold Parquet shards by default so it runs offline with zero latency. To query **live Databricks Unity Catalog Delta tables** instead:

1. Ensure the optional connector is installed:
   ```bash
   pip install databricks-sql-connector
   ```
2. Set the 3 workspace environment variables (from **SQL Warehouses → Connection details** and **User Settings → Access tokens**):
   ```powershell
   $env:DATABRICKS_HOST = "dbc-ce6da86c-6085.cloud.databricks.com"
   $env:DATABRICKS_HTTP_PATH = "/sql/1.0/warehouses/<warehouse-id>"
   $env:DATABRICKS_TOKEN = "<your-personal-access-token>"
   ```
3. Launch `streamlit run dashboard/app.py`. When those 3 variables are present, `dashboard/utils.py` queries `SELECT * FROM workspace.review_analytics.<table>` live; otherwise it automatically falls back to local Gold Parquet.
