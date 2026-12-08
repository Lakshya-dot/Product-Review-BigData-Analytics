# Raw Dataset Archive (`raw_data/`)

This folder contains the complete, lossless **raw sampled Amazon Reviews 2023 + Product Catalog** dataset used in **ReviewSense Analytics (`23RAI351` – Big Data Analytics, Team 1)**, packaged as `zstd`-compressed Apache Parquet files (`< 31 MB` per file) for clean GitHub versioning and reproducible execution in **Databricks** or **Python/PySpark**.

- **Total Reviews:** `1,140,000` genuine Amazon customer reviews across **4 yearly cohorts (`2023–2026`)** and **6 categories** (`469.07 MB` total across 24 Parquet files).
- **Total Products:** `543,748` unique Amazon `parent_asin` catalog records (`162.52 MB` total across 6 Parquet shards).
- **Provenance & `+3 Year Shift`:** Derived via reservoir sampling (`seed = 42`) from [McAuley Lab Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023). Because the source dataset ends around September 2023, `2020–2023` timestamps were shifted forward by exactly `+3 years` (`2020 → 2023`, `2021 → 2024`, `2022 → 2025`, `2023 → 2026`), preserving genuine text, star ratings, `original_timestamp`, `date_shifted = True`, and **`is_synthetic = False`** (0% synthetic records).

---

## 1. Detailed File Inventory (`30` Parquet Files)

### A. 2023 Cohort (`220,000` Reviews — Source Year `2020`, `84.30 MB`)
| File Path | Category | Rows | Size (MB) | Description |
|---|---|---:|---:|---|
| `raw_data/2023/raw_reviews_2023_beauty.parquet` | Beauty and Personal Care | 37,400 | 12.83 | Raw sampled 2020 Beauty & Personal Care reviews shifted to 2023 + joined metadata |
| `raw_data/2023/raw_reviews_2023_books.parquet` | Books | 26,400 | 12.19 | Raw sampled 2020 Books reviews shifted to 2023 + joined metadata |
| `raw_data/2023/raw_reviews_2023_electronics.parquet` | Electronics | 48,400 | 18.72 | Raw sampled 2020 Electronics reviews shifted to 2023 + joined metadata |
| `raw_data/2023/raw_reviews_2023_health_household.parquet` | Health and Household | 35,200 | 12.66 | Raw sampled 2020 Health & Household reviews shifted to 2023 + joined metadata |
| `raw_data/2023/raw_reviews_2023_home_kitchen.parquet` | Home and Kitchen | 44,000 | 17.17 | Raw sampled 2020 Home & Kitchen reviews shifted to 2023 + joined metadata |
| `raw_data/2023/raw_reviews_2023_sports.parquet` | Sports and Outdoors | 28,600 | 10.73 | Raw sampled 2020 Sports & Outdoors reviews shifted to 2023 + joined metadata |

### B. 2024 Cohort (`260,000` Reviews — Source Year `2021`, `103.47 MB`)
| File Path | Category | Rows | Size (MB) | Description |
|---|---|---:|---:|---|
| `raw_data/2024/raw_reviews_2024_beauty.parquet` | Beauty and Personal Care | 46,800 | 16.79 | Raw sampled 2021 Beauty & Personal Care reviews shifted to 2024 + joined metadata |
| `raw_data/2024/raw_reviews_2024_books.parquet` | Books | 26,000 | 12.46 | Raw sampled 2021 Books reviews shifted to 2024 + joined metadata |
| `raw_data/2024/raw_reviews_2024_electronics.parquet` | Electronics | 52,000 | 20.99 | Raw sampled 2021 Electronics reviews shifted to 2024 + joined metadata |
| `raw_data/2024/raw_reviews_2024_health_household.parquet` | Health and Household | 44,200 | 16.66 | Raw sampled 2021 Health & Household reviews shifted to 2024 + joined metadata |
| `raw_data/2024/raw_reviews_2024_home_kitchen.parquet` | Home and Kitchen | 54,600 | 22.30 | Raw sampled 2021 Home & Kitchen reviews shifted to 2024 + joined metadata |
| `raw_data/2024/raw_reviews_2024_sports.parquet` | Sports and Outdoors | 36,400 | 14.27 | Raw sampled 2021 Sports & Outdoors reviews shifted to 2024 + joined metadata |

### C. 2025 Cohort (`310,000` Reviews — Source Year `2022`, `130.88 MB`)
| File Path | Category | Rows | Size (MB) | Description |
|---|---|---:|---:|---|
| `raw_data/2025/raw_reviews_2025_beauty.parquet` | Beauty and Personal Care | 58,900 | 22.56 | Raw sampled 2022 Beauty & Personal Care reviews shifted to 2025 + joined metadata |
| `raw_data/2025/raw_reviews_2025_books.parquet` | Books | 27,900 | 13.49 | Raw sampled 2022 Books reviews shifted to 2025 + joined metadata |
| `raw_data/2025/raw_reviews_2025_electronics.parquet` | Electronics | 58,900 | 25.70 | Raw sampled 2022 Electronics reviews shifted to 2025 + joined metadata |
| `raw_data/2025/raw_reviews_2025_health_household.parquet` | Health and Household | 58,900 | 23.55 | Raw sampled 2022 Health & Household reviews shifted to 2025 + joined metadata |
| `raw_data/2025/raw_reviews_2025_home_kitchen.parquet` | Home and Kitchen | 62,000 | 27.33 | Raw sampled 2022 Home & Kitchen reviews shifted to 2025 + joined metadata |
| `raw_data/2025/raw_reviews_2025_sports.parquet` | Sports and Outdoors | 43,400 | 18.25 | Raw sampled 2022 Sports & Outdoors reviews shifted to 2025 + joined metadata |

### D. 2026 Cohort (`350,000` Reviews — Source Year `2023 Jan–Sep`, `150.40 MB`)
| File Path | Category | Rows | Size (MB) | Description |
|---|---|---:|---:|---|
| `raw_data/2026/raw_reviews_2026_beauty.parquet` | Beauty and Personal Care | 70,000 | 27.41 | Raw sampled 2023 Beauty & Personal Care reviews shifted to 2026 + joined metadata |
| `raw_data/2026/raw_reviews_2026_books.parquet` | Books | 28,000 | 13.27 | Raw sampled 2023 Books reviews shifted to 2026 + joined metadata |
| `raw_data/2026/raw_reviews_2026_electronics.parquet` | Electronics | 63,000 | 28.22 | Raw sampled 2023 Electronics reviews shifted to 2026 + joined metadata |
| `raw_data/2026/raw_reviews_2026_health_household.parquet` | Health and Household | 73,500 | 30.08 | Raw sampled 2023 Health & Household reviews shifted to 2026 + joined metadata |
| `raw_data/2026/raw_reviews_2026_home_kitchen.parquet` | Home and Kitchen | 66,500 | 30.36 | Raw sampled 2023 Home & Kitchen reviews shifted to 2026 + joined metadata |
| `raw_data/2026/raw_reviews_2026_sports.parquet` | Sports and Outdoors | 49,000 | 21.06 | Raw sampled 2023 Sports & Outdoors reviews shifted to 2026 + joined metadata |

### E. Master Product Catalog (`543,748` Unique Products — `162.52 MB`)
Sharded from `products.parquet` (`288.02 MB`) into 6 `zstd` Parquet parts so every file stays below `30 MB`:

| File Path | Rows | Size (MB) | Description |
|---|---:|---:|---|
| `raw_data/products_catalog/raw_products_catalog_part_01.parquet` | 90,625 | 28.04 | Product catalog shard 1 of 6 (`meta_*.jsonl` attributes keyed by `parent_asin`) |
| `raw_data/products_catalog/raw_products_catalog_part_02.parquet` | 90,625 | 29.21 | Product catalog shard 2 of 6 |
| `raw_data/products_catalog/raw_products_catalog_part_03.parquet` | 90,625 | 26.98 | Product catalog shard 3 of 6 |
| `raw_data/products_catalog/raw_products_catalog_part_04.parquet` | 90,625 | 25.15 | Product catalog shard 4 of 6 |
| `raw_data/products_catalog/raw_products_catalog_part_05.parquet` | 90,625 | 25.35 | Product catalog shard 5 of 6 |
| `raw_data/products_catalog/raw_products_catalog_part_06.parquet` | 90,623 | 27.80 | Product catalog shard 6 of 6 |

---

## 2. Schemas

### Review Files (`26` Columns)
`review_id`, `year`, `review_date`, `timestamp`, `category`, `category_key`, `rating`, `title`, `text`, `asin`, `parent_asin`, `user_id`, `helpful_vote`, `verified_purchase`, `has_images`, `original_timestamp`, `original_year`, `date_shifted`, `is_synthetic`, `product_title`, `brand`, `main_category`, `price`, `product_avg_rating`, `product_rating_count`, `product_features`

### Product Catalog Shards (`9` Columns)
`parent_asin`, `category_key`, `product_title`, `brand`, `main_category`, `price`, `product_avg_rating`, `product_rating_count`, `product_features`

---

## 3. Quick Load Examples

### Python / Pandas
```python
import glob, pandas as pd

# Load one year + category
df_elec_2026 = pd.read_parquet("raw_data/2026/raw_reviews_2026_electronics.parquet")

# Load all 1,140,000 raw reviews
df_all_reviews = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob("raw_data/202*/*.parquet"))], ignore_index=True)

# Load all 543,748 catalog products
df_products = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob("raw_data/products_catalog/*.parquet"))], ignore_index=True)
```

### PySpark (Databricks)
```python
reviews_df = spark.read.parquet("raw_data/202*/*.parquet")
products_df = spark.read.parquet("raw_data/products_catalog/*.parquet")
```
