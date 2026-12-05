# Databricks notebook source
# MAGIC %md
# MAGIC # 09 - Real-Time Review Event Producer & Streaming Scorer
# MAGIC Pushes new live customer review events (or live test batches) through Spark Structured Streaming
# MAGIC using `/Volumes/workspace/review_analytics/models/best_sentiment_model` and appends them to
# MAGIC `workspace.review_analytics.stream_scored`.
# MAGIC
# MAGIC **How it powers the Real-Time Databricks Dashboard:**
# MAGIC The AI/BI Dashboard (`ReviewSense AI — Real-Time 4-Year Buying Advisor`) combines `product_recommendations`
# MAGIC + `agg_product_year` with any unarchived events in `stream_scored` (`LEFT ANTI JOIN reviews_scored`)
# MAGIC so every new review streamed here immediately updates the 4-year trend, `Live BUY Score`, and Verdict!

# COMMAND ----------

# MAGIC %md
# MAGIC ### CELL 1: Interactive Live Event Inputs & Streaming Setup

# COMMAND ----------

import time
import uuid
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, LongType, BooleanType
from pyspark.ml import PipelineModel

DB = "workspace.review_analytics"
MODEL_DIR = "/Volumes/workspace/review_analytics/models"
LIVE_IN = "/Volumes/workspace/review_analytics/live_input"
LIVE_CKPT = "/Volumes/workspace/review_analytics/stream_checkpoint/live_producer_v1"

spark.sql(f"CREATE VOLUME IF NOT EXISTS {DB}.live_input")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {DB}.stream_checkpoint")

dbutils.widgets.text("parent_asin", "B07H65KP63", "1. Target Product Parent ASIN")
dbutils.widgets.dropdown("rating", "5.0", ["5.0", "4.0", "3.0", "2.0", "1.0"], "2. Star Rating")
dbutils.widgets.text("review_title", "Works great in 2026!", "3. Review Headline")
dbutils.widgets.text(
    "review_text",
    "Fast setup, clear sound, and reliable Alexa voice response even after years of daily use.",
    "4. Live Review Text",
)
dbutils.widgets.dropdown("mode", "Single Live Review", ["Single Live Review", "Simulate 10 Random Live Events"], "5. Stream Mode")

target_asin = dbutils.widgets.get("parent_asin").strip()
rating_val = float(dbutils.widgets.get("rating"))
rev_title = dbutils.widgets.get("review_title").strip()
rev_text = dbutils.widgets.get("review_text").strip()
run_mode = dbutils.widgets.get("mode")

LABEL_NAMES = {0.0: "Negative", 1.0: "Neutral", 2.0: "Positive"}
model = PipelineModel.load(f"{MODEL_DIR}/best_sentiment_model")
label_map = F.create_map(*[x for k, v in LABEL_NAMES.items() for x in (F.lit(k), F.lit(v))])

STREAM_SCHEMA = StructType([
    StructField("review_id", StringType()),
    StructField("year", LongType()),
    StructField("review_date", StringType()),
    StructField("category", StringType()),
    StructField("parent_asin", StringType()),
    StructField("product_title", StringType()),
    StructField("brand", StringType()),
    StructField("rating", DoubleType()),
    StructField("title", StringType()),
    StructField("text", StringType()),
    StructField("verified_purchase", BooleanType()),
])

print(f"Loaded model & live stream config | Mode: {run_mode} | ASIN: {target_asin}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### CELL 2: Emit New Live JSON Event(s) into `/Volumes/.../live_input`

# COMMAND ----------

batch_tag = f"live_{int(time.time())}_{uuid.uuid4().hex[:6]}"
event_path = f"{LIVE_IN}/{batch_tag}"

if run_mode == "Single Live Review":
    prod_rows = (
        spark.table(f"{DB}.product_recommendations")
        .filter(F.col("parent_asin") == target_asin)
        .select("parent_asin", "product_title", "brand", "category")
        .limit(1)
        .collect()
    )
    if not prod_rows:
        raise ValueError(f"Parent ASIN '{target_asin}' not found in {DB}.product_recommendations.")
    prod = prod_rows[0]
    event_row = [{
        "review_id": f"live_{uuid.uuid4().hex[:12]}",
        "year": 2026,
        "review_date": time.strftime("%Y-%m-%d"),
        "category": prod["category"],
        "parent_asin": prod["parent_asin"],
        "product_title": prod["product_title"],
        "brand": prod["brand"],
        "rating": rating_val,
        "title": rev_title,
        "text": rev_text,
        "verified_purchase": True,
    }]
    spark.createDataFrame(event_row, schema=STREAM_SCHEMA).coalesce(1).write.mode("overwrite").json(event_path)
    print(f"Emitted 1 live review event for {prod['parent_asin']} -> {event_path}")
else:
    sim_df = (
        spark.table(f"{DB}.reviews_2026")
        .orderBy(F.rand())
        .limit(10)
        .select(
            F.concat(F.lit("live_sim_"), F.expr("uuid()")).alias("review_id"),
            F.lit(2026).cast("long").alias("year"),
            F.lit(time.strftime("%Y-%m-%d")).alias("review_date"),
            "category", "parent_asin", "product_title", "brand", "rating",
            "title", "text", "verified_purchase",
        )
    )
    sim_df.coalesce(1).write.mode("overwrite").json(event_path)
    print(f"Emitted 10 simulated live review events -> {event_path}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### CELL 3: Run Structured Streaming Micro-Batch -> Score with MLlib -> Append to `stream_scored`

# COMMAND ----------

raw_stream = (
    spark.readStream
    .schema(STREAM_SCHEMA)
    .option("maxFilesPerTrigger", 10)
    .json(f"{LIVE_IN}/*")
)

cleaned_stream = (
    raw_stream
    .withColumn("review_text", F.concat_ws(". ", "title", "text"))
    .withColumn("clean_text", F.lower("review_text"))
    .withColumn("clean_text", F.regexp_replace("clean_text", r"<[^>]+>", " "))
    .withColumn("clean_text", F.regexp_replace("clean_text", r"(https?://\S+|www\.\S+)", " "))
    .withColumn("clean_text", F.regexp_replace("clean_text", r"n't\b", " not"))
    .withColumn("clean_text", F.regexp_replace("clean_text", r"[^a-z\s]", " "))
    .withColumn("clean_text", F.trim(F.regexp_replace("clean_text", r"\s+", " ")))
    .filter(F.length("clean_text") > 0)
    .withColumn(
        "actual_sentiment",
        F.when(F.col("rating") <= 2, "Negative")
         .when(F.col("rating") == 3, "Neutral")
         .otherwise("Positive"),
    )
    .withColumn("ingested_at", F.current_timestamp())
)

scored_stream = (
    model.transform(cleaned_stream)
    .withColumn("predicted_sentiment", label_map[F.col("prediction")])
    .withColumn("is_negative_alert", F.col("predicted_sentiment") == "Negative")
    .select(
        "review_id", "ingested_at", "category", "parent_asin", "product_title", "brand",
        "rating", "actual_sentiment", "predicted_sentiment", "is_negative_alert",
        "verified_purchase", "title", "text",
    )
)

query = (
    scored_stream.writeStream
    .format("delta")
    .outputMode("append")
    .option("checkpointLocation", LIVE_CKPT)
    .trigger(availableNow=True)
    .toTable(f"{DB}.stream_scored")
)
query.awaitTermination()

print("Live micro-batch committed to workspace.review_analytics.stream_scored.")
display(
    spark.table(f"{DB}.stream_scored")
    .orderBy(F.desc("ingested_at"))
    .limit(10)
)
