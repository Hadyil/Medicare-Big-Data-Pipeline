import argparse
from typing import List, Optional

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import (
    col, trim, when, lit, coalesce,
    sum as Fsum, avg as Favg, stddev as Fstddev,
    log1p
)
from pyspark.sql.window import Window


# ----------------------------
# Spark session
# ----------------------------
def build_spark(app_name: str) -> SparkSession:
    return (
        SparkSession.builder
        .appName(app_name)
        .getOrCreate()
    )


# ----------------------------
# Helpers
# ----------------------------
def safe_cast_numeric(df: DataFrame, cols: List[str]) -> DataFrame:
    for c in cols:
        df = df.withColumn(
            c,
            when(trim(col(c)) == "", lit(None)).otherwise(trim(col(c))).cast("double")
        )
    return df


def ensure_required_columns(df: DataFrame, required: List[str]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}\n"
            f"Available columns: {df.columns}"
        )


# ----------------------------
# Core ETL steps
# ----------------------------
def load_raw_csv(spark: SparkSession, input_path: str, infer_schema: bool) -> DataFrame:

    reader = spark.read.option("header", True).option("mode", "PERMISSIVE")
    if infer_schema:
        reader = reader.option("inferSchema", True)
    return reader.csv(input_path)


def clean_and_select(
    df: DataFrame,
    impute_suppressed: Optional[float],
    default_year: Optional[int]
) -> DataFrame:
    required = [
        "Prscrbr_NPI",
        "Prscrbr_State_Abrvtn",
        "Prscrbr_Type",
        "Brnd_Name",
        "Gnrc_Name",
        "Tot_Clms",
        "Tot_30day_Fills",
        "Tot_Day_Suply",
        "Tot_Drug_Cst",
        "Tot_Benes",
    ]
    ensure_required_columns(df, required)

    cols_to_select = required + (["Year"] if "Year" in df.columns else [])
    df = df.select(*cols_to_select)

    # Trim key strings
    df = (
        df.withColumn("Prscrbr_NPI", trim(col("Prscrbr_NPI")))
          .withColumn("Prscrbr_State_Abrvtn", trim(col("Prscrbr_State_Abrvtn")))
          .withColumn("Prscrbr_Type", trim(col("Prscrbr_Type")))
          .withColumn("Brnd_Name", trim(col("Brnd_Name")))
          .withColumn("Gnrc_Name", trim(col("Gnrc_Name")))
    )

    # Year handling: inject if missing
    if "Year" not in df.columns:
        if default_year is None:
            raise ValueError("Input file has no 'Year' column. Provide it via --year <YYYY>.")
        df = df.withColumn("Year", lit(int(default_year)))
    else:
        df = df.withColumn("Year", when(trim(col("Year")) == "", lit(None)).otherwise(trim(col("Year"))).cast("int"))

    # Cast numerics safely
    numeric_cols = ["Tot_Clms", "Tot_30day_Fills", "Tot_Day_Suply", "Tot_Drug_Cst", "Tot_Benes"]
    df = safe_cast_numeric(df, numeric_cols)

    # Drop rows without identifiers / time
    df = df.dropna(subset=["Prscrbr_NPI", "Year"])

    # Optional imputation for suppressed blanks
    if impute_suppressed is not None:
        for c in numeric_cols:
            df = df.withColumn(c, coalesce(col(c), lit(float(impute_suppressed))))

    # Basic validity filter for "activity"
    df = df.filter(col("Tot_Clms").isNotNull() & (col("Tot_Clms") > 0))

    return df


def aggregate_signals(df: DataFrame) -> DataFrame:
    provider_year = (
        df.groupBy("Year", "Prscrbr_NPI", "Prscrbr_State_Abrvtn", "Prscrbr_Type")
          .agg(
              Fsum(col("Tot_Clms")).alias("activity_level"),
              Fsum(col("Tot_30day_Fills")).alias("fills_30day"),
              Fsum(col("Tot_Day_Suply")).alias("days_supply"),
              Fsum(col("Tot_Drug_Cst")).alias("drug_cost"),
              Fsum(col("Tot_Benes")).alias("beneficiaries"),
          )
    )
    return provider_year


def engineer_features(provider_year: DataFrame, rolling_window_years: int) -> DataFrame:
   
    w = (
        Window.partitionBy("Prscrbr_NPI")
        .orderBy(col("Year"))
        .rowsBetween(-rolling_window_years, -1)
    )

    df = provider_year

    df = (
        df
        .withColumn("ma_activity", Favg(col("activity_level")).over(w))
        .withColumn("std_activity", Fstddev(col("activity_level")).over(w))
        .withColumn("ma_cost", Favg(col("drug_cost")).over(w))
        .withColumn("std_cost", Fstddev(col("drug_cost")).over(w))
        .withColumn("cost_per_claim",
                    when(col("activity_level") > 0, col("drug_cost") / col("activity_level")).otherwise(lit(None)))
        .withColumn("log_activity", log1p(col("activity_level")))
        .withColumn("log_cost", log1p(col("drug_cost")))
    )

    df = df.withColumn(
        "z_activity",
        when((col("std_activity").isNotNull()) & (col("std_activity") > 0),
             (col("activity_level") - col("ma_activity")) / col("std_activity"))
        .otherwise(lit(None))
    )

    df = df.withColumn(
        "is_anomaly_stat",
        when(col("z_activity").isNotNull() & (col("z_activity") >= 3.0), lit(1)).otherwise(lit(0))
    )

    return df


def write_outputs(df: DataFrame, output_path: str) -> None:
    """
    Write optimized Parquet output partitioned by Year.
    """
    (df.write
       .mode("overwrite")
       .partitionBy("Year")
       .parquet(output_path)
    )


def run_quality_checks(df_raw: DataFrame, df_features: DataFrame) -> None:

    print("\n--- QUALITY CHECKS ---")
    print(f"Raw rows (lazy count): {df_raw.count()}")
    print(f"Feature rows (provider-year): {df_features.count()}")

    years = [r["Year"] for r in df_features.select("Year").distinct().orderBy("Year").collect()]
    print(f"Years present: {years}")

    anomalies = df_features.filter(col("is_anomaly_stat") == 1).count()
    print(f"Stat anomalies (z>=3): {anomalies}")
    print("--- END CHECKS ---\n")


def main():
    parser = argparse.ArgumentParser(description="ETL for CMS Medicare Part D provider-drug CSV -> provider-year features (Parquet).")
    parser.add_argument("--input", required=True, help="Input CSV path (HDFS or local). Example: hdfs://namenode:9000/raw_data/batch_medicare.csv")
    parser.add_argument("--output", required=True, help="Output Parquet path. Example: hdfs://namenode:9000/healthcare/processed/medicare_features")
    parser.add_argument("--infer-schema", action="store_true", help="Infer schema (slower for very large files).")
    parser.add_argument("--impute-suppressed", type=float, default=None, help="Impute blank numeric values with this (e.g., 5).")
    parser.add_argument("--rolling-years", type=int, default=2, help="Rolling window size (previous N years). Default=2")
    parser.add_argument("--year", type=int, default=None, help="If CSV has no 'Year' column, inject this constant year (e.g., 2022).")
    parser.add_argument("--app-name", default="ETL_Medicare_Features", help="Spark application name.")
    args = parser.parse_args()

    spark = build_spark(args.app_name)

    print(f"\n[1/5] Loading raw CSV from: {args.input}")
    df_raw = load_raw_csv(spark, args.input, infer_schema=args.infer_schema)

    print("[2/5] Cleaning + selecting required columns")
    df_clean = clean_and_select(df_raw, impute_suppressed=args.impute_suppressed, default_year=args.year)

    print("[3/5] Aggregating to provider-year signals")
    provider_year = aggregate_signals(df_clean)

    print("[4/5] Engineering time-series features")
    features = engineer_features(provider_year, rolling_window_years=args.rolling_years)

    run_quality_checks(df_raw, features)

    print(f"[5/5] Writing Parquet output to: {args.output} (partitionBy=Year)")
    write_outputs(features, args.output)

    print("\n✅ ETL completed successfully.")
    print(f"Output dataset: {args.output}")
    spark.stop()


if __name__ == "__main__":
    main()
