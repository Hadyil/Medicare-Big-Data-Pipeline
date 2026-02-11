from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, lit
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import DecisionTreeClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator

# Start Spark
spark = SparkSession.builder.appName("Medicare_ML_Safe").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

# HDFS Path (The "Gold" data we created earlier)
INPUT_PATH = "hdfs://namenode:9000/healthcare/processed/medicare_features"
OUTPUT_PATH = "hdfs://namenode:9000/healthcare/processed/ml_results"

print("--- [1/4] Loading Data from HDFS ---")
df = spark.read.parquet(INPUT_PATH)

# Simplified Labeling (Using approxQuantile for compatibility)
print("--- [2/4] Defining High-Risk Threshold ---")
thresholds = df.stat.approxQuantile("drug_cost", [0.75], 0.05)
cost_threshold = thresholds[0]
df_ml = df.withColumn("label", when(col("drug_cost") > cost_threshold, 1).otherwise(0)).dropna()

# Simplified Pipeline (NO NUMPY OR SCALING NEEDED)
indexer_type = StringIndexer(inputCol="Prscrbr_Type", outputCol="type_index", handleInvalid="keep")
indexer_state = StringIndexer(inputCol="Prscrbr_State_Abrvtn", outputCol="state_index", handleInvalid="keep")

feature_cols = ["type_index", "state_index", "activity_level", "beneficiaries", "cost_per_claim"]
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")

# Decision Tree is very light and runs on standard Spark
dt = DecisionTreeClassifier(labelCol="label", featuresCol="features")
pipeline = Pipeline(stages=[indexer_type, indexer_state, assembler, dt])

print("--- [3/4] Training Model on Cluster ---")
train, test = df_ml.randomSplit([0.8, 0.2], seed=42)
model = pipeline.fit(train)

print("--- [4/4] Evaluating Results ---")
predictions = model.transform(test)
auc = BinaryClassificationEvaluator().evaluate(predictions)
print(f"\n✅ SAFE ML COMPLETE. AUC SCORE: {auc:.4f}\n")

# Save results back to HDFS
predictions.select("Prscrbr_NPI", "label", "prediction").write.mode("overwrite").parquet(OUTPUT_PATH)
print(f"Results saved to: {OUTPUT_PATH}")

spark.stop()