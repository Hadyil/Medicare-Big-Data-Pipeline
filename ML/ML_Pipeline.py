import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns

# 1. ENVIRONMENT SETUP
os.environ["JAVA_HOME"] = r"C:\Program Files\Java\jdk-23"
os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import RandomForestClassifier

# 2. START SPARK WITH THE "JAVA 23 MASTER KEY"
# The flag '-Djava.security.manager=allow' is what fixes your error.
spark = SparkSession.builder \
    .appName("Phase3_Final_Fix") \
    .config("spark.driver.extraJavaOptions", 
            "-Djava.security.manager=allow " +
            "--add-opens=java.base/java.lang=ALL-UNNAMED " +
            "--add-opens=java.base/java.util=ALL-UNNAMED " +
            "--add-opens=java.base/java.lang.reflect=ALL-UNNAMED " +
            "--add-opens=java.base/java.io=ALL-UNNAMED " +
            "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED " +
            "--add-opens=java.base/javax.security.auth=ALL-UNNAMED") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

try:
    print("\n" + "="*50)
    print("PHASE 3: MACHINE LEARNING START")
    print("="*50)

    # 3. LOAD DATA
    df = spark.read.csv("medicare_data.csv", header=True, inferSchema=True)
    
    # 4. ETL & LABELING (80th Percentile for Balance)
    df_clean = df.withColumn("Tot_Drug_Cst", 
        F.when(F.col("Tot_Drug_Cst").cast("string").contains("*"), 0)
        .otherwise(F.col("Tot_Drug_Cst").cast("double"))) \
        .withColumn("Tot_Clms", F.col("Tot_Clms").cast("double")) \
        .filter(F.col("Prscrbr_Type").isNotNull())

    # We use 80% to ensure the model has enough '1' labels to learn from
    threshold = df_clean.stat.approxQuantile("Tot_Drug_Cst", [0.80], 0.05)[0]
    df_ml = df_clean.withColumn("label", F.when(F.col("Tot_Drug_Cst") > threshold, 1).otherwise(0))

    counts = df_ml.groupBy("label").count().collect()
    print(f"[*] Label distribution: {counts}")

    # 5. PIPELINE STAGES
    indexer_spec = StringIndexer(inputCol="Prscrbr_Type", outputCol="Spec_Index", handleInvalid="keep")
    indexer_state = StringIndexer(inputCol="Prscrbr_State_Abrvtn", outputCol="State_Index", handleInvalid="keep")
    assembler = VectorAssembler(inputCols=["Tot_Clms", "Spec_Index", "State_Index"], outputCol="features")
    
    # RF Model with high maxBins for your 176 specialties
    rf = RandomForestClassifier(labelCol="label", featuresCol="features", numTrees=50, maxBins=250)

    # 6. TRAIN PIPELINE
    print("Training Random Forest model (this may take 1-2 minutes)...")
    pipeline = Pipeline(stages=[indexer_spec, indexer_state, assembler, rf])
    model = pipeline.fit(df_ml)

    # 7. EXTRACT FEATURE IMPORTANCE
    rf_model = model.stages[-1]
    importances = rf_model.featureImportances.toArray()
    features = ["Claims Volume", "Medical Specialty", "State Region"]

    # 8. GENERATE THE CHART
    print("Generating Feature Importance Chart...")
    plt.figure(figsize=(10, 6))
    sns.set_theme(style="whitegrid")
    
    # Use a high-contrast palette so it's not empty
    sns.barplot(x=importances, y=features, palette="viridis")
    
    plt.title("Key Factors Driving High-Risk Spend Predictions", fontsize=14, fontweight='bold')
    plt.xlabel("Importance Score")
    plt.xlim(0, max(importances) + 0.05 if sum(importances) > 0 else 1)
    
    plt.tight_layout()
    plt.savefig("ML_Importance_Fixed.png")
    print("\n[SUCCESS] Chart saved as 'ML_Importance_Fixed.png'")
    plt.show()

except Exception as e:
    print(f"\n[CRITICAL ERROR]: {e}")
finally:
    spark.stop()