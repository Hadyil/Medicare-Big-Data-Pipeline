import os
import sys
import shutil

# 1. ENVIRONMENT SETUP
os.environ["JAVA_HOME"] = r"C:\Program Files\Java\jdk-17.0.18.8-hotspot"
os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] += os.pathsep + r"C:\hadoop\bin"
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable


from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, DoubleType
from pyspark.ml.regression import LinearRegression
from pyspark.ml.feature import VectorAssembler

# --- FOLDER SETUP ---
base_path = os.getcwd()
input_folder = os.path.join(base_path, "stream_input")
checkpoint_folder = os.path.join(base_path, "checkpoint")
# Path to your existing data
batch_file = os.path.join(base_path, "raw_data", "batch_medicare.csv")

for p in [input_folder, checkpoint_folder]:
    if not os.path.exists(p):
        os.makedirs(p)

# 2. START SPARK
spark = SparkSession.builder \
    .appName("Medicare_RealTime_Forecast") \
    .config("spark.driver.extraJavaOptions", "-Djava.security.manager=allow --add-opens=java.base/java.lang=ALL-UNNAMED") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# 3. DEFINE SCHEMA (For the 100k streaming rows)
schema = StructType([
    StructField("Prscrbr_NPI", StringType(), True),
    StructField("Prscrbr_Type", StringType(), True),
    StructField("Tot_Clms", DoubleType(), True),
    StructField("Tot_Drug_Cst", DoubleType(), True)
])

try:
    # 4. STEP 1: TRAINING (Batch Processing)
    print(f"\n[1/3] TRAINING: Loading {batch_file} for historical baseline...")
    raw_batch = spark.read.csv(batch_file, header=True, inferSchema=True)
    
    # Clean training data
    train_df = raw_batch.select(
        F.col("Tot_Clms").cast("double").alias("Tot_Clms"),
        F.col("Tot_Drug_Cst").cast("double").alias("label")
    ).dropna()

    assembler = VectorAssembler(inputCols=["Tot_Clms"], outputCol="features")
    train_data = assembler.transform(train_df)
    
    lr = LinearRegression(featuresCol="features", labelCol="label")
    lr_model = lr.fit(train_data)
    print("SUCCESS: Forecast Model Trained.")

    # 5. STEP 2: STREAMING (Real-Time Ingestion)
    print(f"\n[2/3] STREAMING: Monitoring folder '{input_folder}'...")
    
    # Spark watches for NEW files in the input folder
    streaming_df = spark.readStream \
        .schema(schema) \
        .option("header", "true") \
        .csv(input_folder)

    # Apply the forecast model to the incoming stream
    stream_features = assembler.transform(streaming_df)
    predictions = lr_model.transform(stream_features)

    # 6. STEP 3: OUTPUT (To Console)
    print("[3/3] SYSTEM LIVE. Move 'stream_medicare.csv' to 'stream_input' to begin.")
    
    query = predictions.select(
            "Prscrbr_NPI", 
            "Tot_Clms", 
            F.round("prediction", 2).alias("Predicted_Cost")
        ) \
        .writeStream \
        .outputMode("append") \
        .format("console") \
        .option("checkpointLocation", checkpoint_folder) \
        .start()

    query.awaitTermination()

except Exception as e:
    print(f"\nPipeline Error: {e}")
finally:
    spark.stop()