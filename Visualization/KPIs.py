import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns

# 1. ENVIRONMENT SETUP (Must be in every script)
os.environ["JAVA_HOME"] = r"C:\Program Files\Java\jdk-23"
os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# 2. START SPARK
spark = SparkSession.builder \
    .appName("Medicare_Phase1") \
    .config("spark.driver.extraJavaOptions", 
            "-Djava.security.manager=allow " +
            "--add-opens=java.base/java.lang=ALL-UNNAMED " +
            "--add-opens=java.base/java.lang.invoke=ALL-UNNAMED " +
            "--add-opens=java.base/java.io=ALL-UNNAMED " +
            "--add-opens=java.base/java.util=ALL-UNNAMED " +
            "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

try:
    # 3. LOAD & CLEAN DATA (Creating 'df_clean')
    print("Loading data...")
    df = spark.read.csv("medicare_data.csv", header=True, inferSchema=True)
    
    df_clean = df.withColumn("Tot_Drug_Cst", 
        F.when(F.col("Tot_Drug_Cst").cast("string").contains("*"), 0)
        .otherwise(F.col("Tot_Drug_Cst").cast("double"))) \
        .withColumn("Tot_Clms", F.col("Tot_Clms").cast("double")) \
        .withColumn("Tot_Benes", 
        F.when(F.col("Tot_Benes").cast("string").contains("*"), 0)
        .otherwise(F.col("Tot_Benes").cast("double")))

    # 4. BRAND VS GENERIC LOGIC
    # Brand usually costs more. If Brand Name != Generic Name, it's a Brand drug.
    df_viz = df_clean.withColumn("Drug_Type", 
        F.when(F.col("Brnd_Name") == F.col("Gnrc_Name"), "Generic").otherwise("Brand"))

    # 5. CALCULATE KPIs
    print("Calculating KPIs...")
    kpis = df_viz.select(
        F.sum("Tot_Drug_Cst").alias("Total_Spend"),
        F.countDistinct("Prscrbr_NPI").alias("Unique_NPIs"),
        F.sum("Tot_Benes").alias("Total_Patients"),
        F.sum("Tot_Clms").alias("Total_Claims")
    ).collect()[0]

    avg_per_claim = kpis["Total_Spend"] / kpis["Total_Claims"]

    print("\n" + "="*40)
    print(f"TOTAL SPEND: ${kpis['Total_Spend']:,.2f}")
    print(f"PROVIDERS: {kpis['Unique_NPIs']:,}")
    print(f"AVG COST/CLAIM: ${avg_per_claim:.2f}")
    print("="*40)

    # 6. VISUALIZATION
    print("Generating Visuals...")
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # A: Top 10 Specialties by Expenditure
    top_spec = df_viz.groupBy("Prscrbr_Type").agg(F.sum("Tot_Drug_Cst").alias("Total_Cost")) \
                     .orderBy(F.desc("Total_Cost")).limit(10).toPandas()

    sns.barplot(data=top_spec, x="Total_Cost", y="Prscrbr_Type", ax=axes[0], palette="magma")
    axes[0].set_title("Top 10 Specialties by Total Expenditure", fontweight='bold')

    # B: Brand vs Generic Ratio
    brand_gen_stats = df_viz.groupBy("Drug_Type").agg(F.sum("Tot_Drug_Cst").alias("Cost")).collect()
    labels = [row['Drug_Type'] for row in brand_gen_stats]
    sizes = [row['Cost'] for row in brand_gen_stats]
    
    axes[1].pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90, colors=['#ff9999','#66b3ff'])
    axes[1].set_title("National Spend: Brand vs. Generic Drugs", fontweight='bold')

    plt.tight_layout()
    plt.savefig("Phase1_KPIs.png")
    print("\n[SUCCESS] Phase 1 finished. Chart saved as 'Phase1_KPIs.png'")
    plt.show()

except Exception as e:
    print(f"Error: {e}")
finally:
    spark.stop()