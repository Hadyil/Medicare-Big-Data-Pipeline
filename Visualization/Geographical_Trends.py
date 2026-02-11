import os
import sys
import plotly.express as px

# 1. ENVIRONMENT SETUP
os.environ["JAVA_HOME"] = r"C:\Program Files\Java\jdk-23"
os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# 2. START SPARK
spark = SparkSession.builder \
    .appName("Medicare_Phase2_HighContrast") \
    .config("spark.driver.extraJavaOptions", 
            "-Djava.security.manager=allow " +
            "--add-opens=java.base/java.lang=ALL-UNNAMED " +
            "--add-opens=java.base/java.io=ALL-UNNAMED " +
            "--add-opens=java.base/java.util=ALL-UNNAMED " +
            "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

try:
    # 3. LOAD & CLEAN DATA
    df = spark.read.csv("medicare_data.csv", header=True, inferSchema=True)
    df_clean = df.withColumn("Tot_Drug_Cst", 
        F.when(F.col("Tot_Drug_Cst").cast("string").contains("*"), 0)
        .otherwise(F.col("Tot_Drug_Cst").cast("double"))) \
        .withColumn("Tot_Clms", F.col("Tot_Clms").cast("double"))

    # 4. AGGREGATE BY STATE
    state_stats = df_clean.groupBy("Prscrbr_State_Abrvtn") \
        .agg(
            F.sum("Tot_Drug_Cst").alias("Total_Spend"),
            F.sum("Tot_Clms").alias("Total_Claims")
        ) \
        .withColumn("Avg_Cost_Per_Claim", F.col("Total_Spend") / F.col("Total_Claims")) \
        .filter(F.col("Prscrbr_State_Abrvtn").isNotNull())
    
    pdf = state_stats.toPandas()

    # 5. VISUALIZATION A: TOTAL EXPENDITURE (High Contrast 'Electric' Scale)
    # This scale goes from Black to Deep Blue to Bright Yellow.
    print("Generating High-Visibility Spend Map...")
    fig1 = px.choropleth(
        pdf,
        locations='Prscrbr_State_Abrvtn',
        locationmode="USA-states",
        color='Total_Spend',
        scope="usa",
        color_continuous_scale="Electric", 
        title='<b>Total Medicare Part D Spending by State</b>',
        labels={'Total_Spend': 'Total Spend ($)'}
    )
    fig1.update_traces(marker_line_color='white', marker_line_width=1) # Add white borders
    fig1.show()

    # 6. VISUALIZATION B: COST-PER-CLAIM HOTSPOTS (High Contrast 'YlOrRd' Scale)
    # This is the classic "Heat Map" scale: Yellow -> Orange -> Red.
    print("Generating High-Visibility Cost-Per-Claim Map...")
    fig2 = px.choropleth(
        pdf,
        locations='Prscrbr_State_Abrvtn',
        locationmode="USA-states",
        color='Avg_Cost_Per_Claim',
        scope="usa",
        color_continuous_scale="YlOrRd", 
        title='<b>Average Drug Cost Per Claim by State (Hotspots)</b>',
        labels={'Avg_Cost_Per_Claim': 'Avg Cost ($)'}
    )
    fig2.update_traces(marker_line_color='black', marker_line_width=0.5) # Add thin black borders
    fig2.show()

    print("\n[SUCCESS] Phase 2 maps generated with high-contrast color degradation.")

except Exception as e:
    print(f"Error: {e}")
finally:
    spark.stop()