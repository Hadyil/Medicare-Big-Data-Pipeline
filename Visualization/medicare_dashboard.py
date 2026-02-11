import os
import sys
import time
import matplotlib.pyplot as plt

# 1. WINDOWS & JAVA 23 ENVIRONMENT SETUP
os.environ["JAVA_HOME"] = r"C:\Program Files\Java\jdk-23"
os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# 2. START SPARK WITH BYPASS FLAGS
# (Necessary for Java 23 compatibility on Windows)
spark = SparkSession.builder \
    .appName("Medicare_BigData_Project") \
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

start_time = time.time()

try:
    print("\n" + "="*50)
    print("STEP 1: DATA INGESTION")
    print("="*50)
    
    file_path = "medicare_data.csv" 
    df = spark.read.csv(file_path, header=True, inferSchema=True)
    
    # ---------------------------------------------------------
    print("\nSTEP 2: ETL & DATA CLEANING")
    # Handling suppressed values (*) and converting to numeric
    # Requirement 4.C: Data Processing Pipeline
    # ---------------------------------------------------------
    df_clean = df.withColumn("Tot_Drug_Cst", 
        F.when(F.col("Tot_Drug_Cst").cast("string").contains("*"), 0)
        .otherwise(F.col("Tot_Drug_Cst").cast("double"))) \
        .withColumn("Tot_Clms", F.col("Tot_Clms").cast("double")) \
        .withColumn("Tot_Benes", 
        F.when(F.col("Tot_Benes").cast("string").contains("*"), 0)
        .otherwise(F.col("Tot_Benes").cast("double")))

    # ---------------------------------------------------------
    print("\nSTEP 3: CALCULATING GLOBAL KPIs")
    # Requirement 2.5: Dashboards and KPIs
    # ---------------------------------------------------------
    kpis = df_clean.select(
        F.sum("Tot_Drug_Cst").alias("Total_Spend"),
        F.countDistinct("Prscrbr_NPI").alias("Total_Providers"),
        F.sum("Tot_Clms").alias("Total_Claims")
    ).collect()[0]

    avg_cost_per_claim = kpis["Total_Spend"] / kpis["Total_Claims"]

    print(f"[*] TOTAL SPEND: ${kpis['Total_Spend']:,.2f}")
    print(f"[*] UNIQUE PROVIDERS: {kpis['Total_Providers']:,}")
    print(f"[*] AVG COST PER CLAIM: ${avg_cost_per_claim:.2f}")

    # ---------------------------------------------------------
    print("\nSTEP 4: ANOMALY DETECTION (STATISTICAL OUTLIERS)")
    # Finding providers who spend 5x more than their specialty average
    # ---------------------------------------------------------
    # Group by Specialty
    spec_avg = df_clean.groupBy("Prscrbr_Type") \
        .agg(F.avg("Tot_Drug_Cst").alias("Avg_Spec_Spend")) \
        .filter(F.col("Avg_Spec_Spend") > 0)

    # Join and flag outliers
    df_anomalies = df_clean.join(spec_avg, "Prscrbr_Type") \
        .withColumn("is_anomaly", F.when(F.col("Tot_Drug_Cst") > (F.col("Avg_Spec_Spend") * 5), 1).otherwise(0))

    anomaly_count = df_anomalies.filter(F.col("is_anomaly") == 1).count()
    print(f"[*] RED FLAG ANOMALIES DETECTED: {anomaly_count:,}")

# ---------------------------------------------------------
    print("\nSTEP 5: GENERATING CLEANED DASHBOARD")
    # ---------------------------------------------------------
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns

        # --- HELPER FUNCTION FOR ABBREVIATIONS ---
        def abbreviate(name):
            if not name: return ""
            mapping = {
                "Hematology-Oncology": "Hem/Onc",
                "Internal Medicine": "Int. Med",
                "Nurse Practitioner": "NP",
                "Physician Assistant": "PA",
                "Family Practice": "Family Prac",
                "Emergency Medicine": "ER Med",
                "General Practice": "Gen Prac",
                "Preventive Medicine": "Prev Med",
                "Medical Oncology": "Med Onc",
                "Transplant Cardiology": "Trans Cardio",
                "Genetics and Genomics": "Genetics",
                "Congenital Heart Disease": "Congen Heart",
                "Pulmonary Disease": "Pulmonary",
                "Obstetrics & Gynecology": "OB/GYN",
                "Anesthesiology": "Anesthesia",
                "Blood and Cellular Therapy": "Blood/Cell"
            }
            # Return abbreviation if in map, else truncate to 15 chars
            return mapping.get(name, name[:15] + ".." if len(name) > 15 else name)

        # --- DATA PREPARATION ---
        top_10_rows = spec_avg.filter(F.col("Prscrbr_Type").isNotNull()).orderBy(F.desc("Avg_Spec_Spend")).limit(10).collect()
        state_data = df_clean.filter(F.col("Prscrbr_State_Abrvtn").isNotNull()).groupBy("Prscrbr_State_Abrvtn").agg(F.sum("Tot_Drug_Cst").alias("State_Spend")).orderBy(F.desc("State_Spend")).limit(10).collect()
        anomaly_dist = df_anomalies.filter(F.col("is_anomaly") == 1).groupBy("Prscrbr_Type").count().orderBy(F.desc("count")).limit(10).collect()
        scatter_data = df_clean.select("Tot_Clms", "Tot_Drug_Cst").sample(0.001).collect()

        # --- DASHBOARD LAYOUT ---
        sns.set_theme(style="whitegrid")
        fig, axes = plt.subplots(2, 2, figsize=(18, 12))
        plt.subplots_adjust(hspace=0.4, wspace=0.4) # Increased spacing

        # CHART 1: Top Specialties (Shortened Names)
        spec_names = [abbreviate(row['Prscrbr_Type']) for row in top_10_rows]
        spec_values = [row['Avg_Spec_Spend'] for row in top_10_rows]
        sns.barplot(x=spec_values, y=spec_names, ax=axes[0,0], palette="Blues_d")
        axes[0,0].set_title('Top 10 Specialties by Avg Spend', fontsize=14, fontweight='bold')
        axes[0,0].set_xlabel('Avg Cost ($)')

        # CHART 2: Top States
        st_names = [row['Prscrbr_State_Abrvtn'] for row in state_data]
        st_values = [row['State_Spend'] for row in state_data]
        sns.barplot(x=st_names, y=st_values, ax=axes[0,1], palette="Greens_d")
        axes[0,1].set_title('Top 10 States by Expenditure', fontsize=14, fontweight='bold')

        # CHART 3: Anomaly Distribution (Cleaned Pie Chart)
        anom_labels = [abbreviate(row['Prscrbr_Type']) for row in anomaly_dist]
        anom_sizes = [row['count'] for row in anomaly_dist]
        
        # We remove labels from the pie itself and use a legend instead to avoid overlap
        wedges, texts, autotexts = axes[1,0].pie(
            anom_sizes, 
            autopct='%1.1f%%', 
            startangle=140, 
            colors=sns.color_palette("rocket"),
            pctdistance=0.85 # Move percentages further out
        )
        axes[1,0].legend(wedges, anom_labels, title="Specialties", loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))
        axes[1,0].set_title('Anomalies by Specialty', fontsize=14, fontweight='bold')

        # CHART 4: Correlation
        clms = [row['Tot_Clms'] for row in scatter_data]
        costs = [row['Tot_Drug_Cst'] for row in scatter_data]
        sns.scatterplot(x=clms, y=costs, ax=axes[1,1], alpha=0.5, color='#e74c3c')
        axes[1,1].set_title('Volume vs. Cost Correlation', fontsize=14, fontweight='bold')
        axes[1,1].set_xlabel('Total Claims')
        axes[1,1].set_ylabel('Total Cost ($)')

        # Final adjustments
        plt.savefig("medicare_clean_dashboard.png", dpi=300, bbox_inches='tight')
        print("\nSUCCESS: Cleaned dashboard saved as 'medicare_clean_dashboard.png'")
        plt.show()

    except Exception as viz_error:
        print(f"\nDashboard Error: {viz_error}")

    # ---------------------------------------------------------
    print("\nSTEP 6: PERFORMANCE ASSESSMENT")
    # ---------------------------------------------------------
    end_time = time.time()
    total_duration = end_time - start_time
    # We use a try-block here because df.count() can be slow on 10M rows
    print(f"[*] PIPELINE EXECUTION TIME: {total_duration:.2f} seconds")
    print("="*50 + "\n")

    # Show a few anomalies for the report
    print("PREVIEW OF DETECTED OUTLIERS:")
    df_anomalies.filter(F.col("is_anomaly") == 1) \
        .select("Prscrbr_Last_Org_Name", "Prscrbr_Type", "Tot_Drug_Cst", "Avg_Spec_Spend") \
        .orderBy(F.desc("Tot_Drug_Cst")).show(5)

except Exception as e:
    print(f"ERROR OCCURRED: {e}")

finally:
    spark.stop()