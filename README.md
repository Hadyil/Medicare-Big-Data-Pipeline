# Big Data Analytics Capstone: Medicare Fraud Detection System

## 1. Project Overview
**Domain:** Healthcare & Anomaly Detection

This project implements a scalable Big Data pipeline to analyze **26 Million records** of Medicare Part D Prescriber data. The system is designed to detect provider anomalies (potential fraud/waste) and forecast prescription costs using distributed processing and real-time streaming.

**Key Objectives:**
1.  **Ingest:** Capture massive historical datasets (Batch) and live transaction streams (Real-time).
2.  **Process:** Clean and aggregate data using Apache Spark.
3.  **Analyze:** Detect outliers in prescription patterns (Machine Learning).
4.  **Visualize:** Dashboarding for cost monitoring and fraud alerts.

---

## 2. Technical Architecture (Hadyl Implementation)
This repository currently contains the **Data Engineering Foundation** of the project.

*   **Infrastructure:** Dockerized Cluster (HDFS, Kafka, Zookeeper, Spark Master/Workers).
*   **Storage:** Hadoop Distributed File System (HDFS) for the 25M+ historical records.
*   **Streaming:** Apache Kafka for real-time prescription feed simulation.
*   **Languages:** Python 3.11, PySpark, Bash.

---

## 3. Prerequisites
To run this project, ensure you have:
*   **Docker Desktop** (Running and "Engine" is green).
*   **VSCode** (With Python and Jupyter Extensions installed).
*   **Python 3.11+** installed locally.

---

## 4. Setup & Installation Guide

### Step 1: Initialize the Project
1.  Unzip the project folder.
2.  Install the required Python dependencies for the local scripts:
    ```bash
    pip install -r requirements.txt
    ```

### Step 2: Launch the Infrastructure
We use Docker Compose to spin up the Big Data cluster instantly.
1.  Navigate to the infrastructure folder:
    ```bash
    cd infrastructure
    ```
2.  Start the containers:
    ```bash
    docker-compose up -d
    ```
3.  **Verify Status:**
    *   **HDFS (Storage UI):** [http://localhost:9870](http://localhost:9870)
    *   **Spark (Cluster UI):** [http://localhost:8080](http://localhost:8080)

### Step 3: Data Preparation
*Note: The raw 26M row CSV is too large for GitHub. Follow these steps to generate the split.*
1.  Ensure `medicare_data.csv` is in the `raw_data/` folder (or download it from CMS.gov).
2.  Run the splitter script to separate Historical Data (Batch) from New Data (Stream):
    ```bash
    cd ../data_preparation
    python split_medicare.py
    ```

---

## 5. Usage Instructions (Pipeline Components)

### A. Batch Data Ingestion (HDFS)
**Goal:** Load the 25 Million historical records into HDFS for the ETL Team.
*   **Notebook:** `notebooks/2_hdfs_ingestion.ipynb`
*   **Action:** Run the notebook cells to copy data from local `raw_data/` to `hdfs://namenode:9000/project/landing/batch/`.
*   **Verification:**
    ```bash
    docker exec namenode hdfs dfs -ls -h /project/landing/batch/
    # Expected Output: batch_medicare.csv (~3.5 GB)
    ```

### B. Real-Time Streaming (Kafka)
**Goal:** Simulate live prescription data flowing into the system for the Analyst Team.
*   **Notebook:** `notebooks/1_kafka_producer.ipynb`
*   **Action:** Open the notebook and run **Cell 2**.
*   **Kafka Topic:** `medicare_stream`
*   **Details:** Reads `stream_medicare.csv` and pushes JSON messages to Kafka on `localhost:9092`.

