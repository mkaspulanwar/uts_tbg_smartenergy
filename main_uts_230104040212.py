from pyspark.sql import SparkSession
from pyspark.sql.functions import col, window, sum as _sum, hour
import random
from datetime import datetime, timedelta
import os
import shutil

# ==================================================
# ABSOLUTE PATH
# ==================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# ==================================================
# INIT SPARK
# ==================================================

spark = SparkSession.builder \
    .appName("UTS_BigData_SmartEnergy") \
    .config("spark.sql.parquet.compression.codec", "snappy") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

print("Spark Ready - Memulai Pemrosesan...")

# ==================================================
# MEMBERSIHKAN OUTPUT LAMA
# ==================================================

if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================================================
# GENERATE DUMMY DATA
# ==================================================

sectors = [
    "Industrial_A",
    "Industrial_B",
    "Residential_C"
]

start_time = datetime(2026, 5, 1, 0, 0)

sensor_data = []

for i in range(150):

    for sector in sectors:

        power_usage = random.randint(100, 1000)

        sensor_data.append((
            start_time + timedelta(minutes=i),
            sector,
            power_usage
        ))

# ==================================================
# MEMBUAT DATAFRAME SPARK
# ==================================================

energy_df = spark.createDataFrame(
    sensor_data,
    ["timestamp", "sector", "power_usage"]
)

print("\nData Awal:")
energy_df.show(5)

# ==================================================
# TOTAL KONSUMSI ENERGI PER SEKTOR
# ==================================================

energy_total_df = energy_df.groupBy("sector") \
    .agg(
        _sum("power_usage").alias("total_power_usage")
    )

print("\nTotal Konsumsi Energi:")
energy_total_df.show()

# ==================================================
# AGREGASI TIAP 10 MENIT
# ==================================================

energy_time_df = energy_df.groupBy(
    window(col("timestamp"), "10 minutes"),
    col("sector")
).agg(
    _sum("power_usage").alias("total_power_usage")
)

print("\nAgregasi Konsumsi 10 Menit:")
energy_time_df.show()

# ==================================================
# DATASET AI BERDASARKAN HOUR
# ==================================================

ml_df = energy_df.withColumn(
    "hour",
    hour(col("timestamp"))
)

print("\nDataset AI:")
ml_df.show(5)

# ==================================================
# FUNCTION SAVE PARQUET
# ==================================================

def save_parquet(df, folder_name):

    path = os.path.join(OUTPUT_DIR, folder_name)

    print(f"Menyimpan data ke: {path}")

    df.write.mode("overwrite").parquet(path)

# ==================================================
# SAVE PARQUET
# ==================================================

try:

    save_parquet(energy_total_df, "energy_total")
    save_parquet(energy_time_df, "energy_time")
    save_parquet(ml_df, "ml_energy")

    print("\nSEMUA DATA BERHASIL DISIMPAN")

except Exception as e:

    print(f"\nERROR SAAT MENULIS PARQUET: {e}")

# ==================================================
# STOP SPARK
# ==================================================

spark.stop()

print("\nSpark Session Closed")