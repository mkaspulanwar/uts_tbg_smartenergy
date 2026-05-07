import streamlit as st
from pyspark.sql import SparkSession
import plotly.express as px
from sklearn.linear_model import LinearRegression
import pandas as pd
import os

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="Smart Energy Analytics",
    page_icon="⚡",
    layout="wide"
)

# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

.metric-card {
    background-color: #1E1E1E;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #333333;
}

h1, h2, h3 {
    color: white;
}

</style>
""", unsafe_allow_html=True)

# ==================================================
# PATH CONFIG
# ==================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# ==================================================
# TITLE
# ==================================================

st.title("Smart Energy Consumption Analytics")
st.markdown(
    "### Big Data Pipeline • PySpark • Parquet • AI Forecasting • Streamlit"
)

# ==================================================
# INIT SPARK
# ==================================================

@st.cache_resource
def get_spark():
    return SparkSession.builder \
        .appName("Dashboard_App") \
        .getOrCreate()

spark = get_spark()

# ==================================================
# LOAD PARQUET
# ==================================================

def load_parquet(folder_name):

    path = os.path.join(OUTPUT_DIR, folder_name)

    if not os.path.exists(path):

        st.error(f"Folder '{folder_name}' tidak ditemukan.")
        st.stop()

    return spark.read.parquet(path).toPandas()

try:

    total_df = load_parquet("energy_total")
    time_df = load_parquet("energy_time")
    ml_df = load_parquet("ml_energy")

except Exception as e:

    st.error(f"Gagal memuat data: {e}")
    st.stop()

# ==================================================
# DATA PREPARATION
# ==================================================

time_df["start_time"] = time_df["window"].apply(
    lambda x: x["start"]
)

time_df = time_df.sort_values(by="start_time")

# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("Dashboard Filter")

sector_list = ["All"] + list(total_df["sector"].unique())

selected_sector = st.sidebar.selectbox(
    "Pilih Sektor",
    sector_list
)

# ==================================================
# FILTER DATA
# ==================================================

if selected_sector == "All":

    filtered_time = time_df
    filtered_total = total_df
    filtered_ml = ml_df

else:

    filtered_time = time_df[
        time_df["sector"] == selected_sector
    ]

    filtered_total = total_df[
        total_df["sector"] == selected_sector
    ]

    filtered_ml = ml_df[
        ml_df["sector"] == selected_sector
    ]

# ==================================================
# KPI METRICS
# ==================================================

st.markdown("---")

total_consumption = int(filtered_total["total_power_usage"].sum())
avg_consumption = int(filtered_ml["power_usage"].mean())
max_consumption = int(filtered_ml["power_usage"].max())

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Total Consumption",
        f"{total_consumption:,} kWh".replace(",", ".")
    )

with col2:

    st.metric(
        "Average Usage",
        f"{avg_consumption:,} kWh".replace(",", ".")
    )

with col3:

    st.metric(
        "Peak Usage",
        f"{max_consumption:,} kWh".replace(",", ".")
    )

# ==================================================
# CHART SECTION
# ==================================================

st.markdown("---")

col_chart1, col_chart2 = st.columns([2,1])

# ==================================================
# LINE CHART
# ==================================================

with col_chart1:

    st.subheader("Energy Consumption Trend")

    fig_line = px.line(
        filtered_time,
        x="start_time",
        y="total_power_usage",
        color="sector",
        markers=True
    )

    fig_line.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        height=500,
        xaxis_title="Time",
        yaxis_title="Power Usage (kWh)",
        legend_title="Sector"
    )

    st.plotly_chart(fig_line, use_container_width=True)

# ==================================================
# PIE CHART
# ==================================================

with col_chart2:

    st.subheader("Consumption Distribution")

    fig_pie = px.pie(
        total_df,
        names="sector",
        values="total_power_usage",
        hole=0.5
    )

    fig_pie.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        height=500
    )

    st.plotly_chart(fig_pie, use_container_width=True)

# ==================================================
# AI PREDICTION
# ==================================================

st.markdown("---")

st.subheader("AI Energy Forecasting")

col_ai1, col_ai2 = st.columns([1,2])

X = filtered_ml[["hour"]]
y = filtered_ml["power_usage"]

model = LinearRegression()
model.fit(X, y)

with col_ai1:

    hour_input = st.slider(
        "Pilih Jam",
        0,
        23,
        12
    )

    prediction = model.predict([[hour_input]])

    st.metric(
        "Predicted Usage",
        f"{int(prediction[0]):,} kWh".replace(",", ".")
    )

# ==================================================
# AI VISUALIZATION
# ==================================================

with col_ai2:

    prediction_df = pd.DataFrame({
        "hour": list(range(24))
    })

    prediction_df["predicted_usage"] = model.predict(
        prediction_df[["hour"]]
    )

    fig_ai = px.line(
        prediction_df,
        x="hour",
        y="predicted_usage",
        markers=True
    )

    fig_ai.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        xaxis_title="Hour",
        yaxis_title="Predicted Power Usage",
        height=400
    )

    st.plotly_chart(fig_ai, use_container_width=True)

# ==================================================
# DATA TABLE
# ==================================================

st.markdown("---")

st.subheader("Energy Consumption Data")

display_df = filtered_ml[[
    "timestamp",
    "sector",
    "power_usage",
    "hour"
]]

display_df = display_df.sort_values(
    by="timestamp",
    ascending=False
)

st.dataframe(
    display_df.head(20),
    use_container_width=True
)

# ==================================================
# ANALYTICS INSIGHT
# ==================================================

st.markdown("---")

st.subheader("Analytics Insight")

highest_sector = total_df.sort_values(
    by="total_power_usage",
    ascending=False
).iloc[0]

peak_hour = filtered_ml.groupby("hour")[
    "power_usage"
].mean().idxmax()

st.success(
    f"""
    Sector dengan konsumsi energi tertinggi adalah
    **{highest_sector['sector']}**
    dengan total penggunaan energi sebesar
    **{int(highest_sector['total_power_usage']):,} kWh**.

    Jam dengan rata-rata konsumsi tertinggi terjadi pada pukul
    **{peak_hour}:00**.
    """.replace(",", ".")
)

# ==================================================
# FOOTER
# ==================================================

st.markdown("---")

st.caption(
    "Smart Energy Consumption Analytics Dashboard | "
    "UTS Teknologi Big Data 2026"
)