
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="FlowCast | Smart Traffic Analytics",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "traffic_model_dataset_raw.csv"

# --------------------------------------------------
# CUSTOM STYLE
# --------------------------------------------------

st.markdown("""
<style>
    .main {
        background-color: #f5f7fb;
    }

    .block-container {
        padding-top: 1.5rem;
    }

    .metric-card {
        background-color: white;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #e5e7eb;
    }

    h1, h2, h3 {
        color: #17365D;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH, low_memory=False)
    data["timestamp"] = pd.to_datetime(data["timestamp"])
    return data

try:
    df = load_data()
except Exception as error:
    st.error(f"Unable to load traffic dataset: {error}")
    st.stop()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("🚦 FlowCast")
st.sidebar.caption("AI-Powered Smart Traffic Analytics")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Traffic Trends",
        "Congestion Analysis",
        "Road Comparison",
        "Model Performance",
        "Feature Importance",
        "Traffic Forecast",
        "Prediction Confidence",
        "Weather Analysis"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "FlowCast uses machine learning and time-series "
    "analysis to understand and predict traffic patterns."
)

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🚦 FlowCast")
st.subheader("AI-Powered Smart Traffic Flow Prediction Platform")

st.caption(
    "Explore traffic patterns, congestion, road performance "
    "and machine-learning predictions."
)

st.divider()

# --------------------------------------------------
# FILTERS
# --------------------------------------------------

st.sidebar.subheader("Data Filters")

roads = sorted(df["road_name"].dropna().unique())

selected_roads = st.sidebar.multiselect(
    "Select Roads",
    roads,
    default=roads
)

min_date = df["timestamp"].min().date()
max_date = df["timestamp"].max().date()

date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if not selected_roads:
    st.warning("Please select at least one road.")
    st.stop()

if len(date_range) != 2:
    st.info("Please select both a start date and an end date.")
    st.stop()

start_date, end_date = date_range

filtered_df = df[
    (df["road_name"].isin(selected_roads)) &
    (df["timestamp"].dt.date >= start_date) &
    (df["timestamp"].dt.date <= end_date)
].copy()

if filtered_df.empty:
    st.warning("No data available for the selected filters.")
    st.stop()

# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.header("Traffic Overview")

    total_observations = len(filtered_df)
    average_volume = filtered_df["traffic_volume"].mean()
    average_speed = filtered_df["avg_speed"].mean()
    average_occupancy = filtered_df["occupancy"].mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Observations",
        f"{total_observations:,}"
    )

    col2.metric(
        "Average Traffic Volume",
        f"{average_volume:.2f}" if pd.notna(average_volume) else "N/A"
    )

    col3.metric(
        "Average Speed",
        f"{average_speed:.2f}" if pd.notna(average_speed) else "N/A"
    )

    col4.metric(
        "Average Occupancy",
        f"{average_occupancy:.2f}%" if pd.notna(average_occupancy) else "N/A"
    )

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Traffic Volume Over Time")

        trend = (
            filtered_df.groupby("timestamp")["traffic_volume"]
            .mean()
            .reset_index()
            .set_index("timestamp")
        )

        st.line_chart(trend)

    with right:
        st.subheader("Congestion Distribution")

        congestion_counts = (
            filtered_df["congestion_level"]
            .value_counts()
        )

        st.bar_chart(congestion_counts)

    st.subheader("Recent Traffic Records")

    st.dataframe(
        filtered_df[
            [
                "road_name",
                "timestamp",
                "traffic_volume",
                "avg_speed",
                "congestion_level",
                "weather_condition"
            ]
        ].tail(20),
        use_container_width=True
    )

# --------------------------------------------------
# TRAFFIC TRENDS
# --------------------------------------------------

elif page == "Traffic Trends":

    st.header("Historical Traffic Trends")

    interval = st.selectbox(
        "Aggregation",
        ["30 Minutes", "Hourly", "Daily"]
    )

    trend_df = filtered_df.set_index("timestamp")

    if interval == "Hourly":
        trend_df = trend_df.resample("h")["traffic_volume"].mean()
    elif interval == "Daily":
        trend_df = trend_df.resample("D")["traffic_volume"].mean()
    else:
        trend_df = trend_df.groupby(level=0)["traffic_volume"].mean()

    st.line_chart(trend_df)

    st.subheader("Traffic Volume by Hour")

    hourly = filtered_df.groupby("hour")["traffic_volume"].mean()

    st.bar_chart(hourly)

# --------------------------------------------------
# CONGESTION ANALYSIS
# --------------------------------------------------

elif page == "Congestion Analysis":

    st.header("Congestion Analysis")

    congestion = filtered_df["congestion_level"].value_counts()

    st.bar_chart(congestion)

    st.subheader("Congestion by Hour")

    congestion_hour = pd.crosstab(
        filtered_df["hour"],
        filtered_df["congestion_level"]
    )

    st.bar_chart(congestion_hour)

    st.caption(
        "Charts describe observed congestion labels, not future predictions."
    )

# --------------------------------------------------
# ROAD COMPARISON
# --------------------------------------------------

elif page == "Road Comparison":

    st.header("Road Performance Comparison")

    road_stats = (
        filtered_df.groupby("road_name")
        .agg(
            Average_Traffic=("traffic_volume", "mean"),
            Average_Speed=("avg_speed", "mean"),
            Average_Occupancy=("occupancy", "mean"),
            Average_Travel_Time=("travel_time", "mean")
        )
        .round(2)
    )

    st.dataframe(
        road_stats.sort_values(
            "Average_Traffic",
            ascending=False
        ),
        use_container_width=True
    )

    st.subheader("Average Traffic by Road")

    st.bar_chart(road_stats["Average_Traffic"])

# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    st.header("Machine Learning Model Performance")

    st.subheader("Traffic Volume Prediction")

    traffic_path = BASE_DIR / "reports" / "traffic_volume_model_comparison.csv"

    if traffic_path.exists():
        st.dataframe(
            pd.read_csv(traffic_path),
            use_container_width=True
        )

    final_path = BASE_DIR / "reports" / "lstm_xgboost_final_test_comparison.csv"

    if final_path.exists():
        st.subheader("Final LSTM vs XGBoost Test Results")
        st.dataframe(
            pd.read_csv(final_path),
            use_container_width=True
        )

    travel_path = BASE_DIR / "reports" / "travel_time_model_comparison.csv"

    if travel_path.exists():
        st.subheader("Travel Time Prediction")
        st.dataframe(
            pd.read_csv(travel_path),
            use_container_width=True
        )

    congestion_path = BASE_DIR / "reports" / "congestion_model_comparison.csv"

    if congestion_path.exists():
        st.subheader("Congestion Classification")
        st.dataframe(
            pd.read_csv(congestion_path),
            use_container_width=True
        )

    accident_path = BASE_DIR / "reports" / "accident_risk_model_comparison.csv"

    if accident_path.exists():
        st.subheader("Accident Risk Classification")
        st.dataframe(
            pd.read_csv(accident_path),
            use_container_width=True
        )

# --------------------------------------------------
# FEATURE IMPORTANCE
# --------------------------------------------------

elif page == "Feature Importance":

    st.header("Accident Risk Model – Feature Coefficients")

    importance_path = (
        BASE_DIR / "reports" / "accident_risk_feature_importance.csv"
    )

    if importance_path.exists():

        importance = pd.read_csv(importance_path)

        if {"feature", "coefficient"}.issubset(importance.columns):

            importance["Direction"] = np.where(
                importance["coefficient"] > 0,
                "Positive association",
                "Negative association"
            )

            importance = importance.rename(
                columns={
                    "absolute_importance": "absolute_coefficient"
                }
            )

            st.caption(
                "These coefficients describe how each feature is associated "
                "with the accident-risk model's predicted log-odds. "
                "They do not establish causation."
            )

            st.dataframe(
                importance,
                use_container_width=True
            )

        else:
            st.warning("The feature coefficient file has an unexpected format.")

    else:
        st.info("Accident risk feature coefficient report is not available.")

# --------------------------------------------------
# TRAFFIC FORECAST
# --------------------------------------------------

elif page == "Traffic Forecast":

    st.header("Historical Traffic Prediction Comparison")

    predictions_path = (
        BASE_DIR / "reports" /
        "lstm_xgboost_final_test_predictions.csv"
    )

    if predictions_path.exists():

        predictions = pd.read_csv(
            predictions_path,
            parse_dates=["timestamp"]
        )

        # Apply sidebar road and date filters
        available_roads = sorted(
            filtered_df["road_id"].dropna().unique()
        )

        road_predictions = predictions[
            predictions["road_id"].isin(available_roads)
        ].copy()

        road_predictions = road_predictions[
            (road_predictions["timestamp"].dt.date >= start_date) &
            (road_predictions["timestamp"].dt.date <= end_date)
        ]

        if road_predictions.empty:
            st.warning(
                "No prediction records are available for the selected roads and dates."
            )

        else:

            selected_road = st.selectbox(
                "Choose a road",
                sorted(road_predictions["road_id"].unique())
            )

            road_predictions = road_predictions[
                road_predictions["road_id"] == selected_road
            ].sort_values("timestamp")

            st.subheader(f"Traffic Predictions: {selected_road}")

            st.line_chart(
                road_predictions.set_index("timestamp")[
                    [
                        "actual_traffic_volume",
                        "lstm_prediction",
                        "xgboost_prediction"
                    ]
                ]
            )

            st.subheader("Prediction Records")

            st.dataframe(
                road_predictions.tail(20),
                use_container_width=True
            )

        st.caption(
            "These are historical test-period predictions, "
            "not live future forecasts."
        )

    else:
        st.info("Final prediction file is not available.")
        
# --------------------------------------------------
# PREDICTION CONFIDENCE
# --------------------------------------------------

elif page == "Prediction Confidence":

    st.header("Prediction Error Analysis")

    predictions_path = (
        BASE_DIR / "reports" /
        "lstm_xgboost_final_test_predictions.csv"
    )

    if predictions_path.exists():

        predictions = pd.read_csv(predictions_path)

        predictions["LSTM_Absolute_Error"] = abs(
            predictions["actual_traffic_volume"] -
            predictions["lstm_prediction"]
        )

        predictions["XGBoost_Absolute_Error"] = abs(
            predictions["actual_traffic_volume"] -
            predictions["xgboost_prediction"]
        )

        st.subheader("LSTM Absolute Error Distribution")

        st.line_chart(
            predictions["LSTM_Absolute_Error"].reset_index(drop=True)
        )

        st.subheader("Error Summary")

        st.dataframe(
            predictions[
                [
                    "LSTM_Absolute_Error",
                    "XGBoost_Absolute_Error"
                ]
            ].describe(),
            use_container_width=True
        )

        st.caption(
            "Absolute prediction error is shown; it is not a "
            "statistical confidence interval."
        )

    else:
        st.info("Prediction results are not available.")

# --------------------------------------------------
# WEATHER ANALYSIS
# --------------------------------------------------

elif page == "Weather Analysis":

    st.header("Weather vs Traffic Analysis")

    weather_labels = (
        filtered_df["weather_condition"]
        .fillna("UNKNOWN")
        .astype(str)
        .str.strip()
        .str.upper()
        .replace({
            "FOGGY": "FOG",
            "RAINY": "RAIN",
            "": "UNKNOWN"
       })
    )

    weather_stats = (
        filtered_df.assign(weather_display=weather_labels)
        .groupby("weather_display")["traffic_volume"]
        .mean()
        .sort_values(ascending=False)
    )

    st.subheader("Average Traffic by Weather")

    st.bar_chart(weather_stats)

    st.subheader("Rain vs Traffic")

    rain_stats = (
        filtered_df.groupby("is_rainy")["traffic_volume"]
        .mean()
    )

    st.bar_chart(rain_stats)

    st.caption(
        "These are observed associations, not evidence of causation."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "FlowCast | AI-Powered Smart Traffic Flow Prediction Platform"
)

st.caption(
    "Developed using Python, Pandas, Scikit-learn, "
    "XGBoost, PyTorch and Streamlit."
)
