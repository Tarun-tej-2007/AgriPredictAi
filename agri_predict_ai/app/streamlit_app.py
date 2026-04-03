from __future__ import annotations

import time

import pandas as pd
import plotly.express as px
import streamlit as st

from intelligence.alerts import generate_alerts
from intelligence.chatbot import ask_chatbot
from intelligence.recommendation import recommend_crops
from intelligence.supply_chain import suggest_best_selling_time
from services.demand_forecasting import demand_service
from services.price_prediction import price_service
from services.weather_analysis import weather_service
from services.yield_prediction import yield_service

st.set_page_config(page_title="AgriPredict AI", page_icon="🌾", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 10% 20%, #f6fbe8 0%, #f1f8df 35%, #e8f1cc 100%);
    }
    .title-block {
        padding: 1rem 1.2rem;
        border-radius: 14px;
        background: linear-gradient(120deg, #2f6f43, #4f8f5c);
        color: white;
        box-shadow: 0 8px 20px rgba(47, 111, 67, 0.25);
        margin-bottom: 1rem;
    }
    .card {
        background: #ffffff;
        border-radius: 14px;
        padding: 1rem;
        box-shadow: 0 6px 18px rgba(27, 50, 18, 0.12);
        border: 1px solid #dce9c6;
        margin-bottom: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="title-block">
        <h2 style="margin:0;">AgriPredict AI</h2>
        <p style="margin:0.3rem 0 0 0;">Data-driven agricultural intelligence for pricing, risks, yield, and selling decisions.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

all_crops = price_service.list_crops() or ["Wheat", "Rice", "Maize", "Cotton", "Soybean"]
soil_options = ["Loamy", "Clay", "Sandy", "Silty", "Peaty", "Chalky"]

with st.sidebar:
    st.header("Input Controls")
    crop = st.selectbox("Crop", options=all_crops, index=0)
    location = st.text_input("Location", value="Pune")
    soil_type = st.selectbox("Soil Type", options=soil_options, index=0)
    month = st.slider("Month", min_value=1, max_value=12, value=6)
    rainfall = st.slider("Rainfall (mm)", min_value=0.0, max_value=200.0, value=60.0, step=1.0)
    temperature = st.slider("Temperature (C)", min_value=5.0, max_value=45.0, value=27.0, step=0.5)
    api_key = st.text_input("OpenWeather API Key (optional)", type="password")

price_tab, weather_tab, yield_tab, reco_tab, alert_tab = st.tabs(
    [
        "📈 Price Prediction",
        "🌦 Weather Analysis",
        "🌱 Yield Prediction",
        "💡 Recommendations",
        "🚨 Alerts",
    ]
)

with price_tab:
    with st.spinner("Calculating market outlook..."):
        time.sleep(0.4)
        predicted_price = price_service.predict_price(crop=crop, month=month, rainfall=rainfall)
        trend = price_service.forecast_price_trend(crop=crop, rainfall=rainfall, months_ahead=6)
        demand = demand_service.forecast_demand(crop=crop, steps=6)

    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted Price", f"{predicted_price}")
    col2.metric("Target Crop", crop)
    col3.metric("Rainfall Input", f"{rainfall} mm")

    trend_df = pd.DataFrame(trend)
    fig_trend = px.line(
        trend_df,
        x="month",
        y="predicted_price",
        markers=True,
        title=f"6-Month Price Trend for {crop}",
        color_discrete_sequence=["#2f6f43"],
    )
    fig_trend.update_layout(template="plotly_white")
    st.plotly_chart(fig_trend, use_container_width=True)

    d_hist = pd.DataFrame(demand["historical"])
    d_fore = pd.DataFrame(demand["forecast"])
    d_hist["type"] = "historical"
    d_fore["type"] = "forecast"
    d_all = pd.concat([d_hist, d_fore], ignore_index=True)

    fig_demand = px.line(
        d_all,
        x="date",
        y="demand",
        color="type",
        title="Demand Forecast (ARIMA)",
        color_discrete_map={"historical": "#7aa35a", "forecast": "#b45f06"},
    )
    fig_demand.update_layout(template="plotly_white")
    st.plotly_chart(fig_demand, use_container_width=True)

    sell_tip = suggest_best_selling_time(crop=crop, rainfall=rainfall)
    st.markdown(
        f"<div class='card'><b>Supply Chain Insight:</b> {sell_tip['message']}</div>",
        unsafe_allow_html=True,
    )

with weather_tab:
    with st.spinner("Fetching weather and risk factors..."):
        time.sleep(0.4)
        weather = weather_service.fetch_weather(location=location, api_key=api_key or None)

    c1, c2, c3 = st.columns(3)
    c1.metric("Temperature", f"{weather['temperature']} C")
    c2.metric("Humidity", f"{weather['humidity']}%")
    c3.metric("Rainfall", f"{weather['rainfall']} mm")

    weather_frame = pd.DataFrame(
        {
            "metric": ["temperature", "humidity", "rainfall"],
            "value": [weather["temperature"], weather["humidity"], weather["rainfall"]],
        }
    )
    fig_weather = px.bar(
        weather_frame,
        x="metric",
        y="value",
        title=f"Weather Snapshot for {location} ({weather['source']})",
        color="metric",
        color_discrete_sequence=["#2f6f43", "#7aa35a", "#b45f06"],
    )
    fig_weather.update_layout(template="plotly_white")
    st.plotly_chart(fig_weather, use_container_width=True)

    st.subheader("Risk Insights")
    for risk in weather["risks"]:
        st.info(risk)

with yield_tab:
    with st.spinner("Estimating crop yield..."):
        time.sleep(0.4)
        predicted_yield = yield_service.predict_yield(
            soil_type=soil_type,
            rainfall=rainfall,
            temperature=temperature,
        )
        band = yield_service.estimate_yield_band(
            soil_type=soil_type,
            rainfall=rainfall,
            temperature=temperature,
        )

    y1, y2, y3 = st.columns(3)
    y1.metric("Expected Yield", f"{predicted_yield} t/ha")
    y2.metric("Low Scenario", f"{band['low']} t/ha")
    y3.metric("High Scenario", f"{band['high']} t/ha")

    band_df = pd.DataFrame(
        {
            "scenario": ["low", "expected", "high"],
            "yield": [band["low"], band["expected"], band["high"]],
        }
    )
    fig_yield = px.bar(
        band_df,
        x="scenario",
        y="yield",
        title="Yield Scenarios",
        color="scenario",
        color_discrete_sequence=["#b45f06", "#2f6f43", "#7aa35a"],
    )
    fig_yield.update_layout(template="plotly_white")
    st.plotly_chart(fig_yield, use_container_width=True)

with reco_tab:
    with st.spinner("Building recommendation scorecards..."):
        time.sleep(0.4)
        recommendations = recommend_crops(
            soil_type=soil_type,
            rainfall=rainfall,
            temperature=temperature,
            top_n=3,
        )

    st.markdown("### Top 3 Recommended Crops")
    reco_df = pd.DataFrame(recommendations)
    st.dataframe(reco_df, use_container_width=True)

    fig_reco = px.bar(
        reco_df,
        x="crop",
        y="score",
        title="Recommendation Scores",
        color="crop",
    )
    fig_reco.update_layout(template="plotly_white")
    st.plotly_chart(fig_reco, use_container_width=True)

    st.markdown("### AI Chatbot")
    query = st.text_input("Ask the assistant", value="What crop should I grow?")
    if st.button("Ask", type="primary"):
        with st.spinner("Thinking..."):
            time.sleep(0.3)
            response = ask_chatbot(
                query=query,
                soil_type=soil_type,
                rainfall=rainfall,
                temperature=temperature,
            )
        st.success(response)

with alert_tab:
    with st.spinner("Running alert checks..."):
        time.sleep(0.4)
        alert_messages = generate_alerts(
            crop=crop,
            location=location,
            rainfall=rainfall,
            api_key=api_key or None,
        )

    st.subheader("Active Alerts")
    for alert in alert_messages:
        if "warning" in alert.lower() or "risk" in alert.lower():
            st.warning(alert)
        else:
            st.success(alert)
