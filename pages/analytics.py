"""Statistics and Analytics module powered by SQLite and Plotly."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from database.db import DatabaseError, get_predictions, get_summary_stats


def render() -> None:
    st.header("Statistics and Analytics")
    st.write("Interactive analytics generated directly from your stored SQLite prediction records.")

    try:
        stats = get_summary_stats()
        records = get_predictions()
    except DatabaseError as exc:
        st.error(f"Failed to load analytics data: {exc}")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Predictions", stats["total_predictions"])
    c2.metric("Healthy Predictions", stats["healthy_count"])
    c3.metric("Disease Detections", stats["disease_count"])
    c4.metric("Avg. Confidence", f"{stats['avg_confidence']:.2f}%")

    if not records:
        st.info("No prediction records are available yet. Run predictions on the Disease Detection page to populate charts.")
        return

    df = pd.DataFrame(records)
    df["created_dt"] = pd.to_datetime(df["created_at"], errors="coerce")
    df["date"] = df["created_dt"].dt.date

    row1_left, row1_right = st.columns(2)

    with row1_left:
        status_counts = df["health_status"].value_counts().reset_index()
        status_counts.columns = ["Health Status", "Count"]
        fig_status = px.pie(
            status_counts,
            names="Health Status",
            values="Count",
            title="Health Status Distribution",
            color="Health Status",
            color_discrete_map={
                "Healthy": "#2D6A4F",
                "Disease Detected": "#C44536",
                "Uncertain": "#E9C46A",
            },
            hole=0.4,
        )
        fig_status.update_layout(margin=dict(t=50, b=20, l=20, r=20))
        st.plotly_chart(fig_status, use_container_width=True)

    with row1_right:
        disease_df = df[df["health_status"] == "Disease Detected"]
        if not disease_df.empty:
            top_diseases = (
                disease_df["predicted_disease"].value_counts().head(10).reset_index()
            )
            top_diseases.columns = ["Disease", "Detections"]
            fig_diseases = px.bar(
                top_diseases,
                x="Detections",
                y="Disease",
                orientation="h",
                title="Most Frequently Detected Diseases",
                color_discrete_sequence=["#40916C"],
            )
            fig_diseases.update_layout(yaxis=dict(autorange="reversed"), margin=dict(t=50, b=20, l=20, r=20))
            st.plotly_chart(fig_diseases, use_container_width=True)
        else:
            st.info("No confirmed disease detections recorded yet.")

    trend_df = df.dropna(subset=["date"]).groupby(["date", "health_status"]).size().reset_index(name="Count")
    if not trend_df.empty:
        fig_trend = px.line(
            trend_df,
            x="date",
            y="Count",
            color="health_status",
            markers=True,
            title="Prediction Trends Over Time",
            color_discrete_map={
                "Healthy": "#2D6A4F",
                "Disease Detected": "#C44536",
                "Uncertain": "#E9C46A",
            },
        )
        fig_trend.update_layout(xaxis_title="Date", yaxis_title="Predictions", margin=dict(t=50, b=20, l=20, r=20))
        st.plotly_chart(fig_trend, use_container_width=True)

    plant_counts = df["plant_name"].value_counts().reset_index()
    plant_counts.columns = ["Plant Species", "Count"]
    fig_plants = px.bar(
        plant_counts,
        x="Plant Species",
        y="Count",
        title="Predictions by Plant Species",
        color_discrete_sequence=["#1B4332"],
    )
    fig_plants.update_layout(margin=dict(t=50, b=20, l=20, r=20))
    st.plotly_chart(fig_plants, use_container_width=True)
