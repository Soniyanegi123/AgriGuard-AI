"""Prediction History module backed by SQLite."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from database.db import DatabaseError, clear_predictions, delete_prediction, get_predictions


def render() -> None:
    st.header("Prediction History")
    st.write("Review, filter, or manage past plant disease predictions stored in the local SQLite database.")

    col_search, col_filter = st.columns([3, 1])
    with col_search:
        search_term = st.text_input(
            "Search history",
            placeholder="Search by plant name, disease, or image filename...",
        )
    with col_filter:
        health_filter = st.selectbox(
            "Health Status",
            options=["All", "Healthy", "Disease Detected", "Uncertain"],
        )

    try:
        records = get_predictions(search=search_term, health_filter=health_filter)
    except DatabaseError as exc:
        st.error(f"Failed to retrieve prediction history: {exc}")
        return

    if not records:
        st.info("No matching prediction records found.")
        return

    df = pd.DataFrame(records)[
        ["id", "created_at", "image_filename", "plant_name", "predicted_disease", "confidence", "health_status"]
    ]
    df.columns = [
        "Prediction ID",
        "Date & Time",
        "Image Filename",
        "Plant Name",
        "Predicted Disease",
        "Confidence (%)",
        "Health Status",
    ]
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.divider()
    col_del, col_clear = st.columns(2)

    with col_del:
        st.subheader("Delete Individual Record")
        id_options = [r["id"] for r in records]
        selected_id = st.selectbox("Select Prediction ID to delete", options=id_options)
        if st.button("Delete Selected Record"):
            try:
                deleted = delete_prediction(selected_id)
                if deleted:
                    st.success(f"Deleted record #{selected_id}.")
                    st.rerun()
                else:
                    st.warning(f"Record #{selected_id} was not found.")
            except DatabaseError as exc:
                st.error(f"Error deleting record: {exc}")

    with col_clear:
        st.subheader("Clear All History")
        confirm_clear = st.checkbox("Confirm permanent deletion of all prediction records")
        if st.button("Clear All History", disabled=not confirm_clear):
            try:
                count = clear_predictions()
                st.success(f"Cleared {count} prediction record(s).")
                st.rerun()
            except DatabaseError as exc:
                st.error(f"Error clearing history: {exc}")
