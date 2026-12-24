
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="PITCHMIND AI",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ PITCHMIND AI")
st.caption("Understand the game. Predict the possibilities.")

st.divider()

st.header("Football Intelligence Dashboard")

st.write(
    "Welcome to PITCHMIND AI — "
    "a worldwide football analytics platform."
)

st.info(
    "The prediction engine is under development. "
    "Our first task is building the data laboratory."
)

st.subheader("Football Data Laboratory")

uploaded_file = st.file_uploader(
    "Upload your football dataset",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        st.success("Dataset uploaded successfully!")

        st.subheader("Dataset Preview")
        st.dataframe(df.head(10))

        col1, col2 = st.columns(2)
        col1.metric("Total Matches / Rows", len(df))
        col2.metric("Total Columns", len(df.columns))

    except Exception as error:
        st.error(f"Could not read file: {error}")

st.divider()
st.caption("PITCHMIND AI | Version 0.1")
