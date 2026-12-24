
import streamlit as st
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# ==========================================
# PITCHMIND AI — VERSION 0.3
# ==========================================

st.set_page_config(
    page_title="PITCHMIND AI",
    page_icon="⚽",
    layout="wide"
)

# Make engine importable
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from engine.prediction_engine import (
    load_model,
    calculate_match_prediction
)

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("⚽ PITCHMIND AI")
st.sidebar.caption("Football Intelligence Platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Match Predictor",
        "Data Laboratory",
        "Model Center",
        "About"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Version 0.3")

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def get_model():
    return load_model()

try:
    model = get_model()
    model_status = True
except Exception as error:
    model = None
    model_status = False
    model_error = str(error)

# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.title("⚽ PITCHMIND AI")

    st.caption(
        "Understand the game. Predict the possibilities."
    )

    st.divider()

    st.header("Football Intelligence Dashboard")

    st.write(
        "Explore football statistics and "
        "probability-based match predictions."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Platform", "Operational")

    col2.metric(
        "Prediction Engine",
        "Online" if model_status else "Offline"
    )

    col3.metric(
        "Supported Teams",
        len(model["teams"]) if model_status else 0
    )

    if model_status:
        st.success(
            "The prediction model loaded successfully."
        )
    else:
        st.error(
            f"Prediction engine unavailable: {model_error}"
        )

    st.divider()

    st.subheader("Platform Modules")

    st.write("⚽ Match Predictor — Generate match probabilities.")
    st.write("📊 Data Laboratory — Upload historical match data.")
    st.write("🧠 Model Center — Explore model research.")
    st.write("📈 Performance Tracking — Planned module.")

# ==========================================
# MATCH PREDICTOR
# ==========================================

elif page == "Match Predictor":

    st.title("⚽ Match Predictor")

    st.write(
        "Generate statistical match predictions "
        "using the PITCHMIND Time-Weighted Poisson model."
    )

    if not model_status:

        st.error(
            "The prediction model could not be loaded."
        )

        st.stop()

    teams = model["teams"]

    col1, col2 = st.columns(2)

    with col1:
        home_team = st.selectbox(
            "Select Home Team",
            teams,
            index=0
        )

    with col2:
        away_options = [
            team for team in teams
            if team != home_team
        ]

        away_team = st.selectbox(
            "Select Away Team",
            away_options,
            index=0
        )

    st.divider()

    if st.button(
        "Generate Match Prediction",
        type="primary",
        use_container_width=True
    ):

        try:

            result = calculate_match_prediction(
                home_team,
                away_team
            )

            st.success("Prediction generated successfully!")

            st.subheader("Expected Goals")

            c1, c2 = st.columns(2)

            c1.metric(
                f"{home_team} Expected Goals",
                f"{result['home_xg']:.2f}"
            )

            c2.metric(
                f"{away_team} Expected Goals",
                f"{result['away_xg']:.2f}"
            )

            st.divider()

            st.subheader("Match Outcome Probabilities")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Home Win",
                f"{result['home_win_probability'] * 100:.2f}%"
            )

            c2.metric(
                "Draw",
                f"{result['draw_probability'] * 100:.2f}%"
            )

            c3.metric(
                "Away Win",
                f"{result['away_win_probability'] * 100:.2f}%"
            )

            probability_data = pd.DataFrame({
                "Outcome": [
                    "Home Win",
                    "Draw",
                    "Away Win"
                ],
                "Probability": [
                    result["home_win_probability"],
                    result["draw_probability"],
                    result["away_win_probability"]
                ]
            })

            st.bar_chart(
                probability_data.set_index("Outcome")
            )

            st.divider()

            st.subheader("Most Likely Scorelines")

            score_data = pd.DataFrame([
                {
                    "Home Goals": item["home_goals"],
                    "Away Goals": item["away_goals"],
                    "Probability": (
                        f"{item['probability'] * 100:.2f}%"
                    )
                }
                for item in result["top_scorelines"]
            ])

            st.dataframe(
                score_data,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                f"Model: {result['model_name']} "
                f"| Version: {result['model_version']}"
            )

            st.info(
                "These are statistical estimates based on "
                "historical data, not guaranteed match outcomes. "
                "The current model does not account for "
                "live team news, injuries or lineups."
            )

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )

# ==========================================
# DATA LABORATORY
# ==========================================

elif page == "Data Laboratory":

    st.title("📊 Football Data Laboratory")

    st.write(
        "Upload historical football match data "
        "for basic exploration."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV or Excel",
        type=["csv", "xlsx"]
    )

    if uploaded_file is not None:

        try:

            if uploaded_file.name.lower().endswith(".csv"):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)

            st.success("File uploaded successfully.")

            st.metric("Dataset Rows", len(df))
            st.metric("Dataset Columns", len(df.columns))

            st.dataframe(
                df.head(20),
                use_container_width=True
            )

        except Exception as error:

            st.error(
                f"Could not read dataset: {error}"
            )

# ==========================================
# MODEL CENTER
# ==========================================

elif page == "Model Center":

    st.title("🧠 Model Research Center")

    models = pd.DataFrame({
        "Model": [
            "Independent Poisson",
            "Dixon-Coles",
            "Time-Weighted Poisson 45D",
            "Elo",
            "Hybrid v1"
        ],
        "Status": [
            "Experimental",
            "Experimental",
            "Production Candidate",
            "Experimental",
            "Experimental"
        ]
    })

    st.dataframe(
        models,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "The current prediction engine uses the "
        "Time-Weighted Poisson model. Other models "
        "remain experimental."
    )

# ==========================================
# ABOUT
# ==========================================

elif page == "About":

    st.title("About PITCHMIND AI")

    st.write(
        """
        PITCHMIND AI is a football analytics research
        platform focused on statistical modelling,
        historical match analysis and probability-based
        football research.

        The current production candidate is trained on
        one Premier League 2025–26 dataset.
        """
    )

    st.subheader("Development Principles")

    st.markdown(
        """
        - Transparent statistical predictions
        - Chronological model evaluation
        - Reliable data processing
        - Reproducible experiments
        - Continuous model improvement
        """
    )

st.divider()

st.caption(
    "PITCHMIND AI | Version 0.3 | "
    "Football Analytics Research Platform"
)
