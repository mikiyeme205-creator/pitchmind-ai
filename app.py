
import streamlit as st
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# ==========================================
# PITCHMIND AI — VERSION 0.4
# ==========================================

st.set_page_config(
    page_title="PITCHMIND AI",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# PROJECT PATHS AND IMPORTS
# ==========================================

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from engine.football_api import (
    get_api_status,
    get_current_competitions,
    get_competition_fixtures
)

from engine.prediction_engine import (
    load_model,
    calculate_match_prediction
)

from engine.football_api import get_api_status


# ==========================================
# CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background-color: #0b1220;
}

[data-testid="stHeader"] {
    background: rgba(11,18,32,0.85);
}

[data-testid="stSidebar"] {
    background-color: #111c2e;
    border-right: 1px solid #25344b;
}

[data-testid="stSidebar"] p {
    color: #cbd5e1;
}

h1, h2, h3 {
    color: #f8fafc !important;
    font-weight: 700 !important;
}

p, label {
    color: #cbd5e1;
}

[data-testid="stMetric"] {
    background: #142238;
    border: 1px solid #263b56;
    padding: 18px;
    border-radius: 14px;
}

[data-testid="stMetricLabel"] {
    color: #94a3b8 !important;
}

[data-testid="stMetricValue"] {
    color: #f8fafc !important;
}

div.stButton > button {
    background: #16a36a;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1rem;
    font-weight: 700;
    transition: 0.2s;
}

div.stButton > button:hover {
    background: #128456;
    color: white;
    border: none;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #142238;
    border-color: #263b56;
    border-radius: 14px;
}

hr {
    border-color: #263b56;
}

.small-caption {
    color: #94a3b8;
    font-size: 0.85rem;
}

.hero {
    padding: 28px;
    border-radius: 18px;
    background: linear-gradient(120deg, #142d39, #173d36);
    border: 1px solid #285548;
    margin-bottom: 24px;
}

.hero-label {
    color: #8ce0b5;
    font-size: 0.8rem;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero-title {
    color: white;
    font-size: 2.4rem;
    font-weight: 800;
    margin-top: 8px;
}

.hero-description {
    color: #cbd5e1;
    font-size: 1rem;
}

.module-title {
    color: #f8fafc;
    font-weight: 700;
    font-size: 1.1rem;
}

.module-description {
    color: #94a3b8;
    font-size: 0.9rem;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.markdown(
    """
    <div style="padding: 12px 0 20px 0;">
        <div style="font-size: 2rem;">⚽</div>
        <div style="font-size: 1.45rem; font-weight: 800;
                    color: white;">PITCHMIND AI</div>
        <div style="color: #8ce0b5; font-size: 0.8rem;">
            FOOTBALL INTELLIGENCE
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "MAIN MENU",
    [
        "Dashboard",
        "Match Predictor",
        "Data Laboratory",
        "Model Center",
        "API Connection",
        "Global Competitions"
        "About"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### SYSTEM INFORMATION")
st.sidebar.caption("Platform Version: 0.4")
st.sidebar.caption("Prediction Engine: Time-Weighted Poisson")
st.sidebar.caption("Data Provider: API-Football")

st.sidebar.divider()

st.sidebar.caption(
    "Understand the game.\nPredict the possibilities."
)


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def get_model():
    return load_model()


try:
    model = get_model()
    model_status = True
    model_error = None

except Exception as error:
    model = None
    model_status = False
    model_error = str(error)


# ==========================================
# HELPER: API STATUS DISPLAY
# ==========================================

def get_status_details(api_data):

    response = api_data.get("response", [])

    if isinstance(response, list) and response:
        details = response[0]
    elif isinstance(response, dict):
        details = response
    else:
        details = {}

    subscription = details.get("subscription", {})
    requests_info = details.get("requests", {})

    plan = subscription.get("plan", "Unknown")
    active = subscription.get("active", None)

    current = requests_info.get("current", None)
    daily_limit = requests_info.get("limit_day", None)

    return plan, active, current, daily_limit


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.markdown(
        """
        <div class="hero">
            <div class="hero-label">FOOTBALL ANALYTICS PLATFORM</div>
            <div class="hero-title">PITCHMIND AI</div>
            <div class="hero-description">
                Understand the game. Predict the possibilities.
                <br>
                A statistical intelligence platform for modern football.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.subheader("Platform Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Platform",
            "Operational"
        )

    with col2:
        st.metric(
            "Prediction Engine",
            "Online" if model_status else "Offline"
        )

    with col3:
        st.metric(
            "Supported Teams",
            len(model["teams"]) if model_status else 0
        )

    with col4:
        api_state = st.session_state.get(
            "api_connection_status",
            "Not tested"
        )

        st.metric(
            "Football API",
            api_state
        )

    st.divider()

    if model_status:
        st.success(
            "Prediction model loaded successfully."
        )
    else:
        st.error(
            f"Prediction engine unavailable: {model_error}"
        )

    st.subheader("Intelligence Modules")

    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.markdown(
                """
                <div class="module-title">
                    ⚽ Match Predictor
                </div>
                <div class="module-description">
                    Generate expected goals, outcome probabilities
                    and likely scorelines using statistical models.
                </div>
                """,
                unsafe_allow_html=True
            )

    with col2:
        with st.container(border=True):
            st.markdown(
                """
                <div class="module-title">
                    📊 Data Laboratory
                </div>
                <div class="module-description">
                    Upload and explore historical football datasets
                    for research and model development.
                </div>
                """,
                unsafe_allow_html=True
            )

    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.markdown(
                """
                <div class="module-title">
                    🧠 Model Center
                </div>
                <div class="module-description">
                    Explore prediction algorithms, experiments
                    and model development.
                </div>
                """,
                unsafe_allow_html=True
            )

    with col2:
        with st.container(border=True):
            st.markdown(
                """
                <div class="module-title">
                    🌐 Football Data Connection
                </div>
                <div class="module-description">
                    Connect to external football data services
                    and prepare for automated data collection.
                </div>
                """,
                unsafe_allow_html=True
            )

    st.divider()

    st.subheader("Current Research Model")

    if model_status:

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Model",
            model.get("model_name", "Poisson")
        )

        c2.metric(
            "Training Matches",
            model.get("training_matches", 0)
        )

        c3.metric(
            "Training Teams",
            model.get("team_count", len(model["teams"]))
        )

        st.caption(
            "Current training dataset: Premier League 2025–26. "
            "The model does not yet use live team news."
        )


# ==========================================
# MATCH PREDICTOR
# ==========================================

elif page == "Global Competitions":

    st.title("🌍 Global Competitions")
    st.caption(
        "Explore available football competitions "
        "and retrieve their upcoming fixtures."
    )

    try:
        with st.spinner("Loading global competitions..."):
            competitions = get_current_competitions()

        if not competitions:
            st.warning("No active competitions were returned.")
        else:
            competition_options = {}

            for item in competitions:
                league = item.get("league", {})
                country = item.get("country", {})

                name = league.get("name", "Unknown")
                country_name = country.get("name", "International")
                league_type = league.get("type", "Competition")
                league_id = league.get("id")

                if league_id is not None:
                    label = (
                        f"{country_name} — {name} ({league_type})"
                    )
                    competition_options[label] = item

            selected_label = st.selectbox(
                "Choose a competition",
                list(competition_options.keys())
            )

            selected = competition_options[selected_label]

            league = selected.get("league", {})
            seasons = selected.get("seasons", [])

            st.divider()

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Competition",
                    league.get("name", "Unknown")
                )

            with col2:
                st.metric(
                    "Country",
                    selected.get("country", {}).get(
                        "name", "International"
                    )
                )

            if seasons:
                season_years = sorted(
                    [s["year"] for s in seasons],
                    reverse=True
                )

                selected_season = st.selectbox(
                    "Select season",
                    season_years
                )

                if st.button(
                    "Load Upcoming Fixtures",
                    type="primary"
                ):
                    with st.spinner("Retrieving fixtures..."):
                        fixtures = get_competition_fixtures(
                            league.get("id"),
                            selected_season
                        )

                    if not fixtures:
                        st.info(
                            "No upcoming fixtures were returned "
                            "for this competition and season."
                        )
                    else:
                        rows = []

                        for match in fixtures:
                            fixture = match.get("fixture", {})
                            teams = match.get("teams", {})
                            goals = match.get("goals", {})
                            status = fixture.get("status", {})

                            rows.append({
                                "Date": fixture.get("date", ""),
                                "Home Team": teams.get(
                                    "home", {}
                                ).get("name", ""),
                                "Away Team": teams.get(
                                    "away", {}
                                ).get("name", ""),
                                "Score": (
                                    f"{goals.get('home')}"
                                    f" - {goals.get('away')}"
                                    if goals.get("home") is not None
                                    else "—"
                                ),
                                "Status": status.get(
                                    "long", "Unknown"
                                )
                            })

                        st.subheader("Competition Fixtures")
                        st.dataframe(
                            rows,
                            use_container_width=True,
                            hide_index=True
                        )

                        st.success(
                            f"Retrieved {len(rows)} fixtures."
                        )

            else:
                st.warning(
                    "No season information is available."
                )

            with st.expander("Competition data coverage"):
                coverage = (
                    seasons[0].get("coverage", {})
                    if seasons else {}
                )
                st.json(coverage)

    except Exception as error:
        st.error(f"Could not load competition data: {error}")

elif page == "Match Predictor":

    st.title("⚽ Match Predictor")

    st.caption(
        "Statistical match analysis using the "
        "PITCHMIND Time-Weighted Poisson model."
    )

    if not model_status:

        st.error("Prediction model unavailable.")
        st.stop()

    teams = model["teams"]

    col1, col2 = st.columns(2)

    with col1:
        home_team = st.selectbox(
            "Home Team",
            teams,
            index=0
        )

    with col2:

        away_options = [
            team for team in teams
            if team != home_team
        ]

        away_team = st.selectbox(
            "Away Team",
            away_options,
            index=0
        )

    st.divider()

    if st.button(
        "Generate Match Analysis",
        type="primary",
        use_container_width=True
    ):

        try:

            result = calculate_match_prediction(
                home_team,
                away_team
            )

            st.success("Analysis generated successfully.")

            st.subheader("Expected Goals")

            c1, c2 = st.columns(2)

            c1.metric(
                home_team,
                f"{result['home_xg']:.2f} xG"
            )

            c2.metric(
                away_team,
                f"{result['away_xg']:.2f} xG"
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
                "historical data, not guaranteed outcomes. "
                "The current model does not account for "
                "live injuries, lineups or current team news."
            )

        except Exception as error:

            st.error(f"Prediction failed: {error}")


# ==========================================
# DATA LABORATORY
# ==========================================

elif page == "Data Laboratory":

    st.title("📊 Football Data Laboratory")

    st.caption(
        "Explore historical football datasets."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV or Excel dataset",
        type=["csv", "xlsx"]
    )

    if uploaded_file is not None:

        try:

            if uploaded_file.name.lower().endswith(".csv"):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)

            st.success("Dataset uploaded successfully.")

            c1, c2, c3 = st.columns(3)

            c1.metric("Total Records", len(df))
            c2.metric("Total Columns", len(df.columns))
            c3.metric("Missing Values", int(df.isna().sum().sum()))

            st.subheader("Dataset Preview")

            st.dataframe(
                df.head(20),
                use_container_width=True,
                hide_index=True
            )

            st.subheader("Column Information")

            column_info = pd.DataFrame({
                "Column": df.columns,
                "Data Type": df.dtypes.astype(str).values,
                "Missing Values": df.isna().sum().values
            })

            st.dataframe(
                column_info,
                use_container_width=True,
                hide_index=True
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

    st.caption(
        "Prediction algorithms and model experiments."
    )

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

    st.divider()

    st.subheader("Active Model")

    if model_status:

        st.write(
            model.get("model_name", "Unknown")
        )

        st.metric(
            "Training Matches",
            model.get("training_matches", 0)
        )

        st.caption(
            "Training period: "
            + str(model.get("training_start", "Unknown"))
            + " to "
            + str(model.get("training_end", "Unknown"))
        )

    st.info(
        "The current engine uses the Time-Weighted Poisson "
        "model. Other models remain experimental. "
        "The model has not yet been validated on a new "
        "untouched season."
    )


# ==========================================
# API CONNECTION
# ==========================================

elif page == "API Connection":

    st.title("🌐 API-Football Connection")

    st.caption(
        "External football data infrastructure."
    )

    st.markdown(
        """
        Connect PITCHMIND AI to API-Football to prepare
        for retrieving fixtures, team information,
        player statistics, injuries and lineups.
        """
    )

    st.info(
        "Your API key is stored in Streamlit Secrets. "
        "It is not displayed or sent to the browser."
    )

    if st.button(
        "Test API Connection",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Connecting to API-Football..."
            ):

                api_data = get_api_status()

            plan, active, current, daily_limit = (
                get_status_details(api_data)
            )

            st.session_state[
                "api_connection_status"
            ] = "Connected"

            st.success(
                "PITCHMIND AI successfully connected "
                "to API-Football."
            )

            st.subheader("API Account Information")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Connection",
                "Successful"
            )

            c2.metric(
                "Subscription",
                str(plan)
            )

            c3.metric(
                "Subscription Active",
                (
                    "Yes" if active is True
                    else "No" if active is False
                    else "Unknown"
                )
            )

            if current is not None and daily_limit is not None:

                st.subheader("API Request Usage")

                c1, c2 = st.columns(2)

                c1.metric(
                    "Requests Used",
                    str(current)
                )

                c2.metric(
                    "Daily Request Limit",
                    str(daily_limit)
                )

                if daily_limit:
                    usage = min(
                        current / daily_limit,
                        1.0
                    )

                    st.progress(usage)

                    st.caption(
                        f"{usage * 100:.1f}% of the daily "
                        "request allowance used."
                    )

            st.success(
                "Connection verification completed."
            )

        except Exception as error:

            st.session_state[
                "api_connection_status"
            ] = "Failed"

            st.error(
                f"Connection failed: {error}"
            )

            st.write(
                "Check your Streamlit Secrets, "
                "API key and provider account."
            )

    st.divider()

    st.subheader("Planned Data Integration")

    st.write("🌍 Global competitions and fixtures")
    st.write("🏟️ Teams and player information")
    st.write("📊 Team and player statistics")
    st.write("🏥 Injuries and unavailable players")
    st.write("📋 Predicted and confirmed lineups")
    st.write("🕒 Data timestamps and freshness tracking")

    st.warning(
        "These data modules are planned. A successful "
        "connection test does not mean that all these "
        "data sources have already been integrated."
    )


# ==========================================
# ABOUT
# ==========================================

elif page == "About":

    st.title("About PITCHMIND AI")

    st.markdown(
        """
        PITCHMIND AI is a football analytics research
        platform focused on statistical modelling,
        historical match analysis and probability-based
        football research.

        Its long-term objective is to combine historical
        performance, current team information, player
        availability and advanced statistical methods
        into one football intelligence platform.
        """
    )

    st.divider()

    st.subheader("Development Principles")

    st.markdown(
        """
        - Transparent statistical predictions
        - Chronological model evaluation
        - Reliable data processing
        - Reproducible experiments
        - Responsible use of data
        - Continuous model improvement
        """
    )

    st.subheader("Current Platform Status")

    st.write("Platform: Version 0.4")
    st.write("Historical model: Time-Weighted Poisson")
    st.write("External data: API-Football connection module")
    st.write("Live data intelligence: Under development")


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "PITCHMIND AI | Version 0.4 | "
    "Football Analytics Research Platform"
)
