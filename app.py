
import streamlit as st
import pandas as pd
import numpy as np

# ==========================================
# PITCHMIND AI — VERSION 0.2
# FOOTBALL DATA LABORATORY
# ==========================================

st.set_page_config(
    page_title="PITCHMIND AI",
    page_icon="⚽",
    layout="wide"
)

# ==========================================
# DESIGN
# ==========================================

st.title("⚽ PITCHMIND AI")
st.caption("Understand the game. Predict the possibilities.")

st.divider()

st.header("Football Intelligence Dashboard")

st.write(
    "A football analytics research platform "
    "for match data, statistical modelling and "
    "performance evaluation."
)

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("PITCHMIND AI")
st.sidebar.caption("Football Analytics Platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Data Laboratory",
        "Model Center",
        "About"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Version 0.2 | Research Edition")

# ==========================================
# DATA VALIDATION FUNCTION
# ==========================================

REQUIRED_COLUMNS = [
    "date",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals"
]

def prepare_dataset(data):

    df = data.copy()

    # Normalize column names
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
    )

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing)
        )

    # Optional columns
    if "league" not in df.columns:
        df["league"] = "Unknown"

    if "season" not in df.columns:
        df["season"] = "Unknown"

    # Normalize team names
    for col in ["home_team", "away_team"]:
        df[col] = df[col].astype("string").str.strip()

    # Convert dates
    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    # Convert scores
    for col in ["home_goals", "away_goals"]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # Identify invalid rows
    invalid_date = df["date"].isna()

    invalid_team = (
        df["home_team"].isna()
        | df["away_team"].isna()
        | (df["home_team"] == "")
        | (df["away_team"] == "")
        | (df["home_team"] == "nan")
        | (df["away_team"] == "nan")
    )

    invalid_score = (
        df["home_goals"].isna()
        | df["away_goals"].isna()
        | (df["home_goals"] < 0)
        | (df["away_goals"] < 0)
        | (df["home_goals"] % 1 != 0)
        | (df["away_goals"] % 1 != 0)
    )

    invalid_rows = (
        invalid_date
        | invalid_team
        | invalid_score
    )

    rejected_count = int(invalid_rows.sum())

    clean = df.loc[~invalid_rows].copy()

    clean["home_goals"] = clean["home_goals"].astype(int)
    clean["away_goals"] = clean["away_goals"].astype(int)

    clean["league"] = (
        clean["league"].fillna("Unknown").astype(str)
    )
    clean["season"] = (
        clean["season"].fillna("Unknown").astype(str)
    )

    # Remove duplicate matches
    duplicate_mask = clean.duplicated(
        subset=[
            "date",
            "home_team",
            "away_team",
            "league",
            "season"
        ],
        keep="first"
    )

    duplicate_count = int(duplicate_mask.sum())

    clean = clean.loc[~duplicate_mask].copy()

    # Sort chronologically
    clean = clean.sort_values("date").reset_index(drop=True)

    # Determine match results
    clean["result"] = np.select(
        [
            clean["home_goals"] > clean["away_goals"],
            clean["home_goals"] == clean["away_goals"]
        ],
        [
            "Home Win",
            "Draw"
        ],
        default="Away Win"
    )

    clean["total_goals"] = (
        clean["home_goals"] + clean["away_goals"]
    )

    report = {
        "original": len(df),
        "accepted": len(clean),
        "rejected": rejected_count,
        "duplicates": duplicate_count
    }

    return clean, report


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.subheader("Platform Overview")

    st.info(
        "Upload a football dataset in the Data Laboratory "
        "to begin analysing matches."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Analytics Engine", "In Development")
    col2.metric("Model Versions", "5 Experimental")
    col3.metric("Data Status", "Awaiting Upload")

    st.divider()

    st.subheader("Platform Modules")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📊 Data Laboratory")
        st.write(
            "Upload, validate and explore football datasets."
        )

        st.markdown("### 🧠 Model Center")
        st.write(
            "Compare statistical prediction models."
        )

    with col2:
        st.markdown("### ⚽ Match Analytics")
        st.write(
            "Explore match statistics and team performance."
        )

        st.markdown("### 📈 Performance Tracking")
        st.write(
            "Evaluate predictions against actual results."
        )


# ==========================================
# DATA LABORATORY
# ==========================================

elif page == "Data Laboratory":

    st.header("📊 Football Data Laboratory")

    st.write(
        "Upload a CSV or Excel dataset containing "
        "historical football match results."
    )

    st.caption(
        "Required columns: date, home_team, away_team, "
        "home_goals, away_goals."
    )

    uploaded_file = st.file_uploader(
        "Upload football dataset",
        type=["csv", "xlsx"]
    )

    if uploaded_file is not None:

        try:

            if uploaded_file.name.lower().endswith(".csv"):
                raw_data = pd.read_csv(uploaded_file)
            else:
                raw_data = pd.read_excel(uploaded_file)

            clean_data, report = prepare_dataset(raw_data)

            st.success("Dataset processed successfully!")

            # Validation report
            st.subheader("Data Quality Report")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Original Rows", report["original"])
            c2.metric("Accepted Matches", report["accepted"])
            c3.metric("Rejected Rows", report["rejected"])
            c4.metric("Duplicates", report["duplicates"])

            if clean_data.empty:

                st.warning(
                    "No valid matches remain. "
                    "Please check your dataset."
                )

            else:

                # Match statistics
                st.divider()
                st.subheader("Match Statistics")

                total_matches = len(clean_data)

                total_teams = len(
                    set(clean_data["home_team"])
                    | set(clean_data["away_team"])
                )

                total_goals = int(
                    clean_data["total_goals"].sum()
                )

                average_goals = clean_data[
                    "total_goals"
                ].mean()

                col1, col2, col3, col4 = st.columns(4)

                col1.metric("Matches", total_matches)
                col2.metric("Teams", total_teams)
                col3.metric("Total Goals", total_goals)
                col4.metric(
                    "Goals / Match",
                    f"{average_goals:.2f}"
                )

                # Competition information
                st.divider()
                st.subheader("Competition Coverage")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Competitions",
                    clean_data["league"].nunique()
                )

                col2.metric(
                    "Seasons",
                    clean_data["season"].nunique()
                )

                st.write(
                    "Date coverage:",
                    clean_data["date"].min().date(),
                    "to",
                    clean_data["date"].max().date()
                )

                # Result analysis
                st.divider()
                st.subheader("Match Result Distribution")

                result_counts = (
                    clean_data["result"]
                    .value_counts()
                    .reindex(
                        ["Home Win", "Draw", "Away Win"],
                        fill_value=0
                    )
                )

                st.bar_chart(result_counts)

                result_table = pd.DataFrame({
                    "Result": result_counts.index,
                    "Matches": result_counts.values,
                    "Percentage": (
                        result_counts.values
                        / total_matches * 100
                    ).round(2)
                })

                st.dataframe(
                    result_table,
                    use_container_width=True,
                    hide_index=True
                )

                # Preview
                st.divider()
                st.subheader("Clean Dataset Preview")

                st.dataframe(
                    clean_data.head(20),
                    use_container_width=True
                )

                # Download
                csv_data = clean_data.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download Clean Dataset",
                    data=csv_data,
                    file_name="pitchmind_clean_matches.csv",
                    mime="text/csv"
                )

                st.caption(
                    "Uploaded data is processed during this session. "
                    "It is not permanently stored."
                )

        except Exception as error:

            st.error(
                f"Dataset processing failed: {error}"
            )


# ==========================================
# MODEL CENTER
# ==========================================

elif page == "Model Center":

    st.header("🧠 Model Research Center")

    st.write(
        "PITCHMIND AI currently has five experimental "
        "models under research."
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
            "Leading Validation Model",
            "Experimental",
            "Experimental"
        ]
    })

    st.dataframe(
        models,
        use_container_width=True,
        hide_index=True
    )

    st.warning(
        "These models have not yet been exported "
        "and connected to the production application. "
        "No live predictions are available yet."
    )


# ==========================================
# ABOUT
# ==========================================

elif page == "About":

    st.header("About PITCHMIND AI")

    st.write(
        """
        PITCHMIND AI is a football analytics research
        platform focused on statistical modelling,
        historical match analysis and probability-based
        football research.

        Our goal is to build a reliable and transparent
        analytical system using real football data.
        """
    )

    st.subheader("Development Principles")

    st.markdown(
        """
        - Data quality and transparency
        - Chronological model evaluation
        - Reproducible experiments
        - Honest performance reporting
        - Continuous model improvement
        """
    )

st.divider()

st.caption(
    "PITCHMIND AI | Version 0.2 | "
    "Football Analytics Research Platform"
)
