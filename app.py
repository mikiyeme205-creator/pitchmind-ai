"""
PITCHMIND AI — global football intelligence dashboard.

This is the new data-foundation dashboard. It does not overwrite the
user's existing app automatically; test it as app.py in a separate branch
or project copy before changing the live Streamlit entry point.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

from engine.data_pipeline import build_future_fixture_features
from engine.predictor import load_global_model, predict_from_feature_row
from engine.football_api import (
    get_api_status,
    get_current_competitions,
    get_competition_fixtures,
    get_league_standings,
    get_fixture_lineups,
    get_fixture_injuries,
)


APP_VERSION = "0.5.0"
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"

LEAGUE_NAMES = {
    "E0": "England Premier League",
    "D1": "Germany Bundesliga",
    "I1": "Italy Serie A",
    "F1": "France Ligue 1",
    "SP1": "Spain La Liga",
    "SP2": "Spain Segunda Division",
    "P1": "Portugal Primeira Liga",
}

st.set_page_config(
    page_title="PITCHMIND AI | Football Intelligence",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --pmi-bg: #0B1220;
        --pmi-panel: #142236;
        --pmi-panel-2: #1A2C43;
        --pmi-green: #16A36A;
        --pmi-gold: #C8A66A;
        --pmi-text: #F2F5F8;
        --pmi-muted: #AAB7C4;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
          radial-gradient(circle at 85% 0%, rgba(22,163,106,.12), transparent 28%),
          linear-gradient(180deg, #0B1220 0%, #0C1727 100%);
        color: var(--pmi-text);
    }

    [data-testid="stSidebar"] {
        background: #0D1929;
        border-right: 1px solid rgba(200,166,106,.18);
    }

    [data-testid="stSidebar"] * {
        color: var(--pmi-text);
    }

    .block-container {
        padding-top: 1.7rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    h1, h2, h3 {
        font-family: 'Manrope', sans-serif !important;
        letter-spacing: -0.035em;
    }

    h1 { font-weight: 800 !important; }
    h2, h3 { font-weight: 700 !important; }

    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #17283D, #122034);
        border: 1px solid rgba(200,166,106,.16);
        padding: 16px;
        border-radius: 15px;
    }

    [data-testid="stMetricLabel"] {
        color: #AAB7C4 !important;
    }

    [data-testid="stMetricValue"] {
        color: #F5F7FA !important;
    }

    [data-testid="stDataFrame"], [data-testid="stTable"] {
        border: 1px solid rgba(200,166,106,.16);
        border-radius: 12px;
        overflow: hidden;
    }

    div.stButton > button {
        background: linear-gradient(100deg, #16885D, #16A36A);
        border: 0;
        color: white;
        border-radius: 12px;
        min-height: 44px;
        font-weight: 700;
    }

    div.stButton > button:hover {
        border: 1px solid #C8A66A;
        color: white;
    }

    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        background: #17283D;
        border-color: rgba(200,166,106,.2);
    }

    .pmi-kicker {
        color: #C8A66A;
        text-transform: uppercase;
        letter-spacing: .16em;
        font-size: .72rem;
        font-weight: 800;
        margin-bottom: .25rem;
    }

    .pmi-subtitle {
        color: #AAB7C4;
        font-size: 1rem;
    }

    .pmi-panel {
        background: linear-gradient(145deg, #17283D, #122034);
        border: 1px solid rgba(200,166,106,.16);
        border-radius: 16px;
        padding: 18px;
    }

    .pmi-note {
        color: #B9C5D0;
        font-size: .88rem;
    }

    .pmi-green { color: #5AD69A; }
    .pmi-gold { color: #D7B779; }

    @media (max-width: 700px) {
        .block-container { padding-left: 1rem; padding-right: 1rem; }
        h1 { font-size: 1.85rem !important; }
        h2 { font-size: 1.35rem !important; }
        [data-testid="stMetric"] { padding: 11px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_master_data():
    path = DATA_DIR / "matches_master.csv"
    if not path.exists():
        raise FileNotFoundError(
            "The cleaned match file is missing. Run the data pipeline first."
        )
    return pd.read_csv(path, parse_dates=["date"])


@st.cache_data(show_spinner=False)
def load_json_file(path_string):
    path = Path(path_string)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_resource(show_spinner=False)
def get_model_bundle():
    return load_global_model(MODEL_DIR / "pitchmind_global_model.joblib")


def api_key_available():
    try:
        return bool(st.secrets.get("API_FOOTBALL_KEY"))
    except Exception:
        return False


def page_heading(kicker, title, subtitle):
    st.markdown(f'<div class="pmi-kicker">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="pmi-subtitle">{subtitle}</div>', unsafe_allow_html=True)


def make_recent_team_results(master, code, team_name, limit=10):
    team_matches = master[
        (master["competition_code"] == code)
        & (
            (master["home_team"] == team_name)
            | (master["away_team"] == team_name)
        )
    ].copy()

    if team_matches.empty:
        return pd.DataFrame()

    team_matches = team_matches.sort_values("date", ascending=False).head(limit)
    output = []

    for row in team_matches.to_dict("records"):
        is_home = row["home_team"] == team_name
        opponent = row["away_team"] if is_home else row["home_team"]
        goals_for = int(row["home_goals"] if is_home else row["away_goals"])
        goals_against = int(row["away_goals"] if is_home else row["home_goals"])
        points = 3 if goals_for > goals_against else 1 if goals_for == goals_against else 0
        result = "W" if points == 3 else "D" if points == 1 else "L"

        output.append({
            "Date": row["date"].strftime("%Y-%m-%d"),
            "Venue": "Home" if is_home else "Away",
            "Opponent": opponent,
            "Score": f"{goals_for} - {goals_against}",
            "Result": result,
            "Points": points,
        })

    return pd.DataFrame(output)


def display_match_prediction(master, model_bundle, code, home, away, fixture_date):
    if home == away:
        st.error("Choose two different teams.")
        return

    try:
        with st.spinner("Preparing pre-match features and calculating the model estimate..."):
            feature_row = build_future_fixture_features(
                master=master,
                competition_code=code,
                home_team=home,
                away_team=away,
                fixture_date=fixture_date.isoformat(),
            )
            result = predict_from_feature_row(
                model_bundle, feature_row.iloc[0].to_dict()
            )

        st.session_state.setdefault("pmi_prediction_history", [])
        st.session_state["pmi_prediction_history"].insert(0, {
            "Created": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "Competition": LEAGUE_NAMES.get(code, code),
            "Fixture date": fixture_date.isoformat(),
            "Home team": home,
            "Away team": away,
            "Home xG": round(result["home_expected_goals"], 2),
            "Away xG": round(result["away_expected_goals"], 2),
            "Home win": round(result["home_win_probability"] * 100, 1),
            "Draw": round(result["draw_probability"] * 100, 1),
            "Away win": round(result["away_win_probability"] * 100, 1),
        })

        st.divider()
        st.subheader(f"{home}  vs  {away}")
        st.caption(
            f"{LEAGUE_NAMES.get(code, code)} · {fixture_date.isoformat()} · "
            f"Model {result['model_version']}"
        )

        x1, x2 = st.columns(2)
        x1.metric(f"{home} expected goals", f"{result['home_expected_goals']:.2f}")
        x2.metric(f"{away} expected goals", f"{result['away_expected_goals']:.2f}")

        st.markdown("### Estimated match outcome")
        probability_frame = pd.DataFrame({
            "Probability": [
                result["home_win_probability"] * 100,
                result["draw_probability"] * 100,
                result["away_win_probability"] * 100,
            ]
        }, index=["Home win", "Draw", "Away win"])
        st.bar_chart(probability_frame, horizontal=True, height=190)

        a, b, c = st.columns(3)
        a.metric("Home win", f"{result['home_win_probability']:.1%}")
        b.metric("Draw", f"{result['draw_probability']:.1%}")
        c.metric("Away win", f"{result['away_win_probability']:.1%}")

        st.markdown("### Most likely scorelines")
        scorelines = pd.DataFrame(result["top_scorelines"])
        scorelines["Score"] = (
            scorelines["home_goals"].astype(str)
            + " - "
            + scorelines["away_goals"].astype(str)
        )
        scorelines["Probability"] = scorelines["probability"].map(
            lambda value: f"{value:.1%}"
        )
        st.dataframe(
            scorelines[["Score", "Probability"]],
            hide_index=True,
            use_container_width=True,
        )

        st.markdown("### Recent form used")
        f = feature_row.iloc[0]
        form_cols = st.columns(4)
        form_cols[0].metric(
            f"{home} goals / match",
            "—" if pd.isna(f["home_form_goals_for_5"])
            else f"{f['home_form_goals_for_5']:.2f}",
        )
        form_cols[1].metric(
            f"{home} points / match",
            "—" if pd.isna(f["home_form_points_5"])
            else f"{f['home_form_points_5']:.2f}",
        )
        form_cols[2].metric(
            f"{away} goals / match",
            "—" if pd.isna(f["away_form_goals_for_5"])
            else f"{f['away_form_goals_for_5']:.2f}",
        )
        form_cols[3].metric(
            f"{away} points / match",
            "—" if pd.isna(f["away_form_points_5"])
            else f"{f['away_form_points_5']:.2f}",
        )

        st.info(
            "This is a historical team-form baseline. It does not yet adjust "
            "for injuries, suspensions, confirmed lineups, player-level data, "
            "or tactical news. Probabilities are estimates, not guarantees."
        )

    except Exception as error:
        st.error(f"Could not calculate this fixture: {error}")


# Load local project data once and show a clear error if files are missing.
try:
    master = load_master_data()
    model_bundle = get_model_bundle()
    audit = load_json_file(str(DATA_DIR / "dataset_audit.json")) or {}
    evaluation = load_json_file(str(MODEL_DIR / "evaluation_metrics.json")) or []
    baseline = load_json_file(str(MODEL_DIR / "baseline_comparison.json")) or []
except Exception as error:
    st.error(f"PITCHMIND AI could not load its data/model files: {error}")
    st.stop()


# Sidebar navigation
with st.sidebar:
    st.markdown(
        """
        <div style="padding: 8px 0 18px 0;">
          <div style="font-size:2rem;line-height:1;">⚽</div>
          <div style="font-size:1.2rem;font-weight:800;letter-spacing:.04em;">
            PITCHMIND <span style="color:#D7B779;">AI</span>
          </div>
          <div style="font-size:.72rem;color:#AAB7C4;">
            Understand the game. Predict the possibilities.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("FOOTBALL INTELLIGENCE")
    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Global Competitions",
            "Match Intelligence",
            "Team Intelligence",
            "Player Intelligence",
            "Prediction History",
            "Data Laboratory",
            "Model Center",
            "API & Data Health",
            "About PITCHMIND",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption(f"APP · {APP_VERSION}")
    st.caption(f"MODEL · {model_bundle.get('version', 'unknown')}")
    st.caption(
        "API key configured" if api_key_available()
        else "API key not configured"
    )
    st.caption("Mobile-first research dashboard")


# Dashboard
if page == "Dashboard":
    page_heading(
        "Global football intelligence",
        "PITCHMIND AI",
        "One workspace for historical performance, match analysis and football data quality.",
    )

    last_date = pd.to_datetime(master["date"]).max()
    competitions_count = int(master["competition_code"].nunique())
    countries_count = 6
    total_matches = len(master)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Competitions", competitions_count)
    c2.metric("Historical matches", f"{total_matches:,}")
    c3.metric("Countries", countries_count)
    c4.metric("Latest archive match", last_date.strftime("%d %b %Y"))

    st.markdown("### Competition coverage")
    league_counts = (
        master.groupby(["competition_code", "competition"])
        .size()
        .reset_index(name="Matches")
        .sort_values("Matches", ascending=False)
    )
    left, right = st.columns([1.25, 1])
    with left:
        st.bar_chart(
            league_counts.set_index("competition")["Matches"],
            horizontal=True,
            height=300,
        )
    with right:
        st.dataframe(
            league_counts[["competition", "Matches"]],
            hide_index=True,
            use_container_width=True,
        )

    st.markdown("### Intelligence modules")
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            '<div class="pmi-panel"><div class="pmi-gold">01 · EXPLORE</div>'
            '<h3>Global Competitions</h3><div class="pmi-note">'
            'Browse available leagues, seasons and fixtures from the connected provider.'
            '</div></div>', unsafe_allow_html=True
        )
    with m2:
        st.markdown(
            '<div class="pmi-panel"><div class="pmi-gold">02 · ANALYZE</div>'
            '<h3>Match Intelligence</h3><div class="pmi-note">'
            'Review team form, expected goals, outcome probabilities and scorelines.'
            '</div></div>', unsafe_allow_html=True
        )
    with m3:
        st.markdown(
            '<div class="pmi-panel"><div class="pmi-gold">03 · IMPROVE</div>'
            '<h3>Model Center</h3><div class="pmi-note">'
            'Track chronological tests, probability quality and model limitations.'
            '</div></div>', unsafe_allow_html=True
        )

    st.markdown("### Data and model status")
    latest_sync = "Historical archive through " + last_date.strftime("%d %B %Y")
    st.write(f"**Historical data:** {latest_sync}")
    st.write(
        f"**Model:** {model_bundle.get('model_name')} "
        f"(version {model_bundle.get('version')})"
    )
    st.write(
        "**Live data:** "
        + ("API key configured; endpoint access still needs testing."
           if api_key_available()
           else "API key not configured.")
    )
    st.caption(
        "The current model is an early multi-competition baseline. "
        "Player availability and confirmed lineups are not included yet."
    )


# Global Competitions
elif page == "Global Competitions":
    page_heading(
        "Worldwide competition explorer",
        "Global Competitions",
        "Explore active competitions, upcoming fixtures, standings and provider-reported team availability.",
    )

    if not api_key_available():
        st.warning(
            "Add API_FOOTBALL_KEY in Streamlit Community Cloud Secrets "
            "to load live competition data."
        )
    else:
        if st.button("Load active competitions", type="primary"):
            try:
                with st.spinner("Retrieving active competitions..."):
                    competitions = get_current_competitions()
                st.session_state["pmi_competitions"] = competitions
                st.success(f"Retrieved {len(competitions)} competition entries.")
            except Exception as error:
                st.error(f"Could not retrieve competitions: {error}")

        competitions = st.session_state.get("pmi_competitions", [])
        if competitions:
            query = st.text_input(
                "Search by league or country",
                placeholder="Example: England, Premier League, Spain",
            ).strip().lower()

            filtered = []
            for item in competitions:
                league = item.get("league", {})
                country = item.get("country", {})
                search_text = (
                    str(league.get("name", "")) + " "
                    + str(country.get("name", ""))
                ).lower()
                if not query or query in search_text:
                    filtered.append(item)

            labels = {}
            for item in filtered:
                league = item.get("league", {})
                country = item.get("country", {})
                league_id = league.get("id")
                label = (
                    f"{country.get('name', 'International')} — "
                    f"{league.get('name', 'Unknown')} "
                    f"({league.get('type', 'Competition')})"
                )
                if league_id is not None:
                    labels[label] = item

            if labels:
                selected_label = st.selectbox(
                    "Choose a competition", list(labels.keys())
                )
                selected = labels[selected_label]
                selected_league = selected.get("league", {})
                league_id = int(selected_league.get("id"))
                seasons = selected.get("seasons", [])
                season_years = sorted(
                    {int(item["year"]) for item in seasons if item.get("year") is not None},
                    reverse=True,
                )

                if season_years:
                    default_season = next(
                        (int(item["year"]) for item in seasons if item.get("current")),
                        season_years[0],
                    )
                    selected_season = st.selectbox(
                        "Season",
                        season_years,
                        index=season_years.index(default_season),
                    )

                    season_info = next(
                        (item for item in seasons if int(item.get("year", -1)) == selected_season),
                        {},
                    )
                    coverage = season_info.get("coverage", {})
                    st.markdown("### Competition overview")
                    left, right = st.columns(2)
                    left.metric("Competition", selected_league.get("name", "Unknown"))
                    right.metric("Season", selected_season)
                    with st.expander("Provider coverage for this season"):
                        st.json(coverage)

                    tab_fixtures, tab_standings = st.tabs(["Upcoming fixtures", "Standings"])

                    with tab_fixtures:
                        number = st.select_slider(
                            "Number of upcoming fixtures",
                            options=[5, 10, 20, 30, 50],
                            value=20,
                        )
                        fixture_cache_key = f"{league_id}:{selected_season}:{number}"
                        if st.button("Load upcoming fixtures"):
                            try:
                                with st.spinner("Retrieving upcoming fixtures..."):
                                    fetched = get_competition_fixtures(
                                        league_id, selected_season, number
                                    )
                                st.session_state["pmi_fixtures_cache_key"] = fixture_cache_key
                                st.session_state["pmi_selected_fixtures"] = fetched
                                st.success(f"Retrieved {len(fetched)} fixtures.")
                            except Exception as error:
                                st.error(f"Fixture request failed: {error}")

                        fixtures = (
                            st.session_state.get("pmi_selected_fixtures", [])
                            if st.session_state.get("pmi_fixtures_cache_key") == fixture_cache_key
                            else []
                        )
                        if fixtures:
                            rows = []
                            fixture_options = {}
                            for fixture in fixtures:
                                info = fixture.get("fixture", {})
                                teams = fixture.get("teams", {})
                                status = info.get("status", {})
                                home_name = teams.get("home", {}).get("name", "Unknown")
                                away_name = teams.get("away", {}).get("name", "Unknown")
                                date_text = info.get("date", "")
                                fixture_id = info.get("id")
                                status_text = status.get("long", "Unknown")
                                goals = fixture.get("goals", {})
                                score_text = (
                                    f"{goals.get('home')} - {goals.get('away')}"
                                    if goals.get("home") is not None and goals.get("away") is not None
                                    else "—"
                                )
                                rows.append({
                                    "Date": date_text,
                                    "Home": home_name,
                                    "Away": away_name,
                                    "Score": score_text,
                                    "Status": status_text,
                                })
                                if fixture_id is not None:
                                    option_label = f"{date_text} · {home_name} vs {away_name} · {status_text}"
                                    fixture_options[option_label] = fixture

                            st.markdown("### Fixture list")
                            st.dataframe(
                                pd.DataFrame(rows),
                                hide_index=True,
                                use_container_width=True,
                            )

                            if fixture_options:
                                st.markdown("### Match availability report")
                                selected_fixture_label = st.selectbox(
                                    "Choose a fixture to inspect",
                                    list(fixture_options.keys()),
                                )
                                selected_fixture = fixture_options[selected_fixture_label]
                                fixture_id = int(selected_fixture["fixture"]["id"])
                                fixture_time = selected_fixture.get("fixture", {}).get("date", "")
                                if st.button("Check lineups and reported absences"):
                                    lineups = []
                                    absences = []
                                    lineup_error = None
                                    absence_error = None
                                    with st.spinner("Checking provider match data..."):
                                        try:
                                            lineups = get_fixture_lineups(fixture_id)
                                        except Exception as error:
                                            lineup_error = str(error)
                                        try:
                                            absences = get_fixture_injuries(fixture_id)
                                        except Exception as error:
                                            absence_error = str(error)
                                    st.session_state["pmi_fixture_report"] = {
                                        "fixture_id": fixture_id,
                                        "lineups": lineups,
                                        "absences": absences,
                                        "lineup_error": lineup_error,
                                        "absence_error": absence_error,
                                        "checked_at": datetime.now().astimezone().isoformat(timespec="minutes"),
                                    }

                                report = st.session_state.get("pmi_fixture_report", {})
                                if report.get("fixture_id") == fixture_id:
                                    st.caption(
                                        f"Provider report checked: {report.get('checked_at', 'Unknown')} · "
                                        f"Fixture time returned by provider: {fixture_time or 'Not supplied'}"
                                    )
                                    lineups = report.get("lineups", [])
                                    absences = report.get("absences", [])

                                    if report.get("lineup_error"):
                                        st.warning(
                                            "Lineup endpoint could not be read: "
                                            + report["lineup_error"]
                                        )
                                    elif lineups:
                                        st.success("Lineup information was returned by the provider.")
                                        for lineup in lineups:
                                            team_info = lineup.get("team", {})
                                            coach = lineup.get("coach", {})
                                            st.markdown(
                                                f"**{team_info.get('name', 'Team')}** · "
                                                f"Formation: {lineup.get('formation') or 'Not supplied'} · "
                                                f"Coach: {coach.get('name') or 'Not supplied'}"
                                            )
                                            player_rows = []
                                            for role, key in [("Starting XI", "startXI"), ("Substitute", "substitutes")]:
                                                for entry in lineup.get(key, []) or []:
                                                    player = entry.get("player", {})
                                                    player_rows.append({
                                                        "Group": role,
                                                        "Number": player.get("number"),
                                                        "Player": player.get("name", "Unknown"),
                                                        "Position": player.get("pos"),
                                                        "Pitch grid": player.get("grid"),
                                                    })
                                            if player_rows:
                                                st.dataframe(
                                                    pd.DataFrame(player_rows),
                                                    hide_index=True,
                                                    use_container_width=True,
                                                )
                                    else:
                                        st.info(
                                            "No lineup data was returned. Lineups may not be published yet, "
                                            "or this competition may not provide lineup coverage. "
                                            "This is not a predicted lineup."
                                        )

                                    st.markdown("#### Reported injuries and suspensions")
                                    if report.get("absence_error"):
                                        st.warning(
                                            "Absence endpoint could not be read: "
                                            + report["absence_error"]
                                        )
                                    elif absences:
                                        absence_rows = []
                                        for item in absences:
                                            player = item.get("player", {})
                                            team = item.get("team", {})
                                            absence_rows.append({
                                                "Team": team.get("name", "Unknown"),
                                                "Player": player.get("name", "Unknown"),
                                                "Type": item.get("type", "Not supplied"),
                                                "Reason": item.get("reason", "Not supplied"),
                                            })
                                        st.dataframe(
                                            pd.DataFrame(absence_rows),
                                            hide_index=True,
                                            use_container_width=True,
                                        )
                                    else:
                                        st.info(
                                            "The provider returned no absence records for this fixture. "
                                            "This does not prove that every player is available."
                                        )
                                    st.caption(
                                        "These provider records are displayed for context only. "
                                        "They are not yet included in PITCHMIND's trained prediction model."
                                    )
                        else:
                            st.info("Load upcoming fixtures to inspect match schedules and team availability.")

                    with tab_standings:
                        standings_cache_key = f"{league_id}:{selected_season}"
                        if st.button("Load league standings"):
                            try:
                                with st.spinner("Retrieving standings..."):
                                    table_response = get_league_standings(
                                        league_id, selected_season
                                    )
                                st.session_state.setdefault("pmi_standings_cache", {})
                                st.session_state["pmi_standings_cache"][standings_cache_key] = table_response
                                st.success("Standings request completed.")
                            except Exception as error:
                                st.error(f"Standings request failed: {error}")

                        table_response = st.session_state.get(
                            "pmi_standings_cache", {}
                        ).get(standings_cache_key, [])
                        table_rows = []
                        for response_item in table_response:
                            league_info = response_item.get("league", {})
                            for table_group in league_info.get("standings", []) or []:
                                for item in table_group:
                                    team_info = item.get("team", {})
                                    all_stats = item.get("all", {})
                                    goals = all_stats.get("goals", {}) or {}
                                    table_rows.append({
                                        "Pos": item.get("rank"),
                                        "Team": team_info.get("name", "Unknown"),
                                        "Played": all_stats.get("played"),
                                        "Won": all_stats.get("win"),
                                        "Drawn": all_stats.get("draw"),
                                        "Lost": all_stats.get("lose"),
                                        "GF": goals.get("for"),
                                        "GA": goals.get("against"),
                                        "GD": item.get("goalsDiff"),
                                        "Points": item.get("points"),
                                    })
                        if table_rows:
                            st.dataframe(
                                pd.DataFrame(table_rows),
                                hide_index=True,
                                use_container_width=True,
                            )
                        else:
                            st.info(
                                "No standings table is currently stored for this competition and season. "
                                "Load standings to request it from the provider."
                            )
                else:
                    st.info("No season years were returned for this competition.")
            else:
                st.info("No competitions match your search.")
        else:
            st.info("Load active competitions to begin exploring available football data.")

    st.caption(
        "Lineups and absences depend on provider coverage. API-Football notes that lineups may only appear shortly before kickoff, "
        "and an empty response must not be interpreted as confirmation that all players are available."
    )


# Match Intelligence
elif page == "Match Intelligence":
    page_heading(
        "Pre-match statistical research",
        "Match Intelligence",
        "Use historical team performance to estimate goals and match-outcome probabilities.",
    )

    options = {
        f"{code} — {LEAGUE_NAMES[code]}": code
        for code in sorted(LEAGUE_NAMES)
        if code in master["competition_code"].unique()
    }
    selected_competition = st.selectbox(
        "Competition", list(options.keys())
    )
    code = options[selected_competition]

    teams = sorted(
        set(master.loc[master["competition_code"] == code, "home_team"])
        | set(master.loc[master["competition_code"] == code, "away_team"])
    )

    col1, col2 = st.columns(2)
    with col1:
        home = st.selectbox("Home team", teams, key="pmi_home_team")
    with col2:
        away_options = [team for team in teams if team != home]
        away_default = away_options.index("Man City") if code == "E0" and "Man City" in away_options else 0
        away = st.selectbox(
            "Away team",
            away_options,
            index=away_default,
            key="pmi_away_team",
        )

    fixture_date = st.date_input(
        "Fixture date",
        value=date.today() + timedelta(days=1),
        min_value=date(2016, 1, 1),
        max_value=date(2035, 12, 31),
    )

    if st.button("Analyze match", type="primary"):
        display_match_prediction(
            master, model_bundle, code, home, away, fixture_date
        )

    st.caption(
        "This first model is based on team history. It does not yet use confirmed "
        "lineups, injuries, player availability or live match events."
    )


# Team Intelligence
elif page == "Team Intelligence":
    page_heading(
        "Team performance profiles",
        "Team Intelligence",
        "Study recent results and home/away performance using the historical archive.",
    )

    options = {
        f"{code} — {LEAGUE_NAMES[code]}": code
        for code in sorted(LEAGUE_NAMES)
        if code in master["competition_code"].unique()
    }
    comp_label = st.selectbox("Competition", list(options.keys()))
    code = options[comp_label]
    teams = sorted(
        set(master.loc[master["competition_code"] == code, "home_team"])
        | set(master.loc[master["competition_code"] == code, "away_team"])
    )
    team = st.selectbox("Select team", teams)

    recent = make_recent_team_results(master, code, team, 10)
    if not recent.empty:
        played = recent.head(5)
        wins = int((played["Result"] == "W").sum())
        draws = int((played["Result"] == "D").sum())
        losses = int((played["Result"] == "L").sum())
        goals_for = sum(int(x.split(" - ")[0]) for x in played["Score"])
        goals_against = sum(int(x.split(" - ")[1]) for x in played["Score"])

        a, b, c, d = st.columns(4)
        a.metric("Last 5 record", f"{wins}W · {draws}D · {losses}L")
        b.metric("Goals scored", goals_for)
        c.metric("Goals conceded", goals_against)
        d.metric("Points", int(played["Points"].sum()))

        st.markdown("### Recent matches")
        st.dataframe(recent, hide_index=True, use_container_width=True)
    else:
        st.info("No historical results were found for this team.")


# Player Intelligence
elif page == "Player Intelligence":
    page_heading(
        "Player-level information",
        "Player Intelligence",
        "A future module for player performance, injuries, suspensions and lineup status.",
    )
    st.info(
        "The 67 CSV files contain team-level match records, not a complete "
        "player-by-player database. Player intelligence will be enabled after "
        "we connect and verify provider endpoints for the selected competitions."
    )
    st.markdown("### Planned information")
    st.write("- Player appearances, minutes and performance statistics.")
    st.write("- Injury and suspension status with update timestamps.")
    st.write("- Predicted and confirmed lineups shown as separate statuses.")
    st.write("- Team-strength adjustments based on validated player data.")
    st.caption(
        "Unavailable information will be shown as unavailable, never guessed."
    )


# Prediction History
elif page == "Prediction History":
    page_heading(
        "Model activity log",
        "Prediction History",
        "Review match analyses created during the current app session.",
    )
    history = st.session_state.get("pmi_prediction_history", [])
    if history:
        st.dataframe(
            pd.DataFrame(history),
            hide_index=True,
            use_container_width=True,
        )
        if st.button("Clear current-session history"):
            st.session_state["pmi_prediction_history"] = []
            st.rerun()
        st.caption(
            "This history is session-only at this stage. Persistent storage "
            "and automatic result comparison will be added later."
        )
    else:
        st.info(
            "No match analyses yet. Open Match Intelligence and run an analysis."
        )


# Data Laboratory
elif page == "Data Laboratory":
    page_heading(
        "Historical dataset inspection",
        "Data Laboratory",
        "Check what the archive contains before using information in a model.",
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Source CSV files", audit.get("source_files_loaded", 0))
    c2.metric(
        "Unique match records",
        f"{audit.get('match_rows_after_deduplication', len(master)):,}",
    )
    c3.metric("Duplicate rows removed", audit.get("duplicate_rows_removed", 0))

    st.markdown("### Competition coverage")
    competition_rows = []
    for code, item in audit.get("competitions", {}).items():
        competition_rows.append({
            "Competition": item.get("name", code),
            "Matches": item.get("matches", 0),
            "Teams across years": item.get("teams", 0),
            "First match": item.get("first_date", ""),
            "Latest match": item.get("last_date", ""),
            "Seasons": len(item.get("seasons", [])),
        })
    st.dataframe(
        pd.DataFrame(competition_rows),
        hide_index=True,
        use_container_width=True,
    )

    st.markdown("### Field availability")
    fields = audit.get("field_coverage", {})
    if fields:
        coverage_frame = pd.DataFrame([
            {
                "Field": name,
                "Available rows": item.get("available_rows", 0),
                "Coverage": f"{item.get('coverage_percent', 0):.2f}%",
            }
            for name, item in fields.items()
        ])
        st.dataframe(
            coverage_frame,
            hide_index=True,
            use_container_width=True,
        )

    st.markdown("### Data rules")
    st.write(
        "Only information available before a match is used in that match's "
        "pre-match features. Same-day match results are added to form history "
        "only after that date's features have been generated."
    )
    st.write(
        "The normalized model dataset excludes bookmaker-market columns. "
        "Historical shots, corners and cards are used only as context from "
        "previous matches."
    )


# Model Center
elif page == "Model Center":
    page_heading(
        "Training and evaluation",
        "Model Center",
        "Measure the model over time and inspect its current limitations.",
    )
    st.metric(
        "Model",
        model_bundle.get("model_name", "PITCHMIND AI"),
        help=f"Version {model_bundle.get('version', 'unknown')}",
    )
    st.write(
        f"Final training data through: **{model_bundle.get('trained_through', 'unknown')}**"
    )
    st.write(
        f"Matches used in final fit: **{model_bundle.get('training_match_count', 0):,}**"
    )

    if evaluation:
        st.markdown("### Chronological evaluation")
        eval_frame = pd.DataFrame(evaluation)
        if "draw_top_probability_rate" in eval_frame:
            eval_frame["draw_top_probability_rate"] = (
                eval_frame["draw_top_probability_rate"] * 100
            ).round(2).astype(str) + "%"
        if "actual_draw_rate" in eval_frame:
            eval_frame["actual_draw_rate"] = (
                eval_frame["actual_draw_rate"] * 100
            ).round(2).astype(str) + "%"
        st.dataframe(
            eval_frame,
            hide_index=True,
            use_container_width=True,
        )

    if baseline:
        with st.expander("Compare with league-average reference"):
            st.dataframe(
                pd.DataFrame(baseline),
                hide_index=True,
                use_container_width=True,
            )

    st.warning(
        "Known limitation: in the current evaluation, Draw was the highest "
        "probability outcome in 0% of matches, despite actual draw rates of "
        "about one quarter. The next model stage must improve draw estimation "
        "and probability calibration."
    )
    st.markdown("### Current model boundaries")
    st.write("- Historical team-form model; no player or injury adjustments yet.")
    st.write("- No automatic online learning. Training is a deliberate versioned step.")
    st.write("- Evaluation is limited to the competitions and seasons in this archive.")


# API & Data Health
elif page == "API & Data Health":
    page_heading(
        "External data infrastructure",
        "API & Data Health",
        "Check provider authentication and account usage without exposing credentials.",
    )

    if not api_key_available():
        st.warning(
            "API_FOOTBALL_KEY is not configured in Streamlit Secrets."
        )
    else:
        st.success("API key is present in Streamlit Secrets.")
        if st.button("Test API-Football connection", type="primary"):
            try:
                with st.spinner("Testing API authentication..."):
                    payload = get_api_status()
                response_items = payload.get("response", [])
                status = response_items[0] if response_items else {}

                subscription = status.get("subscription", {})
                requests_used = status.get("requests", {})

                st.success("PITCHMIND AI successfully authenticated with API-Football.")

                a, b, c = st.columns(3)
                a.metric(
                    "Subscription",
                    subscription.get("plan", "Not returned"),
                )
                b.metric(
                    "Active",
                    str(subscription.get("active", "Not returned")),
                )
                c.metric(
                    "Requests used",
                    str(requests_used.get("current", "Not returned")),
                )

                st.caption(
                    "Authentication success does not guarantee that every "
                    "league, lineup, injury or player endpoint is included "
                    "in your API plan."
                )
            except Exception as error:
                st.error(f"API connection test failed: {error}")

    st.markdown("### Data source responsibilities")
    st.write("**Historical CSV archive:** team results and match statistics.")
    st.write("**API-Football:** fixtures and additional competition/team/player data where permitted.")
    st.write("**Model engine:** pre-match features, goal estimates and scoreline probabilities.")
    st.write(
        "**Security:** the API key stays in Streamlit Secrets and is never "
        "written to the repository or displayed in the dashboard."
    )


# About
elif page == "About PITCHMIND":
    page_heading(
        "Project mission",
        "About PITCHMIND AI",
        "A football intelligence platform built to understand performance, context and uncertainty.",
    )
    st.markdown(
        """
        PITCHMIND AI combines historical match data, daily football information
        and statistical models to explain what may happen in a match.

        **Core principles**

        - Use verified sources and track data freshness.
        - Separate historical facts from model estimates.
        - Distinguish predicted lineups from confirmed lineups.
        - Measure performance with chronological evaluation.
        - Show missing data and model limitations clearly.
        - Improve the model only when evaluation supports the change.
        """
    )
    st.caption(
        "PITCHMIND AI is an educational and analytical research project. "
        "Its estimates are not guarantees."
    )
