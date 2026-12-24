
import requests
import streamlit as st

BASE_URL = "https://v3.football.api-sports.io"


def _get_api_key():
    api_key = st.secrets.get("API_FOOTBALL_KEY")

    if not api_key:
        raise RuntimeError(
            "API key not found. Check Streamlit Secrets."
        )

    return api_key


def _api_get(endpoint, params=None):
    headers = {
        "x-apisports-key": _get_api_key()
    }

    try:
        response = requests.get(
            f"{BASE_URL}/{endpoint}",
            headers=headers,
            params=params or {},
            timeout=25
        )

        if response.status_code == 401:
            raise RuntimeError(
                "Authentication failed. Check your API key."
            )

        if response.status_code == 403:
            raise RuntimeError(
                "Access denied. Check your API plan and permissions."
            )

        response.raise_for_status()
        data = response.json()

        if data.get("errors"):
            raise RuntimeError(
                f"API-Football error: {data['errors']}"
            )

        return data.get("response", [])

    except requests.exceptions.Timeout:
        raise RuntimeError("API request timed out.")

    except requests.exceptions.RequestException as error:
        raise RuntimeError(f"API connection error: {error}")


def get_api_status():
    """Test API authentication and account access."""
    api_key = _get_api_key()

    try:
        response = requests.get(
            f"{BASE_URL}/status",
            headers={"x-apisports-key": api_key},
            timeout=20
        )

        if response.status_code == 401:
            raise RuntimeError("Authentication failed.")

        response.raise_for_status()
        data = response.json()

        if data.get("errors"):
            raise RuntimeError(
                f"API error: {data['errors']}"
            )

        return data

    except requests.exceptions.RequestException:
        raise RuntimeError("Could not connect to API-Football.")


@st.cache_data(ttl=86400, show_spinner=False)
def get_current_competitions():
    """Retrieve competitions with active seasons."""
    return _api_get(
        "leagues",
        {"current": "true"}
    )


@st.cache_data(ttl=86400, show_spinner=False)
def get_competition_fixtures(
    league_id,
    season,
    number_of_fixtures=20
):
    """Retrieve upcoming fixtures for a competition."""
    return _api_get(
        "fixtures",
        {
            "league": int(league_id),
            "season": int(season),
            "next": int(number_of_fixtures),
            "timezone": "Africa/Addis_Ababa"
        }
    )
