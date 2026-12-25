"""PITCHMIND AI — secure API-Football data connector.

API keys belong in Streamlit Community Cloud Secrets under API_FOOTBALL_KEY.
This module never prints, logs, or returns the key.
"""

from __future__ import annotations

from typing import Any

import requests
import streamlit as st

BASE_URL = "https://v3.football.api-sports.io"
TIMEZONE = "Africa/Addis_Ababa"


def _get_api_key() -> str:
    """Read the API key from Streamlit Secrets without exposing it."""
    try:
        api_key = st.secrets.get("API_FOOTBALL_KEY")
    except Exception as exc:
        raise RuntimeError(
            "API_FOOTBALL_KEY is not configured in Streamlit Secrets."
        ) from exc

    if not api_key or not str(api_key).strip():
        raise RuntimeError(
            "API_FOOTBALL_KEY is not configured in Streamlit Secrets."
        )
    return str(api_key).strip()


def _format_api_errors(errors: Any) -> str:
    if isinstance(errors, dict):
        return "; ".join(
            f"{key}: {value}" for key, value in errors.items()
        )
    if isinstance(errors, list):
        return "; ".join(str(item) for item in errors)
    return str(errors)


def _api_get(endpoint: str, params: dict | None = None) -> dict:
    """Perform one authenticated GET request and return its JSON payload."""
    headers = {"x-apisports-key": _get_api_key()}

    try:
        response = requests.get(
            f"{BASE_URL}/{endpoint.lstrip('/')}",
            headers=headers,
            params=params or {},
            timeout=25,
        )

        if response.status_code == 401:
            raise RuntimeError(
                "API authentication failed. Check the key in Streamlit Secrets."
            )
        if response.status_code == 403:
            raise RuntimeError(
                "This endpoint is not permitted by the API account or plan."
            )
        if response.status_code == 429:
            raise RuntimeError(
                "The API request limit has been reached. Check the account "
                "quota and retry after it resets."
            )
        if response.status_code == 204:
            return {"response": [], "results": 0, "errors": {}}

        response.raise_for_status()
        try:
            payload = response.json()
        except ValueError as exc:
            raise RuntimeError(
                "API-Football returned a response that was not valid JSON."
            ) from exc

        errors = payload.get("errors") if isinstance(payload, dict) else None
        if errors:
            raise RuntimeError(
                "API-Football reported: " + _format_api_errors(errors)
            )
        if not isinstance(payload, dict):
            raise RuntimeError("API-Football returned an unexpected response format.")

        return payload

    except requests.exceptions.Timeout as exc:
        raise RuntimeError("API-Football request timed out.") from exc
    except requests.exceptions.RequestException as exc:
        raise RuntimeError("Could not connect to API-Football.") from exc


def get_api_status() -> dict:
    """Check account authentication and read quota information when returned."""
    return _api_get("status")


@st.cache_data(ttl=86400, show_spinner=False)
def get_current_competitions() -> list[dict]:
    """Get active competitions; cache for 24 hours."""
    payload = _api_get("leagues", {"current": "true"})
    return payload.get("response", [])


@st.cache_data(ttl=1800, show_spinner=False)
def get_competition_fixtures(
    league_id: int,
    season: int,
    number_of_fixtures: int = 20,
) -> list[dict]:
    """Get a limited list of upcoming fixtures; cache for 30 minutes."""
    count = max(1, min(int(number_of_fixtures), 50))
    payload = _api_get(
        "fixtures",
        {
            "league": int(league_id),
            "season": int(season),
            "next": count,
            "timezone": TIMEZONE,
        },
    )
    return payload.get("response", [])


@st.cache_data(ttl=43200, show_spinner=False)
def get_league_standings(league_id: int, season: int) -> list[dict]:
    """Get a competition table; cache for 12 hours."""
    payload = _api_get(
        "standings",
        {"league": int(league_id), "season": int(season)},
    )
    return payload.get("response", [])


@st.cache_data(ttl=600, show_spinner=False)
def get_fixture_lineups(fixture_id: int) -> list[dict]:
    """Get lineups for one fixture; cache for 10 minutes.

    The provider may only publish lineups shortly before kickoff, depending
    on competition coverage. An empty response does not mean a team has no XI.
    """
    payload = _api_get("fixtures/lineups", {"fixture": int(fixture_id)})
    return payload.get("response", [])


@st.cache_data(ttl=14400, show_spinner=False)
def get_fixture_injuries(fixture_id: int) -> list[dict]:
    """Get provider-reported absences for one fixture; cache for four hours."""
    payload = _api_get("injuries", {"fixture": int(fixture_id)})
    return payload.get("response", [])
