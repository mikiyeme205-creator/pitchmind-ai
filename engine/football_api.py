
import requests
import streamlit as st

BASE_URL = "https://v3.football.api-sports.io"


def get_api_status():
    """Test the API-Football connection securely."""

    api_key = st.secrets.get("API_FOOTBALL_KEY")

    if not api_key:
        raise RuntimeError(
            "API key not found. Check Streamlit Secrets."
        )

    headers = {
        "x-apisports-key": api_key
    }

    try:
        response = requests.get(
            f"{BASE_URL}/status",
            headers=headers,
            timeout=20
        )

        if response.status_code == 401:
            raise RuntimeError(
                "Authentication failed. Check your API key."
            )

        response.raise_for_status()

        data = response.json()

        if data.get("errors"):
            raise RuntimeError(
                "API-Football returned an error. "
                "Check your account and API access."
            )

        return data

    except requests.exceptions.Timeout:
        raise RuntimeError(
            "The API request timed out. Try again."
        )

    except requests.exceptions.RequestException:
        raise RuntimeError(
            "Could not connect to API-Football."
        )
