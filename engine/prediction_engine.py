
# ==========================================
# PITCHMIND AI — PREDICTION ENGINE
# Version 1.0
# ==========================================

import os
import joblib
import numpy as np

from scipy.stats import poisson


# ==========================================
# MODEL LOADER
# ==========================================

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "models",
    "pitchmind_model.joblib"
)

MODEL_PATH = os.path.abspath(MODEL_PATH)


def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    required = [
        "teams",
        "attack",
        "defence",
        "intercept",
        "home_advantage"
    ]

    missing = [
        key for key in required
        if key not in model
    ]

    if missing:
        raise ValueError(
            f"Invalid model. Missing: {missing}"
        )

    n = len(model["teams"])

    if len(model["attack"]) != n:
        raise ValueError("Attack parameters do not match teams.")

    if len(model["defence"]) != n:
        raise ValueError("Defence parameters do not match teams.")

    return model


# ==========================================
# POISSON PROBABILITY
# ==========================================

def calculate_match_prediction(
    home_team,
    away_team,
    max_goals=10
):

    model = load_model()

    teams = model["teams"]

    # Team validation
    if home_team not in teams:
        raise ValueError(
            f"Home team not supported: {home_team}"
        )

    if away_team not in teams:
        raise ValueError(
            f"Away team not supported: {away_team}"
        )

    if home_team == away_team:
        raise ValueError(
            "Home and away teams must be different."
        )

    # Team indices
    home_id = teams.index(home_team)
    away_id = teams.index(away_team)

    attacks = model["attack"]
    defences = model["defence"]

    intercept = model["intercept"]
    home_advantage = model["home_advantage"]

    # Expected goals
    home_xg = np.exp(
        intercept
        + home_advantage
        + attacks[home_id]
        - defences[away_id]
    )

    away_xg = np.exp(
        intercept
        + attacks[away_id]
        - defences[home_id]
    )

    # Poisson goal probabilities
    goal_range = np.arange(max_goals + 1)

    home_probs = poisson.pmf(
        goal_range,
        home_xg
    )

    away_probs = poisson.pmf(
        goal_range,
        away_xg
    )

    # Score probability matrix
    score_matrix = np.outer(
        home_probs,
        away_probs
    )

    # Normalize truncated goal range
    score_matrix = score_matrix / score_matrix.sum()

    # Match outcome probabilities
    home_win = np.tril(
        score_matrix,
        k=-1
    ).sum()

    draw = np.trace(score_matrix)

    away_win = np.triu(
        score_matrix,
        k=1
    ).sum()

    # Most likely scorelines
    scorelines = []

    for h in range(max_goals + 1):
        for a in range(max_goals + 1):

            scorelines.append({
                "home_goals": h,
                "away_goals": a,
                "probability": score_matrix[h, a]
            })

    scorelines.sort(
        key=lambda item: item["probability"],
        reverse=True
    )

    return {
        "model_name": model.get(
            "model_name",
            "PITCHMIND AI"
        ),

        "model_version": model.get(
            "model_version",
            "1.0"
        ),

        "home_team": home_team,
        "away_team": away_team,

        "home_xg": float(home_xg),
        "away_xg": float(away_xg),

        "home_win_probability": float(home_win),
        "draw_probability": float(draw),
        "away_win_probability": float(away_win),

        "top_scorelines": scorelines[:5]
    }


# ==========================================
# QUICK TEST
# ==========================================

if __name__ == "__main__":

    model = load_model()

    print("PITCHMIND AI PREDICTION ENGINE")
    print("-" * 40)

    print("Available teams:")

    for team in model["teams"]:
        print("-", team)

    print("\nEngine loaded successfully.")
