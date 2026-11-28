# The backend for the shot app: loads the trained models and lookup files once, then answers requests.
# Run locally from the project folder:   uvicorn app.api:app --reload
# Then open http://127.0.0.1:8000/docs to try every endpoint in your browser.

import json
import os
import pickle

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from nba_shots import config
from nba_shots.calibrate import apply_calibrator
from nba_shots.export_app_data import square_key
from nba_shots.family_correction import CORRECTION_PATH, apply_correction
from nba_shots.features import all_features, describe_spot, skill_category

# one real shot description per family, so the model sees exactly the shot families it learned from
FAMILY_EXAMPLES = {
    "jumper": "Jump Shot",
    "pull-up": "Pullup Jump shot",
    "step-back": "Step Back Jump shot",
    "turnaround/fadeaway": "Fadeaway Jump Shot",
    "floater": "Floating Jump shot",
    "hook": "Hook Shot",
    "layup": "Layup Shot",
    "dunk": "Dunk Shot",
    "tip/putback": "Tip Layup Shot",
}
SKILL_AND_DEFENSE = ["shooter_skill", "shooter_prior_shots", "opponent_defense", "opponent_prior_shots"]

# if only the shooter OR the opponent is picked, the other side is "average": skill 0 with a typical history
TYPICAL_PRIOR_SHOTS = 1000

# where the files live (environment variables let a hosting service point elsewhere)
MODEL_PATH = os.environ.get("MODEL_PATH", config.FINAL_MODEL_PATH)
APP_DATA_DIR = os.environ.get("APP_DATA_DIR", config.APP_DATA_DIR)


class Situation(BaseModel):
    """Everything about a shot except where it's taken from."""
    family: str = "jumper"
    quarter: int = Field(1, ge=1, le=5)            # 5 = overtime
    seconds_left: int = Field(360, ge=0, le=720)   # seconds left in the period
    home: bool = True
    shooter_id: str | None = None
    opponent: str | None = None


class Shot(Situation):
    """A situation plus a spot on the court."""
    x: float = Field(ge=-25, le=25)   # feet from the middle; positive = the data's "Left" side
    y: float = Field(ge=0, le=47)     # feet from the baseline (the hoop is at 5.25)


def build_rows(x, y, situation, players, teams):
    """One row per spot, in the same format the models were trained on."""
    rows = describe_spot(x, y)
    rows["action_type"] = FAMILY_EXAMPLES[situation.family]
    rows["quarter"] = situation.quarter
    rows["mins_left"] = situation.seconds_left // 60
    rows["secs_left"] = situation.seconds_left % 60
    rows["is_home"] = int(situation.home)

    categories = skill_category(rows)  # rim / two / three, per spot
    if situation.shooter_id is not None:
        record = players[situation.shooter_id]
        rows["shooter_skill"] = [record["skill"][c] for c in categories]
        rows["shooter_prior_shots"] = [record["shots"][c] for c in categories]
    else:
        rows["shooter_skill"] = 0.0
        rows["shooter_prior_shots"] = TYPICAL_PRIOR_SHOTS
    if situation.opponent is not None:
        record = teams[situation.opponent]
        rows["opponent_defense"] = [record["skill"][c] for c in categories]
        rows["opponent_prior_shots"] = [record["shots"][c] for c in categories]
    else:
        rows["opponent_defense"] = 0.0
        rows["opponent_prior_shots"] = TYPICAL_PRIOR_SHOTS
    return rows


def predict(bundle, rows, correction=None):
    """Calibrated P(make) for each row, from one saved model bundle, plus the per-shot-type correction if given."""
    X = all_features(rows, bundle["common_actions"], "family", with_xy=True, extra_cols=SKILL_AND_DEFENSE)
    X = X.reindex(columns=bundle["feature_columns"], fill_value=0)  # exactly the columns, in the order, it trained on
    raw = bundle["model"].predict_proba(X.to_numpy())[:, 1]
    p = apply_calibrator(bundle["calibration_method"], bundle["calibrator"], raw)
    if correction is not None:
        p = apply_correction(correction, p, rows)
    return p


def create_app(bundles=None, players=None, teams=None, spots=None, corrections=None):
    """Build the API. bundles = {"main": ..., "+ both": ...}; players / teams / spots = the exported JSON contents;
    corrections = {"main": ..., "+ both": ...} from family_correction.py (None = no correction)."""
    app = FastAPI(title="NBA shot-make probability")
    origins = os.environ.get("ALLOWED_ORIGINS", "*").split(",")
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])

    players_by_id = {p["id"]: p for p in players["players"]} if players else {}
    teams_by_id = {t["id"]: t for t in teams["teams"]} if teams else {}
    # where each shot type is really taken: {"dunk": {"-2,4", "0,4", ...}}; no file = allowed everywhere
    allowed_squares = {family: set(keys) for family, keys in spots["spots"].items()} if spots else {}
    corrections = corrections or {}

    def behind_board(x, y):
        """True for spots behind the backboard, where no shot can be taken."""
        return y < config.BEHIND_BOARD_MAX_Y and abs(x) < config.BEHIND_BOARD_HALF_WIDTH

    def rare_spot(family, x, y):
        """True if real shots of this type (almost) never come from this spot."""
        return family in allowed_squares and square_key(x, y) not in allowed_squares[family]

    def check_ready_and_valid(situation):
        if bundles is None:
            raise HTTPException(503, "Model files not found: run final_test and export_app_data first")
        if situation.family not in FAMILY_EXAMPLES:
            raise HTTPException(400, f"Unknown shot family '{situation.family}'")
        if situation.shooter_id is not None and situation.shooter_id not in players_by_id:
            raise HTTPException(400, f"Unknown shooter '{situation.shooter_id}'")
        if situation.opponent is not None and situation.opponent not in teams_by_id:
            raise HTTPException(400, f"Unknown opponent '{situation.opponent}'")

    def model_for(situation):
        """The shot-only model, unless a shooter or opponent was picked."""
        if situation.shooter_id is None and situation.opponent is None:
            return "main"
        return "+ both"

    @app.get("/health")
    def health():
        return {"status": "ok", "models_loaded": bundles is not None}

    @app.get("/options")
    def options():
        return {
            "families": list(FAMILY_EXAMPLES),
            "players": [{"id": p["id"], "name": p["name"]} for p in players["players"]] if players else [],
            "teams": [{"id": t["id"], "name": t["name"]} for t in teams["teams"]] if teams else [],
            "as_of": players["as_of"] if players else None,
            "spots": spots["spots"] if spots else {},
            "square_ft": config.SPOT_SQUARE_FT,
            "min_shots": config.MIN_SHOTS_PER_SQUARE,
            "behind_board": {"max_y": config.BEHIND_BOARD_MAX_Y, "half_width": config.BEHIND_BOARD_HALF_WIDTH},
        }

    @app.post("/predict")
    def predict_shot(shot: Shot):
        check_ready_and_valid(shot)
        rows = build_rows(shot.x, shot.y, shot, players_by_id, teams_by_id)
        distance = int(rows["shot_distance"].iloc[0])
        points = 3 if rows["is_three"].iloc[0] == 1 else 2
        spot = {"points": points, "distance_ft": distance, "zone": rows["basic_zone"].iloc[0],
                "side": rows["zone_name"].iloc[0]}
        no_prediction = {"probability": None, "average_player_probability": None, "expected_points": None, "model": None}
        if behind_board(shot.x, shot.y):
            return {**spot, **no_prediction, "behind_board": True, "rare_spot": False}
        if rare_spot(shot.family, shot.x, shot.y):
            # no prediction: the model never saw this shot type from here
            return {**spot, **no_prediction, "behind_board": False, "rare_spot": True}
        name = model_for(shot)
        p = float(predict(bundles[name], rows, corrections.get(name))[0])
        # same shot, average player vs average defense
        average = float(predict(bundles["main"], rows, corrections.get("main"))[0])
        # how much evidence the shooter's rating rests on (his shots of this kind since 2012-13)
        category = str(skill_category(rows)[0])
        shooter_shots = players_by_id[shot.shooter_id]["shots"][category] if shot.shooter_id else None
        return {**spot, "behind_board": False, "rare_spot": False, "shooter_shots": shooter_shots,
                "shot_category": category, "probability": p, "average_player_probability": average,
                "expected_points": p * points, "model": name}

    @app.post("/heatmap")
    def heatmap(situation: Situation):
        check_ready_and_valid(situation)
        xs, ys = np.meshgrid(np.arange(-25, 26), np.arange(0, 36))  # every whole foot of the scoring area
        rows = build_rows(xs.ravel(), ys.ravel(), situation, players_by_id, teams_by_id)
        name = model_for(situation)
        p = predict(bundles[name], rows, corrections.get(name))
        cells = []
        for x, y, v in zip(xs.ravel(), ys.ravel(), p):
            if not rare_spot(situation.family, x, y) and not behind_board(x, y):  # leave out spots no real shot comes from
                cells.append({"x": int(x), "y": int(y), "p": round(float(v), 4)})
        return {"step": 1, "cells": cells}

    return app


def load_files():
    """Read the saved models and lookup files (None for anything that's missing)."""
    bundles = players = teams = spots = corrections = None
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:  # "rb" = read bytes
            bundles = pickle.load(f)
    if os.path.exists(os.path.join(APP_DATA_DIR, "players.json")):
        with open(os.path.join(APP_DATA_DIR, "players.json")) as f:
            players = json.load(f)
        with open(os.path.join(APP_DATA_DIR, "teams.json")) as f:
            teams = json.load(f)
    if os.path.exists(os.path.join(APP_DATA_DIR, "shot_spots.json")):
        with open(os.path.join(APP_DATA_DIR, "shot_spots.json")) as f:
            spots = json.load(f)
    correction_path = os.path.join(APP_DATA_DIR, os.path.basename(CORRECTION_PATH))
    if os.path.exists(correction_path):
        with open(correction_path, "rb") as f:
            corrections = pickle.load(f)
    return bundles, players, teams, spots, corrections


app = create_app(*load_files())
