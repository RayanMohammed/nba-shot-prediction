# Write the small lookup files the app needs: every current player's shooter skill and every team's defense,
# as of the END of the data (after 2023-24). No model training; takes about a minute.
# Run from the project folder:   python -m nba_shots.export_app_data

import json
import os

import numpy as np
import pandas as pd

from nba_shots import config
from nba_shots.check_data import load_clean_data
from nba_shots.features import add_opponent, add_residuals, add_team_abbr, expected_make_rates, shot_family
from nba_shots.splits import assign_split
from nba_shots.train_skill import SKILL_DATA_COLUMNS

CATEGORIES = ["rim", "two", "three"]


def skill_table(df, who, k):
    """Total makes above average and shot counts per (who, category), and the shrunk skill."""
    totals = df.groupby([who, "skill_cat"])["resid"].agg(["sum", "count"]).reset_index()
    totals["skill"] = totals["sum"] / (totals["count"] + k)
    return totals


def as_records(totals, who, names):
    """One dict per player/team: {"id", "name", "skill": {rim, two, three}, "shots": {rim, two, three}}."""
    records = []
    for key, rows in totals.groupby(who):
        record = {"id": str(key), "name": names.get(key, str(key)), "skill": {}, "shots": {}}
        for cat in CATEGORIES:
            row = rows[rows["skill_cat"] == cat]
            record["skill"][cat] = float(row["skill"].iloc[0]) if len(row) else 0.0
            record["shots"][cat] = int(row["count"].iloc[0]) if len(row) else 0
        records.append(record)
    return sorted(records, key=lambda r: r["name"])


def square_key(x, y):
    """Which 2 ft square of the court a spot is in, as text: (3.1, 7.9) -> "2,6". The app uses the same rule."""
    size = config.SPOT_SQUARE_FT
    return f"{int(np.floor(x / size) * size)},{int(np.floor(y / size) * size)}"


def shot_spots(df):
    """For each shot family, the squares of the court where real shots of that family are taken
    (at least config.MIN_SHOTS_PER_SQUARE of them): {"dunk": ["-2,4", "0,4", ...], ...}."""
    families = df["action_type"].map({a: shot_family(a) for a in df["action_type"].unique()})
    size = config.SPOT_SQUARE_FT
    squares = pd.DataFrame({"family": families.to_numpy(),
                            "x": (np.floor(df["loc_x"] / size) * size).astype(int).to_numpy(),
                            "y": (np.floor(df["loc_y"] / size) * size).astype(int).to_numpy()})
    counts = squares.value_counts().reset_index(name="shots")
    common = counts[counts["shots"] >= config.MIN_SHOTS_PER_SQUARE]
    return {family: sorted(f"{x},{y}" for x, y in zip(rows["x"], rows["y"]))
            for family, rows in common.groupby("family")}


def main():
    seasons = [f.replace(".parquet", "") for f in sorted(os.listdir(config.CLEAN_DIR))]
    seasons = [s for s in seasons if s >= config.MAIN_TRAIN_START]
    df = assign_split(load_clean_data(config.CLEAN_DIR, columns=SKILL_DATA_COLUMNS + ["player_name"], seasons=seasons))
    expected = expected_make_rates(df[df["split"] == "train"])  # same league averages the models used
    df = add_residuals(df, expected)
    latest = df["season"].max()

    # shooters: whole career since 2012-13 (like the model), only players who appear in the latest season
    players = skill_table(df, "player_id", config.SKILL_K)
    current = set(df.loc[df["season"] == latest, "player_id"])
    players = players[players["player_id"].isin(current)]
    player_names = df.drop_duplicates("player_id", keep="last").set_index("player_id")["player_name"].to_dict()

    # defenses: the latest season only (rosters change every summer, like the model)
    last = add_opponent(df[df["season"] == latest])
    teams = skill_table(last, "opponent", config.DEFENSE_K)
    # full team names: each team's own abbreviation -> its name ("BOS" -> "Boston Celtics")
    named = add_team_abbr(last[["season", "team_name", "game_key", "home_team", "away_team"]].drop_duplicates())
    team_names = named.drop_duplicates("team_abbr").set_index("team_abbr")["team_name"].to_dict()

    os.makedirs(config.APP_DATA_DIR, exist_ok=True)
    with open(os.path.join(config.APP_DATA_DIR, "players.json"), "w") as f:
        json.dump({"as_of": latest, "players": as_records(players, "player_id", player_names)}, f)
    with open(os.path.join(config.APP_DATA_DIR, "teams.json"), "w") as f:
        json.dump({"as_of": latest, "teams": as_records(teams, "opponent", team_names)}, f)
    spots = shot_spots(df)  # every season since 2012-13: where each shot type really gets taken
    with open(os.path.join(config.APP_DATA_DIR, "shot_spots.json"), "w") as f:
        json.dump({"square_ft": config.SPOT_SQUARE_FT, "min_shots": config.MIN_SHOTS_PER_SQUARE, "spots": spots}, f)
    print("2 ft squares each shot type is allowed in:", {family: len(keys) for family, keys in spots.items()})
    print(f"wrote {len(players['player_id'].unique())} players and {len(team_names)} teams (as of {latest}) to {config.APP_DATA_DIR}")


if __name__ == "__main__":
    main()
