# Shot quality vs. shot making for one season (2023-24 unless you name another). (added Nov 17, 2026)
#
#   shot quality = expected points of the shots a player takes, from the shot-only model ("main"): where the
#                  shot is from, what kind it is, the clock. Nothing about WHO is shooting.
#   shot making  = actual points minus expected points. Positive = makes more than an average player would.
#
# Expected make chances come from the main model plus a per-shot-type correction learned on the season before.
# For 2023-24 (the test season) nothing here was fit on its results. The model DID see earlier seasons
# (it trained on 2021-22 and was calibrated on 2022-23), so treat those numbers as descriptive. It never
# sees who is shooting, so player and team numbers are still meaningful there. Free throws aren't in the data, so shots that draw
# fouls (mostly at the rim) look a little worse than they are.
#
# Then: is shot making a skill or luck? Split each player's games into two halves (odd and even games) and
# check whether the players who beat expectations in one half also do in the other.
#
# Run from the project folder (about 2 minutes):
#   python -m nba_shots.shot_quality             (2023-24)
#   python -m nba_shots.shot_quality 2022-23     (any other season)

import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")  # save figures to files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nba_shots import config
from nba_shots.check_data import load_clean_data
from nba_shots.family_correction import apply_correction, bundle_predict, fit_correction
from nba_shots.features import add_opponent
from nba_shots.train_baselines import COLUMNS

DEFAULT_SEASON = "2023-24"
MIN_SHOTS = 400           # players with fewer shots are left out of the player table


def expected_path(season):
    return os.path.join(config.PREDICTIONS_DIR, f"expected_{season}.parquet")


def previous_season(season):
    seasons = sorted(f.replace(".parquet", "") for f in os.listdir(config.CLEAN_DIR))
    return seasons[seasons.index(season) - 1]


def load_season(season):
    columns = list(dict.fromkeys(COLUMNS + ["player_id", "player_name", "team_name", "home_team", "away_team"]))
    return load_clean_data(config.CLEAN_DIR, columns=columns, seasons=[season]).reset_index(drop=True)


def season_with_expected(season):
    """Every shot of the season with its expected make chance (p), points if made, and expected points."""
    with open(config.FINAL_MODEL_PATH, "rb") as f:
        main = pickle.load(f)["main"]
    older = load_season(previous_season(season))  # only used to learn the per-shot-type correction
    correction = fit_correction(bundle_predict(main, older), older)
    del older

    df = load_season(season)
    df["p"] = apply_correction(correction, bundle_predict(main, df), df)
    df["points"] = np.where(df["is_three"] == 1, 3, 2)
    df["expected_points"] = df["p"] * df["points"]
    df["actual_points"] = df["made"] * df["points"]
    df["above_expected"] = df["actual_points"] - df["expected_points"]
    return add_opponent(df)


def summarize(df, by):
    """Per group: shots, shot quality (expected points per shot), actual points per shot, shot making."""
    t = df.groupby(by).agg(shots=("made", "size"),
                           quality=("expected_points", "mean"),
                           actual=("actual_points", "mean"),
                           making=("above_expected", "mean"),
                           making_sd=("above_expected", "std"),
                           points_above_expected=("above_expected", "sum")).reset_index()
    t["making_se"] = t["making_sd"] / np.sqrt(t["shots"])  # how much the making number could be luck
    return t.drop(columns="making_sd")


def player_table(df):
    t = summarize(df, ["player_id", "player_name"])
    main_team = df.groupby("player_id")["team_name"].agg(lambda s: s.value_counts().index[0])  # team with most shots
    t["team"] = t["player_id"].map(main_team)
    return t[t["shots"] >= MIN_SHOTS].sort_values("points_above_expected", ascending=False)


def split_half_check(df):
    """Correlation between each player's odd-game and even-game numbers. Near 0 = luck, near 1 = skill."""
    games = df[["player_id", "game_date", "game_key"]].drop_duplicates().sort_values(["player_id", "game_date"])
    games["half"] = games.groupby("player_id").cumcount() % 2  # 0, 1, 0, 1, ... through each player's games
    df = df.merge(games[["player_id", "game_key", "half"]], on=["player_id", "game_key"])
    regulars = df.groupby("player_id")["made"].size()
    df = df[df["player_id"].isin(regulars[regulars >= MIN_SHOTS].index)]
    halves = df.groupby(["player_id", "half"])[["expected_points", "above_expected"]].mean().unstack("half")
    return {"players": len(halves),
            "quality": halves["expected_points"][0].corr(halves["expected_points"][1]),
            "making": halves["above_expected"][0].corr(halves["above_expected"][1])}


def plot_players(players, path, season):
    """Shot quality (x) vs shot making (y), one dot per player; the most extreme players labeled."""
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(players["quality"], players["making"], s=players["shots"] / 40, alpha=0.5, color="#2f5d9e")
    ax.axvline(players["quality"].mean(), color="gray", linewidth=0.8)
    ax.axhline(0, color="gray", linewidth=0.8)
    label = pd.concat([players.nlargest(6, "making"), players.nsmallest(4, "making"),
                       players.nlargest(4, "quality"), players.nsmallest(4, "quality")]).drop_duplicates("player_id")
    for i, (_, row) in enumerate(label.iterrows()):
        offset = (4, 4) if i % 2 == 0 else (4, -10)  # alternate above/below so close labels don't overlap
        ax.annotate(row["player_name"], (row["quality"], row["making"]), fontsize=8,
                    xytext=offset, textcoords="offset points")
    ax.set_xlabel("Shot quality: expected points per shot (an average player taking his shots)")
    ax.set_ylabel("Shot making: points per shot above expected")
    ax.set_title(f"Shot quality vs. shot making, {season} (players with {MIN_SHOTS}+ shots; dot size = shots)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(season):
    df = season_with_expected(season)
    os.makedirs(config.PREDICTIONS_DIR, exist_ok=True)
    df[["game_key", "game_date", "player_id", "player_name", "team_name", "opponent", "action_type", "basic_zone",
        "shot_distance", "is_three", "made", "p", "points", "expected_points", "actual_points",
        "above_expected"]].to_parquet(expected_path(season))  # shot_selection.py reads this

    print(f"{season}: {len(df)} shots | expected points per shot {df['expected_points'].mean():.3f} "
          f"| actual {df['actual_points'].mean():.3f}\n")

    players = player_table(df)
    players.to_csv(os.path.join(config.RESULTS_DIR, f"shot_quality_players_{season}.csv"), index=False)
    show = ["player_name", "team", "shots", "quality", "actual", "making", "making_se", "points_above_expected"]
    print(f"Players ({len(players)} with {MIN_SHOTS}+ shots), most points above expected:")
    print(players[show].head(12).round(3).to_string(index=False))
    print("\nFewest points above expected:")
    print(players[show].tail(8).round(3).to_string(index=False))
    print("\nBest shot quality (takes the most valuable shots):")
    print(players.nlargest(8, "quality")[show].round(3).to_string(index=False))
    print("\nWorst shot quality:")
    print(players.nsmallest(8, "quality")[show].round(3).to_string(index=False))

    check = split_half_check(df)
    print(f"\nSkill or luck? Odd games vs even games, {check['players']} players:")
    print(f"  shot quality correlation: {check['quality']:.2f}")
    print(f"  shot making correlation:  {check['making']:.2f}")

    offense = summarize(df, "team_name").sort_values("quality", ascending=False)
    defense = summarize(df, "opponent").sort_values("quality")
    offense.to_csv(os.path.join(config.RESULTS_DIR, f"shot_quality_offense_{season}.csv"), index=False)
    defense.to_csv(os.path.join(config.RESULTS_DIR, f"shot_quality_defense_{season}.csv"), index=False)
    print("\nOffense: shot quality created and shot making, by team:")
    print(offense.round(3).to_string(index=False))
    print("\nDefense: shot quality allowed (lower = forces worse shots) and opponents' shot making:")
    print(defense.round(3).to_string(index=False))

    plot_players(players, os.path.join(config.RESULTS_DIR, f"shot_quality_vs_making_{season}.png"), season)
    print("\nsaved tables and figure to", config.RESULTS_DIR)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SEASON)
