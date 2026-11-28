# Shot selection for one season (2023-24 unless you name another): which teams take the shots their players are best at, and which could use a shift.
# (added Nov 17, 2026)
#
# Uses the expected points saved by shot_quality.py, so run that first:
#   python -m nba_shots.shot_quality             (add a season like 2022-23 to both for another season)
#   python -m nba_shots.shot_selection
#
# For every team and kind of shot, the team's VALUE per shot = what an average player would score on those
# exact shots (expected points) + how much the team's shooters beat that, shrunk toward 0 by SHRINK_K shots
# (same idea, and same k, as the model's shooter skill), so a few lucky games don't count for much.
#
# Each team's edge from its shot mix (points per shot, compared with taking the league's mix) splits in two:
#   efficient_mix = leaning toward shots that are valuable for EVERYONE (rim, corner threes)
#   talent_fit    = leaning toward shots that are valuable for THIS team (its players beat the league there)
#
# Suggested shift: move SHIFT_SHARE of the team's lowest-value kind of shot to its highest-value kind a player
# can choose to take. Rim shots and corner threes are left out as targets: they come from drives, kick-outs
# and how the defense rotates, so a team can't just decide to take more of them.
# The gain is a rough upper bound: defenses adjust, extra shots of a kind are usually a bit worse than the
# ones a team already takes, and free throws aren't in the data.

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nba_shots import config
from nba_shots.features import shot_family
from nba_shots.shot_quality import DEFAULT_SEASON, expected_path

SHRINK_K = config.SKILL_K   # shots: how much evidence before a team's own shooting counts fully
SHIFT_SHARE = 0.2          # share of the "from" shots moved in the suggested shift
MIN_SHARE = 0.05           # only shift away from a kind of shot that's at least 5% of the team's shots
MIN_PLAYER_SHOTS = 50      # a player needs this many shots of a kind to be named for it
WINS_PER_POINT = 2.7       # rule of thumb: +1 point of scoring margin per game is about 2.7 wins a season
CATEGORY_ORDER = ["rim", "paint (not rim)", "mid-range, off the dribble", "mid-range, other",
                  "corner 3", "above-the-break 3"]
OFF_THE_DRIBBLE = ["pull-up", "step-back", "turnaround/fadeaway"]
CHOOSABLE = ["paint (not rim)", "mid-range, off the dribble", "mid-range, other", "above-the-break 3"]


def shot_category(df):
    """One of six kinds of shot, from the zone and (for mid-range) the shot family."""
    family = df["action_type"].map({a: shot_family(a) for a in df["action_type"].unique()})
    zone = df["basic_zone"]
    return np.select(
        [zone == "Restricted Area", zone == "In The Paint (Non-RA)",
         (zone == "Mid-Range") & family.isin(OFF_THE_DRIBBLE), zone == "Mid-Range",
         zone.isin(["Left Corner 3", "Right Corner 3"]), zone == "Above the Break 3"],
        CATEGORY_ORDER, default="other")


def league_table(df):
    t = df.groupby("category").agg(shots=("made", "size"), make_rate=("made", "mean"),
                                   expected_points=("expected_points", "mean"),
                                   actual_points=("actual_points", "mean")).reindex(CATEGORY_ORDER)
    t.insert(1, "share", t["shots"] / t["shots"].sum())
    return t


def team_diet(df):
    """Each team's share of shots in each category."""
    return pd.crosstab(df["team_name"], df["category"], normalize="index")[CATEGORY_ORDER]


def team_values(df):
    """Points per shot each team gets on each kind of shot: expected + shrunk shooting above expected."""
    g = df.groupby(["team_name", "category"])
    expected = g["expected_points"].mean()
    shrunk_making = g["above_expected"].sum() / (g.size() + SHRINK_K)
    return (expected + shrunk_making).unstack()[CATEGORY_ORDER]


def mix_edge(diet, values, league):
    """Split each team's edge from its shot mix (points per shot vs the league's mix) into two parts."""
    extra_share = diet - league["share"]                       # + = takes more of this kind than the league
    efficient_mix = (extra_share * league["expected_points"]).sum(axis=1)
    talent_fit = (extra_share * (values - league["expected_points"])).sum(axis=1)
    t = pd.DataFrame({"efficient_mix": efficient_mix, "talent_fit": talent_fit,
                      "total_mix_edge": efficient_mix + talent_fit})
    return t.sort_values("talent_fit", ascending=False)


def split_half_check(df, league):
    """Is talent_fit a real team trait or noise? Compute everything on each team's odd games and on its even
    games separately, and correlate the two. Near 0 = noise."""
    games = df[["team_name", "game_date", "game_key"]].drop_duplicates().sort_values(["team_name", "game_date"])
    games["half"] = games.groupby("team_name").cumcount() % 2
    df = df.merge(games[["team_name", "game_key", "half"]], on=["team_name", "game_key"])
    halves = [mix_edge(team_diet(h), team_values(h), league) for _, h in df.groupby("half")]
    return {column: halves[0][column].corr(halves[1][column]) for column in ["efficient_mix", "talent_fit"]}


def top_player(df, team, category, by):
    """The team's player with the most `by` (e.g. shots, or points above expected) on one kind of shot."""
    shots = df[(df["team_name"] == team) & (df["category"] == category)]
    per_player = shots.groupby("player_name").agg(shots=("made", "size"), above=("above_expected", "sum"))
    per_player = per_player[per_player["shots"] >= MIN_PLAYER_SHOTS]
    if len(per_player) == 0:
        return ""
    return per_player[by].idxmax()


def suggested_shifts(df, diet, values):
    """For each team: move SHIFT_SHARE of its lowest-value kind of shot to its best kind it can choose."""
    games = df.groupby("team_name")["game_key"].nunique()
    counts = df.groupby(["team_name", "category"]).size().unstack()[CATEGORY_ORDER]
    rows = []
    for team in values.index:
        common = [c for c in CATEGORY_ORDER if diet.loc[team, c] >= MIN_SHARE]
        worst = values.loc[team, common].idxmin()
        choosable = [c for c in CHOOSABLE if c != worst]
        best = values.loc[team, choosable].idxmax()
        moved = SHIFT_SHARE * counts.loc[team, worst] / games[team]
        rows.append({"team": team,
                     "shift_from": worst, "value_from": values.loc[team, worst], "share_from": diet.loc[team, worst],
                     "shift_to": best, "value_to": values.loc[team, best], "share_to": diet.loc[team, best],
                     "shots_moved_per_game": moved,
                     "points_per_game": moved * (values.loc[team, best] - values.loc[team, worst]),
                     "who_takes_from_shots": top_player(df, team, worst, "shots"),
                     "best_at_to_shots": top_player(df, team, best, "above")})
    return pd.DataFrame(rows).sort_values("points_per_game", ascending=False)


def plot_team_grid(values, diet, league, order, path, season):
    """Teams x kinds of shot. Color = team's value per shot minus the league's; text = share vs the league's."""
    relative = (values - league["expected_points"]).loc[order]
    extra_share = (diet - league["share"]).loc[order]
    fig, ax = plt.subplots(figsize=(10, 12))
    limit = np.abs(relative.to_numpy()).max()
    image = ax.imshow(relative.to_numpy(), cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    for i in range(len(order)):
        for j in range(len(CATEGORY_ORDER)):
            dark = abs(relative.iloc[i, j]) > 0.6 * limit  # white text on the darkest cells
            ax.text(j, i, f"{extra_share.iloc[i, j] * 100:+.0f}%", ha="center", va="center", fontsize=8,
                    color="white" if dark else "black")
    ax.set_xticks(range(len(CATEGORY_ORDER)), CATEGORY_ORDER, rotation=25, ha="right")
    ax.set_yticks(range(len(order)), order)
    fig.colorbar(image, ax=ax, label="Team's points per shot minus league's (red = better)", shrink=0.6)
    ax.set_title(f"Do teams take the shots they're good at? ({season})\n"
                 "Color: how well the team scores on that shot. Text: how much more/less of it they take than the league.",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def team_summary(df, edge, shifts):
    """One row per team: how efficient its offense was, why, and what the suggested shift would add."""
    games = df.groupby("team_name")["game_key"].nunique()
    t = df.groupby("team_name").agg(shots=("made", "size"), points_per_100=("actual_points", "mean"),
                                    quality_per_100=("expected_points", "mean"),
                                    making_per_100=("above_expected", "mean"))
    t[["points_per_100", "quality_per_100", "making_per_100"]] *= 100
    t["shots_per_game"] = t["shots"] / games
    t["mix_efficiency_per_100"] = edge["efficient_mix"] * 100
    t["talent_fit_per_100"] = edge["talent_fit"] * 100
    shift = shifts.set_index("team")
    t["shift"] = shift["shift_from"] + " -> " + shift["shift_to"]
    t["shift_points_per_game"] = shift["points_per_game"]
    t["shift_wins"] = shift["points_per_game"] * WINS_PER_POINT
    return t.drop(columns="shots").sort_values("points_per_100", ascending=False)


def plot_league(league, path, season):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(league.index[::-1], league["expected_points"][::-1], color="#2f5d9e")
    for i, (cat, row) in enumerate(league[::-1].iterrows()):
        ax.text(row["expected_points"] + 0.01, i, f"{row['expected_points']:.2f}  ({row['share']:.0%} of shots)",
                va="center", fontsize=9)
    ax.set_xlabel("Expected points per shot (average player)")
    ax.set_xlim(0, league["expected_points"].max() * 1.35)
    ax.set_title(f"What each kind of shot is worth, {season}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(season):
    df = pd.read_parquet(expected_path(season))
    df["category"] = shot_category(df)

    league = league_table(df)
    print(f"League, {season}:")
    print(league.round(3).to_string())

    diet = team_diet(df)

    values = team_values(df)
    edge = mix_edge(diet, values, league)
    print("\nPlaying to their talents? Points per shot from each team's shot mix, compared with the league's mix")
    print("(efficient_mix = generally good shots, talent_fit = shots THIS team is good at):")
    print(edge.round(4).to_string())

    check = split_half_check(df, league)
    print(f"\nReal or noise? Odd games vs even games, correlation across teams: "
          f"efficient_mix {check['efficient_mix']:.2f}, talent_fit {check['talent_fit']:.2f}")

    shifts = suggested_shifts(df, diet, values)
    print(f"\nSuggested shift: move {SHIFT_SHARE:.0%} of each team's lowest-value kind of shot to its best one:")
    print(shifts.round(3).to_string(index=False))

    summary = team_summary(df, edge, shifts)
    print("\nTeam summary (per 100 shots: points = actual, quality = average shooter on the same shots,")
    print("making = points above that; shift = suggested shift; wins = rough season value of the shift):")
    print(summary.round(2).to_string())

    league.to_csv(os.path.join(config.RESULTS_DIR, f"shot_selection_league_{season}.csv"))
    diet.to_csv(os.path.join(config.RESULTS_DIR, f"shot_selection_team_diet_{season}.csv"))
    values.to_csv(os.path.join(config.RESULTS_DIR, f"shot_selection_team_values_{season}.csv"))
    edge.to_csv(os.path.join(config.RESULTS_DIR, f"shot_selection_talent_fit_{season}.csv"))
    shifts.to_csv(os.path.join(config.RESULTS_DIR, f"shot_selection_shifts_{season}.csv"), index=False)
    summary.to_csv(os.path.join(config.RESULTS_DIR, f"team_summary_{season}.csv"))
    plot_team_grid(values, diet, league, list(edge.index),
                   os.path.join(config.RESULTS_DIR, f"shot_selection_team_grid_{season}.png"), season)
    plot_league(league, os.path.join(config.RESULTS_DIR, f"shot_value_by_type_{season}.png"), season)
    print("\nsaved tables and figure to", config.RESULTS_DIR)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SEASON)
