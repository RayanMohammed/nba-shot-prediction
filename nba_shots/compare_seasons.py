# Do the shot quality / shot making / shot selection results carry over from one season to the next?
# (added Nov 17, 2026)
#
# A number that's a real skill or habit should be similar for the same player or team the next season;
# luck shouldn't be. Reads the tables written by shot_quality.py and shot_selection.py, so run those first
# for every season below:
#   python -m nba_shots.shot_quality 2021-22     (and 2022-23, 2023-24; same for shot_selection)
#   python -m nba_shots.compare_seasons

import os

import pandas as pd

from nba_shots import config

SEASONS = ["2021-22", "2022-23", "2023-24"]
PLAYER_COLUMNS = ["quality", "making"]
TEAM_RENAMES = {"Los Angeles Clippers": "LA Clippers"}  # same team, renamed in the data after 2021-22
TEAM_COLUMNS = ["points_per_100", "quality_per_100", "making_per_100", "mix_efficiency_per_100",
                "talent_fit_per_100", "shift_points_per_game"]


def read(name, season, index):
    return pd.read_csv(os.path.join(config.RESULTS_DIR, f"{name}_{season}.csv")).set_index(index)


def year_to_year(tables, columns):
    """Correlation between each season and the next, for players/teams in both."""
    rows = []
    for this, nxt in zip(SEASONS[:-1], SEASONS[1:]):
        both = tables[this][columns].join(tables[nxt][columns], lsuffix="_this", rsuffix="_next", how="inner")
        row = {"seasons": f"{this} -> {nxt}", "count": len(both)}
        for column in columns:
            row[column] = both[f"{column}_this"].corr(both[f"{column}_next"])
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    players = {s: read("shot_quality_players", s, "player_id") for s in SEASONS}
    teams = {s: read("team_summary", s, "team_name").rename(index=TEAM_RENAMES) for s in SEASONS}

    player_check = year_to_year(players, PLAYER_COLUMNS)
    team_check = year_to_year(teams, TEAM_COLUMNS)
    print("Players (400+ shots both seasons): correlation with the next season")
    print(player_check.round(2).to_string(index=False))
    print("\nTeams: correlation with the next season")
    print(team_check.round(2).to_string(index=False))

    # one table: each team's key numbers in every season
    wide = pd.concat({s: teams[s][["points_per_100", "quality_per_100", "making_per_100", "talent_fit_per_100",
                                   "shift_points_per_game"]] for s in SEASONS}, axis=1)
    wide = wide.swaplevel(axis=1).sort_index(axis=1, level=0)
    wide.columns = [f"{column} {season}" for column, season in wide.columns]
    wide = wide.sort_values(f"points_per_100 {SEASONS[-1]}", ascending=False)
    print("\nEach team, every season:")
    print(wide.round(2).to_string())

    shifts = pd.DataFrame({s: teams[s]["shift"] for s in SEASONS})
    print("\nSuggested shift each season:")
    print(shifts.to_string())

    player_check.to_csv(os.path.join(config.RESULTS_DIR, "compare_seasons_players.csv"), index=False)
    team_check.to_csv(os.path.join(config.RESULTS_DIR, "compare_seasons_teams.csv"), index=False)
    wide.to_csv(os.path.join(config.RESULTS_DIR, "compare_seasons_team_table.csv"))
    print("\nsaved to", config.RESULTS_DIR)


if __name__ == "__main__":
    main()
