# A small fix on top of the final model, for the app only. (added Nov 14, 2026)
#
# Why: the play-by-play's shot labels drift. Every season, more shots get called "pull-up" or "step-back"
# (step-back threes went in 45.9% of the time in 2015-16 but 35.4% in 2023-24), and close "jump shots" go in
# more often (24% -> 44%). The model learned mostly from older seasons, so on 2023-24 it rated pull-ups about
# 6 points too high and layups about 5 too low, even though its overall calibration was fine.
#
# Fix: for each shot family, a tiny logistic regression that re-maps the model's probability, using the
# probability itself, the distance and the three-point flag. The app uses one fit on the newest season.
# Check first: learn it on 2022-23 and score it on 2023-24. The final test results in the README stay
# exactly what they were; this is a separate, app-only step.
#
# Needs the full shot history, so run it on your own computer (a few minutes):
#   python -m nba_shots.family_correction

import os
import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from nba_shots import config
from nba_shots.calibrate import apply_calibrator
from nba_shots.evaluate import bootstrap_log_loss_diff, expected_calibration_error, logit, shot_log_loss
from nba_shots.features import add_opponent_defense, add_shooter_skill, all_features, shot_family
from nba_shots.train_skill import load_with_history

CORRECTION_PATH = os.path.join(config.APP_DATA_DIR, "family_correction.pkl")


def families_of(df):
    """The shot family of every row, as a numpy array."""
    return df["action_type"].map({a: shot_family(a) for a in df["action_type"].unique()}).to_numpy()


def correction_features(p, df):
    """What each family's correction looks at: the model's log-odds, the three-point flag, the distance."""
    return pd.DataFrame({"logit_p": logit(np.asarray(p)),
                         "is_three": df["is_three"].to_numpy(),
                         "distance_10ft": df["shot_distance"].to_numpy() / 10})


def fit_correction(p, df):
    """One small logistic regression per shot family: {family: model}."""
    families = families_of(df)
    made = df["made"].to_numpy()
    models = {}
    for family in np.unique(families):
        rows = families == family
        models[family] = LogisticRegression().fit(correction_features(p[rows], df[rows]), made[rows])
    return models


def apply_correction(models, p, df):
    """Corrected probabilities. A family with no correction keeps the model's probability."""
    families = families_of(df)
    corrected = np.array(p, dtype=float)
    for family, model in models.items():
        rows = families == family
        if rows.any():
            corrected[rows] = model.predict_proba(correction_features(p[rows], df[rows]))[:, 1]
    return corrected


def bundle_predict(bundle, df):
    """The saved model's calibrated probabilities (same steps as the app)."""
    X = all_features(df, bundle["common_actions"], "family", with_xy=True, extra_cols=bundle["extra_cols"])
    X = X.reindex(columns=bundle["feature_columns"], fill_value=0)
    raw = bundle["model"].predict_proba(X.to_numpy())[:, 1]
    return apply_calibrator(bundle["calibration_method"], bundle["calibrator"], raw)


def family_gaps(df, p):
    """Predicted minus actual make rate for each family."""
    t = pd.DataFrame({"family": families_of(df), "made": df["made"].to_numpy(), "p": p})
    t = t.groupby("family").agg(shots=("made", "size"), actual=("made", "mean"), predicted=("p", "mean"))
    return t["predicted"] - t["actual"]


def main():
    df = load_with_history(include_test=True)
    df = add_opponent_defense(add_shooter_skill(df, config.SKILL_K), config.DEFENSE_K)
    older = df[df["season"] == config.CALIBRATION_CHECK_SEASON].reset_index(drop=True)  # 2022-23
    newest = df[df["split"] == "test"].reset_index(drop=True)                            # 2023-24
    del df

    with open(config.FINAL_MODEL_PATH, "rb") as f:
        bundles = pickle.load(f)

    rows, gap_tables, corrections = [], [], {}
    for name, bundle in bundles.items():
        p_older = bundle_predict(bundle, older)
        p_newest = bundle_predict(bundle, newest)

        # the check: learned on 2022-23, scored on 2023-24
        p_fixed = apply_correction(fit_correction(p_older, older), p_newest, newest)
        diff, low, high = bootstrap_log_loss_diff(newest["made"], p_fixed, p_newest, newest["game_key"],
                                                  n_boot=config.N_BOOTSTRAP)
        rows.append({"model": name,
                     "log_loss_before": shot_log_loss(newest["made"], p_newest).mean(),
                     "log_loss_after": shot_log_loss(newest["made"], p_fixed).mean(),
                     "diff": diff, "ci_low": low, "ci_high": high,
                     "ece_before": expected_calibration_error(newest["made"], p_newest),
                     "ece_after": expected_calibration_error(newest["made"], p_fixed)})
        gap_tables.append(pd.DataFrame({"model": name, "gap_before": family_gaps(newest, p_newest),
                                        "gap_after": family_gaps(newest, p_fixed)}))

        # what the app uses: learned on the newest season
        corrections[name] = fit_correction(p_newest, newest)

    check = pd.DataFrame(rows)
    gaps = pd.concat(gap_tables).reset_index()
    check.to_csv(os.path.join(config.RESULTS_DIR, "family_correction_check.csv"), index=False)
    gaps.to_csv(os.path.join(config.RESULTS_DIR, "family_correction_gaps.csv"), index=False)
    print("Learned on 2022-23, scored on 2023-24 (diff = after minus before, negative = better):")
    print(check.round(4).to_string(index=False))
    print("\nPredicted minus actual make rate, by family:")
    print(gaps.round(3).to_string(index=False))

    os.makedirs(config.APP_DATA_DIR, exist_ok=True)
    with open(CORRECTION_PATH, "wb") as f:
        pickle.dump(corrections, f)
    print("\nsaved the app's correction to", CORRECTION_PATH)


if __name__ == "__main__":
    main()
