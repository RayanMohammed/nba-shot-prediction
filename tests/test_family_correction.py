# The per-shot-type correction the app puts on top of the model.
import numpy as np
from test_models import fake_shots

from nba_shots.family_correction import apply_correction, fit_correction


def test_correction_fixes_a_shot_type_the_model_gets_wrong():
    shots = fake_shots(n_games=200, seed=4)
    layup = (shots["action_type"] == "Layup Shot").to_numpy()
    p = np.where(layup, 0.45, 0.35)  # truth: layups 0.60, jumpers 0.35 -> layups rated 15 points too low
    fixed = apply_correction(fit_correction(p, shots), p, shots)
    assert abs(fixed[layup].mean() - shots["made"][layup].mean()) < 0.01
    assert abs(fixed[~layup].mean() - shots["made"][~layup].mean()) < 0.01


def test_shot_types_without_a_correction_keep_the_model_probability():
    shots = fake_shots(seed=5)
    p = np.full(len(shots), 0.4)
    assert np.array_equal(apply_correction({}, p, shots), p)
