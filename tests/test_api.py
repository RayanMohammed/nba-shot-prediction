# The backend, tested with tiny made-up models and lookup files (no real data or saved model needed).
import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_models import fake_shots

from app.api import FAMILY_EXAMPLES, create_app
from nba_shots.features import shot_family
from nba_shots.final_test import fit_final_model
from nba_shots.models import DEFENSE_COLUMNS, SKILL_COLUMNS

SKILLS = {"rim": 0.05, "two": 0.02, "three": 0.04}
SHOTS = {"rim": 3000, "two": 4000, "three": 8000}


@pytest.fixture(scope="module")
def client():
    """A test client for an app built from two tiny trained models (made once for all tests here)."""
    rng = np.random.default_rng(8)
    extra = {"shooter_skill": lambda d: rng.normal(0, 0.03, len(d)),
             "shooter_prior_shots": lambda d: rng.integers(0, 3000, len(d)),
             "opponent_defense": lambda d: rng.normal(0, 0.01, len(d)),
             "opponent_prior_shots": lambda d: rng.integers(0, 3000, len(d))}
    train = fake_shots(seed=0).assign(season="2021-22", **extra)
    calib = fake_shots(n_games=10, seed=3).assign(**extra)
    _, _, main = fit_final_model(train, calib, calib, None)
    _, _, both = fit_final_model(train, calib, calib, SKILL_COLUMNS + DEFENSE_COLUMNS)
    players = {"as_of": "2023-24", "players": [{"id": "p1", "name": "Test Shooter", "skill": SKILLS, "shots": SHOTS}]}
    teams = {"as_of": "2023-24", "teams": [{"id": "AAA", "name": "Test Team", "skill": SKILLS, "shots": SHOTS}]}
    spots = {"spots": {"dunk": ["-2,4", "0,4", "-2,6", "0,6"]}}  # dunks only right at the rim; other types anywhere
    return TestClient(create_app({"main": main, "+ both": both}, players, teams, spots))


def test_every_family_example_really_belongs_to_its_family():
    for family, example in FAMILY_EXAMPLES.items():
        assert shot_family(example) == family


def test_health_and_options(client):
    assert client.get("/health").json() == {"status": "ok", "models_loaded": True}
    options = client.get("/options").json()
    assert options["families"] == list(FAMILY_EXAMPLES)
    assert options["players"] == [{"id": "p1", "name": "Test Shooter"}]


def test_predict_without_shooter_uses_main_model(client):
    r = client.post("/predict", json={"x": 23, "y": 3, "family": "jumper"}).json()
    assert r["model"] == "main"
    assert 0 < r["probability"] < 1
    assert r["probability"] == r["average_player_probability"]
    assert r["points"] == 3 and r["zone"] == "Left Corner 3"


def test_predict_with_shooter_uses_full_model(client):
    r = client.post("/predict", json={"x": 0, "y": 6, "family": "layup", "shooter_id": "p1", "opponent": "AAA"}).json()
    assert r["model"] == "+ both"
    assert r["points"] == 2 and r["zone"] == "Restricted Area"


def test_bad_inputs_are_rejected(client):
    assert client.post("/predict", json={"x": 0, "y": 6, "family": "skyhook"}).status_code == 400
    assert client.post("/predict", json={"x": 0, "y": 6, "family": "layup", "shooter_id": "nobody"}).status_code == 400
    assert client.post("/predict", json={"x": 99, "y": 6, "family": "layup"}).status_code == 422  # off the court


def test_heatmap_covers_the_scoring_area(client):
    cells = client.post("/heatmap", json={"family": "jumper"}).json()["cells"]
    assert len(cells) == 51 * 36 - 11 * 4  # every whole-foot spot except the 11 x 4 behind the backboard
    assert all(0 < c["p"] < 1 for c in cells)


def test_shot_types_only_allowed_where_they_happen(client):
    far = client.post("/predict", json={"x": 0, "y": 40, "family": "dunk"}).json()
    assert far["rare_spot"] is True and far["probability"] is None
    close = client.post("/predict", json={"x": 0.5, "y": 5.5, "family": "dunk"}).json()  # square "0,4"
    assert close["rare_spot"] is False and 0 < close["probability"] < 1
    cells = client.post("/heatmap", json={"family": "dunk"}).json()["cells"]
    assert {(c["x"], c["y"]) for c in cells} == {(x, y) for x in [-2, -1, 0, 1] for y in [4, 5, 6, 7]}


def test_shooter_evidence_is_reported(client):
    r = client.post("/predict", json={"x": 0, "y": 31, "family": "jumper", "shooter_id": "p1"}).json()
    assert r["shot_category"] == "three" and r["shooter_shots"] == SHOTS["three"]
    assert client.post("/predict", json={"x": 0, "y": 28}).json()["shooter_shots"] is None


def test_no_shots_from_behind_the_backboard(client):
    r = client.post("/predict", json={"x": 0, "y": 1, "family": "dunk"}).json()
    assert r["behind_board"] is True and r["probability"] is None
    corner = client.post("/predict", json={"x": 23, "y": 1, "family": "jumper"}).json()  # baseline corner three is fine
    assert corner["behind_board"] is False and 0 < corner["probability"] < 1
    cells = client.post("/heatmap", json={"family": "jumper"}).json()["cells"]
    assert not any(c["y"] < 3.5 and abs(c["x"]) < 6 for c in cells)


def test_app_without_model_files_says_so():
    c = TestClient(create_app())
    assert c.get("/health").json()["models_loaded"] is False
    assert c.post("/predict", json={"x": 0, "y": 6}).status_code == 503
