# The six kinds of shot used in the shot-selection analysis.
import pandas as pd

from nba_shots.shot_selection import shot_category


def test_shot_categories():
    shots = pd.DataFrame({
        "basic_zone": ["Restricted Area", "In The Paint (Non-RA)", "Mid-Range", "Mid-Range",
                       "Left Corner 3", "Above the Break 3"],
        "action_type": ["Layup Shot", "Floating Jump shot", "Pullup Jump shot", "Jump Shot",
                        "Jump Shot", "Step Back Jump shot"],
    })
    assert list(shot_category(shots)) == ["rim", "paint (not rim)", "mid-range, off the dribble",
                                          "mid-range, other", "corner 3", "above-the-break 3"]
