"""Feature whitelists. Models may only read columns listed here.

E1 = H + T + C            (9 columns)
E2 = E1 + previous-hour weather (14)
E3 = E1 + target-hour weather   (14, after-the-fact information, not deployable)
"""
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

H = ["lag_1", "lag_24", "lag_168"]
T = ["hour_sin", "hour_cos", "weekday_sin", "weekday_cos"]
C = ["holiday_yes", "holiday_no"]
W_PREV = ["temp_prev", "humidity_prev", "wind_prev", "rain_prev", "snow_prev"]
W_NOW = ["temp_now", "humidity_now", "wind_now", "rain_now", "snow_now"]
SEASONS = ["season_winter", "season_spring", "season_summer", "season_autumn"]

SCENARIOS = {
    "E1": H + T + C,
    "E2": H + T + C + W_PREV,
    "E3": H + T + C + W_NOW,
}

# X4 ablations, all built on E2 and sharing the Full-E2 sample set
ABLATIONS = {
    "Full E2": SCENARIOS["E2"],
    "-H": T + C + W_PREV,
    "-T": H + C + W_PREV,
    "-C": H + T + W_PREV,
    "-W": H + T + C,
    "+Seasons": SCENARIOS["E2"] + SEASONS,
}

# columns that are standardized (fit on the training rows of each fit only)
SCALED = set(H + W_PREV + W_NOW)
FORBIDDEN = {"y", "Functioning", "split", "eligible", "timestamp", "Seasons",
             "Holiday", "Date", "month"} | set(W_NOW)


def check_whitelist(cols, allow_target_weather=False):
    bad = set(cols) & FORBIDDEN
    if allow_target_weather:
        bad -= set(W_NOW)
    assert not bad, f"forbidden columns in X: {bad}"


def preprocessor(cols):
    """Standardize lag and weather columns; pass sin/cos and one-hot through."""
    scaled = [c for c in cols if c in SCALED]
    passed = [c for c in cols if c not in SCALED]
    return ColumnTransformer([("scale", StandardScaler(), scaled),
                              ("pass", "passthrough", passed)])


for name, cols in SCENARIOS.items():
    check_whitelist(cols, allow_target_weather=(name == "E3"))
for name, cols in ABLATIONS.items():
    check_whitelist(cols)
assert [len(SCENARIOS[k]) for k in ("E1", "E2", "E3")] == [9, 14, 14]
