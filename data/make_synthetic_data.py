"""Generate SYNTHETIC stand-ins for the NFL training and test files.

The real files (not redistributed) are 2023 regular-season plays (training, weeks 1-18,
33,957 rows, 18 columns) and 2023-24 playoff plays (test, weeks 19-22, 1,643 rows, 27
columns).  This script produces files with the same column names, so the notebook runs
unchanged, but every value is random:

* down / distance / field position / clock are drawn from simple distributions,
* the run-vs-pass label comes from a logistic model whose coefficients were fitted on the
  original training file (down, yards to go, red zone, score differential from the
  offense's point of view, quarter, clock).

Games are not coherent (scores and plays are independent across rows), and the real
data's structure (drives, team tendencies) is absent.  Use it to run the notebook end to
end, not to draw conclusions.

    python data/make_synthetic_data.py             # 6,000 / 800 rows -> data/synthetic_*.csv
    python data/make_synthetic_data.py --train-rows 33957 --test-rows 1643 --seed 1
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TEAMS = ["ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE", "DAL", "DEN", "DET", "GB", "HOU", "IND", "JAX", "KC",
         "LA", "LAC", "LV", "MIA", "MIN", "NE", "NO", "NYG", "NYJ", "PHI", "PIT", "SEA", "SF", "TB", "TEN", "WAS"]
PLAYOFF_TEAMS = ["BAL", "BUF", "CLE", "DAL", "DET", "GB", "HOU", "KC", "LA", "MIA", "PHI", "PIT", "SF", "TB"]

C_VENUE = "OFFENSIVE \nTEAM VENUE \nRoad,\nHome,\nNeutral"
C_POINTS = "POINTS SCORED\nBY EITHER TEAM"
C_DIFF = "SCORE\nDIFFERENTIAL\n(Home Team's Score) \n-\n(Road Team's Score)"
TRAIN_COLUMNS = ["DATE", "WEEK#", "PLAY-ID", "DRIVE-ID", "QUARTER", "REMAINING TIME IN THE QUARTER (mm:ss)", "DOWN",
                 "TO GO", "YARD LINE 0-100", "OFFENSIVE TEAM", "DEFENSIVE TEAM", C_VENUE, C_POINTS,
                 "ROAD TEAM'S ACCUMULATED SCORE", "HOME TEAM'S ACCUMULATED SCORE", C_DIFF, "Play_Type", "YARDS GAINED"]
TEST_EXTRA = ["PASS OUTCOME Complete,\nIncomplete,\nSack", "PASS LENGTH Short,\nDeep",
              "PASS LOCATION Left,\nMiddle,\nRight", "AIR YARDS", "YARDS AFTER CATCH \n(YAC)",
              "RUN LOCATION Left,\nMiddle,\nRight",
              "TOUCHDOWN Pass/Offensive TD,\nRush/Offensive TD,\nReturn/Defensive TD"]
TEST_COLUMNS = TRAIN_COLUMNS[:2] + ["ROAD TEAM", "HOME TEAM"] + TRAIN_COLUMNS[2:] + TEST_EXTRA


def _plays(n, teams, weeks, start_date, rng):
    week = rng.integers(weeks[0], weeks[1] + 1, n)
    quarter = rng.choice([1, 2, 3, 4], n, p=[0.27, 0.27, 0.23, 0.23])
    secs = rng.integers(0, 901, n)
    down = rng.choice([1, 2, 3, 4], n, p=[0.434, 0.331, 0.211, 0.024])
    to_go = np.where(down == 1, np.where(rng.random(n) < 0.9, 10, rng.integers(1, 21, n)),
                     np.clip(rng.geometric(0.12, n), 1, 30))
    yard_line = np.clip(rng.triangular(1, 75, 99, n).round(), 1, 99).astype(int)   # yards to the opponent end zone
    to_go = np.minimum(to_go, yard_line)
    off_idx = rng.integers(0, len(teams), n)
    def_idx = (off_idx + rng.integers(1, len(teams), n)) % len(teams)
    offense, defense = np.array(teams)[off_idx], np.array(teams)[def_idx]
    home = rng.random(n) < 0.5
    progress = ((quarter - 1) * 900 + (900 - secs)) / 3600
    road_pts, home_pts = rng.poisson(23 * progress), rng.poisson(23 * progress)
    diff = home_pts - road_pts
    off_diff = np.where(home, diff, -diff)
    logit = (-1.533 + 0.773 * (down == 2) + 1.83 * (down == 3) + 1.443 * (down == 4) + 0.148 * np.minimum(to_go, 20)
             - 0.165 * (yard_line <= 20) - 0.282 * np.clip(off_diff, -28, 28) / 10 - 0.002 * secs / 900)
    is_pass = rng.random(n) < 1 / (1 + np.exp(-logit))
    date = pd.to_datetime(start_date) + pd.to_timedelta((week - weeks[0]) * 7, unit="D")
    df = pd.DataFrame({
        "DATE": date.strftime("%Y-%m-%d"), "WEEK#": week, "PLAY-ID": np.arange(1, n + 1),
        "DRIVE-ID": rng.integers(1, 25, n), "QUARTER": quarter,
        "REMAINING TIME IN THE QUARTER (mm:ss)": [f"{s // 60}:{s % 60:02d}" for s in secs],
        "DOWN": down.astype(float), "TO GO": to_go, "YARD LINE 0-100": yard_line,
        "OFFENSIVE TEAM": offense, "DEFENSIVE TEAM": defense, C_VENUE: np.where(home, "Home", "Road"),
        C_POINTS: 0, "ROAD TEAM'S ACCUMULATED SCORE": road_pts, "HOME TEAM'S ACCUMULATED SCORE": home_pts,
        C_DIFF: diff, "Play_Type": np.where(is_pass, "Pass", "Run"),
        "YARDS GAINED": rng.integers(-5, 25, n).astype(float)})
    df.loc[rng.random(n) < 0.0036, "DOWN"] = np.nan   # the real files have ~0.3% missing downs
    df["ROAD TEAM"] = np.where(home, defense, offense)
    df["HOME TEAM"] = np.where(home, offense, defense)
    return df


def generate(n_train: int = 6000, n_test: int = 800, seed: int = 42):
    """Return (train_df, test_df) with the same column names as the original files."""
    rng = np.random.default_rng(seed)
    train = _plays(n_train, TEAMS, (1, 18), "2023-09-07", rng)[TRAIN_COLUMNS]
    test = _plays(n_test, PLAYOFF_TEAMS, (19, 22), "2024-01-13", rng)
    for col in TEST_EXTRA:
        test[col] = np.nan
    return train, test[TEST_COLUMNS]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-rows", type=int, default=6000)
    ap.add_argument("--test-rows", type=int, default=800)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", default=str(HERE))
    a = ap.parse_args()
    tr, te = generate(a.train_rows, a.test_rows, a.seed)
    out = Path(a.outdir)
    tr.to_csv(out / "synthetic_train.csv", index=False)
    te.to_csv(out / "synthetic_test.csv", index=False)
    print(f"wrote {out}/synthetic_train.csv ({len(tr)} rows) and synthetic_test.csv ({len(te)} rows) (SYNTHETIC)")
