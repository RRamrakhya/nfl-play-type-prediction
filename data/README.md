# Data

The real datasets are **not included** in this repository. The source was not recorded with the files, so check its terms before redistributing.

## Expected files

| File | Contents |
|---|---|
| `data/Training_Data.xlsx` | 2023 NFL regular season, weeks 1-18: 33,957 plays × 18 columns, 32 teams |
| `data/Test_Data.xlsx` | 2023-24 playoffs, weeks 19-22: 1,643 plays × 27 columns, 14 teams |

Columns used by the notebook (names contain line breaks in the Excel files): `DATE`, `WEEK#`, `PLAY-ID`, `DRIVE-ID`, `QUARTER`, `REMAINING TIME IN THE QUARTER (mm:ss)`, `DOWN`, `TO GO`, `YARD LINE 0-100` (**yards to the opponent's end zone**), `OFFENSIVE TEAM`, `DEFENSIVE TEAM`, offensive team venue (Home/Road), road and home accumulated scores, score differential, and the target `Play_Type` (Pass 58% / Run 42% in training).

Also present but excluded because they describe the outcome of the play: `POINTS SCORED BY EITHER TEAM`, `YARDS GAINED`, and in the test file the pass outcome, pass length and location, air yards, yards after catch, run location and touchdown columns, plus `ROAD TEAM` / `HOME TEAM`.

## Synthetic stand-ins

```bash
python data/make_synthetic_data.py                    # 6,000 / 800 rows -> data/synthetic_train.csv, synthetic_test.csv
python data/make_synthetic_data.py --train-rows 33957 --test-rows 1643 --seed 1
```

Same column names as the real files. Situation variables are drawn from simple distributions, and the label comes from a logistic model whose coefficients were fitted on the real training file; no real row is stored. Games are not coherent (scores and plays are independent across rows). The notebook uses synthetic data automatically when the real files are absent, so its numbers will differ from the README.
