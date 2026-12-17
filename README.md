# Predicting NFL play type: run or pass

Given only what is known before the snap (down, distance, field position, quarter clock, score, teams), how well can a model predict whether the offense will **run** or **pass**? Random Forest and Gradient Boosting with Bayesian hyperparameter tuning, compared with two baselines, on 2023 regular-season plays (training) and 2023-24 playoff plays (test).

| | |
|---|---|
| **Task** | Binary classification: Run vs Pass |
| **Training data** | 2023 regular season, weeks 1-18: 33,957 plays × 18 columns (33,836 after dropping 121 rows with no down) |
| **Test data** | 2023-24 playoffs, weeks 19-22: 1,643 plays × 27 columns (1,638 after dropping 5); 14 teams |
| **Best model** | Gradient Boosting, 11 features: **68.6%** accuracy on the playoff test set |
| **Tools** | Python, pandas, scikit-learn, scikit-optimize (Bayesian search), matplotlib, seaborn |

## Results

| Model | Hold-out (20% of training file) | Playoff test set |
|---|---|---|
| Always predict Pass (majority class) | 58.1% | 60.2% |
| Logistic regression (7 situation features) | 63.2% | 64.5% |
| Random Forest (14 features) | 67.0% | 67.5% |
| Gradient Boosting (14 features) | 68.2% | 68.3% |
| **Gradient Boosting (11 features)** | **68.2%** | **68.6%** |

The tree models beat "always Pass" by about 7-10 points and beat a plain logistic regression by about 3-5. Gradient Boosting is ahead of Random Forest by about 1 point, which on ~1,600 test plays is within noise. **Run plays are the harder class**: on the test set Run has precision 0.61 / recall 0.59, Pass 0.73 / 0.75.

**Which features matter** (final model, test set): yards to go and down dominate, both by impurity importance (0.26 and 0.21) and by permutation importance (each costs about 7 points of accuracy when shuffled). Quarter clock, score differential and venue (home/road) come next. Descriptive findings from the training data: Pass share rises from 49% on 1st down to 76% on 3rd; inside the 20-yard line plays are more run-heavy (49% pass vs 60% elsewhere); teams pass slightly more when little time is left in the quarter. Importance describes what the model uses, not what causes coaching decisions.

## Approach

1. **Data.** Keep only columns known before the snap; outcome columns (yards gained, points scored, pass outcome, air yards, touchdown) are excluded because they would leak the label.
2. **Split.** Stratified 80/20 hold-out of the training file for model comparison; the playoff file is used once, at the end. Outlier caps (1.5 × IQR) and category codes are fitted on training data only.
3. **Features.** Quarter clock in seconds, distance to the nearest goal line, red zone (within 20 yards of the opponent's end zone), `yard_line / (to_go + 1)`; teams and venue label-encoded. The final model drops `home_score`, `yards_to_nearest_goal_line` and `red_zone`, the three least important features.
4. **Tuning.** Bayesian optimisation (`BayesSearchCV`, 20 iterations, 5-fold stratified CV). The stored best values are used by default; set `RUN_SEARCH = True` in the notebook to repeat the search.

## Limitations

- Label-encoded team codes impose an arbitrary order; one-hot or target encoding would be cleaner. Teams have low importance here.
- No game context (previous play, drive number, weather, personnel).
- The playoff test set covers only 14 teams and about 1,600 plays; small differences between models are not meaningful.
- Single splits and fixed seeds; no repeated runs.

## Repository

```
├── notebooks/nfl_play_type_prediction.ipynb        # full analysis with outputs
├── reports/nfl_play_type_prediction_report.pdf     # original written report (see note below)
├── data/                                           # see data/README.md
├── tests/test_synthetic_data.py
├── requirements.txt
└── .github/workflows/ci.yml
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt jupyterlab
jupyter lab notebooks/nfl_play_type_prediction.ipynb
```

The original data is not included. Without it, the notebook automatically uses **synthetic** files (see `data/README.md`), so it runs end to end but its numbers will differ. To use real data, put `Training_Data.xlsx` and `Test_Data.xlsx` in `data/`.

Tests: `python -m unittest discover -s tests -v`. CI also executes the notebook on synthetic data.

## Notes on this version

This is a corrected re-run, so some numbers differ from the original submission (Gradient Boosting: 68.18% hold-out and 67.64% on the test file). Changes, all in the notebook:

- **Run/Pass labels.** The original code assumed Run = 0, Pass = 1, but the encoder assigns alphabetically (Pass = 0, Run = 1). Class 0, with 58% of plays, is Pass; the data is 58% Pass / 42% Run, not "60% Run". The original plots, per-class reports and the statement "Pass is predicted worse than Run" were therefore inverted: **Run** is the harder class. The coding is now explicit.
- **Red zone.** `YARD LINE` counts yards to the opponent's end zone (goal-to-go plays have `to_go == yard_line`), so the original `red_zone = yard_line >= 80` flagged the offense's own end of the field. It is now `yard_line <= 20`.
- **Encoders and scaler were refitted on the test file**, so team codes in the test data did not match the training codes (the test file has 14 teams, the training file 32). Everything is now fitted on training data only. The standard scaler was dropped; tree models do not need it.
- **Undefined variable.** Two cells used `xgb_param_space`, which was never defined; the models are scikit-learn `GradientBoostingClassifier`, not XGBoost.
- **Parameters.** The original test evaluation mixed two parameter sets; it now uses the 11-feature search result throughout.
- **Added:** baselines, permutation importance, and the correct package (`scikit-optimize`, not `bayesian-optimization`) in `requirements.txt`.

The written report is the original submission and predates these fixes: it still has the inverted Run/Pass labelling (including "~60% Run and ~40% Pass") and the original figures.

Author: Kareena Ramrakhya · [github.com/RRamrakhya](https://github.com/RRamrakhya)
