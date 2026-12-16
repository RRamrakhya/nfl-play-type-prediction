# Predicting NFL Play Type: Run or Pass

A machine-learning project that predicts whether an NFL play will be a **Run** or a **Pass** from game-situation features such as down, distance to go, field position, teams and score differential. The goal is to support play-calling strategy and game-management analysis.

## Table of contents
[At a glance](#at-a-glance) · [Problem](#problem) · [Data](#data) · [Approach](#approach) · [Results](#results) · [How to read the results](#how-to-read-the-results) · [Repository structure](#repository-structure) · [Run it](#run-it) · [Limitations](#limitations-and-next-steps) · [Glossary](#glossary)

## At a glance
| | |
|---|---|
| **Task** | Binary classification: Run vs Pass |
| **Data** | Training set 33,957 rows × 18 columns; test set 1,643 rows × 18 columns |
| **Models** | Random Forest and Gradient Boosting |
| **Best model** | Gradient Boosting: **68.18%** accuracy on training data, **67.64%** on test data |
| **Tools** | Python, pandas, NumPy, scikit-learn, XGBoost, Bayesian optimisation, matplotlib, seaborn, plotly |

## Problem
Coaches and analysts want to know how predictable a team's next play is from the game situation, which helps both offence (avoid being predictable) and defence (anticipate the play). The question: **given the situation, how accurately can a model tell run from pass, and which factors matter most?**

## Data
Play-level records with 18 columns, including down, yards to go, yard line, offensive and defensive team, score differential and time remaining. The datasets are **not redistributed**; see `data/README.md` for the expected file names.

## Approach
1. **Cleaning.** Missing values handled, irrelevant columns removed, outliers **capped with the IQR method**.
2. **Exploratory analysis.** Distributions and relationships between situation features and play type.
3. **Feature engineering.** New features: **Yards to Goal**, **Red Zone** (within 20 yards of the goal line), **Field Position Factor**, **Time Remaining**.
4. **Encoding.** Label encoding of categorical variables (play type, offensive team, defensive team).
5. **Models.** **Random Forest** and **Gradient Boosting** (XGBoost), with hyperparameters tuned by **Bayesian optimisation**.
6. **Evaluation.** Accuracy, precision, recall and F1-score for both classes.

## Results
| Model | Train accuracy | Test accuracy |
|---|---|---|
| Random Forest | lower than Gradient Boosting on all reported metrics | lower than Gradient Boosting |
| **Gradient Boosting** | **68.18%** | **67.64%** |

The train/test gap is only about half a point, so the model is not badly overfitted.

**Most important features (Gradient Boosting)**
| Feature | Importance / effect |
|---|---|
| `TO GO` (yards to a first down) | **25.5%** |
| `DOWN` | **13.09%** |
| Time remaining | Less time remaining → more likely a pass |
| Red zone | Plays inside the 20-yard line tend to favour runs |

**Class imbalance.** The model predicts **Pass** plays somewhat worse than **Run** plays.

## How to read the results
- **~68% accuracy needs a baseline.** In football, play type is only moderately predictable from situation alone. To judge value, compare against the share of the majority class (always guessing the more common play) and against a simple model such as logistic regression.
- **Accuracy alone hides the imbalance problem.** Per-class precision and recall (reported in the notebook) matter for the weaker class; consider precision-recall curves or class weighting.
- **Label encoding teams** assigns arbitrary numeric order to team names. Tree-based models cope with this, but target or one-hot encoding is cleaner and avoids spurious ordering.
- **Feature importance is not causation.** "To go" matters because it reflects the coaching logic of the situation, not because changing it would change the outcome.

## Repository structure
```
├── notebooks/nfl_play_type_prediction.ipynb         # cleaning, EDA, features, Random Forest, Gradient Boosting, evaluation
├── reports/nfl_play_type_prediction_report.docx     # full written report
├── data/README.md                                   # where to place the (non-redistributed) datasets
├── tests/test_repo_integrity.py
├── requirements.txt
└── .github/workflows/ci.yml
```
Links: [notebook](notebooks/nfl_play_type_prediction.ipynb) · [report](reports/nfl_play_type_prediction_report.docx)

## Run it
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# place the datasets as described in data/README.md, then:
jupyter notebook notebooks/nfl_play_type_prediction.ipynb
```
Integrity checks (no ML libraries needed): `python -m unittest discover -s tests -t . -v`

## Limitations and next steps
- Add a majority-class baseline and a logistic-regression baseline for context.
- Address imbalance (class weights, threshold tuning) and report precision-recall by class.
- Replace label encoding of teams with target or one-hot encoding; add game-context features (previous play, drive number, weather).
- Use time-aware validation (train on earlier games, test on later ones) to avoid leakage across plays from the same game.

## Glossary
**Down / To go:** the attempt number and the yards needed for a first down. **Red zone:** the area within 20 yards of the opponent's goal line. **Random Forest:** an ensemble of decision trees. **Gradient Boosting:** trees built sequentially to fix earlier errors. **IQR capping:** limiting extreme values to a range based on the interquartile range. **Bayesian optimisation:** efficient hyperparameter search. **Class imbalance:** unequal numbers of examples per class.

## License and attribution
Copyright © 2026 Kareena Ramrakhya. All rights reserved; see `LICENSE`. Published for portfolio review. Datasets are not redistributed. Security contact: see `SECURITY.md`.
