# Machine Failure Prediction (AI4I 2020)

Can a unit's current sensor readings show that it is likely to fail? This project trains an **XGBoost** classifier on temperature, speed, torque and tool-wear readings, explains its predictions with **SHAP**, and turns the results into a **Tableau** dashboard for people who don't work with models: which units to inspect first, and when to replace the tool.

**Dashboard:** [Machine Failure Risk on Tableau Public](https://public.tableau.com/shared/2YWWT9QTX)

<a href="https://public.tableau.com/shared/2YWWT9QTX"><img width="560" alt="Machine Failure Risk dashboard" src="https://github.com/user-attachments/assets/d628ae7d-ae83-496b-ba16-5eaaaac55407" /></a>

## Highlights

- **PR-AUC 0.89 on 2,000 held-out units.** Of 68 test failures the model flags 55, with 4 false alarms among 1,932 healthy units.
- **No leakage.** The failure-mode columns (which reveal the answer) are never used as inputs, the alert threshold is chosen on training data only, and every score shown on the dashboard is out-of-fold.
- **Explanations agree with the failure causes.** For each failed unit, the factor SHAP ranks highest matches the recorded failure type in 100% of power failures, 99% of overstrain and 93% of tool-wear failures.
- **Results stated as decisions.** The dashboard gives a tool-replacement point, a torque × wear danger zone and a ranked watch list instead of model metrics.

## How it works

1. `src/features.py` loads the data and adds three features that combine readings: temperature gap (process − air), mechanical power (torque × speed) and strain (tool wear × torque).
2. `src/pipeline.py` compares Logistic Regression with XGBoost on a stratified 80/20 split, weighting failures up because only 3.4% of units fail.
3. Each unit gets an out-of-fold risk score and a band: **High** (at or above the alert threshold), **Medium** (≥ 0.20) or **Low**.
4. SHAP ranks the inputs and names the main reason behind each High/Medium unit.
5. The results are exported as four CSVs in `outputs/tableau/` for the dashboard.

## Results

Test set: 2,000 units (68 failures), never seen during training.

| Metric | Logistic Regression | XGBoost |
|---|---|---|
| PR-AUC | 0.43 | **0.89** |
| ROC-AUC | 0.94 | **0.98** |
| Recall (failures caught) | 37% | **81%** |
| Precision (alerts that are real) | 53% | **93%** |
| 5-fold PR-AUC (all 10,000 units) | 0.45 ± 0.05 | **0.87 ± 0.02** |

<img src="reports/figures/confusion_matrix.png" width="620" alt="Confusion matrices on the test set">

PR-AUC is the main metric because failures are rare. A random guess scores 0.03. Logistic Regression does poorly because failures follow combined conditions (for example, low speed *and* a small temperature gap) that a linear model can't represent.

## What the data shows

- **Tool replacement:** 92% of wear-related failures (tool wear and overstrain, 141 units) happened on tools worn **190 minutes** or more, which is 75% of the longest tool life in the data. Counting from 210 minutes, the share drops to 47%. This makes about 190 minutes a replacement point worth testing.
- **Danger zone:** units with torque above 50 Nm and a tool worn 200 minutes or more failed 41–100% of the time, compared with 0–2% at 20–50 Nm and under 200 minutes.

  <img src="reports/figures/danger_zone_heatmap.png" width="720" alt="Failure rate by torque and tool wear">

- **Power:** failures rise sharply below about 3.5 kW and above about 9 kW.
- **Watch list:** the 528 High and Medium units (5% of all units) include 293 of the 339 failures (86%).

These figures describe this dataset. They are not targets for a real production line.

## Data

[Predictive Maintenance Dataset (AI4I 2020)](https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020) by Stephan Matzka: 10,000 units, 339 failures (3.39%), no missing values. Save the CSV as `data/raw/ai4i2020.csv`.

Label choices (see `src/features.py`):
- 9 failed units have no failure type → **Unknown**.
- 18 units flagged "random failure" are recorded as not failed → kept as **No failure**.
- 24 units with several failure types → **Multiple**.

## Quickstart

Tested on macOS (Apple Silicon) with Python 3.13.

```bash
git clone https://github.com/Nuay-coder/Machine-Failure-Prediction.git
cd Machine-Failure-Prediction
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/pipeline.py                 # trains, evaluates, writes outputs/tableau/*.csv (~15 s)
jupyter notebook notebooks/01_analysis.ipynb
```

## Project structure

| Path | Purpose |
|---|---|
| `src/features.py` | Loading, feature engineering, failure-type labels |
| `src/pipeline.py` | Training, evaluation, SHAP, CSV export (with sanity checks) |
| `notebooks/01_analysis.ipynb` | The full analysis, step by step |
| `outputs/tableau/` | `machines.csv`, `shap_importance.csv`, `failure_rates.csv`, `tool_replacement.csv` |
| `reports/figures/` | Figures used in the notebook and README |

## Limitations

- **The data is synthetic.** Failures were generated from fixed rules, and the engineered features closely mirror those rules. Real sensor data would be noisier and the scores lower.
- **One reading per unit.** The model classifies a snapshot. It does not estimate remaining useful life or how soon a failure will happen.
- **Risk scores are not probabilities.** Weighting failures up inflates the scores, which is why the dashboard uses bands instead of percentages.
- Some heatmap cells contain only 1–3 units; they are marked `*` and should be read with caution.

## Credits

- **Dataset:** [Predictive Maintenance Dataset (AI4I 2020)](https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020) by Stephan Matzka, described in S. Matzka, "Explainable Artificial Intelligence for Predictive Maintenance Applications," *2020 Third International Conference on Artificial Intelligence for Industries (AI4I)*, pp. 69–74, [doi:10.1109/AI4I49448.2020.00023](https://doi.org/10.1109/AI4I49448.2020.00023).
- **Libraries:** [XGBoost](https://xgboost.ai), [SHAP](https://github.com/shap/shap), [scikit-learn](https://scikit-learn.org), [pandas](https://pandas.pydata.org) and [Matplotlib](https://matplotlib.org).
- **Dashboard:** built with [Tableau Public](https://public.tableau.com).

## License

The code in this repository is released under the [MIT License](LICENSE). The dataset is not covered by this license; see its [Kaggle page](https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020) for its terms.
