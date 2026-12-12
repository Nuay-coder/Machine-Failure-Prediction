"""Train, evaluate, explain and export the AI4I failure model.

Run from the project root:  python src/pipeline.py
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEATURE_LABELS, FEATURES, ROOT, TARGET, DataNotFoundError, load_dataset  # noqa: E402

SEED = 42
TEST_SIZE = 0.2
N_FOLDS = 5


def make_models(pos_weight: float) -> dict:
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=5000, random_state=SEED),
        ),
        "XGBoost": XGBClassifier(
            n_estimators=400,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            min_child_weight=1,
            scale_pos_weight=pos_weight,
            eval_metric="aucpr",
            random_state=SEED,
            n_jobs=-1,
        ),
    }


def pick_threshold(y_true, proba) -> float:
    """Threshold that maximises F1 (balance of catching failures vs false alarms)."""
    prec, rec, thr = precision_recall_curve(y_true, proba)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[np.argmax(f1)])


def metrics_at(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "PR-AUC": average_precision_score(y_true, proba),
        "ROC-AUC": roc_auc_score(y_true, proba),
        "Recall": recall_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Brier": brier_score_loss(y_true, proba),
        "threshold": threshold,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }


@dataclass
class ModelResults:
    table: pd.DataFrame          # test-set metrics per model
    cv: pd.DataFrame             # 5-fold PR-AUC per model on the full data
    thresholds: dict             # chosen on training data only
    fitted: dict                 # models refit on the training split
    X_test: pd.DataFrame
    y_test: pd.Series


def train_and_evaluate(df: pd.DataFrame) -> ModelResults:
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED
    )
    pos_weight = (y_tr == 0).sum() / (y_tr == 1).sum()
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)

    rows, cv_rows, thresholds, fitted = [], [], {}, {}
    for name, model in make_models(pos_weight).items():
        # Threshold from out-of-fold predictions on the TRAIN split (test set untouched).
        oof_tr = cross_val_predict(model, X_tr, y_tr, cv=skf, method="predict_proba")[:, 1]
        thresholds[name] = pick_threshold(y_tr, oof_tr)

        model.fit(X_tr, y_tr)
        fitted[name] = model
        proba_te = model.predict_proba(X_te)[:, 1]
        rows.append({"model": name, **metrics_at(y_te, proba_te, thresholds[name])})

        # Stability check: PR-AUC on each of 5 folds of the full dataset.
        for k, (a, b) in enumerate(skf.split(X, y)):
            m = make_models((y.iloc[a] == 0).sum() / (y.iloc[a] == 1).sum())[name]
            m.fit(X.iloc[a], y.iloc[a])
            cv_rows.append({"model": name, "fold": k,
                            "PR-AUC": average_precision_score(y.iloc[b], m.predict_proba(X.iloc[b])[:, 1])})

    return ModelResults(
        table=pd.DataFrame(rows).set_index("model"),
        cv=pd.DataFrame(cv_rows),
        thresholds=thresholds,
        fitted=fitted,
        X_test=X_te,
        y_test=y_te,
    )


def report_models(res: ModelResults) -> None:
    pd.set_option("display.width", 200)
    t = res.table
    print(f"Test set: {len(res.y_test)} units, {int(res.y_test.sum())} failures\n")
    print(t[["PR-AUC", "ROC-AUC", "Recall", "Precision", "Brier", "threshold"]].round(3).to_string())
    print("\nConfusion matrix on test set (at chosen threshold):")
    print(t[["TP", "FN", "FP", "TN"]].to_string())
    cv = res.cv.groupby("model")["PR-AUC"].agg(["mean", "std", "min", "max"]).round(3)
    print(f"\n{N_FOLDS}-fold PR-AUC on all 10,000 units:")
    print(cv.to_string())
    print(f"\nBaseline PR-AUC (random guess) = failure rate = {res.y_test.mean():.3f}")


# ---------------------------------------------------------------- SHAP (step 4)
TYPE_COLS = ["type_L", "type_M", "type_H"]
# The three one-hot type columns are reported as one driver, "Product type".
DRIVER_LABELS = {**{f: FEATURE_LABELS[f] for f in FEATURES if f not in TYPE_COLS},
                 "product_type": "Product type (L/M/H)"}
FIGURES = ROOT / "reports" / "figures"


def fit_final_model(df: pd.DataFrame) -> XGBClassifier:
    """XGBoost refit on all 10,000 units; used for explanations."""
    y = df[TARGET]
    model = make_models((y == 0).sum() / (y == 1).sum())["XGBoost"]
    return model.fit(df[FEATURES], y)


def oof_proba(df: pd.DataFrame) -> np.ndarray:
    """Out-of-fold risk score for every unit: no unit is scored by a model that saw it."""
    X, y = df[FEATURES], df[TARGET]
    out = np.zeros(len(df))
    for a, b in StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(X, y):
        m = make_models((y.iloc[a] == 0).sum() / (y.iloc[a] == 1).sum())["XGBoost"]
        out[b] = m.fit(X.iloc[a], y.iloc[a]).predict_proba(X.iloc[b])[:, 1]
    return out


def shap_frame(model: XGBClassifier, X: pd.DataFrame) -> pd.DataFrame:
    """Per-unit SHAP values (log-odds), with the type one-hots merged into one column."""
    sv = shap.TreeExplainer(model).shap_values(X)
    s = pd.DataFrame(sv, columns=X.columns, index=X.index)
    s["product_type"] = s[TYPE_COLS].sum(axis=1)
    return s.drop(columns=TYPE_COLS)


def shap_importance(s: pd.DataFrame) -> pd.DataFrame:
    imp = s.abs().mean().sort_values(ascending=False)
    out = pd.DataFrame({"feature": imp.index, "label": imp.index.map(DRIVER_LABELS),
                        "mean_abs_shap": imp.values.astype(float)})
    out["share_pct"] = 100 * out["mean_abs_shap"] / out["mean_abs_shap"].sum()
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def top_driver(s: pd.DataFrame) -> pd.Series:
    """The feature pushing each unit's risk UP the most."""
    return s.idxmax(axis=1).map(DRIVER_LABELS).rename("top_driver")


def plot_shap_importance(imp: pd.DataFrame, path: Path):
    """Save the SHAP bar chart and return the figure (shown inline in notebooks).

    Does not switch the matplotlib backend: doing so inside a notebook kernel
    stops every later figure from rendering.
    """
    import matplotlib.pyplot as plt

    d = imp.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    bars = ax.barh(d["label"], d["share_pct"], color="#257de0", height=0.6)
    for b, v in zip(bars, d["share_pct"]):
        ax.text(b.get_width() + 0.6, b.get_y() + b.get_height() / 2, f"{v:.0f}%",
                va="center", fontsize=9, color="#191919")
    ax.set_xlabel("Share of total impact on failure risk (mean |SHAP|)", color="#666666", fontsize=9)
    ax.set_title("What drives machine failure risk", loc="left", fontsize=12, color="#191919")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(axis="y", length=0, labelsize=9, colors="#191919")
    ax.tick_params(axis="x", colors="#666666", labelsize=8)
    ax.xaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True)
    ax.set_xlim(0, d["share_pct"].max() * 1.12)
    fig.text(0.01, 0.01, "AI4I 2020 synthetic dataset · XGBoost · SHAP TreeExplainer",
             fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return fig


def report_shap(df: pd.DataFrame, s: pd.DataFrame, imp: pd.DataFrame,
                risk: np.ndarray, threshold: float) -> None:
    print("\nSHAP importance (final XGBoost, all 10,000 units):")
    print(imp[["rank", "label", "mean_abs_shap", "share_pct"]].round(3).to_string(index=False))
    drv = top_driver(s)
    high = risk >= threshold
    print(f"\nHigh-risk units (out-of-fold risk ≥ {threshold:.3f}): {high.sum()}"
          f" of which actually failed: {int(df.loc[high, TARGET].sum())}")
    print("Top driver among high-risk units:")
    print(drv[high].value_counts().to_string())
    print("\nSanity check: most common top driver per actual failure type:")
    ft = df.loc[df[TARGET] == 1, "failure_type"]
    tab = pd.crosstab(ft, drv[df[TARGET] == 1])
    print(pd.DataFrame({"n": tab.sum(axis=1), "top driver": tab.idxmax(axis=1),
                        "share": (tab.max(axis=1) / tab.sum(axis=1) * 100).round(0)}).to_string())


# ------------------------------------------------------- Tableau export (step 5)
TABLEAU = ROOT / "outputs" / "tableau"
MEDIUM_CUTOFF = 0.20  # below this, observed failure rate is ~0.5% (vs 3.4% overall)
TYPE_NAMES = {"L": "L (low quality)", "M": "M (medium quality)", "H": "H (high quality)"}

DRIVER_EXPLANATIONS = {
    "tool_wear_min": "Older tools fail more; risk climbs sharply after ~200 min of use.",
    "rpm": "Low speed means less cooling airflow; combined with a small temperature gap it overheats.",
    "power_w": "Power = torque × speed. Too low or too high (outside ~3.5–9 kW) breaks the machine.",
    "strain_minNm": "A worn tool under high torque is overloaded and breaks (overstrain).",
    "torque_nm": "Higher torque loads the tool and drive more heavily.",
    "temp_diff_k": "A small gap between process and air temperature means heat cannot escape.",
    "air_temp_k": "Ambient temperature; matters mainly through the temperature gap.",
    "process_temp_k": "Process temperature; matters mainly through the temperature gap.",
    "product_type": "L-type products fail slightly more often than M and H.",
}


def risk_band(score: np.ndarray, high_cutoff: float) -> np.ndarray:
    return np.select([score >= high_cutoff, score >= MEDIUM_CUTOFF], ["High", "Medium"], "Low")


def build_machines(df, risk, s, high_cutoff) -> pd.DataFrame:
    out = pd.DataFrame({
        "unit_id": df["udi"],
        "product_id": df["product_id"],
        "product_type": df["type"].map(TYPE_NAMES),
        "air_temp_k": df["air_temp_k"],
        "process_temp_k": df["process_temp_k"],
        "temp_diff_k": df["temp_diff_k"].round(1),
        "rpm": df["rpm"],
        "torque_nm": df["torque_nm"],
        "power_w": df["power_w"].round(0).astype(int),
        "tool_wear_min": df["tool_wear_min"],
        "strain_minNm": df["strain_minNm"].round(0).astype(int),
        "failed": df[TARGET],
        "failure_type": df["failure_type"],
        "risk_score": risk.round(4),
        "risk_band": risk_band(risk, high_cutoff),
        "top_driver": top_driver(s).values,
    })
    # For Low-risk units the "largest push up" is noise (often every reading lowers risk),
    # so the watch list only names a driver where there is a real risk to explain.
    out.loc[out["risk_band"] == "Low", "top_driver"] = "No strong driver (low risk)"
    out["risk_rank"] = out["risk_score"].rank(ascending=False, method="first").astype(int)
    return out.sort_values("risk_rank")


def build_failure_rates(df) -> pd.DataFrame:
    tq = pd.cut(df["torque_nm"], range(0, 81, 10), right=False)
    wr = pd.cut(df["tool_wear_min"], range(0, 276, 25), right=False)
    g = df.assign(tq=tq, wr=wr).groupby(["tq", "wr"], observed=True)
    out = g.agg(units=(TARGET, "size"), failures=(TARGET, "sum")).reset_index()
    out["failure_rate"] = (out["failures"] / out["units"]).round(4)
    fails = df[df[TARGET] == 1].assign(tq=tq, wr=wr)
    dom = (fails.groupby(["tq", "wr"], observed=True)["failure_type"]
           .agg(lambda x: x.value_counts().index[0]).rename("dominant_failure_type"))
    out = out.merge(dom.reset_index(), on=["tq", "wr"], how="left")
    out["dominant_failure_type"] = out["dominant_failure_type"].fillna("No failures")
    out["torque_bin_start"] = out["tq"].map(lambda i: int(i.left))
    out["torque_bin"] = out["tq"].map(lambda i: f"{int(i.left)}–{int(i.right)} Nm")
    out["wear_bin_start"] = out["wr"].map(lambda i: int(i.left))
    out["wear_bin"] = out["wr"].map(lambda i: f"{int(i.left)}–{int(i.right)} min")
    out["low_sample"] = out["units"] < 30
    return out[["torque_bin", "torque_bin_start", "wear_bin", "wear_bin_start", "units",
                "failures", "failure_rate", "dominant_failure_type", "low_sample"]]


def build_tool_replacement(df) -> pd.DataFrame:
    """If tools were replaced at wear level T, which wear-related failures would not happen?

    Wear-related = tool-wear failure (TWF) or overstrain (OSF). Heat and power
    failures do not depend on tool wear, so they are not counted as avoidable.
    """
    wear_fail = (df[TARGET] == 1) & ((df["TWF"] == 1) | (df["OSF"] == 1))
    max_wear = df["tool_wear_min"].max()
    rows = []
    for t in range(0, int(max_wear) + 1, 10):
        above = df["tool_wear_min"] >= t
        rows.append({
            "replace_at_wear_min": t,
            "tool_life_used_pct": round(100 * t / max_wear, 1),
            "units_beyond_threshold": int(above.sum()),
            "wear_failures_avoided": int((wear_fail & above).sum()),
            "wear_failures_avoided_pct": round(100 * (wear_fail & above).sum() / wear_fail.sum(), 1),
            "failure_rate_above_pct": round(100 * df.loc[above, TARGET].mean(), 2) if above.any() else None,
            "failure_rate_below_pct": round(100 * df.loc[~above, TARGET].mean(), 2) if (~above).any() else None,
        })
    out = pd.DataFrame(rows)
    # Suggested point: the latest wear level with >= 80% of wear failures at or beyond it.
    ok = out[out["wear_failures_avoided_pct"] >= 80]
    out["recommended"] = out["replace_at_wear_min"] == ok["replace_at_wear_min"].max()
    return out


def build_shap_csv(imp: pd.DataFrame) -> pd.DataFrame:
    out = imp.copy()
    out["explanation"] = out["feature"].map(DRIVER_EXPLANATIONS)
    out["mean_abs_shap"] = out["mean_abs_shap"].round(4)
    out["share_pct"] = out["share_pct"].round(1)
    return out[["rank", "feature", "label", "mean_abs_shap", "share_pct", "explanation"]]


def export_tableau(df, risk, s, imp, high_cutoff) -> dict:
    TABLEAU.mkdir(parents=True, exist_ok=True)
    tables = {
        "machines.csv": build_machines(df, risk, s, high_cutoff),
        "shap_importance.csv": build_shap_csv(imp),
        "failure_rates.csv": build_failure_rates(df),
        "tool_replacement.csv": build_tool_replacement(df),
    }
    for name, t in tables.items():
        t.to_csv(TABLEAU / name, index=False)

    m, fr = tables["machines.csv"], tables["failure_rates.csv"]
    assert len(m) == 10_000 and m["unit_id"].is_unique, "machines.csv must have 10,000 unique units"
    assert m["failed"].sum() == 339, "failure count must match raw data (339)"
    assert m["risk_score"].between(0, 1).all(), "risk scores must be in [0, 1]"
    assert fr["units"].sum() == 10_000 and fr["failures"].sum() == 339, "heatmap must cover every unit"
    assert not {"TWF", "HDF", "PWF", "OSF", "RNF"} & set(FEATURES), "leakage in features"
    return tables


def report_export(tables: dict, high_cutoff: float) -> None:
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print(f"\nSanity checks passed. Files in {TABLEAU}:")
    for name, t in tables.items():
        print(f"\n== {name}: {t.shape[0]} rows × {t.shape[1]} cols")
        print(t.head(4).to_string(index=False))
    m = tables["machines.csv"]
    print(f"\nRisk bands (High ≥ {high_cutoff:.3f}, Medium ≥ {MEDIUM_CUTOFF}):")
    print(m.groupby("risk_band")["failed"].agg(units="size", failed="sum", rate="mean")
          .reindex(["High", "Medium", "Low"]).assign(rate=lambda d: (d.rate * 100).round(1)).to_string())
    tr = tables["tool_replacement.csv"]
    print("\nTool replacement trade-off (170–250 min):")
    print(tr[tr["replace_at_wear_min"].between(170, 250)].to_string(index=False))


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")  # script mode only: no display needed

    try:
        data = load_dataset()
    except DataNotFoundError as e:
        sys.exit(f"Error: {e}")
    results = train_and_evaluate(data)
    report_models(results)

    final = fit_final_model(data)
    risk = oof_proba(data)
    shap_vals = shap_frame(final, data[FEATURES])
    importance = shap_importance(shap_vals)
    plot_shap_importance(importance, FIGURES / "shap_importance.png")
    report_shap(data, shap_vals, importance, risk, results.thresholds["XGBoost"])
    print(f"\nSaved {FIGURES / 'shap_importance.png'}")

    tables = export_tableau(data, risk, shap_vals, importance, results.thresholds["XGBoost"])
    report_export(tables, results.thresholds["XGBoost"])
