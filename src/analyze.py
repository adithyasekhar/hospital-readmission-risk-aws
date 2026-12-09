"""EDA, explainability (SHAP) and fairness audit. Run after train.py.

    python src/analyze.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from fairlearn.metrics import MetricFrame, selection_rate, true_positive_rate  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from features import TARGET, clean  # noqa: E402

FIG = Path("figures"); FIG.mkdir(exist_ok=True)
REP = Path("reports")
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10})
BLUE, ORANGE, GREY = "#2563eb", "#ea580c", "#9ca3af"


def save(name: str) -> None:
    plt.tight_layout(); plt.savefig(FIG / name, bbox_inches="tight"); plt.close()


def eda(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    r = df.groupby("number_inpatient")[TARGET].agg(["mean", "size"])
    r = r[r["size"] >= 100]
    axes[0].bar(r.index.astype(str), r["mean"] * 100, color=BLUE)
    axes[0].set(title="Prior inpatient visits drive risk", xlabel="Inpatient visits in prior year", ylabel="30-day readmission %")
    a = df.groupby("age")[TARGET].mean() * 100
    axes[1].bar([s.strip("[)") for s in a.index], a.values, color=BLUE)
    axes[1].set(title="Readmission rate by age band", xlabel="Age", ylabel="%"); axes[1].tick_params(axis="x", rotation=45)
    d = df.groupby("diag_1_group")[TARGET].mean().sort_values() * 100
    axes[2].barh(d.index, d.values, color=BLUE)
    axes[2].set(title="By primary diagnosis", xlabel="30-day readmission %")
    save("eda_risk_factors.png")


def curves(pred: pd.DataFrame, metrics: dict) -> None:
    y = pred[TARGET]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for col, name, c in [("p_xgb", "XGBoost", BLUE), ("p_lr", "Logistic regression", ORANGE)]:
        key = "xgboost" if col == "p_xgb" else "logistic_regression"
        fpr, tpr, _ = roc_curve(y, pred[col])
        axes[0].plot(fpr, tpr, color=c, label=f"{name} (AUC {metrics[key]['roc_auc']:.3f})")
        prec, rec, _ = precision_recall_curve(y, pred[col])
        axes[1].plot(rec, prec, color=c, label=f"{name} (AP {metrics[key]['pr_auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color=GREY); axes[0].set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate"); axes[0].legend(frameon=False)
    axes[1].axhline(y.mean(), ls="--", color=GREY, label=f"Base rate {y.mean():.3f}")
    axes[1].set(title="Precision-recall curve", xlabel="Recall", ylabel="Precision"); axes[1].legend(frameon=False)
    frac, mean_p = calibration_curve(y, pred["p_xgb"], n_bins=10, strategy="quantile")
    axes[2].plot(mean_p, frac, "o-", color=BLUE, label="XGBoost")
    lim = max(mean_p.max(), frac.max()) * 1.05
    axes[2].plot([0, lim], [0, lim], "--", color=GREY, label="Perfect calibration")
    axes[2].set(title="Calibration (deciles)", xlabel="Predicted probability", ylabel="Observed rate"); axes[2].legend(frameon=False)
    save("model_performance.png")

    # Capacity curve: share of readmissions caught vs share of patients contacted
    order = np.argsort(-pred["p_xgb"].to_numpy())
    caught = np.cumsum(y.to_numpy()[order]) / y.sum()
    x = np.arange(1, len(y) + 1) / len(y)
    plt.figure(figsize=(5.5, 4))
    plt.plot(x * 100, caught * 100, color=BLUE, label="Model-ranked outreach")
    plt.plot([0, 100], [0, 100], "--", color=GREY, label="Random outreach")
    for row in metrics["capacity_xgboost"]:
        if row["outreach_pct"] in (10, 20):
            plt.scatter(row["outreach_pct"], row["recall"] * 100, color=ORANGE, zorder=3)
            plt.annotate(f"{row['outreach_pct']}% contacted -> {row['recall'] * 100:.0f}% caught",
                         (row["outreach_pct"], row["recall"] * 100), xytext=(8, -14), textcoords="offset points")
    plt.xlabel("% of patients contacted (highest risk first)"); plt.ylabel("% of 30-day readmissions caught")
    plt.title("Care-team capacity curve"); plt.legend(frameon=False, loc="lower right")
    save("capacity_curve.png")


def explain(model_bundle: dict, sample: pd.DataFrame) -> list[dict]:
    pipe = model_bundle["pipeline"]
    pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    X = pre.transform(sample)
    names = [n.replace("num__", "").replace("cat__", "") for n in pre.get_feature_names_out()]
    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(X)
    shap.summary_plot(sv, pd.DataFrame(X, columns=names), max_display=15, show=False, plot_size=(8, 6))
    plt.title("What drives predicted readmission risk (SHAP)")
    save("shap_summary.png")
    imp = pd.Series(np.abs(sv).mean(0), index=names).sort_values(ascending=False)
    return [{"feature": k, "mean_abs_shap": round(float(v), 4)} for k, v in imp.head(15).items()]


def fairness(pred: pd.DataFrame, threshold: float) -> dict:
    y, yhat = pred[TARGET], (pred["p_xgb"] >= threshold).astype(int)
    out = {}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, attr in zip(axes, ["race", "gender", "age"]):
        groups = pred[attr]
        if attr == "age":  # coarser bands for stable estimates
            groups = groups.map(lambda s: "<50" if int(s[1:].split("-")[0]) < 50 else ("50-69" if int(s[1:].split("-")[0]) < 70 else "70+"))
        counts = groups.value_counts()
        keep = counts[counts >= 300].index
        m = groups.isin(keep)
        mf = MetricFrame(metrics={"selection_rate": selection_rate, "recall": true_positive_rate,
                                  "base_rate": lambda yt, yp: yt.mean()},
                         y_true=y[m], y_pred=yhat[m], sensitive_features=groups[m])
        g = mf.by_group
        if attr == "age":
            g = g.reindex(["<50", "50-69", "70+"])
        out[attr] = {
            "by_group": g.round(4).assign(n=counts[keep]).to_dict(orient="index"),
            "recall_gap": round(float(g["recall"].max() - g["recall"].min()), 4),
            "selection_rate_ratio": round(float(g["selection_rate"].min() / g["selection_rate"].max()), 4),
        }
        idx = np.arange(len(g))
        ax.bar(idx - 0.2, g["recall"] * 100, 0.4, color=BLUE, label="Recall (readmissions caught)")
        ax.bar(idx + 0.2, g["selection_rate"] * 100, 0.4, color=ORANGE, label="Flagged for outreach")
        ax.set_xticks(idx, g.index, rotation=30); ax.set_title(f"By {attr}"); ax.set_ylabel("%")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Fairness audit at the 20%-outreach threshold (race and gender are not model inputs)", y=1.03)
    save("fairness_audit.png")
    return out


def main() -> None:
    metrics = json.loads((REP / "metrics.json").read_text())
    pred = pd.read_csv(REP / "test_predictions.csv")
    raw = pd.read_csv("../../data/uci/diabetic_data.csv", low_memory=False)
    bundle = joblib.load("model/model.joblib")
    df = clean(raw, bundle["specialties"])
    eda(df)
    curves(pred, metrics)
    top = explain(bundle, df.sample(3000, random_state=0))
    thr = next(r["threshold"] for r in metrics["capacity_xgboost"] if r["outreach_pct"] == 20)
    fair = fairness(pred, thr)
    (REP / "explainability_fairness.json").write_text(json.dumps({"top_features": top, "fairness": fair}, indent=2))
    print(json.dumps({"top_features": top[:8], "fairness_gaps": {k: {kk: v[kk] for kk in ("recall_gap", "selection_rate_ratio")} for k, v in fair.items()}}, indent=2))


if __name__ == "__main__":
    main()
