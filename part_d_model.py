"""Fit churn models, check leakage and optimize contact thresholds in INR."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold, cross_val_predict, cross_validate, train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
NUMERIC = [
    "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
    "tickets_90d", "avg_resolution_hours", "high_priority_tickets",
    "usage_change_pct", "usage_3m_avg_gb",
]
CANDIDATES = NUMERIC + ["line", "contract"]


def pipeline(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def model_grid():
    return [
        ("lr", LogisticRegression(max_iter=1000, random_state=42)),
        *[(f"knn_k{k}", KNeighborsClassifier(n_neighbors=k)) for k in (3, 5, 7, 9, 11)],
        ("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1)),
        ("dt_entropy", DecisionTreeClassifier(criterion="entropy", random_state=42)),
        ("dt_gini", DecisionTreeClassifier(criterion="gini", random_state=42)),
        ("dt_entropy_d4", DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42)),
        *[(f"rf_{n}", RandomForestClassifier(n_estimators=n, random_state=42)) for n in (10, 20, 50, 100)],
        ("gb_lr0.1", GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=42)),
        ("gb_lr0.5", GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=42)),
    ]


def score_metrics(model, X_test, y_test):
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, prob),
    }


def main():
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    df = pd.read_csv(out / "subscriber_features.csv", keep_default_na=False)
    y = df["churned"].astype(int)
    model_df = df.copy()
    model_df[["tickets_90d", "high_priority_tickets"]] = model_df[
        ["tickets_90d", "high_priority_tickets"]
    ].replace("", 0).astype(float)
    X = pd.get_dummies(
        model_df[CANDIDATES].replace("", np.nan),
        columns=["line", "contract"], drop_first=True,
    ).astype(float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    train_indices = X_train.index
    test_indices = X_test.index

    baseline = {
        "train_rows": len(X_train), "test_rows": len(X_test),
        "train_churners": int(y_train.sum()), "test_churners": int(y_test.sum()),
        "lazy_accuracy": float((y_test == 0).mean()), "lazy_recall": 0.0,
    }

    # Direction-free single-feature AUC scan, including the two post-outcome leakage fields.
    leak_features = pd.DataFrame(index=df.index)
    for column in NUMERIC:
        leak_features[column] = pd.to_numeric(model_df[column].replace("", np.nan), errors="coerce")
    leak_features["avg_resolution_hours"] = leak_features["avg_resolution_hours"].fillna(
        leak_features["avg_resolution_hours"].median()
    )
    leak_features["tickets_90d"] = leak_features["tickets_90d"].fillna(0)
    leak_features["high_priority_tickets"] = leak_features["high_priority_tickets"].fillna(0)
    leak_features["retention_offer_declined"] = df["retention_offer_declined"].astype(int)
    leak_features["cancellation_reason"] = df["cancellation_reason"].astype(str).ne("").astype(int)
    scan_rows = []
    for column in [*NUMERIC, "retention_offer_declined", "cancellation_reason"]:
        auc = roc_auc_score(y, leak_features[column])
        direction_free = max(auc, 1 - auc)
        scan_rows.append({"feature": column, "single_feature_auc": direction_free,
                          "flagged": bool(direction_free >= 0.90)})
    pd.DataFrame(scan_rows).to_csv(out / "leakage_scan.csv", index=False)

    clean_lr = pipeline(LogisticRegression(max_iter=1000, random_state=42))
    clean_lr.fit(X_train, y_train)
    clean_auc = roc_auc_score(y_test, clean_lr.predict_proba(X_test)[:, 1])
    leaked_X = X.copy()
    leaked_X["retention_offer_declined"] = leak_features["retention_offer_declined"]
    leaked_X["cancellation_reason"] = leak_features["cancellation_reason"]
    leak_lr = pipeline(LogisticRegression(max_iter=1000, random_state=42))
    leak_lr.fit(leaked_X.loc[train_indices], y_train)
    leaked_prob = leak_lr.predict_proba(leaked_X.loc[test_indices])[:, 1]
    coefficients = np.abs(leak_lr.named_steps["logisticregression"].coef_[0])
    leak_rows = [
        {"variant": "clean", "test_auc": clean_auc,
         "largest_abs_coefficient": float(np.max(np.abs(clean_lr.named_steps["logisticregression"].coef_[0]))),
         "median_abs_other_coefficients": float(np.median(np.abs(clean_lr.named_steps["logisticregression"].coef_[0])))},
        {"variant": "with_leaks", "test_auc": roc_auc_score(y_test, leaked_prob),
         "largest_abs_coefficient": float(coefficients.max()),
         "median_abs_other_coefficients": float(np.median(np.delete(coefficients, coefficients.argmax())))},
    ]
    pd.DataFrame(leak_rows).to_csv(out / "leakage_model_comparison.csv", index=False)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_rows = []
    for name, estimator in model_grid():
        started = time.perf_counter()
        scores = cross_validate(
            pipeline(estimator), X_train, y_train, cv=cv,
            scoring={"f1": "f1", "auc": "roc_auc", "accuracy": "accuracy"},
            return_train_score=True,
        )
        auc_mean = float(scores["test_auc"].mean())
        auc_std = float(scores["test_auc"].std(ddof=1))
        cv_rows.append({
            "model": name,
            "cv_f1_mean": float(scores["test_f1"].mean()),
            "cv_f1_std": float(scores["test_f1"].std(ddof=1)),
            "cv_auc_mean": auc_mean, "cv_auc_std": auc_std,
            "cv_auc_low": auc_mean - 2 * auc_std, "cv_auc_high": auc_mean + 2 * auc_std,
            "cv_accuracy_mean": float(scores["test_accuracy"].mean()),
            "train_accuracy_mean": float(scores["train_accuracy"].mean()),
            "fit_seconds_mean": float(scores["fit_time"].mean()),
        })
    pd.DataFrame(cv_rows).to_csv(out / "model_comparison.csv", index=False)

    # Imbalance alternatives share one training-only imputer/scaler.
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(imputer.fit_transform(X_train))
    Xte = scaler.transform(imputer.transform(X_test))
    imbalance_rows = []
    for strategy, classifier in [
        ("none", LogisticRegression(max_iter=1000, random_state=42)),
        ("class_weight_balanced", LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")),
    ]:
        classifier.fit(Xtr, y_train)
        prob = classifier.predict_proba(Xte)[:, 1]
        pred = (prob >= 0.5).astype(int)
        imbalance_rows.append({
            "strategy": strategy, "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0), "roc_auc": roc_auc_score(y_test, prob),
        })
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(Xtr, y_train)
    baseline["smote_train_rows"] = int(len(X_resampled))
    baseline["smote_train_churners"] = int(y_resampled.sum())
    smote_lr = LogisticRegression(max_iter=1000, random_state=42)
    smote_lr.fit(X_resampled, y_resampled)
    smote_prob = smote_lr.predict_proba(Xte)[:, 1]
    smote_pred = (smote_prob >= 0.5).astype(int)
    imbalance_rows.append({
        "strategy": "smote", "accuracy": accuracy_score(y_test, smote_pred),
        "precision": precision_score(y_test, smote_pred, zero_division=0),
        "recall": recall_score(y_test, smote_pred, zero_division=0),
        "f1": f1_score(y_test, smote_pred, zero_division=0), "roc_auc": roc_auc_score(y_test, smote_prob),
    })
    pd.DataFrame(imbalance_rows).to_csv(out / "imbalance_comparison.csv", index=False)
    (out / "split_and_baseline.json").write_text(json.dumps(baseline, indent=2), encoding="utf-8")

    test_prob = clean_lr.predict_proba(X_test)[:, 1]
    threshold_rows = []
    for threshold in np.round(np.arange(0.10, 0.701, 0.05), 2):
        prediction = test_prob >= threshold
        tp = int(((prediction == 1) & (y_test.to_numpy() == 1)).sum())
        fp = int(((prediction == 1) & (y_test.to_numpy() == 0)).sum())
        fn = int(((prediction == 0) & (y_test.to_numpy() == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        net = tp * 0.35 * 4800 - (tp + fp) * 500
        threshold_rows.append({
            "threshold": float(threshold), "tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1, "net_value_inr": net,
        })
    threshold_frame = pd.DataFrame(threshold_rows)
    threshold_frame.to_csv(out / "threshold_table.csv", index=False)
    best_net = threshold_frame.sort_values(["net_value_inr", "threshold"], ascending=[False, True]).iloc[0]
    best_f1 = threshold_frame.sort_values(["f1", "threshold"], ascending=[False, True]).iloc[0]
    chosen = {
        "threshold": float(best_net.threshold), "net_value_inr": float(best_net.net_value_inr),
        "f1_optimal_threshold": float(best_f1.threshold),
        "net_value_at_f1_optimal_inr": float(best_f1.net_value_inr),
    }
    (out / "chosen_threshold.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")

    lr = clean_lr.named_steps["logisticregression"]
    pd.DataFrame({"feature": X.columns, "coefficient": lr.coef_[0]}).to_csv(
        out / "lr_coefficients.csv", index=False
    )
    oof_pipeline = pipeline(LogisticRegression(max_iter=1000, random_state=42))
    oof_prob = cross_val_predict(
        oof_pipeline, X, y, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        method="predict_proba",
    )[:, 1]
    bands = np.where(oof_prob >= chosen["threshold"], "High",
                     np.where(oof_prob >= chosen["threshold"] / 2, "Medium", "Low"))
    churn_scores = pd.DataFrame({
        "subscriber_id": df["subscriber_id"], "churn_probability": np.round(oof_prob, 4),
        "risk_band": bands,
    })
    churn_scores.to_csv(out / "churn_scores.csv", index=False)
    summary = {
        "oof_roc_auc": float(roc_auc_score(y, oof_prob)),
        "threshold": chosen["threshold"],
        "rows_per_band": {band: int((bands == band).sum()) for band in ("High", "Medium", "Low")},
        "churn_rate_per_band": {
            band: float(y.loc[bands == band].mean()) for band in ("High", "Medium", "Low")
        },
    }
    (out / "churn_scores_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
