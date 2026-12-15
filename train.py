import json
import os
import sys
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import confusion_matrix

from prep import clean_customers, load_raw


NUMERIC = ["tenure_months", "monthly_fee", "avg_speed_mbps",
           "outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"]
CATEGORICAL = ["plan", "payment_mode"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


def split_data(df, features=FEATURES):
    return train_test_split(
        df[features], df[TARGET], test_size=0.25, stratify=df[TARGET], random_state=42
    )


# AI-assisted (Gemini), checked by me.
def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    preprocessor = ColumnTransformer([
        ("numbers", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric),
        ("text", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def evaluate(pipe, X_test, y_test):
    pred = pipe.predict(X_test)
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    return {
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "precision": round(precision_score(y_test, pred, pos_label=1, zero_division=0), 3),
        "recall": round(recall_score(y_test, pred, pos_label=1, zero_division=0), 3),
        "f1": round(f1_score(y_test, pred, pos_label=1, zero_division=0), 3),
        "confusion": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
    }


# AI-assisted (Gemini), checked by me.
def group_report(y_true, y_pred, groups):
    data = pd.DataFrame({"actual": y_true, "predicted": y_pred, "group": groups})
    rows = []
    for group in sorted(data["group"].astype(str).unique()):
        subset = data[data["group"].astype(str) == group]
        actual_churn_pct = round(subset["actual"].mean() * 100, 1)
        predicted_churn_pct = round(subset["predicted"].mean() * 100, 1)
        actual_positives = subset["actual"].eq(1).sum()
        if actual_positives == 0:
            recall = 0.0
        else:
            true_positive = ((subset["actual"] == 1) & (subset["predicted"] == 1)).sum()
            recall = round(true_positive / actual_positives, 3)
        rows.append([len(subset), actual_churn_pct, predicted_churn_pct, recall])
    return pd.DataFrame(rows, index=sorted(data["group"].astype(str).unique()),
                        columns=["customers", "actual_churn_pct", "predicted_churn_pct", "recall"])


def _print_metrics(name, metrics):
    print("{} Accuracy {:.3f} Precision {:.3f} Recall {:.3f} F1 {:.3f} Confusion {}".format(
        name, metrics["accuracy"], metrics["precision"], metrics["recall"],
        metrics["f1"], metrics["confusion"]))


def main(argv=None):
    df = clean_customers(load_raw("data/customers.csv"))
    X_train, X_test, y_train, y_test = split_data(df)

    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    }
    all_results = {}
    fitted = {}
    for name, model in models.items():
        pipe = build_pipeline(model).fit(X_train, y_train)
        metrics = evaluate(pipe, X_test, y_test)
        fitted[name] = pipe
        all_results[name] = metrics
        _print_metrics(name, metrics)

    cv_pipe = build_pipeline(
        LogisticRegression(max_iter=1000, class_weight="balanced")
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    from sklearn.model_selection import cross_val_score
    scores = cross_val_score(cv_pipe, X_train, y_train, cv=cv, scoring="f1")
    print("CV F1 {:.3f} +/- {:.3f}".format(scores.mean(), scores.std()))

    balanced_pred = fitted["logistic_balanced"].predict(X_test)
    groups = df.loc[X_test.index, "area_type"]
    report = group_report(y_test, balanced_pred, groups)
    print(report.to_string())

    leakage_features = FEATURES + ["final_bill_raised"]
    X_train_l, X_test_l, y_train_l, y_test_l = train_test_split(
        df[leakage_features], df[TARGET], test_size=0.25, stratify=df[TARGET], random_state=42
    )
    leakage_pipe = build_pipeline(
        LogisticRegression(max_iter=1000),
        numeric=NUMERIC,
        categorical=CATEGORICAL + ["final_bill_raised"],
    ).fit(X_train_l, y_train_l)
    leakage_metrics = evaluate(leakage_pipe, X_test_l, y_test_l)
    all_results["leakage"] = leakage_metrics
    _print_metrics("leakage", leakage_metrics)

    os.makedirs("out", exist_ok=True)
    with open("out/metrics.json", "w", encoding="utf-8") as handle:
        json.dump(all_results, handle, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
