import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier


MODEL_CONFIGS = {
    "Logistic Regression": LogisticRegression(
        solver="liblinear",
        random_state=42,
        max_iter=2000,
    ),
    "Random Forest": RandomForestClassifier(random_state=42),
    "XGBoost": XGBClassifier(random_state=42, eval_metric="logloss"),
    "LightGBM": LGBMClassifier(random_state=42, verbose=-1),
    "CatBoost": CatBoostClassifier(random_state=42, verbose=0),
}


def _prepare_target(y):
    """Normalize common yes/no target labels into binary 0/1 integers."""
    y_series = pd.Series(y).copy()
    if y_series.dtype == object:
        y_series = y_series.str.strip().str.lower()
        mapping = {"yes": 1, "no": 0}
        if y_series.isin(mapping).all():
            return y_series.map(mapping).astype(int)
    return y_series.astype(int)


def build_feature_sets(df, target_col="y", leakage_columns=("duration",)):
    """Create feature sets for post-contact and pre-campaign modeling."""
    feature_columns = [col for col in df.columns if col != target_col]
    data_post = df[feature_columns].copy()
    data_pre = df[[col for col in feature_columns if col not in leakage_columns]].copy()
    return data_post, data_pre


def evaluate_model_set(X, y, n_splits=5, random_state=42):
    """Evaluate the 5-model benchmark for a single feature set."""
    X = X.copy()
    y = _prepare_target(y)

    if len(pd.unique(y)) != 2:
        raise ValueError("The target must be binary for this evaluation pipeline.")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    results = []

    for model_name, estimator in MODEL_CONFIGS.items():
        y_true_all = []
        y_pred_all = []
        y_proba_all = []

        for train_idx, valid_idx in cv.split(X, y):
            model = clone(estimator)
            X_train = X.iloc[train_idx] if hasattr(X, "iloc") else X[train_idx]
            X_valid = X.iloc[valid_idx] if hasattr(X, "iloc") else X[valid_idx]
            y_train = y.iloc[train_idx] if hasattr(y, "iloc") else y[train_idx]
            y_valid = y.iloc[valid_idx] if hasattr(y, "iloc") else y[valid_idx]

            model.fit(X_train, y_train)
            y_pred = model.predict(X_valid)
            y_proba = model.predict_proba(X_valid)[:, 1]

            y_true_all.extend(y_valid)
            y_pred_all.extend(y_pred)
            y_proba_all.extend(y_proba)

        results.append(
            {
                "Model": model_name,
                "Accuracy": accuracy_score(y_true_all, y_pred_all),
                "Precision": precision_score(y_true_all, y_pred_all, zero_division=0),
                "Recall": recall_score(y_true_all, y_pred_all, zero_division=0),
                "F1-Score": f1_score(y_true_all, y_pred_all, zero_division=0),
                "Log Loss": log_loss(y_true_all, y_proba_all, labels=[0, 1]),
                "ROC-AUC": roc_auc_score(y_true_all, y_proba_all),
                "PR-AUC": average_precision_score(y_true_all, y_proba_all),
            }
        )

    return pd.DataFrame(results).sort_values(by="ROC-AUC", ascending=False).reset_index(drop=True)


def compare_dual_model_strategy(df, target_col="y", leakage_columns=("duration",), random_state=42):
    """Compare post-contact and pre-campaign model performance under 5-fold CV."""
    X_post, X_pre = build_feature_sets(df, target_col=target_col, leakage_columns=leakage_columns)
    y = _prepare_target(df[target_col])

    X_post_encoded = pd.get_dummies(X_post, drop_first=False)
    X_pre_encoded = pd.get_dummies(X_pre, drop_first=False)

    post_results = evaluate_model_set(X_post_encoded, y, random_state=random_state)
    pre_results = evaluate_model_set(X_pre_encoded, y, random_state=random_state)

    comparison = post_results.merge(
        pre_results,
        on="Model",
        suffixes=("_Post", "_Pre"),
    )

    metric_names = [
        "ROC-AUC",
        "PR-AUC",
        "Precision",
        "Recall",
        "F1-Score",
    ]

    summary_rows = []
    for model_name in comparison["Model"]:
        row = {"Model": model_name}
        for metric in metric_names:
            post_value = comparison.loc[comparison["Model"] == model_name, f"{metric}_Post"].iloc[0]
            pre_value = comparison.loc[comparison["Model"] == model_name, f"{metric}_Pre"].iloc[0]
            row[f"{metric} (Post)"] = post_value
            row[f"{metric} (Pre)"] = pre_value
            row[f"{metric} Gap"] = post_value - pre_value
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df = summary_df[["Model"] + [col for col in summary_df.columns if col != "Model"]]

    print("\nDual-Model Strategy: Post-Contact vs. Pre-Campaign Benchmark")
    print("=" * 160)
    print("Model A = Post-Contact features including 'duration' (leakage-prone)")
    print("Model B = Pre-Campaign features dropping 'duration' and other post-contact interaction variables")
    print("=" * 160)
    print(summary_df.to_string(index=False, justify="center"))

    print("\nPerformance gap caused by excluding 'duration':")
    for metric in metric_names:
        gap_by_model = summary_df[f"{metric} Gap"].mean()
        worst_gap = summary_df[f"{metric} Gap"].max()
        best_gap = summary_df[f"{metric} Gap"].min()
        print(
            f"- {metric}: average gap = {gap_by_model:.4f} | largest drop = {worst_gap:.4f} | smallest drop = {best_gap:.4f}"
        )

    print("\nImportant note:")
    print(
        "Model B is the only realistic model for pre-campaign customer selection because 'duration' is only known after the call starts. "
        "Model A overstates performance by using post-contact information that is unavailable when deciding whom to target before outreach."
    )

    return summary_df


if __name__ == "__main__":
    df = pd.read_csv("bank-full.csv", sep=";")
    compare_dual_model_strategy(df)
