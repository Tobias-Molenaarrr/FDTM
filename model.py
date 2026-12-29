import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
np.random.seed(SEED)
CSV_PATH = "student-por.csv"

# ==============================================================================
# 1. Load Data, Define Target & Drop Leakage / Late-Year Features
# ==============================================================================
df = pd.read_csv(CSV_PATH, sep=";")
df["fail"] = (df["G3"] < 10).astype(int)
y = df["fail"].values

# Late / reactive features that may reflect in-year performance or interventions.
# Dropped from BOTH experiments so the comparison strictly isolates the added
# predictive value of G1 and G2.
LATE = ["absences", "paid", "schoolsup"]
X_base = df.drop(columns=["G3", "fail"] + LATE)

X_bg = X_base.drop(columns=["G1", "G2"])  # Background only (27 features)
X_grades = X_base.copy()                  # Background + G1 & G2 (29 features)

sensitive_cols = [c for c in ["sex", "address", "school"] if c in X_bg.columns]

print(f"Dataset shape: {df.shape}")
print(f"Fail count: {y.sum()} / {len(y)} ({100 * y.mean():.1f}%)")
print(f"Background-only features: {X_bg.shape[1]}")
print(f"With G1 & G2 features:    {X_grades.shape[1]}")

# ==============================================================================
# 2. Visualisation: Pass / Fail Class Balance
# ==============================================================================
plt.figure(figsize=(6, 4))
ax = sns.countplot(x=y, hue=y, palette=["#2ecc71", "#e74c3c"], legend=False)
plt.xticks([0, 1], ["Pass (>= 10)", "Fail (< 10)"])
plt.title("Class Balance: Pass vs. Fail (student-por.csv)")
plt.ylabel("Number of Students")
plt.xlabel("Outcome")

total = len(y)
for p in ax.patches:
    count = int(p.get_height())
    pct = 100 * count / total
    ax.annotate(
        f"{count} ({pct:.1f}%)",
        (p.get_x() + p.get_width() / 2.0, p.get_height()),
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )
plt.tight_layout()
plt.savefig("pass_fail_balance_por.png", dpi=150)
plt.show()


# ==============================================================================
# 3. Pipeline Builder (Leakage-Safe Preprocessing)
# ==============================================================================
def make_pipelines(X_df):
    num_cols = X_df.select_dtypes(include=[np.number]).columns
    cat_cols = X_df.select_dtypes(
        include=["object", "category", "string"]
    ).columns

    # Logistic Regression: scale numeric features + one-hot encode categoricals
    lr_prep = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", drop="first"),
                cat_cols,
            ),
        ]
    )

    # Random Forest: no scaling needed + one-hot encode categoricals
    rf_prep = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    lr_pipe = Pipeline(
        [
            ("preprocessor", lr_prep),
            (
                "classifier",
                LogisticRegression(
                    C=0.1,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=SEED,
                ),
            ),
        ]
    )

    rf_pipe = Pipeline(
        [
            ("preprocessor", rf_prep),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=None,
                    min_samples_split=5,
                    class_weight="balanced",
                    random_state=SEED,
                ),
            ),
        ]
    )
    return lr_pipe, rf_pipe


# ==============================================================================
# 4. Repeated Stratified 5x10 Cross-Validation (50 Paired Splits)
# ==============================================================================
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]

results = {
    ("Logistic Regression", "Background Only"): {m: [] for m in metrics},
    ("Logistic Regression", "With G1 & G2"): {m: [] for m in metrics},
    ("Random Forest", "Background Only"): {m: [] for m in metrics},
    ("Random Forest", "With G1 & G2"): {m: [] for m in metrics},
}

# Store out-of-fold predictions for the cautious group error audit
oof_audit = {col: [] for col in sensitive_cols}
oof_audit["y_true"] = []
oof_audit["y_pred"] = []

for train_idx, test_idx in rskf.split(X_bg, y):
    y_tr, y_te = y[train_idx], y[test_idx]

    for exp_name, X_exp in [("Background Only", X_bg), ("With G1 & G2", X_grades)]:
        X_tr, X_te = X_exp.iloc[train_idx], X_exp.iloc[test_idx]
        lr_pipe, rf_pipe = make_pipelines(X_tr)

        for model_name, pipe in [
            ("Logistic Regression", lr_pipe),
            ("Random Forest", rf_pipe),
        ]:
            pipe.fit(X_tr, y_tr)
            preds = pipe.predict(X_te)
            probs = pipe.predict_proba(X_te)[:, 1]

            results[(model_name, exp_name)]["Accuracy"].append(
                accuracy_score(y_te, preds)
            )
            results[(model_name, exp_name)]["Precision"].append(
                precision_score(y_te, preds, zero_division=0)
            )
            results[(model_name, exp_name)]["Recall"].append(
                recall_score(y_te, preds, zero_division=0)
            )
            results[(model_name, exp_name)]["F1"].append(
                f1_score(y_te, preds, zero_division=0)
            )
            results[(model_name, exp_name)]["ROC_AUC"].append(
                roc_auc_score(y_te, probs)
            )

            if model_name == "Logistic Regression" and exp_name == "Background Only":
                for col in sensitive_cols:
                    oof_audit[col].extend(X_te[col].values)
                oof_audit["y_true"].extend(y_te)
                oof_audit["y_pred"].extend(preds)

# ==============================================================================
# 5. Summary Statistics & Paired Improvement (With G1 & G2 - Background Only)
# ==============================================================================
summary_rows = []
for model_name in ["Logistic Regression", "Random Forest"]:
    print(f"\n{'=' * 75}")
    print(f"{model_name} (5x10 Repeated Stratified CV — 50 Splits)")
    print(f"{'=' * 75}")
    for exp_name in ["Background Only", "With G1 & G2"]:
        vals = results[(model_name, exp_name)]
        line = " | ".join(
            f"{m}: {np.mean(vals[m]):.3f} ± {np.std(vals[m]):.3f}"
            for m in metrics
        )
        print(f"  {exp_name:16s}: {line}")

        for m in metrics:
            summary_rows.append(
                {
                    "Model": model_name,
                    "Experiment": exp_name,
                    "Metric": m,
                    "Mean": np.mean(vals[m]),
                    "Std": np.std(vals[m]),
                }
            )

    diff_line = " | ".join(
        f"Δ{m}: {np.mean(np.array(results[(model_name, 'With G1 & G2')][m]) - np.array(results[(model_name, 'Background Only')][m])):+.3f}"
        f" ± {np.std(np.array(results[(model_name, 'With G1 & G2')][m]) - np.array(results[(model_name, 'Background Only')][m])):.3f}"
        for m in metrics
    )
    print(f"  {'Improvement':16s}: {diff_line}")

# ==============================================================================
# 6. Visualisation: Model Comparison (Mean ± SD)
# ==============================================================================
plot_df = pd.DataFrame(summary_rows)
plot_df = plot_df[plot_df["Metric"].isin(["Accuracy", "F1", "ROC_AUC"])]

g = sns.catplot(
    data=plot_df,
    x="Metric",
    y="Mean",
    hue="Model",
    col="Experiment",
    kind="bar",
    palette=["#3498db", "#9b59b6"],
    height=4.5,
    aspect=1.1,
)
g.set(ylim=(0, 1.05))
g.set_ylabels("Mean Score (50 CV Splits)")
g.fig.subplots_adjust(top=0.82)
g.fig.suptitle(
    "Fail Prediction (student-por.csv): Background Only vs. With G1 & G2",
    fontsize=13,
)
plt.savefig("model_comparison_por.png", dpi=150)
plt.show()

# ==============================================================================
# 7. Cautious Group Error Audit (Logistic Regression, Background Only, Aggregated OOF)
# ==============================================================================
audit_df = pd.DataFrame(oof_audit)
print(f"\n{'=' * 75}")
print("GROUP ERROR AUDIT (Logistic Regression, Background Only — Aggregated 5x10 CV)")
print(f"{'=' * 75}")
print(
    "Note: Each student is evaluated 10 times across repeats; use for directional "
    "exploration only.\n"
)
for col in sensitive_cols:
    print(f"--- {col} ---")
    for group, grp in audit_df.groupby(col):
        n_unique = len(grp) // 10
        acc = accuracy_score(grp["y_true"], grp["y_pred"])
        actual_fail = grp[grp["y_true"] == 1]
        actual_pass = grp[grp["y_true"] == 0]
        fnr = (
            (actual_fail["y_pred"] == 0).mean()
            if len(actual_fail) > 0
            else np.nan
        )
        fpr = (
            (actual_pass["y_pred"] == 1).mean()
            if len(actual_pass) > 0
            else np.nan
        )
        print(
            f"  {group} (~n={n_unique}): Acc={acc:.3f} | FNR={fnr:.3f} | FPR={fpr:.3f}"
        )
    print()