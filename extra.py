"""Makes threshold.png and f1_spread.png. Needs student-por.csv in the same folder."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("student-por.csv", sep=";")
y = (df["G3"] < 10).astype(int)
background = df.drop(columns=["G1", "G2", "G3", "absences", "paid", "schoolsup"])
feature_sets = {
    "Background": background,
    "+ G1": background.join(df["G1"]),
    "+ G2": background.join(df["G2"]),
    "+ G1, G2": background.join(df[["G1", "G2"]]),
}

numbers = make_column_selector(dtype_include=np.number)
words = make_column_selector(dtype_exclude=np.number)
models = {
    "Logistic Regression": make_pipeline(
        make_column_transformer(
            (StandardScaler(), numbers),
            (OneHotEncoder(drop="first", handle_unknown="ignore"), words),
        ),
        LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42),
    ),
    "Random Forest": make_pipeline(
        make_column_transformer(
            ("passthrough", numbers),
            (OneHotEncoder(handle_unknown="ignore"), words),
        ),
        RandomForestClassifier(n_estimators=200, min_samples_split=5,
                               class_weight="balanced", random_state=42),
    ),
}

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
thresholds = np.linspace(0.1, 0.9, 17)
f1 = {name: {s: [] for s in feature_sets} for name in models}
precision = {name: [] for name in models}
recall = {name: [] for name in models}

for set_name, X in feature_sets.items():
    print("Training:", set_name)
    for train, test in cv.split(X, y):
        for name, model in models.items():
            model.fit(X.iloc[train], y.iloc[train])
            f1[name][set_name].append(f1_score(y.iloc[test], model.predict(X.iloc[test])))

            if set_name == "Background":
                probs = model.predict_proba(X.iloc[test])[:, 1]
                precision[name].append([precision_score(y.iloc[test], probs >= t, zero_division=0)
                                        for t in thresholds])
                recall[name].append([recall_score(y.iloc[test], probs >= t) for t in thresholds])

# Figure: precision and recall by threshold
fig, axes = plt.subplots(2, 1, figsize=(5, 6), sharex=True)
for ax, name in zip(axes, models):
    ax.plot(thresholds, np.mean(precision[name], axis=0), label="Precision")
    ax.plot(thresholds, np.mean(recall[name], axis=0), "--", label="Recall")
    ax.axvline(0.5, color="grey", linewidth=0.8)
    ax.set_title(name)
    ax.set_ylim(0, 1.05)
    ax.legend()
axes[1].set_xlabel("Threshold")
fig.tight_layout()
fig.savefig("threshold.png", dpi=200)

# Figure: spread of F1 over the 50 splits
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, name in zip(axes, models):
    ax.boxplot(f1[name].values())
    ax.set_xticklabels(feature_sets)
    ax.set_title(name)
axes[0].set_ylabel("F1 on each of 50 splits")
fig.tight_layout()
fig.savefig("f1_spread.png", dpi=200)

print("Saved threshold.png and f1_spread.png")
