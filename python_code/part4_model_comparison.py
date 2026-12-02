import os
import pandas as pd
import matplotlib.pyplot as plt


# ==============================================================================
# 1. Load model results
# ==============================================================================

baseline_metrics = pd.read_csv(
    "results/tables/baseline_test_metrics.csv"
)

herbert_metrics = pd.read_csv(
    "results/tables/herbert_test_metrics.csv"
)

baseline_report = pd.read_csv(
    "results/tables/baseline_classification_report.csv",
    index_col=0,
)

herbert_report = pd.read_csv(
    "results/tables/herbert_classification_report.csv",
    index_col=0,
)

print("Baseline test metrics:")
print(baseline_metrics)

print("\nHerBERT test metrics:")
print(herbert_metrics)


# ==============================================================================
# 2. Compare the main test metrics
# ==============================================================================

model_comparison = pd.DataFrame({
    "model": [
        "TF-IDF + Logistic Regression",
        "HerBERT",
    ],
    "accuracy": [
        baseline_metrics.loc[0, "accuracy"],
        herbert_metrics.loc[0, "accuracy"],
    ],
    "balanced_accuracy": [
        baseline_metrics.loc[0, "balanced_accuracy"],
        herbert_metrics.loc[0, "balanced_accuracy"],
    ],
    "f1_macro": [
        baseline_metrics.loc[0, "f1_macro"],
        herbert_metrics.loc[0, "f1_macro"],
    ],
})

print("\nModel comparison:")
print(model_comparison.round(4))


# ==============================================================================
# 3. Compare F1 score for each class
# ==============================================================================

class_names = [
    "neutral",
    "negative",
    "positive",
    "ambiguous",
]

class_comparison = []

for class_name in class_names:
    baseline_f1 = baseline_report.loc[
        class_name,
        "f1-score",
    ]

    herbert_f1 = herbert_report.loc[
        class_name,
        "f1-score",
    ]

    class_comparison.append({
        "class": class_name,
        "baseline_f1": baseline_f1,
        "herbert_f1": herbert_f1,
        "difference": herbert_f1 - baseline_f1,
    })

class_comparison = pd.DataFrame(class_comparison)

print("\nF1 score comparison by class:")
print(class_comparison.round(4))


# ==============================================================================
# 4. Plot the model comparison
# ==============================================================================

plot_data = model_comparison.set_index("model")[
    [
        "accuracy",
        "balanced_accuracy",
        "f1_macro",
    ]
]

axes = plot_data.plot(
    kind="bar",
    figsize=(10, 6),
    width=0.75,
)

axes.set_title("Test Performance Comparison")
axes.set_xlabel("Model")
axes.set_ylabel("Score")
axes.set_ylim(0, 1)
axes.tick_params(axis="x", rotation=0)
axes.legend(
    [
        "Accuracy",
        "Balanced accuracy",
        "F1 macro",
    ],
    loc="lower right",
)

for container in axes.containers:
    axes.bar_label(
        container,
        fmt="%.3f",
        padding=3,
    )

plt.tight_layout()
plt.savefig(
    "results/figures/model_comparison.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close()


# ==============================================================================
# 5. Plot F1 score by class
# ==============================================================================

class_plot = class_comparison.set_index("class")[
    [
        "baseline_f1",
        "herbert_f1",
    ]
]

axes = class_plot.plot(
    kind="bar",
    figsize=(10, 6),
    width=0.75,
)

axes.set_title("F1 Score by Sentiment Class")
axes.set_xlabel("Sentiment class")
axes.set_ylabel("F1 score")
axes.set_ylim(0, 1)
axes.tick_params(axis="x", rotation=0)
axes.legend(
    [
        "TF-IDF + Logistic Regression",
        "HerBERT",
    ],
    loc="lower right",
)

for container in axes.containers:
    axes.bar_label(
        container,
        fmt="%.3f",
        padding=3,
    )

plt.tight_layout()
plt.savefig(
    "results/figures/class_f1_comparison.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close()


# ==============================================================================
# 6. Save comparison tables
# ==============================================================================

os.makedirs("results/tables", exist_ok=True)

model_comparison.to_csv(
    "results/tables/model_comparison.csv",
    index=False,
)

class_comparison.to_csv(
    "results/tables/class_f1_comparison.csv",
    index=False,
)

print("\nSaved comparison results:")
print("results/figures/model_comparison.png")
print("results/figures/class_f1_comparison.png")
print("results/tables/model_comparison.csv")
print("results/tables/class_f1_comparison.csv")