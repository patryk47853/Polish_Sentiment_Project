import os
import time
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# ==============================================================================
# 1. Load processed datasets
# ==============================================================================

train = pd.read_csv("data/processed/train.csv")
validation = pd.read_csv("data/processed/validation.csv")
test = pd.read_csv("data/processed/test.csv")

print("Train size:", len(train))
print("Validation size:", len(validation))
print("Test size:", len(test))

label_names = {
    0: "neutral",
    1: "negative",
    2: "positive",
    3: "ambiguous",
}

label_order = [0, 1, 2, 3]
class_names = [label_names[label] for label in label_order]


# ==============================================================================
# 2. TF-IDF feature extraction
# ==============================================================================

# Unigrams and bigrams are used to represent both individual words and short
# expressions such as "nie polecam"
vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True,
    max_features=50000,
)

start_time = time.time()

X_train = vectorizer.fit_transform(train["text"])
X_validation = vectorizer.transform(validation["text"])
X_test = vectorizer.transform(test["text"])

vectorization_time = time.time() - start_time

print("\nTF-IDF feature extraction completed.")
print("Number of features:", X_train.shape[1])
print("Train matrix shape:", X_train.shape)
print("Validation matrix shape:", X_validation.shape)
print("Test matrix shape:", X_test.shape)
print("Vectorization time:", round(vectorization_time, 2), "seconds")


# ==============================================================================
# 3. Select model parameters on the validation set
# ==============================================================================

c_values = [0.1, 1.0, 10.0]
class_weights = [None, "balanced"]

validation_results = []

best_model = None
best_c = None
best_class_weight = None
best_validation_f1 = -1

for class_weight in class_weights:
    for c_value in c_values:
        print(
            "\nTraining Logistic Regression with C =",
            c_value,
            "and class weight =",
            class_weight,
        )

        model = LogisticRegression(
            C=c_value,
            solver="lbfgs",
            class_weight=class_weight,
            max_iter=1000,
            random_state=42,
        )

        start_time = time.time()

        model.fit(X_train, train["target"])
        validation_predictions = model.predict(X_validation)

        training_time = time.time() - start_time

        accuracy = accuracy_score(
            validation["target"],
            validation_predictions,
        )
        balanced_accuracy = balanced_accuracy_score(
            validation["target"],
            validation_predictions,
        )
        f1_macro = f1_score(
            validation["target"],
            validation_predictions,
            average="macro",
        )

        validation_results.append({
            "C": c_value,
            "class_weight": (
                "none" if class_weight is None else class_weight
            ),
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "f1_macro": f1_macro,
            "training_time_seconds": training_time,
        })

        print("Accuracy:", round(accuracy, 4))
        print("Balanced accuracy:", round(balanced_accuracy, 4))
        print("F1 macro:", round(f1_macro, 4))
        print("Training time:", round(training_time, 2), "seconds")

        if f1_macro > best_validation_f1:
            best_validation_f1 = f1_macro
            best_c = c_value
            best_class_weight = class_weight
            best_model = model

validation_results = pd.DataFrame(validation_results)

print("\nValidation results:")
print(validation_results.round(4))

print("\nBest C:", best_c)
print("Best class weight:", best_class_weight)
print("Best validation F1 macro:", round(best_validation_f1, 4))

# ==============================================================================
# 4. Evaluate the selected model on the test set
# ==============================================================================

test_predictions = best_model.predict(X_test)

test_accuracy = accuracy_score(
    test["target"],
    test_predictions,
)
test_balanced_accuracy = balanced_accuracy_score(
    test["target"],
    test_predictions,
)
test_f1_macro = f1_score(
    test["target"],
    test_predictions,
    average="macro",
)

print("\nTest results:")
print("Accuracy:", round(test_accuracy, 4))
print("Balanced accuracy:", round(test_balanced_accuracy, 4))
print("F1 macro:", round(test_f1_macro, 4))

print("\nClassification report:")
print(
    classification_report(
        test["target"],
        test_predictions,
        labels=label_order,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
)


# ==============================================================================
# 5. Confusion matrix
# ==============================================================================

confusion = confusion_matrix(
    test["target"],
    test_predictions,
    labels=label_order,
)

confusion_normalized = confusion_matrix(
    test["target"],
    test_predictions,
    labels=label_order,
    normalize="true",
)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.heatmap(
    confusion,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
    ax=axes[0],
)
axes[0].set_title("Confusion Matrix - TF-IDF and Logistic Regression")
axes[0].set_xlabel("Predicted class")
axes[0].set_ylabel("True class")

sns.heatmap(
    confusion_normalized,
    annot=True,
    fmt=".2f",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
    vmin=0,
    vmax=1,
    ax=axes[1],
)
axes[1].set_title("Normalized Confusion Matrix")
axes[1].set_xlabel("Predicted class")
axes[1].set_ylabel("True class")

plt.tight_layout()
plt.savefig(
    "results/figures/baseline_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close()


# ==============================================================================
# 6. Most important n-grams
# ==============================================================================

feature_names = vectorizer.get_feature_names_out()
important_ngrams = []

print("\nMost important n-grams for each class:")

for class_index, class_name in enumerate(class_names):
    coefficients = best_model.coef_[class_index]
    top_indices = coefficients.argsort()[-20:][::-1]

    print("\nClass:", class_name)

    for rank, feature_index in enumerate(top_indices, start=1):
        ngram = feature_names[feature_index]
        coefficient = coefficients[feature_index]

        print(rank, "-", ngram, "-", round(coefficient, 4))

        important_ngrams.append({
            "class": class_name,
            "rank": rank,
            "ngram": ngram,
            "coefficient": coefficient,
        })

important_ngrams = pd.DataFrame(important_ngrams)


# ==============================================================================
# 7. Save predictions and results
# ==============================================================================

os.makedirs("models", exist_ok=True)

test_results = test[
    ["text", "target", "label", "word_count", "character_count"]
].copy()

test_results["predicted_target"] = test_predictions
test_results["predicted_label"] = test_results[
    "predicted_target"
].map(label_names)

test_results["correct_prediction"] = (
    test_results["target"] == test_results["predicted_target"]
)

test_results.to_csv(
    "data/processed/baseline_test_predictions.csv",
    index=False,
)

validation_results.to_csv(
    "results/tables/baseline_validation_results.csv",
    index=False,
)

test_metrics = pd.DataFrame({
    "model": ["TF-IDF + Logistic Regression"],
    "best_C": [best_c],
    "class_weight": [
        "none" if best_class_weight is None else best_class_weight
    ],
    "accuracy": [test_accuracy],
    "balanced_accuracy": [test_balanced_accuracy],
    "f1_macro": [test_f1_macro],
    "number_of_features": [X_train.shape[1]],
})

test_metrics.to_csv(
    "results/tables/baseline_test_metrics.csv",
    index=False,
)

important_ngrams.to_csv(
    "results/tables/baseline_important_ngrams.csv",
    index=False,
)

classification_results = classification_report(
    test["target"],
    test_predictions,
    labels=label_order,
    target_names=class_names,
    output_dict=True,
    zero_division=0,
)

classification_results = pd.DataFrame(
    classification_results
).transpose()

classification_results.to_csv(
    "results/tables/baseline_classification_report.csv"
)

with open("models/tfidf_vectorizer.pkl", "wb") as file:
    pickle.dump(vectorizer, file)

with open("models/logistic_regression.pkl", "wb") as file:
    pickle.dump(best_model, file)

print("\nSaved baseline results:")
print("results/figures/baseline_confusion_matrix.png")
print("results/tables/baseline_validation_results.csv")
print("results/tables/baseline_test_metrics.csv")
print("results/tables/baseline_classification_report.csv")
print("results/tables/baseline_important_ngrams.csv")
print("data/processed/baseline_test_predictions.csv")

print("\nSaved model files:")
print("models/tfidf_vectorizer.pkl")
print("models/logistic_regression.pkl")