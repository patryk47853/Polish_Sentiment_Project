import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset


# ==============================================================================
# 1. Load dataset
# ==============================================================================

# The original dataset uses an old loading script, so the converted Parquet
# files are loaded directly from Hugging Face
data_files = {
    "train": (
        "hf://datasets/clarin-pl/polemo2-official@refs%2Fconvert%2Fparquet/"
        "all_text/train/0000.parquet"
    ),
    "validation": (
        "hf://datasets/clarin-pl/polemo2-official@refs%2Fconvert%2Fparquet/"
        "all_text/validation/0000.parquet"
    ),
    "test": (
        "hf://datasets/clarin-pl/polemo2-official@refs%2Fconvert%2Fparquet/"
        "all_text/test/0000.parquet"
    ),
}

dataset = load_dataset("parquet", data_files=data_files)

print(dataset)
print()
print("Train size:", len(dataset["train"]))
print("Validation size:", len(dataset["validation"]))
print("Test size:", len(dataset["test"]))

# Convert the Hugging Face datasets to pandas DataFrames
train = dataset["train"].to_pandas()
validation = dataset["validation"].to_pandas()
test = dataset["test"].to_pandas()

# Original labels:
# 0 = neutral, 1 = negative, 2 = positive, 3 = ambiguous
label_names = {
    0: "neutral",
    1: "negative",
    2: "positive",
    3: "ambiguous",
}

train["label"] = train["target"].map(label_names)
validation["label"] = validation["target"].map(label_names)
test["label"] = test["target"].map(label_names)


# ==============================================================================
# 2. Check data quality
# ==============================================================================

print("\nTrain column types:")
print(train.dtypes)

print("\nMissing values in train:")
print(train.isnull().sum())

print("\nMissing values in validation:")
print(validation.isnull().sum())

print("\nMissing values in test:")
print(test.isnull().sum())

# Check empty texts after removing whitespace
empty_train = train["text"].fillna("").str.strip().eq("").sum()
empty_validation = validation["text"].fillna("").str.strip().eq("").sum()
empty_test = test["text"].fillna("").str.strip().eq("").sum()

print("\nEmpty texts:")
print("Train:", empty_train)
print("Validation:", empty_validation)
print("Test:", empty_test)

# Check duplicate texts inside each split
print("\nDuplicate texts inside each split:")
print("Train:", train["text"].duplicated().sum())
print("Validation:", validation["text"].duplicated().sum())
print("Test:", test["text"].duplicated().sum())

# Check if the same texts appear in different splits
train_texts = set(train["text"])
validation_texts = set(validation["text"])
test_texts = set(test["text"])

train_validation_overlap = len(train_texts.intersection(validation_texts))
train_test_overlap = len(train_texts.intersection(test_texts))
validation_test_overlap = len(validation_texts.intersection(test_texts))

print("\nText overlap between splits:")
print("Train - validation:", train_validation_overlap)
print("Train - test:", train_test_overlap)
print("Validation - test:", validation_test_overlap)


# ==============================================================================
# 3. Text length analysis
# ==============================================================================

# Count words and characters in each review
for split in [train, validation, test]:
    split["word_count"] = split["text"].str.split().str.len()
    split["character_count"] = split["text"].str.len()

print("\nTrain text length statistics:")
print(train[["word_count", "character_count"]].describe().round(2))

print("\nWord count by class:")
print(train.groupby("label")["word_count"].describe().round(2))


# ==============================================================================
# 4. Class distribution
# ==============================================================================

split_data = {
    "train": train,
    "validation": validation,
    "test": test,
}

class_distribution = []

for split_name, split in split_data.items():
    counts = split["label"].value_counts()
    percentages = split["label"].value_counts(normalize=True) * 100

    print("\nClass distribution -", split_name)
    print(
        pd.DataFrame({
            "count": counts,
            "percentage": percentages.round(2),
        })
    )

    for label in label_names.values():
        class_distribution.append({
            "split": split_name,
            "label": label,
            "count": counts.get(label, 0),
            "percentage": round(percentages.get(label, 0), 2),
        })

class_distribution = pd.DataFrame(class_distribution)


# ==============================================================================
# 5. Show example reviews
# ==============================================================================

print("\nExample reviews from the training set:")

for label in label_names.values():
    example = train[train["label"] == label].iloc[0]

    print("\nLabel:", label)
    print("Word count:", example["word_count"])
    print(example["text"][:500])


# ==============================================================================
# 6. EDA plots
# ==============================================================================

os.makedirs("results/figures", exist_ok=True)
os.makedirs("results/tables", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

class_order = ["negative", "positive", "ambiguous", "neutral"]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: class distribution in the training set
sns.countplot(
    data=train,
    x="label",
    order=class_order,
    ax=axes[0, 0],
)
axes[0, 0].set_title("Class Distribution in the Training Set")
axes[0, 0].set_xlabel("Sentiment class")
axes[0, 0].set_ylabel("Number of reviews")

# Plot 2: class percentages in all splits
distribution_plot = class_distribution[
    class_distribution["label"].isin(class_order)
]

sns.barplot(
    data=distribution_plot,
    x="split",
    y="percentage",
    hue="label",
    hue_order=class_order,
    ax=axes[0, 1],
)
axes[0, 1].set_title("Class Distribution Across Dataset Splits")
axes[0, 1].set_xlabel("Dataset split")
axes[0, 1].set_ylabel("Percentage")
axes[0, 1].legend(title="Sentiment class")

# Plot 3: word count distribution
sns.histplot(
    data=train,
    x="word_count",
    bins=50,
    ax=axes[1, 0],
)
axes[1, 0].set_title("Review Length Distribution")
axes[1, 0].set_xlabel("Number of words")
axes[1, 0].set_ylabel("Number of reviews")

# Limit the plot so a few very long reviews do not hide the main distribution
word_limit = train["word_count"].quantile(0.99)
axes[1, 0].set_xlim(0, word_limit)

# Plot 4: review length by sentiment class
sns.boxplot(
    data=train,
    x="label",
    y="word_count",
    order=class_order,
    showfliers=False,
    ax=axes[1, 1],
)
axes[1, 1].set_title("Review Length by Sentiment Class")
axes[1, 1].set_xlabel("Sentiment class")
axes[1, 1].set_ylabel("Number of words")

plt.tight_layout()
plt.savefig(
    "results/figures/eda_overview.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close()


# ==============================================================================
# 7. Save processed data and EDA tables
# ==============================================================================

# Keep the original target because it will be used by both models
columns_to_save = [
    "text",
    "target",
    "label",
    "word_count",
    "character_count",
]

train[columns_to_save].to_csv(
    "data/processed/train.csv",
    index=False,
)
validation[columns_to_save].to_csv(
    "data/processed/validation.csv",
    index=False,
)
test[columns_to_save].to_csv(
    "data/processed/test.csv",
    index=False,
)

class_distribution.to_csv(
    "results/tables/class_distribution.csv",
    index=False,
)

length_by_class = (
    train.groupby("label")["word_count"]
    .agg(["count", "mean", "median", "std", "min", "max"])
    .round(2)
    .reset_index()
)

length_by_class.to_csv(
    "results/tables/text_length_by_class.csv",
    index=False,
)

data_quality = pd.DataFrame({
    "check": [
        "missing_train",
        "missing_validation",
        "missing_test",
        "empty_train",
        "empty_validation",
        "empty_test",
        "duplicates_train",
        "duplicates_validation",
        "duplicates_test",
        "train_validation_overlap",
        "train_test_overlap",
        "validation_test_overlap",
    ],
    "value": [
        train["text"].isnull().sum(),
        validation["text"].isnull().sum(),
        test["text"].isnull().sum(),
        empty_train,
        empty_validation,
        empty_test,
        train["text"].duplicated().sum(),
        validation["text"].duplicated().sum(),
        test["text"].duplicated().sum(),
        train_validation_overlap,
        train_test_overlap,
        validation_test_overlap,
    ],
})

data_quality.to_csv(
    "results/tables/data_quality.csv",
    index=False,
)

print("\nSaved processed datasets:")
print("data/processed/train.csv")
print("data/processed/validation.csv")
print("data/processed/test.csv")

print("\nSaved EDA results:")
print("results/figures/eda_overview.png")
print("results/tables/class_distribution.csv")
print("results/tables/text_length_by_class.csv")
print("results/tables/data_quality.csv")