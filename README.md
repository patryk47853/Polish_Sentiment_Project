# Sentiment Classification of Polish Reviews

Machine Learning project focused on sentiment classification of Polish-language
reviews.

The project compares a classical text classification approach with a
transformer-based deep learning model. The experiments use the PolEmo 2.0
dataset and its original training, validation and test splits.

## Project Goals

The main goals of the project are:

**Sentiment classification** - assigning Polish reviews to one of four sentiment
classes: neutral, negative, positive or ambiguous.

**Model comparison** - comparing TF-IDF with Logistic Regression against a
fine-tuned HerBERT model.

**Model interpretation** - identifying the most important n-grams for the
baseline model and analyzing token attributions for HerBERT using Integrated
Gradients.

## Dataset

Dataset used in this project:

PolEmo 2.0:
https://huggingface.co/datasets/clarin-pl/polemo2-official

The `all_text` configuration contains full reviews from multiple domains.

The original dataset splits are used:

- 6,573 training reviews
- 823 validation reviews
- 820 test reviews

The sentiment classes are:

- neutral
- negative
- positive
- ambiguous

The dataset is loaded directly from the Parquet version available on the
Hugging Face Hub. The data files do not need to be downloaded manually.

## Project Structure

    Polish_Sentiment_Project/
    ├── python_code/
    │   ├── part1_eda_and_preprocessing.py
    │   ├── part2_tfidf_logistic_regression.py
    │   └── part4_model_comparison.py
    ├── notebooks/
    │   └── part3_herbert_and_interpretation.ipynb
    ├── data/
    │   ├── raw/
    │   └── processed/
    ├── results/
    │   ├── figures/
    │   └── tables/
    ├── report/
    ├── poster/
    ├── requirements.txt
    └── README.md

## Pipeline

The project is divided into four sequential parts.

### Part 1 - EDA and Preprocessing

- Loads the PolEmo 2.0 dataset from the Hugging Face Hub
- Uses the original training, validation and test splits
- Checks missing values, empty texts and duplicate reviews
- Verifies that there is no text overlap between dataset splits
- Analyzes class distribution and review length
- Saves processed CSV files and EDA results

No missing values, empty texts, duplicate reviews or text overlap between the
splits were found.

### Part 2 - TF-IDF and Logistic Regression

- Extracts unigram and bigram TF-IDF features
- Limits the feature space to 50,000 features
- Compares several regularization parameters
- Evaluates standard and balanced class weights
- Selects the best model using validation macro F1
- Interprets the model using the most important n-grams

The selected model uses `C = 10` without balanced class weights.

### Part 3 - HerBERT and Model Interpretation

- Fine-tunes `allegro/herbert-base-cased`
- Uses a maximum sequence length of 256 tokens
- Trains for 3 epochs with an effective batch size of 16
- Selects the best checkpoint using validation macro F1
- Evaluates the selected model once on the test set
- Applies Integrated Gradients to selected review examples
- Analyzes incorrectly classified reviews

The HerBERT experiments were performed in Google Colab using a T4 GPU.

### Part 4 - Model Comparison

- Compares both approaches using the same test split
- Reports accuracy, balanced accuracy and macro F1
- Compares F1 scores for individual sentiment classes
- Creates final comparison tables and plots

## Main Results

| Model | Accuracy | Balanced Accuracy | Macro F1 |
|------|---------:|------------------:|---------:|
| TF-IDF + Logistic Regression | 0.8146 | 0.7852 | 0.7937 |
| HerBERT | **0.8927** | **0.8762** | **0.8775** |

HerBERT improved macro F1 by 0.0838 compared with the baseline model.

The largest improvement was observed for the ambiguous class:

| Model | Ambiguous class F1 |
|------|-------------------:|
| TF-IDF + Logistic Regression | 0.5182 |
| HerBERT | **0.6822** |

The ambiguous class remained the most difficult category. Most errors occurred
between the ambiguous class and the positive or negative classes.

## Model Interpretation

The Logistic Regression coefficients identified interpretable sentiment
indicators:

- negative: `nie polecam`, `odradzam`, `tragedia`
- positive: `polecam`, `dziękuję`, `świetny`
- ambiguous: `ale`, `jednak`, `minus`

Integrated Gradients showed that HerBERT uses both positive and negative parts
of a review. This was especially important for ambiguous reviews containing
mixed sentiment.

The error analysis also showed that some reviews contain both positive and
negative statements even when their dataset label is not ambiguous. This makes
the boundary between sentiment classes partly subjective.

## Setup

Create and activate a Conda environment:

    conda create -n polish-sentiment python=3.11 -y
    conda activate polish-sentiment

Install the required packages:

    pip install -r requirements.txt

## How to Run

Run EDA and preprocessing:

    python python_code/part1_eda_and_preprocessing.py

Run the TF-IDF baseline:

    python python_code/part2_tfidf_logistic_regression.py

Run the model comparison after the HerBERT result files have been added:

    python python_code/part4_model_comparison.py

The HerBERT experiment is available in:

    notebooks/part3_herbert_and_interpretation.ipynb

The notebook is intended to be run in Google Colab with a GPU runtime.

Generated tables and figures are saved into:

    results/tables/
    results/figures/

Processed datasets, predictions, trained models and checkpoints are excluded
from the repository.

## Technologies

- Python 3.11
- pandas, numpy
- scikit-learn
- matplotlib, seaborn
- Hugging Face Datasets
- PyTorch
- Transformers
- HerBERT
- Captum
- Google Colab