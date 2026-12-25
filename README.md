# MediBuddy Insurance Analytics & Claim Prediction

## What this project does
1. Loads the two provided Excel workbooks.
2. Validates and merges them on `Policy no.` (one-to-one).
3. Creates descriptive tables and EDA charts.
4. Compares five regression algorithms.
5. Tunes Gradient Boosting using 5-fold cross-validation on training data.
6. Evaluates once on a held-out test set and saves the trained model.
7. Provides a command-line prediction utility.

## Setup (macOS / VS Code)
```bash
cd MediBuddy_Complete_Project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python run_all.py
```

## Predict one new record
After training:
```bash
python src/predict.py
```

## Key files
- `src/data_preprocessing.py`: data loading, validation and merge
- `src/eda_analysis.py`: summary tables and charts
- `src/model_training.py`: model comparison, tuning and evaluation
- `src/predict.py`: command-line inference
- `PROJECT_REPORT.md`: business interpretation and limitations

## Target and responsible use
The target is the supplied `charges in INR` column, renamed `charges`.
Confirm the source currency/unit and what the field represents before treating
it as paid claims or actual rupee spend. This small teaching dataset is not
sufficient for real underwriting, pricing or medical decisions. Model
associations are not causal effects. Eligibility or pricing decisions require
appropriate actuarial, fairness, legal and regulatory review.
