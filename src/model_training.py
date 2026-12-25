from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from data_preprocessing import load_and_merge, ROOT

FEATURES = ["age", "sex", "bmi", "children", "smoker", "region"]
TARGET = "charges"

def train():
    df = load_and_merge()
    X, y = df[FEATURES], df[TARGET]
    categorical = ["sex", "smoker", "region"]
    numeric = ["age", "bmi", "children"]
    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", StandardScaler(), numeric)
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    candidates = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=10),
        "Random Forest": RandomForestRegressor(n_estimators=400, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "Extra Trees": ExtraTreesRegressor(n_estimators=400, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42)
    }
    rows = []
    for name, estimator in candidates.items():
        pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append({
            "model": name,
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": mean_squared_error(y_test, pred) ** 0.5,
            "R2": r2_score(y_test, pred)
        })
    comparison = pd.DataFrame(rows).sort_values("R2", ascending=False)
    comparison.to_csv(ROOT / "outputs" / "model_comparison.csv", index=False)

    tuned_pipe = Pipeline([
        ("prep", preprocessor),
        ("model", GradientBoostingRegressor(random_state=42))
    ])
    param_dist = {
        "model__n_estimators": [100,150,200,300,400,500],
        "model__learning_rate": [0.01,0.03,0.05,0.07,0.1,0.15],
        "model__max_depth": [2,3,4],
        "model__min_samples_split": [2,5,10,15],
        "model__min_samples_leaf": [1,2,3,4,5],
        "model__subsample": [0.7,0.8,0.9,1.0],
        "model__max_features": [None,"sqrt",0.8]
    }
    search = RandomizedSearchCV(
        tuned_pipe, param_distributions=param_dist, n_iter=40,
        cv=5, scoring="neg_mean_absolute_error", random_state=42, n_jobs=-1
    )
    search.fit(X_train, y_train)
    best = search.best_estimator_
    pred = best.predict(X_test)
    metrics = {
        "best_parameters": search.best_params_,
        "best_cv_mae": float(-search.best_score_),
        "test_mae": float(mean_absolute_error(y_test, pred)),
        "test_rmse": float(mean_squared_error(y_test, pred) ** 0.5),
        "test_r2": float(r2_score(y_test, pred))
    }
    (ROOT / "outputs" / "models").mkdir(exist_ok=True, parents=True)
    joblib.dump(best, ROOT / "outputs" / "models" / "medibuddy_model.joblib")
    with open(ROOT / "outputs" / "tuned_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    pd.DataFrame({"actual": y_test, "predicted": pred, "residual": y_test-pred}).to_csv(
        ROOT / "outputs" / "test_predictions.csv", index=False
    )
    print("\nModel comparison:\n", comparison.to_string(index=False))
    print("\nTuned model:\n", json.dumps(metrics, indent=2))
    return comparison, metrics

if __name__ == "__main__":
    train()
