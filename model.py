"""Data loading, cleaning and Decision Tree training (no Streamlit code here)."""
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

BASE_DIR = Path(__file__).resolve().parent
DATA_FILES = [BASE_DIR / "data" / "starbucks.csv",
              BASE_DIR / "data" / "starbucks_drinkMenu_expanded.csv"]
RANDOM_STATE = 42
TREE_SETTINGS = {"max_depth": 10, "min_samples_leaf": 2, "random_state": RANDOM_STATE}

# Simplified column name -> standard name used in this project
ALIASES = {
    "beveragecategory": "category", "category": "category",
    "beverage": "beverage", "beveragename": "beverage", "drink": "beverage", "drinkname": "beverage",
    "beverageprep": "prep", "preparation": "prep", "size": "prep",
    "calories": "calories",
    "totalfat": "total_fat", "fat": "total_fat",
    "saturatedfat": "saturated_fat", "transfat": "trans_fat",
    "cholesterol": "cholesterol", "sodium": "sodium",
    "totalcarbohydrates": "carbs", "totalcarbohydrate": "carbs", "carbohydrates": "carbs",
    "dietaryfibre": "fibre", "dietaryfiber": "fibre", "fiber": "fibre",
    "sugars": "sugars", "sugar": "sugars", "protein": "protein",
    "vitamina": "vitamin_a", "vitaminc": "vitamin_c",
    "calcium": "calcium", "iron": "iron", "caffeine": "caffeine",
}

# Standard name -> (label shown to users, unit)
NUTRIENTS = {
    "calories": ("Calories", "kcal"), "total_fat": ("Total fat", "g"),
    "saturated_fat": ("Saturated fat", "g"), "trans_fat": ("Trans fat", "g"),
    "cholesterol": ("Cholesterol", "mg"), "sodium": ("Sodium", "mg"),
    "carbs": ("Total carbohydrates", "g"), "fibre": ("Dietary fibre", "g"),
    "sugars": ("Sugars", "g"), "protein": ("Protein", "g"),
    "caffeine": ("Caffeine", "mg"), "vitamin_a": ("Vitamin A", "% DV"),
    "vitamin_c": ("Vitamin C", "% DV"), "calcium": ("Calcium", "% DV"),
    "iron": ("Iron", "% DV"),
}

# Fat, carbohydrates and protein are what calories are calculated from, so using
# them (or their parts, such as sugars) would leak the answer. They are excluded.
CATEGORICAL_FEATURES = ["category", "beverage", "prep"]
NUMERIC_FEATURES = ["sodium", "cholesterol", "caffeine"]


def simplify(name):
    """Turn ' Total Fat (g)' or 'Total_Fat_g' into 'totalfat'."""
    text = re.sub(r"\(.*?\)", "", str(name)).strip().lower()
    text = re.sub(r"_(g|mg)$", "", text)
    return re.sub(r"[^a-z]", "", text)


def find_data_file():
    for path in DATA_FILES:
        if path.exists():
            return path
    raise FileNotFoundError("Dataset not found. Put the Kaggle CSV at data/starbucks.csv.")


def load_raw_data():
    return pd.read_csv(find_data_file())


def clean_data(raw):
    """Return (clean table, list of notes about unreadable values)."""
    data = raw.copy()
    mapping = {}
    for column in data.columns:
        standard = ALIASES.get(simplify(column))
        if standard and standard not in mapping.values():
            mapping[column] = standard
    data = data[list(mapping)].rename(columns=mapping)

    missing = [name for name in ("beverage", "calories") if name not in data.columns]
    if missing:
        raise ValueError(f"The CSV is missing required column(s): {', '.join(missing)}. "
                         "Check that you downloaded the drink menu file.")

    for column, default in (("category", "All drinks"), ("prep", "Standard")):
        if column not in data.columns:
            data[column] = default
    for column in CATEGORICAL_FEATURES:
        data[column] = data[column].fillna("Unknown").astype(str).str.split().str.join(" ")

    notes = []
    for column in [c for c in data.columns if c in NUTRIENTS]:
        text = data[column].astype("string").str.replace(r"[%,]", "", regex=True).str.strip()
        numbers = pd.to_numeric(text, errors="coerce").astype("float64")
        unreadable = text[numbers.isna() & text.notna()]
        if len(unreadable):
            values = ", ".join(sorted(set(unreadable)))
            notes.append(f"{NUTRIENTS[column][0]}: {len(unreadable)} value(s) treated as missing ({values}).")
        data[column] = numbers

    data = data.dropna(subset=["calories"]).drop_duplicates().reset_index(drop=True)
    if len(data) < 20:
        raise ValueError("Fewer than 20 usable rows. The model cannot be trained reliably.")
    return data, notes


def build_pipeline(numeric, categorical):
    preprocessing = ColumnTransformer([
        ("numbers", SimpleImputer(strategy="median"), numeric),
        ("text", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    return Pipeline([("preprocessing", preprocessing),
                     ("tree", DecisionTreeRegressor(**TREE_SETTINGS))])


def scores(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    return {"MAE": mean_absolute_error(actual, predicted), "MSE": mse,
            "RMSE": float(np.sqrt(mse)), "R2": r2_score(actual, predicted)}


def train_model(data):
    """Train on 80% of rows, evaluate on the other 20%."""
    numeric = [c for c in NUMERIC_FEATURES if c in data.columns and data[c].notna().any()]
    features = CATEGORICAL_FEATURES + numeric
    X, y = data[features], data["calories"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE)

    pipeline = build_pipeline(numeric, CATEGORICAL_FEATURES)
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    # Second check: every size of a tested drink is hidden during training
    unseen = None
    groups = data["beverage"]
    if groups.nunique() >= 5:
        guesses = cross_val_predict(build_pipeline(numeric, CATEGORICAL_FEATURES),
                                    X, y, groups=groups, cv=GroupKFold(n_splits=5))
        unseen = scores(y, guesses)

    return {
        "pipeline": pipeline, "features": features,
        "train_size": len(X_train), "test_size": len(X_test),
        "test_index": set(X_test.index), "metrics": scores(y_test, predictions),
        "unseen_metrics": unseen,
        "results": pd.DataFrame({"actual": y_test, "predicted": predictions}),
    }


if __name__ == "__main__":  # python model.py
    table, warnings = clean_data(load_raw_data())
    result = train_model(table)
    print("Features:", result["features"])
    print("Test scores:", {k: round(v, 2) for k, v in result["metrics"].items()})
    if result["unseen_metrics"]:
        print("Unseen-drink scores:", {k: round(v, 2) for k, v in result["unseen_metrics"].items()})
    for warning in warnings:
        print("Note:", warning)
    joblib.dump(result["pipeline"], BASE_DIR / "model.joblib")
    print("Saved model.joblib")
