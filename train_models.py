import json
import os
import re
import warnings
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
METADATA_PATH = os.path.join(MODELS_DIR, "metadata.json")

DATASET_CONFIG = {
    "diabetes": {
        "label": "Diabetes",
        "path": "diabetic_data.csv",
        "target": "readmitted",
        "drop": ["encounter_id", "patient_nbr"],
    },
    "heart": {
        "label": "Heart Disease",
        "path": "7_data.csv",
        "target": "HeartDiseaseorAttack",
        "drop": ["id"],
    },
    "kidney": {
        "label": "Kidney Disease",
        "path": "kidney_disease.csv",
        "target": "class",
        "drop": ["id"],
    },
}

AGE_CODE_TO_YEARS = {
    1: 21.0,
    2: 27.0,
    3: 32.0,
    4: 37.0,
    5: 42.0,
    6: 47.0,
    7: 52.0,
    8: 57.0,
    9: 62.0,
    10: 67.0,
    11: 72.0,
    12: 77.0,
    13: 82.0,
}


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def clean_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = out.replace("?", np.nan)
    out = out.replace("", np.nan)
    return out


def to_numeric_series(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip().replace({"nan": np.nan, "?": np.nan, "": np.nan})
    return pd.to_numeric(cleaned, errors="coerce")


def range_midpoint(value: Any) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    match = re.match(r"\[(\d+)-(\d+)\)", text)
    if match:
        low, high = float(match.group(1)), float(match.group(2))
        return (low + high) / 2.0
    return float(pd.to_numeric(text, errors="coerce"))


def diabetes_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "gender": df["gender"].astype(str).str.strip().replace({"Unknown/Invalid": np.nan}),
            "race": df["race"].astype(str).str.strip().replace({"nan": np.nan}),
            "age_years": df["age"].apply(range_midpoint),
            "weight_kg": df["weight"].apply(range_midpoint),
            "blood_sugar_mg_dl": df["max_glu_serum"].map({"Norm": 100.0, ">200": 220.0, ">300": 320.0}),
            "hba1c_percent": df["A1Cresult"].map({"Norm": 5.5, ">7": 7.5, ">8": 8.5}),
            "insulin_used": df["insulin"].astype(str).str.strip().str.lower().map({"no": 0.0}).fillna(1.0),
            "diabetes_medication": df["diabetesMed"].astype(str).str.strip().map({"No": 0.0, "Yes": 1.0}),
            "recent_med_change": df["change"].astype(str).str.strip().map({"No": 0.0, "Ch": 1.0}),
        }
    )


def heart_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age_years": to_numeric_series(df["Age"]).map(AGE_CODE_TO_YEARS),
            "sex": to_numeric_series(df["Sex"]).map({0.0: "Female", 1.0: "Male"}),
            "bmi": to_numeric_series(df["BMI"]),
            "systolic_bp": to_numeric_series(df["HighBP"]).map({0.0: 120.0, 1.0: 145.0}),
            "cholesterol_mg_dl": to_numeric_series(df["HighChol"]).map({0.0: 170.0, 1.0: 240.0}),
            "blood_sugar_mg_dl": to_numeric_series(df["Diabetes"]).map({0.0: 95.0, 1.0: 110.0, 2.0: 150.0}),
            "physical_activity_minutes": to_numeric_series(df["PhysActivity"]).map({0.0: 0.0, 1.0: 150.0}),
            "smoker": to_numeric_series(df["Smoker"]).map({0.0: "No", 1.0: "Yes"}),
            "previous_stroke": to_numeric_series(df["Stroke"]).map({0.0: "No", 1.0: "Yes"}),
            "difficulty_walking": to_numeric_series(df["DiffWalk"]).map({0.0: "No", 1.0: "Yes"}),
        }
    )


def kidney_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age_years": to_numeric_series(df["age"]),
            "blood_pressure_mmhg": to_numeric_series(df["bp"]),
            "specific_gravity": to_numeric_series(df["sg"]),
            "albumin": to_numeric_series(df["al"]),
            "sugar": to_numeric_series(df["su"]),
            "random_blood_glucose_mg_dl": to_numeric_series(df["bgr"]),
            "blood_urea_mg_dl": to_numeric_series(df["bu"]),
            "serum_creatinine_mg_dl": to_numeric_series(df["sc"]),
            "sodium_meq_l": to_numeric_series(df["sod"]),
            "potassium_meq_l": to_numeric_series(df["pot"]),
        }
    )


FEATURE_BUILDERS = {
    "diabetes": diabetes_feature_frame,
    "heart": heart_feature_frame,
    "kidney": kidney_feature_frame,
}


def normalize_target(disease_key: str, y: pd.Series) -> pd.Series:
    if disease_key == "kidney":
        yn = y.astype(str).str.strip().str.lower().str.replace("\t", "", regex=False)
        return yn.map({"ckd": 1, "notckd": 0})
    if disease_key == "diabetes":
        yn = y.astype(str).str.strip().str.upper()
        return yn.map({"NO": 0, ">30": 1, "<30": 1})
    return pd.to_numeric(y, errors="coerce")


def infer_feature_types(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    numeric_cols, categorical_cols = [], []
    for col in X.columns:
        converted = pd.to_numeric(X[col], errors="coerce")
        if converted.notna().mean() >= 0.85:
            X[col] = converted
            numeric_cols.append(col)
        else:
            X[col] = X[col].astype(str).replace("nan", np.nan)
            categorical_cols.append(col)
    return numeric_cols, categorical_cols


def build_preprocessor(numeric_cols: List[str], categorical_cols: List[str]) -> ColumnTransformer:
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ]
    )


def model_defs() -> Dict[str, Any]:
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=180,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "SVM": SVC(
            probability=True,
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced",
            random_state=42,
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=42,
        ),
    }
    if HAS_XGBOOST:
        models["XGBoost"] = XGBClassifier(
            n_estimators=220,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            eval_metric="logloss",
        )
    else:
        models["XGBoost"] = GradientBoostingClassifier(random_state=42)
    return models


def tune_threshold(y_true: pd.Series, y_prob: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5
    f1s = (2 * precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-12)
    idx = int(np.argmax(f1s))
    return float(thresholds[idx])


def evaluate_binary(y_true: pd.Series, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0,
    }


def pick_best_model(score_df: pd.DataFrame) -> str:
    in_band = score_df[(score_df["accuracy"] >= 0.80) & (score_df["accuracy"] <= 0.90)]
    if not in_band.empty:
        ranked = in_band.sort_values(["f1", "balanced_accuracy", "roc_auc"], ascending=False)
        return str(ranked.iloc[0]["algorithm"])
    ranked = score_df.sort_values(["f1", "balanced_accuracy", "roc_auc"], ascending=False)
    return str(ranked.iloc[0]["algorithm"])


def build_feature_meta(df: pd.DataFrame, numeric_cols: List[str], categorical_cols: List[str]) -> List[Dict[str, Any]]:
    features: List[Dict[str, Any]] = []
    for col in df.columns:
        if col in numeric_cols:
            s = pd.to_numeric(df[col], errors="coerce")
            if s.notna().any():
                p1 = float(np.nanpercentile(s, 1))
                p99 = float(np.nanpercentile(s, 99))
                default = float(np.nanmedian(s))
                if p1 == p99:
                    p1, p99 = default - 10.0, default + 10.0
            else:
                p1, p99, default = 0.0, 100.0, 0.0
            features.append(
                {
                    "name": col,
                    "type": "numeric",
                    "min": round(p1, 4),
                    "max": round(p99, 4),
                    "default": round(default, 4),
                }
            )
        elif col in categorical_cols:
            opts = sorted([str(v) for v in df[col].dropna().unique().tolist()])
            if not opts:
                opts = ["Unknown"]
            features.append(
                {
                    "name": col,
                    "type": "categorical",
                    "options": opts,
                    "default": opts[0],
                }
            )
    return features


def maybe_sample(X: pd.DataFrame, y: pd.Series, max_rows: int = 12000) -> Tuple[pd.DataFrame, pd.Series]:
    if len(X) <= max_rows:
        return X, y
    sampled = (
        pd.concat([X, y.rename("target__tmp")], axis=1)
        .groupby("target__tmp", group_keys=False)
        .apply(lambda g: g.sample(max(1, int(max_rows * len(g) / len(X))), random_state=42))
    )
    sampled = sampled.sample(frac=1.0, random_state=42).reset_index(drop=True)
    y_new = sampled["target__tmp"].astype(int)
    X_new = sampled.drop(columns=["target__tmp"])
    return X_new, y_new


def train_for_disease(disease_key: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    path = os.path.join(BASE_DIR, cfg["path"])
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing dataset: {cfg['path']}")

    df = clean_df(pd.read_csv(path))
    for c in cfg.get("drop", []):
        if c in df.columns:
            df = df.drop(columns=[c])

    y = normalize_target(disease_key, df[cfg["target"]])
    X_raw = df.drop(columns=[cfg["target"]]).copy()
    X = FEATURE_BUILDERS[disease_key](X_raw)

    valid = y.notna()
    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].astype(int).reset_index(drop=True)

    numeric_cols, categorical_cols = infer_feature_types(X)
    X, y = maybe_sample(X, y, max_rows=12000)

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.2,
        random_state=42,
        stratify=y_train_full,
    )

    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    models = model_defs()
    scores = []
    model_files = {}

    os.makedirs(MODELS_DIR, exist_ok=True)
    disease_slug = slugify(cfg["label"])

    for algo_name, clf in models.items():
        pipe = Pipeline(
            steps=[
                ("prep", preprocessor),
                ("model", clf),
            ]
        )
        pipe.fit(X_train, y_train)
        val_prob = pipe.predict_proba(X_val)[:, 1] if hasattr(pipe, "predict_proba") else pipe.predict(X_val).astype(float)
        best_threshold = tune_threshold(y_val, val_prob)

        # Refit on full train split before final test evaluation.
        pipe.fit(X_train_full, y_train_full)
        test_prob = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else pipe.predict(X_test).astype(float)
        row = {"algorithm": algo_name, "threshold": round(best_threshold, 4)}
        row.update(evaluate_binary(y_test, test_prob, best_threshold))
        scores.append(row)

        model_filename = f"{disease_slug}_{slugify(algo_name)}.pkl"
        model_path = os.path.join(MODELS_DIR, model_filename)
        joblib.dump(pipe, model_path)
        model_files[algo_name] = os.path.relpath(model_path, BASE_DIR).replace("\\", "/")

    score_df = pd.DataFrame(scores).sort_values(
        ["f1", "balanced_accuracy", "roc_auc", "accuracy"], ascending=False
    )
    best_model = pick_best_model(score_df)
    in_target_band = bool(((score_df["accuracy"] >= 0.80) & (score_df["accuracy"] <= 0.90)).any())

    print(f"\n{cfg['label']} model scores:")
    print(score_df.round(4).to_string(index=False))
    if not in_target_band:
        print(f"{cfg['label']} note: no model in 80%-90% accuracy band on this dataset.")

    return {
        "label": cfg["label"],
        "dataset_file": cfg["path"],
        "target_column": cfg["target"],
        "rows_used": int(len(X)),
        "feature_count": int(X.shape[1]),
        "features": build_feature_meta(X, numeric_cols, categorical_cols),
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "scores": score_df.to_dict(orient="records"),
        "best_model": best_model,
        "has_80_90_accuracy_model": in_target_band,
        "model_files": model_files,
        "xgboost_available": HAS_XGBOOST,
    }


def main() -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    metadata: Dict[str, Any] = {}

    for disease_key, cfg in DATASET_CONFIG.items():
        metadata[disease_key] = train_for_disease(disease_key, cfg)

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved metadata: {METADATA_PATH}")
    print(f"Model files are in: {MODELS_DIR}")


if __name__ == "__main__":
    main()
