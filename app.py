import json
import os
from datetime import datetime
from functools import wraps
from typing import Any, Dict, List, Optional
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from flask import Flask, flash, redirect, render_template, request, send_file, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

from db import (
    create_user,
    get_all_predictions,
    get_prediction_by_id,
    get_recent_predictions,
    get_user_by_id,
    get_user_by_patient_id,
    get_user_by_username,
    init_db,
    save_prediction,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
METADATA_PATH = os.path.join(MODELS_DIR, "metadata.json")

app = Flask(__name__)
app.secret_key = "multi_disease_prediction_secret"

MODEL_CACHE: Dict[str, Dict[str, Any]] = {}
init_db()

UI_FEATURE_CONFIG: Dict[str, List[Dict[str, Any]]] = {
    "diabetes": [
        {"name": "gender", "label": "Gender"},
        {"name": "race", "label": "Race / Ethnicity"},
        {"name": "age_years", "label": "Age (years)"},
        {"name": "weight_kg", "label": "Weight (kg)"},
        {"name": "blood_sugar_mg_dl", "label": "Blood Sugar (mg/dL)"},
        {"name": "hba1c_percent", "label": "HbA1c (%)"},
        {"name": "insulin_used", "label": "Using Insulin", "widget": "boolean"},
        {"name": "diabetes_medication", "label": "Using Diabetes Medicine", "widget": "boolean"},
        {"name": "recent_med_change", "label": "Recent Diabetes Medicine Change", "widget": "boolean"},
    ],
    "heart": [
        {"name": "age_years", "label": "Age (years)"},
        {"name": "sex", "label": "Sex"},
        {"name": "bmi", "label": "BMI"},
        {"name": "systolic_bp", "label": "Systolic Blood Pressure (mmHg)"},
        {"name": "cholesterol_mg_dl", "label": "Total Cholesterol (mg/dL)"},
        {"name": "blood_sugar_mg_dl", "label": "Fasting Blood Sugar (mg/dL)"},
        {"name": "physical_activity_minutes", "label": "Exercise Minutes Per Week"},
        {"name": "smoker", "label": "Smoker", "widget": "boolean", "true_value": "Yes", "false_value": "No"},
        {"name": "previous_stroke", "label": "Previous Stroke", "widget": "boolean", "true_value": "Yes", "false_value": "No"},
        {"name": "difficulty_walking", "label": "Difficulty Walking", "widget": "boolean", "true_value": "Yes", "false_value": "No"},
    ],
    "kidney": [
        {"name": "age_years", "label": "Age (years)"},
        {"name": "blood_pressure_mmhg", "label": "Blood Pressure (mmHg)"},
        {"name": "specific_gravity", "label": "Specific Gravity"},
        {"name": "albumin", "label": "Albumin"},
        {"name": "sugar", "label": "Sugar"},
        {"name": "random_blood_glucose_mg_dl", "label": "Random Blood Glucose (mg/dL)"},
        {"name": "blood_urea_mg_dl", "label": "Blood Urea (mg/dL)"},
        {"name": "serum_creatinine_mg_dl", "label": "Serum Creatinine (mg/dL)"},
        {"name": "sodium_meq_l", "label": "Sodium (mEq/L)"},
        {"name": "potassium_meq_l", "label": "Potassium (mEq/L)"},
    ],
}


def login_required(view):
    @wraps(view)
    def wrapped_view(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to continue.", "error")
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped_view


def doctor_required(view):
    @wraps(view)
    def wrapped_view(*args, **kwargs):
        user = current_user()
        if not user:
            flash("Please log in to continue.", "error")
            return redirect(url_for("login"))
        if user.get("role") != "doctor":
            flash("Doctor dashboard access is restricted.", "error")
            return redirect(url_for("index"))
        return view(*args, **kwargs)

    return wrapped_view


def current_user() -> Optional[Dict[str, Any]]:
    user_id = session.get("user_id")
    if not user_id:
        return None
    return get_user_by_id(int(user_id))


def generate_patient_id() -> str:
    while True:
        patient_id = f"PT-{uuid4().hex[:8].upper()}"
        if not get_user_by_patient_id(patient_id):
            return patient_id


def load_metadata() -> Dict[str, Any]:
    if not os.path.exists(METADATA_PATH):
        return {}
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    for disease_key, disease_meta in metadata.items():
        disease_meta["ui_features"] = build_ui_features(disease_key, disease_meta.get("features", []))

    return metadata


def build_ui_features(disease_key: str, features: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    feature_map = {feature["name"]: dict(feature) for feature in features}
    configured = UI_FEATURE_CONFIG.get(disease_key)
    if not configured:
        return features[:10]

    ui_features: List[Dict[str, Any]] = []
    for item in configured:
        raw_feature = feature_map.get(item["name"])
        if not raw_feature:
            continue

        ui_feature = dict(raw_feature)
        ui_feature["label"] = item.get("label", raw_feature["name"])
        if item.get("widget") == "boolean":
            true_value = str(item.get("true_value", "1"))
            false_value = str(item.get("false_value", "0"))
            ui_feature["type"] = "boolean"
            ui_feature["options"] = [
                {"value": true_value, "label": "Yes"},
                {"value": false_value, "label": "No"},
            ]
            try:
                ui_feature["default"] = true_value if float(raw_feature.get("default", 0)) >= 1 else false_value
            except Exception:
                default_text = str(raw_feature.get("default", "")).strip().lower()
                ui_feature["default"] = true_value if default_text in {"yes", "present", "abnormal"} else false_value
        ui_features.append(ui_feature)
    return ui_features


def load_disease_models(disease_key: str, disease_meta: Dict[str, Any]) -> Dict[str, Any]:
    if disease_key in MODEL_CACHE:
        return MODEL_CACHE[disease_key]

    loaded = {}
    for algo_name, rel_path in disease_meta["model_files"].items():
        model_path = os.path.join(BASE_DIR, rel_path)
        loaded_model = joblib.load(model_path)
        estimator = getattr(loaded_model, "named_steps", {}).get("model")
        if estimator is not None and hasattr(estimator, "n_jobs"):
            try:
                estimator.n_jobs = 1
            except Exception:
                pass
        loaded[algo_name] = loaded_model
    MODEL_CACHE[disease_key] = loaded
    return loaded


def risk_band(prob: float) -> str:
    if prob < 0.35:
        return "Low"
    if prob < 0.70:
        return "Moderate"
    return "High"


def risk_badge(category: str) -> str:
    icons = {
        "Low": "Safe",
        "Moderate": "Watch",
        "High": "Alert",
    }
    return icons.get(category, "Watch")


def parse_input(feature_meta: List[Dict[str, Any]], form_data: Dict[str, str]) -> Dict[str, Any]:
    row: Dict[str, Any] = {}
    for feature in feature_meta:
        name = feature["name"]
        raw_val = form_data.get(name, "")
        if feature["type"] == "numeric":
            try:
                row[name] = float(raw_val)
            except Exception:
                if str(raw_val).strip().lower() in {"yes", "true", "y"}:
                    row[name] = 1.0
                elif str(raw_val).strip().lower() in {"no", "false", "n"}:
                    row[name] = 0.0
                else:
                    row[name] = float(feature["default"])
        else:
            row[name] = str(raw_val) if raw_val else str(feature["default"])
    return row


def build_form_values(feature_meta: List[Dict[str, Any]], submitted_data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    values: Dict[str, Any] = {feature["name"]: feature.get("default", "") for feature in feature_meta}
    if submitted_data:
        for feature in feature_meta:
            name = feature["name"]
            if name in submitted_data:
                values[name] = submitted_data.get(name, feature.get("default", ""))
    return values


def get_feature_label_map(disease_meta: Dict[str, Any]) -> Dict[str, str]:
    ui_features = disease_meta.get("ui_features", [])
    return {feature["name"]: feature.get("label", feature["name"]) for feature in ui_features}


def format_feature_value(value: Any) -> str:
    try:
        numeric = float(value)
        if numeric.is_integer():
            return str(int(numeric))
        return f"{numeric:.2f}"
    except Exception:
        return str(value)


def predict_probability(model: Any, input_df: pd.DataFrame) -> float:
    if hasattr(model, "predict_proba"):
        return float(model.predict_proba(input_df)[0, 1])
    score = float(model.decision_function(input_df)[0])
    return float(1.0 / (1.0 + np.exp(-score)))


def build_explanation(disease_meta: Dict[str, Any], model: Any, input_row: Dict[str, Any], predicted_prob: float) -> Dict[str, Any]:
    feature_meta = disease_meta["features"]
    label_map = get_feature_label_map(disease_meta)
    baseline_row = {feature["name"]: feature.get("default", "") for feature in feature_meta}
    contributions: List[Dict[str, Any]] = []

    for feature in feature_meta:
        feature_name = feature["name"]
        comparison_row = dict(input_row)
        comparison_row[feature_name] = baseline_row[feature_name]

        comparison_prob = predict_probability(model, pd.DataFrame([comparison_row]))
        impact = predicted_prob - comparison_prob
        if abs(impact) < 0.005:
            continue

        contributions.append(
            {
                "feature": feature_name,
                "label": label_map.get(feature_name, feature_name),
                "value": format_feature_value(input_row.get(feature_name)),
                "baseline": format_feature_value(baseline_row.get(feature_name)),
                "impact": round(impact * 100, 2),
                "direction": "up" if impact > 0 else "down",
            }
        )

    contributions.sort(key=lambda item: abs(item["impact"]), reverse=True)
    raising = [item for item in contributions if item["impact"] > 0][:3]
    lowering = [item for item in contributions if item["impact"] < 0][:3]

    if predicted_prob >= 0.5 and raising:
        headline = "High risk because"
    elif lowering:
        headline = "Lower risk because"
    else:
        headline = "Top risk drivers"

    return {
        "headline": headline,
        "summary": raising if raising else contributions[:3],
        "raising": raising,
        "lowering": lowering,
        "all_factors": contributions[:6],
        "method": "Local feature impact explanation",
    }


def hydrate_prediction_row(row: Dict[str, Any]) -> Dict[str, Any]:
    enriched = dict(row)
    enriched["input_data"] = json.loads(row["input_json"])
    enriched["predictions"] = json.loads(row["predictions_json"])
    enriched["prevention_tips"] = json.loads(row.get("prevention_json") or "[]")
    enriched["explanation"] = json.loads(row.get("explanation_json") or "{}")
    return enriched


def load_doctor_data(limit: int = 120) -> Dict[str, Any]:
    rows = get_all_predictions(limit=limit)
    hydrated_rows = [hydrate_prediction_row(row) for row in rows]

    total_predictions = len(hydrated_rows)
    unique_patients = len({row["patient_id"] for row in hydrated_rows})
    high_risk_rows = [row for row in hydrated_rows if row.get("risk_category") == "High"]
    avg_health_score = round(
        sum(float(row.get("health_score", 0)) for row in hydrated_rows) / total_predictions, 2
    ) if total_predictions else 0.0
    avg_model_risk = round(
        sum(float(row.get("ensemble_risk", 0)) for row in hydrated_rows) / total_predictions, 2
    ) if total_predictions else 0.0

    disease_counts: Dict[str, int] = {}
    risk_counts = {"Low": 0, "Moderate": 0, "High": 0}
    patient_summary: Dict[str, Dict[str, Any]] = {}
    for row in hydrated_rows:
        disease = row["disease"]
        disease_counts[disease] = disease_counts.get(disease, 0) + 1
        category = row.get("risk_category", "Low")
        risk_counts[category] = risk_counts.get(category, 0) + 1

        patient_key = row["patient_id"]
        snapshot = patient_summary.get(patient_key)
        if not snapshot:
            patient_summary[patient_key] = {
                "patient_id": row["patient_id"],
                "full_name": row.get("full_name") or "Unknown",
                "prediction_count": 1,
                "latest_row_id": row["id"],
                "latest_disease": row["disease"],
                "latest_risk": row["risk_category"],
                "latest_health_score": row["health_score"],
                "latest_created_at": row["created_at"],
            }
        else:
            snapshot["prediction_count"] += 1

    patient_cards = sorted(
        patient_summary.values(),
        key=lambda item: (item["prediction_count"], item["latest_health_score"]),
        reverse=True,
    )

    analytics = {
        "total_predictions": total_predictions,
        "unique_patients": unique_patients,
        "high_risk_count": len(high_risk_rows),
        "avg_health_score": avg_health_score,
        "avg_model_risk": avg_model_risk,
        "top_disease": max(disease_counts.items(), key=lambda item: item[1])[0] if disease_counts else "No data",
        "disease_labels": list(disease_counts.keys()),
        "disease_values": list(disease_counts.values()),
        "risk_labels": list(risk_counts.keys()),
        "risk_values": list(risk_counts.values()),
    }

    return {
        "rows": hydrated_rows,
        "analytics": analytics,
        "high_risk_rows": high_risk_rows,
        "patient_cards": patient_cards,
    }


def normalize_boolean(value: Any) -> bool:
    text = str(value).strip().lower()
    return text in {"1", "yes", "true", "y"}


def prevention_tips(disease_key: str, input_row: Dict[str, Any], score: float) -> List[str]:
    tips: List[str] = []

    if disease_key == "diabetes":
        if float(input_row.get("blood_sugar_mg_dl", 0)) >= 180:
            tips.append("Reduce high-sugar foods and monitor blood sugar more frequently.")
        if float(input_row.get("hba1c_percent", 0)) >= 6.5:
            tips.append("Schedule a diabetes review and repeat HbA1c testing soon.")
        if float(input_row.get("weight_kg", 0)) >= 85:
            tips.append("Aim for gradual weight reduction with a meal and activity plan.")
        if normalize_boolean(input_row.get("recent_med_change", 0)):
            tips.append("Track symptoms closely after medicine changes and follow up with your clinician.")
    elif disease_key == "heart":
        if float(input_row.get("systolic_bp", 0)) >= 130:
            tips.append("Lower blood pressure with salt reduction, exercise, and regular BP checks.")
        if float(input_row.get("cholesterol_mg_dl", 0)) >= 200:
            tips.append("Cut saturated fat intake and repeat a lipid profile after lifestyle changes.")
        if normalize_boolean(input_row.get("smoker", "No")):
            tips.append("Stopping smoking is one of the fastest ways to reduce heart risk.")
        if float(input_row.get("physical_activity_minutes", 0)) < 150:
            tips.append("Target at least 150 minutes of moderate activity each week.")
    elif disease_key == "kidney":
        if float(input_row.get("blood_pressure_mmhg", 0)) >= 130:
            tips.append("Control blood pressure to reduce further kidney strain.")
        if float(input_row.get("serum_creatinine_mg_dl", 0)) >= 1.3:
            tips.append("Repeat kidney function tests and discuss creatinine trends with your doctor.")
        if float(input_row.get("random_blood_glucose_mg_dl", 0)) >= 200:
            tips.append("Improve glucose control because high sugar can worsen kidney damage.")
        if float(input_row.get("potassium_meq_l", 0)) > 5.2 or float(input_row.get("potassium_meq_l", 0)) < 3.5:
            tips.append("Review potassium intake and repeat labs if values stay out of range.")

    if score >= 70:
        tips.append("Arrange a clinical review soon because the current risk profile is high.")
    elif score >= 35:
        tips.append("Recheck these values regularly and act early on the abnormal ones.")

    if not tips:
        tips.append("Maintain regular exercise, balanced meals, hydration, and routine checkups.")

    return tips[:5]


def factor_score(disease_key: str, input_row: Dict[str, Any]) -> float:
    if disease_key == "diabetes":
        checks = [
            float(input_row.get("blood_sugar_mg_dl", 0)) >= 180,
            float(input_row.get("hba1c_percent", 0)) >= 6.5,
            float(input_row.get("age_years", 0)) >= 45,
            float(input_row.get("weight_kg", 0)) >= 85,
            normalize_boolean(input_row.get("insulin_used", 0)),
            normalize_boolean(input_row.get("diabetes_medication", 0)),
            normalize_boolean(input_row.get("recent_med_change", 0)),
        ]
    elif disease_key == "heart":
        checks = [
            float(input_row.get("systolic_bp", 0)) >= 130,
            float(input_row.get("cholesterol_mg_dl", 0)) >= 200,
            float(input_row.get("blood_sugar_mg_dl", 0)) >= 126,
            float(input_row.get("bmi", 0)) >= 30,
            float(input_row.get("physical_activity_minutes", 0)) < 150,
            normalize_boolean(input_row.get("smoker", "No")),
            normalize_boolean(input_row.get("previous_stroke", "No")),
            normalize_boolean(input_row.get("difficulty_walking", "No")),
            float(input_row.get("age_years", 0)) >= 55,
        ]
    else:
        sodium = float(input_row.get("sodium_meq_l", 0))
        potassium = float(input_row.get("potassium_meq_l", 0))
        checks = [
            float(input_row.get("blood_pressure_mmhg", 0)) >= 130,
            float(input_row.get("specific_gravity", 0)) < 1.015,
            float(input_row.get("albumin", 0)) >= 2,
            float(input_row.get("sugar", 0)) >= 1,
            float(input_row.get("random_blood_glucose_mg_dl", 0)) >= 200,
            float(input_row.get("blood_urea_mg_dl", 0)) >= 50,
            float(input_row.get("serum_creatinine_mg_dl", 0)) >= 1.3,
            sodium < 135 or sodium > 145,
            potassium < 3.5 or potassium > 5.2,
            float(input_row.get("age_years", 0)) >= 60,
        ]

    return round((sum(1 for check in checks if check) / max(len(checks), 1)) * 100.0, 2)


def categorize_health_risk(ensemble_percent: float, clinical_factor_score: float) -> str:
    combined_score = round((ensemble_percent * 0.5) + (clinical_factor_score * 0.5), 2)
    return risk_band(combined_score / 100.0)


def build_health_risk(disease_key: str, ensemble_percent: float, input_row: Dict[str, Any]) -> Dict[str, Any]:
    clinical_factor_score = factor_score(disease_key, input_row)
    health_score = round((ensemble_percent * 0.7) + (clinical_factor_score * 0.3), 2)
    category = categorize_health_risk(ensemble_percent, clinical_factor_score)
    return {
        "score": health_score,
        "category": category,
        "badge": risk_badge(category),
        "tips": prevention_tips(disease_key, input_row, health_score),
    }


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if current_user():
        user = current_user()
        return redirect(url_for("doctor_dashboard" if user and user.get("role") == "doctor" else "index"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        full_name = request.form.get("full_name", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not username or not full_name or not password:
            flash("All signup fields are required.", "error")
        elif password != confirm_password:
            flash("Passwords do not match.", "error")
        else:
            patient_id = generate_patient_id()
            ok = create_user(username, patient_id, full_name, generate_password_hash(password))
            if not ok:
                flash("Username already exists. Choose another one.", "error")
            else:
                flash(f"Account created successfully. Your patient ID is {patient_id}.", "success")
                flash("Please log in with your username and password.", "success")
                return redirect(url_for("login"))

    return render_template("auth.html", page_title="Sign Up", mode="signup")


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user():
        user = current_user()
        return redirect(url_for("doctor_dashboard" if user and user.get("role") == "doctor" else "index"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        user = get_user_by_username(username)

        if not user or not check_password_hash(user["password_hash"], password):
            flash("Invalid username or password.", "error")
        else:
            session["user_id"] = user["id"]
            flash("Logged in successfully.", "success")
            if user.get("role") == "doctor":
                return redirect(url_for("doctor_dashboard"))
            return redirect(url_for("index"))

    return render_template("auth.html", page_title="Login", mode="login")


@app.route("/logout")
def logout():
    session.clear()
    flash("Logged out.", "success")
    return redirect(url_for("login"))


@app.route("/", methods=["GET", "POST"])
@login_required
def index():
    metadata = load_metadata()
    user = current_user()
    if user and user.get("role") == "doctor":
        return redirect(url_for("doctor_dashboard"))
    if not metadata:
        flash("No trained models found. Run: python train_models.py", "error")
        return render_template("index.html", metadata={}, disease_key=None, current_user=user)

    disease_keys = list(metadata.keys())
    selected_disease = request.args.get("disease", disease_keys[0])
    if selected_disease not in metadata:
        selected_disease = disease_keys[0]

    disease_meta = metadata[selected_disease]
    prediction_result = None
    form_values = build_form_values(disease_meta.get("ui_features", disease_meta.get("features", [])[:10]))

    if request.method == "POST":
        selected_disease = request.form.get("disease", selected_disease)
        if selected_disease not in metadata:
            selected_disease = disease_keys[0]
        disease_meta = metadata[selected_disease]
        form_values = build_form_values(
            disease_meta.get("ui_features", disease_meta.get("features", [])[:10]),
            request.form,
        )

        input_row = parse_input(disease_meta["features"], request.form)
        input_df = pd.DataFrame([input_row])
        models = load_disease_models(selected_disease, disease_meta)

        algo_probs = {}
        for algo_name, model in models.items():
            if hasattr(model, "predict_proba"):
                prob = float(model.predict_proba(input_df)[0, 1])
            else:
                score = float(model.decision_function(input_df)[0])
                prob = float(1.0 / (1.0 + np.exp(-score)))
            algo_probs[algo_name] = prob

        ensemble = float(np.mean(list(algo_probs.values())))
        ensemble_percent = round(ensemble * 100, 2)
        health_risk = build_health_risk(selected_disease, ensemble_percent, input_row)
        best_model_name = disease_meta["best_model"]
        explanation = build_explanation(
            disease_meta=disease_meta,
            model=models[best_model_name],
            input_row=input_row,
            predicted_prob=algo_probs[best_model_name],
        )
        colors = ["#0d6efd", "#20c997", "#fd7e14", "#dc3545"]

        algo_cards = []
        for idx, (algo_name, prob) in enumerate(algo_probs.items()):
            algo_cards.append(
                {
                    "name": algo_name,
                    "risk_percent": round(prob * 100, 2),
                    "band": risk_band(prob),
                    "color": colors[idx % len(colors)],
                }
            )

        prediction_result = {
            "disease_label": disease_meta["label"],
            "patient_id": user["patient_id"],
            "ensemble_percent": ensemble_percent,
            "ensemble_band": risk_band(ensemble),
            "algo_cards": algo_cards,
            "chart_labels": list(algo_probs.keys()),
            "chart_values": [round(v * 100, 2) for v in algo_probs.values()],
            "chart_colors": colors[: len(algo_probs)],
            "best_model": best_model_name,
            "health_score": health_risk["score"],
            "health_category": health_risk["category"],
            "health_badge": health_risk["badge"],
            "prevention_tips": health_risk["tips"],
            "explanation": explanation,
        }

        prediction_id = save_prediction(
            user_id=user["id"],
            patient_id=user["patient_id"],
            disease=disease_meta["label"],
            input_data=input_row,
            predictions={k: round(v * 100, 4) for k, v in algo_probs.items()},
            ensemble_risk=round(ensemble * 100, 4),
            health_score=health_risk["score"],
            risk_category=health_risk["category"],
            prevention_tips=health_risk["tips"],
            explanation=explanation,
        )
        prediction_result["prediction_id"] = prediction_id
        prediction_result["explain_url"] = url_for("explain_prediction", prediction_id=prediction_id)

    return render_template(
        "index.html",
        metadata=metadata,
        disease_key=selected_disease,
        disease_meta=disease_meta,
        form_features=disease_meta.get("ui_features", disease_meta.get("features", [])[:10]),
        form_values=form_values,
        prediction_result=prediction_result,
        current_user=user,
    )


@app.route("/history")
@login_required
def history():
    user = current_user()
    if user and user.get("role") == "doctor":
        return redirect(url_for("doctor_dashboard"))
    rows = get_recent_predictions(user["id"], limit=30)
    for idx, row in enumerate(rows):
        rows[idx] = hydrate_prediction_row(row)
    return render_template("history.html", rows=rows, current_user=user)


@app.route("/doctor")
@doctor_required
def doctor_dashboard():
    user = current_user()
    data = load_doctor_data()
    return render_template("doctor_dashboard.html", current_user=user, **data)


@app.route("/doctor/patients")
@doctor_required
def doctor_patients():
    user = current_user()
    data = load_doctor_data()
    return render_template("doctor_patients.html", current_user=user, **data)


@app.route("/doctor/predictions")
@doctor_required
def doctor_predictions():
    user = current_user()
    data = load_doctor_data()
    return render_template("doctor_predictions.html", current_user=user, **data)


@app.route("/doctor/critical")
@doctor_required
def doctor_critical():
    user = current_user()
    data = load_doctor_data()
    return render_template("doctor_critical.html", current_user=user, **data)


@app.route("/explain/<int:prediction_id>")
@login_required
def explain_prediction(prediction_id: int):
    user = current_user()
    row = get_prediction_by_id(prediction_id)
    if not row:
        flash("Prediction record not found.", "error")
        return redirect(url_for("index"))

    if user.get("role") != "doctor" and int(row.get("user_id") or 0) != int(user["id"]):
        flash("You can only view your own explanation dashboards.", "error")
        return redirect(url_for("index"))

    row = hydrate_prediction_row(row)
    explanation = row.get("explanation", {})
    summary = explanation.get("summary", [])
    lowering = explanation.get("lowering", [])
    all_factors = explanation.get("all_factors", [])

    factor_labels = [factor["label"] for factor in all_factors]
    factor_impacts = [abs(float(factor["impact"])) for factor in all_factors]
    direction_colors = ["#ff8b8b" if float(factor["impact"]) > 0 else "#ffd6d6" for factor in all_factors]

    return render_template(
        "explain_dashboard.html",
        current_user=user,
        row=row,
        explanation=explanation,
        summary=summary,
        lowering=lowering,
        factor_labels=factor_labels,
        factor_impacts=factor_impacts,
        direction_colors=direction_colors,
    )


@app.route("/openapi.yaml")
def openapi_spec():
    spec_path = os.path.join(BASE_DIR, "openapi.yaml")
    return send_file(spec_path, mimetype="application/yaml")


@app.route("/docs")
def swagger_docs():
    return render_template("swagger_ui.html", spec_url=url_for("openapi_spec"))


@app.context_processor
def inject_now():
    return {"now": datetime.utcnow()}


if __name__ == "__main__":
    app.run(debug=True)
