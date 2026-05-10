# API Documentation

## Overview

This project exposes a small Flask web interface for:

- user signup
- user login/logout
- disease risk prediction
- prediction history

It is **not a REST/JSON API** today. All exposed endpoints return rendered HTML pages, use form submissions, and rely on a Flask session cookie for authentication.

Base URL during local development:

```text
http://127.0.0.1:5000
```

## Authentication

Authentication is session-based.

- After a successful login, the app stores `user_id` in the Flask session.
- Protected routes redirect unauthenticated users to `/login`.

## Endpoints

### `GET /signup`

Renders the signup page.

**Authentication**

- Public

**Response**

- `200 OK` with the signup HTML form
- If the user is already logged in, redirects to `/`

---

### `POST /signup`

Creates a new user account.

**Authentication**

- Public

**Form fields**

| Field | Type | Required | Description |
|---|---|---:|---|
| `username` | string | Yes | Unique username used for login |
| `full_name` | string | Yes | User's display name |
| `password` | string | Yes | Account password |
| `confirm_password` | string | Yes | Must match `password` |

**Behavior**

- Validates that required fields are present
- Validates `password == confirm_password`
- Generates a unique patient ID in the format `PT-XXXXXXXX`
- Stores the user in SQLite with a hashed password

**Response**

- On success: redirect to `/login` with flash messages
- On validation failure: re-render signup page with an error message
- If `username` already exists: re-render signup page with an error message

---

### `GET /login`

Renders the login page.

**Authentication**

- Public

**Response**

- `200 OK` with the login HTML form
- If the user is already logged in, redirects to `/`

---

### `POST /login`

Authenticates a user.

**Authentication**

- Public

**Form fields**

| Field | Type | Required | Description |
|---|---|---:|---|
| `username` | string | Yes | Existing username |
| `password` | string | Yes | Plain-text password checked against stored hash |

**Behavior**

- Looks up the user by `username`
- Verifies the password hash
- Stores `user_id` in the session on success

**Response**

- On success: redirect to `/`
- On failure: re-render login page with `Invalid username or password.`

---

### `GET /logout`

Logs the user out.

**Authentication**

- Public

**Behavior**

- Clears the Flask session

**Response**

- Redirect to `/login`

---

### `GET /`

Renders the main prediction dashboard.

**Authentication**

- Required

**Query parameters**

| Parameter | Type | Required | Description |
|---|---|---:|---|
| `disease` | string | No | Selected disease key: `diabetes`, `heart`, or `kidney` |

**Behavior**

- Loads model metadata from `models/metadata.json`
- Loads disease-specific input fields
- If the `disease` query parameter is missing or invalid, defaults to the first available disease

**Response**

- `200 OK` with the dashboard HTML page
- If the user is not authenticated: redirect to `/login`
- If model metadata is missing: page renders with an error flash asking to run `python train_models.py`

---

### `POST /`

Runs prediction for the selected disease and stores the result in history.

**Authentication**

- Required

**Common form field**

| Field | Type | Required | Description |
|---|---|---:|---|
| `disease` | string | Yes | One of `diabetes`, `heart`, `kidney` |

### Diabetes form fields

| Field | Type |
|---|---|
| `gender` | string |
| `race` | string |
| `age_years` | number |
| `weight_kg` | number |
| `blood_sugar_mg_dl` | number |
| `hba1c_percent` | number |
| `insulin_used` | boolean-like string |
| `diabetes_medication` | boolean-like string |
| `recent_med_change` | boolean-like string |

Accepted boolean-like values include values such as `1`, `0`, `yes`, `no`, `true`, `false`.

### Heart form fields

| Field | Type |
|---|---|
| `age_years` | number |
| `sex` | string |
| `bmi` | number |
| `systolic_bp` | number |
| `cholesterol_mg_dl` | number |
| `blood_sugar_mg_dl` | number |
| `physical_activity_minutes` | number |
| `smoker` | boolean-like string |
| `previous_stroke` | boolean-like string |
| `difficulty_walking` | boolean-like string |

### Kidney form fields

| Field | Type |
|---|---|
| `age_years` | number |
| `blood_pressure_mmhg` | number |
| `specific_gravity` | number |
| `albumin` | number |
| `sugar` | number |
| `random_blood_glucose_mg_dl` | number |
| `blood_urea_mg_dl` | number |
| `serum_creatinine_mg_dl` | number |
| `sodium_meq_l` | number |
| `potassium_meq_l` | number |

**Behavior**

- Parses input using metadata defaults when fields are missing or invalid
- Loads four trained models for the selected disease:
  - Random Forest
  - SVM
  - Logistic Regression
  - XGBoost
- Computes each model's positive-class probability
- Computes:
  - per-model risk percentages
  - ensemble risk percentage as the mean of all model probabilities
  - health score
  - risk category
  - prevention tips
- Saves the prediction to SQLite

**Rendered result fields**

The response is HTML, but the template receives a `prediction_result` object with this shape:

```json
{
  "disease_label": "Diabetes",
  "patient_id": "PT-1234ABCD",
  "ensemble_percent": 64.25,
  "ensemble_band": "Moderate",
  "algo_cards": [
    {
      "name": "Random Forest",
      "risk_percent": 61.32,
      "band": "Moderate",
      "color": "#0d6efd"
    }
  ],
  "chart_labels": ["Random Forest", "SVM", "Logistic Regression", "XGBoost"],
  "chart_values": [61.32, 67.1, 58.9, 69.68],
  "chart_colors": ["#0d6efd", "#20c997", "#fd7e14", "#dc3545"],
  "best_model": "XGBoost",
  "health_score": 62.98,
  "health_category": "Moderate",
  "health_badge": "Watch",
  "prevention_tips": [
    "Reduce high-sugar foods and monitor blood sugar more frequently."
  ]
}
```

**Response**

- `200 OK` with rendered HTML
- If the user is not authenticated: redirect to `/login`

---

### `GET /history`

Shows the authenticated user's recent predictions.

**Authentication**

- Required

**Behavior**

- Loads up to 30 most recent predictions for the current user
- Decodes saved JSON fields for:
  - input values
  - per-model predictions
  - prevention tips

**Response**

- `200 OK` with rendered history HTML
- If the user is not authenticated: redirect to `/login`

## Internal Prediction Logic

The app computes:

- `ensemble_risk`: average of all model probabilities, stored as a percentage
- `health_score`: `70% ensemble risk + 30% clinical factor score`
- `risk_category`: based on a combined score of ensemble risk and clinical factor score

### Risk band thresholds

| Score Range | Band |
|---|---|
| `< 35%` | Low |
| `35% to < 70%` | Moderate |
| `>= 70%` | High |

## Database Persistence

### `users` table

| Column | Type | Notes |
|---|---|---|
| `id` | integer | Primary key |
| `username` | text | Unique |
| `patient_id` | text | Unique, format `PT-XXXXXXXX` |
| `full_name` | text | Required |
| `password_hash` | text | Required |
| `created_at` | text | Timestamp |

### `predictions` table

| Column | Type | Notes |
|---|---|---|
| `id` | integer | Primary key |
| `user_id` | integer | Foreign key to `users.id` |
| `patient_id` | text | User's patient ID |
| `created_at` | text | Timestamp |
| `disease` | text | Disease label |
| `input_json` | text | Original submitted input |
| `predictions_json` | text | Per-model probabilities |
| `ensemble_risk` | real | Ensemble percentage |
| `health_score` | real | Computed health score |
| `risk_category` | text | Low, Moderate, or High |
| `prevention_json` | text | Prevention tips list |

## Notes For API Consumers

- There are currently no JSON endpoints.
- This app is intended for browser use with HTML forms.
- If you want, this can be extended into a REST API with endpoints such as:
  - `POST /api/signup`
  - `POST /api/login`
  - `POST /api/predict`
  - `GET /api/history`

## Using Swagger

Use the OpenAPI file `openapi.yaml` to inspect or import the project routes into Swagger-compatible tools.

### Steps

1. Install dependencies with `pip install -r requirements.txt`
2. Start the Flask app with `python app.py`
3. Open `http://127.0.0.1:5000/docs` to use the built-in Swagger UI
4. Or open Swagger Editor and import `openapi.yaml`
5. Set the server URL to `http://127.0.0.1:5000`
6. Expand an endpoint such as `GET /login` or `POST /`
7. Submit the request from Swagger if your Swagger tool supports form requests

### Important notes

- The application returns HTML, not JSON
- Authentication is based on the Flask `session` cookie
- Protected routes such as `/` and `/history` redirect to `/login` if you are not logged in
- For prediction requests, use `application/x-www-form-urlencoded` fields, not raw JSON
- Swagger is useful here mainly for route exploration and request structure

## Using Postman

Use the file `postman_collection.json` to import ready-made requests into Postman.

### Steps

1. Start the app with `python app.py`
2. Open Postman
3. Import `postman_collection.json`
4. Confirm the collection variable `baseUrl` is `http://127.0.0.1:5000`
5. Run requests in this order:
   - `Signup`
   - `Login`
   - `Dashboard` or one of the `Predict ...` requests
   - `Get Prediction History`

### Important notes

- Postman usually stores the login session cookie automatically after `POST /login`
- If cookies are disabled, protected routes will redirect to `/login`
- Prediction requests must be sent as `x-www-form-urlencoded`
- Responses will be HTML pages showing the rendered result

## Available Documentation Files

- `API_DOCUMENTATION.md`: human-readable route documentation
- `openapi.yaml`: Swagger/OpenAPI import file
- `postman_collection.json`: Postman import file
- `/docs`: built-in Swagger UI page served by Flask
- `/openapi.yaml`: OpenAPI spec served by Flask
