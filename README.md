# Multi Disease Prediction (Flask + SQLite)

This project predicts risk for 3 diseases with 4 algorithms:
- Random Forest
- SVM
- Logistic Regression
- XGBoost

Datasets used:
- `diabetic_data.csv`
- `7_data.csv`
- `kidney_disease.csv`

## Project Files
- `train_models.py` : trains all disease models and saves `.pkl` files.
- `app.py` : Flask web app with HTML UI.
- `db.py` : SQLite database helpers.
- `templates/` : HTML templates.
- `static/style.css` : UI styling.
- `models/` : generated model files and metadata.
- `predictions.db` : SQLite database file (created at runtime).

## Train Models
```bash
pip install -r requirements.txt
python train_models.py
```

Training creates:
- `models/*.pkl` (individual model files for each disease + algorithm)
- `models/metadata.json` (feature schema, scores, model paths)

## Run Web App
```bash
python app.py
```
Open: `http://127.0.0.1:5000`

## Features
- Disease selection and dynamic input form
- Colored bar-graph algorithm comparison (no table required)
- Ensemble risk percentage and risk band
- SQLite prediction history page (`/history`)

## Documentation
- API / route documentation: `API_DOCUMENTATION.md`
- OpenAPI / Swagger spec: `openapi.yaml`
- Postman collection: `postman_collection.json`

## Swagger And Postman

### Swagger
1. Run the app with `python app.py`
2. Open `http://127.0.0.1:5000/docs` for built-in Swagger UI
3. Or import `openapi.yaml` into Swagger Editor manually
4. Set the server URL to `http://127.0.0.1:5000`

### Postman
1. Run the app with `python app.py`
2. Import `postman_collection.json`
3. Set `baseUrl` to `http://127.0.0.1:5000`
4. Use `Signup`, then `Login`, then the prediction requests

### Note
- These endpoints are HTML form endpoints, not JSON REST endpoints
- Authentication uses the Flask `session` cookie
