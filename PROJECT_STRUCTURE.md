# Project Structure And Technologies

## Main Backend Files
- `app.py` : Flask app, authentication, prediction flow, health risk score, prevention suggestions
- `db.py` : SQLite database logic for users and prediction history
- `train_models.py` : model training and metadata generation

## Database File
- `predictions.db` : stores users, generated patient IDs, prediction history, health scores, and prevention tips

## Frontend Files
- `templates/auth.html` : signup and login page
- `templates/index.html` : main prediction dashboard
- `templates/history.html` : patient history page
- `static/style.css` : styling for the full UI

## Model Files
- `models/metadata.json` : feature definitions and model file references
- `models/*.pkl` : trained diabetes, heart, and kidney model files

## Dataset Files
- `diabetic_data.csv`
- `7_data.csv`
- `kidney_disease.csv`

## Technologies Used
- `Python`
- `Flask`
- `SQLite`
- `Pandas`
- `NumPy`
- `scikit-learn`
- `XGBoost`
- `Joblib`
- `HTML`
- `CSS`
- `Chart.js`

## Features Implemented
- Signup and login with username/password
- Auto-generated patient ID in the background
- Prediction history tracking
- Diabetes, heart disease, and kidney disease prediction
- Personalized health risk score
- Disease prevention suggestions
- Model comparison dashboard
