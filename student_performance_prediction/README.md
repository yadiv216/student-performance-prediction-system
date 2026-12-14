# Student Performance Prediction System

An individual minor-project demo: a Flask web application that predicts a performance category (**Good**, **Average**, or **Poor**) from study hours, attendance, previous exam marks, and assignment completion.

## Features
- Student input form with server-side range validation
- Decision Tree classification model using scikit-learn
- Model persistence with Joblib
- Flask routes and Jinja2 templates
- SQLite prediction history and individual record details
- Responsive Bootstrap-based interface

## Project structure
```text
student_performance_prediction/
├── app.py
├── train_model.py
├── requirements.txt
├── data/
│   └── student_performance.csv
├── models/
│   └── student_performance_model.joblib
├── instance/                  # SQLite database is created here at runtime
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── result.html
│   ├── history.html
│   └── detail.html
└── static/css/style.css
```

## Run on Windows
1. Install Python 3.10 or later.
2. Extract this ZIP and open a terminal in the project folder.
3. Create and activate a virtual environment:
   ```powershell
   py -m venv .venv
   .venv\Scripts\activate
   ```
4. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
5. (Optional) Retrain the model:
   ```powershell
   python train_model.py
   ```
6. Start the website:
   ```powershell
   python app.py
   ```
7. Open `http://127.0.0.1:5000` in your browser.

## Run on macOS/Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train_model.py
python app.py
```
Then visit `http://127.0.0.1:5000`.

## Dataset note — important for your project report
The included CSV is **synthetic sample data generated for demonstrating the application**. Its labels are based on an illustrative rule with added random variation; it is not collected from real students and the model's reported accuracy is not evidence of real-world predictive performance. For a genuine academic evaluation, replace it with an approved, representative student dataset, document the source and consent/privacy safeguards, retrain the model, and evaluate it on a separate test set.

The model predicts an estimated category, not a student's ability or guaranteed future result. Avoid using it for high-stakes academic decisions.

## Input ranges
- Study hours: 0–24 hours per day
- Attendance: 0–100%
- Previous exam marks: 0–100
- Assignment completion: 0–100%

## Main routes
- `/` — home and student input form
- `/predict` — accepts the form and displays a prediction
- `/history` — lists saved predictions
- `/history/<id>` — shows one prediction record

## Before deployment
Change `SECRET_KEY`, turn off Flask debug mode, use a production WSGI server, and configure secure database access. This starter project is intended for local academic demonstration.
