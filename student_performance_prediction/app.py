from pathlib import Path
import sqlite3
from datetime import datetime

import joblib
import pandas as pd
from flask import Flask, flash, redirect, render_template, request, url_for

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "student_performance_model.joblib"
DB_PATH = BASE_DIR / "instance" / "predictions.db"
FEATURES = ["study_hours", "attendance", "previous_marks", "assignment_completion"]

app = Flask(__name__)
app.config["SECRET_KEY"] = "change-this-secret-key-before-deployment"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Trained model not found. Run 'python train_model.py' before starting the app."
    )
model = joblib.load(MODEL_PATH)


def get_db_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    with get_db_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                study_hours REAL NOT NULL,
                attendance REAL NOT NULL,
                previous_marks REAL NOT NULL,
                assignment_completion REAL NOT NULL,
                predicted_performance TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        connection.commit()


initialize_database()


def validate_form(form):
    fields = {
        "study_hours": ("Study hours per day", 0, 24),
        "attendance": ("Attendance percentage", 0, 100),
        "previous_marks": ("Previous exam marks", 0, 100),
        "assignment_completion": ("Assignment completion percentage", 0, 100),
    }
    values = {}
    errors = []
    for key, (label, minimum, maximum) in fields.items():
        raw = form.get(key, "").strip()
        try:
            value = float(raw)
            if not minimum <= value <= maximum:
                errors.append(f"{label} must be between {minimum} and {maximum}.")
            else:
                values[key] = value
        except ValueError:
            errors.append(f"Please enter a valid number for {label.lower()}.")
    return values, errors


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return redirect(url_for("home"))

    values, errors = validate_form(request.form)
    if errors:
        for error in errors:
            flash(error, "error")
        return render_template("index.html", form_data=request.form), 400

    input_data = pd.DataFrame([[values[name] for name in FEATURES]], columns=FEATURES)
    prediction = str(model.predict(input_data)[0])

    with get_db_connection() as connection:
        cursor = connection.execute("""
            INSERT INTO predictions (
                study_hours, attendance, previous_marks,
                assignment_completion, predicted_performance, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
        """, (
            values["study_hours"], values["attendance"],
            values["previous_marks"], values["assignment_completion"],
            prediction, datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))
        prediction_id = cursor.lastrowid
        connection.commit()

    return render_template(
        "result.html", prediction=prediction, values=values,
        prediction_id=prediction_id
    )


@app.route("/history")
def history():
    with get_db_connection() as connection:
        records = connection.execute(
            "SELECT * FROM predictions ORDER BY id DESC"
        ).fetchall()
    return render_template("history.html", records=records)


@app.route("/history/<int:prediction_id>")
def prediction_detail(prediction_id):
    with get_db_connection() as connection:
        record = connection.execute(
            "SELECT * FROM predictions WHERE id = ?", (prediction_id,)
        ).fetchone()
    if record is None:
        flash("Prediction record not found.", "error")
        return redirect(url_for("history"))
    return render_template("detail.html", record=record)


if __name__ == "__main__":
    app.run(debug=True)
