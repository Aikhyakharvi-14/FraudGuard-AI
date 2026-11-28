
import sqlite3
from pathlib import Path
from datetime import datetime


BASE_DIR = Path(__file__).resolve().parent.parent
DATABASE_PATH = BASE_DIR / "data" / "prediction_history.db"


def get_connection():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DATABASE_PATH)


def create_table():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                transaction_time TEXT NOT NULL,
                amount REAL NOT NULL,
                fraud_probability REAL NOT NULL,
                prediction INTEGER NOT NULL,
                risk_level TEXT NOT NULL
            )
        """)


def save_prediction(amount, fraud_probability, prediction, risk_level):
    with get_connection() as connection:
        connection.execute("""
            INSERT INTO predictions (
                transaction_time,
                amount,
                fraud_probability,
                prediction,
                risk_level
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            float(amount),
            float(fraud_probability),
            int(prediction),
            str(risk_level)
        ))


def get_prediction_history():
    with get_connection() as connection:
        return connection.execute("""
            SELECT
                id,
                transaction_time,
                amount,
                fraud_probability,
                prediction,
                risk_level
            FROM predictions
            ORDER BY id DESC
        """).fetchall()
def clear_prediction_history():
    with get_connection() as connection:
        connection.execute("DELETE FROM predictions")