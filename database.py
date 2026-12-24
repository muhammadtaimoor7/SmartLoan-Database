"""SQLite storage for SmartLoan users and loan application history."""
import sqlite3
import hashlib
import secrets
from pathlib import Path

DB_PATH = Path(__file__).with_name("smartloan.db")

def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def hash_password(password, salt=None):
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 180_000)
    return salt.hex(), digest.hex()

def initialize_database():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                salt TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS applications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                applicant_income REAL NOT NULL,
                coapplicant_income REAL NOT NULL,
                loan_amount REAL NOT NULL,
                loan_term INTEGER NOT NULL,
                credit_history INTEGER NOT NULL,
                education TEXT NOT NULL,
                self_employed TEXT NOT NULL,
                dependents TEXT NOT NULL,
                property_area TEXT NOT NULL,
                prediction TEXT NOT NULL,
                approval_probability REAL NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        """)

def register_user(username, password):
    salt, digest = hash_password(password)
    try:
        with get_connection() as conn:
            cur = conn.execute(
                "INSERT INTO users(username, salt, password_hash) VALUES (?, ?, ?)",
                (username.strip(), salt, digest)
            )
            return cur.lastrowid, None
    except Exception:
        return None, "Username already exists or could not be saved."

def authenticate_user(username, password):
    import hmac
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username.strip(),)).fetchone()
    if not row:
        return None
    salt = bytes.fromhex(row["salt"])
    _, digest = hash_password(password, salt)
    return row["id"] if hmac.compare_digest(digest, row["password_hash"]) else None

def save_application(user_id, values, prediction, probability):
    with get_connection() as conn:
        cur = conn.execute("""
            INSERT INTO applications(
                user_id, applicant_income, coapplicant_income, loan_amount,
                loan_term, credit_history, education, self_employed,
                dependents, property_area, prediction, approval_probability
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            user_id, values["ApplicantIncome"], values["CoapplicantIncome"],
            values["LoanAmount"], values["Loan_Amount_Term"],
            values["Credit_History"], values["Education"], values["Self_Employed"],
            values["Dependents"], values["Property_Area"], prediction, probability
        ))
        return cur.lastrowid

def get_user_history(user_id):
    with get_connection() as conn:
        return conn.execute("""
            SELECT id, prediction, approval_probability, loan_amount, created_at
            FROM applications WHERE user_id = ? ORDER BY id DESC
        """, (user_id,)).fetchall()
