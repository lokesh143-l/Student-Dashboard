import hmac
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
from werkzeug.security import generate_password_hash

from .ml import FEATURES, generate_synthetic_dataset

RECORD_COLUMNS = [
    "id",
    "student_id",
    "name",
    *FEATURES,
    "placement_probability",
    "readiness_category",
    "placement_label",
    "created_at",
]


@contextmanager
def get_connection(database_path):
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database(database_path, predictor):
    Path(database_path).parent.mkdir(parents=True, exist_ok=True)
    with get_connection(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                name TEXT NOT NULL,
                cgpa REAL NOT NULL,
                programming_score REAL NOT NULL,
                aptitude_score REAL NOT NULL,
                communication_score REAL NOT NULL,
                technical_score REAL NOT NULL,
                interview_score REAL NOT NULL,
                projects INTEGER NOT NULL,
                internship_experience INTEGER NOT NULL,
                placement_probability REAL NOT NULL,
                readiness_category TEXT NOT NULL,
                placement_label INTEGER,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS admins (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL COLLATE NOCASE UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        count = connection.execute("SELECT COUNT(*) FROM students").fetchone()[0]
        if count == 0:
            sample = generate_synthetic_dataset(size=60, seed=314)
            for index, row in sample.iterrows():
                student = {feature: row[feature].item() for feature in FEATURES}
                probability = float(
                    predictor.models["Random Forest"].predict_proba(
                        pd.DataFrame([student], columns=FEATURES)
                    )[0, 1]
                )
                category = (
                    "Placement Ready"
                    if probability >= 0.75
                    else "Developing"
                    if probability >= 0.50
                    else "Needs Focus"
                )
                connection.execute(
                    """
                    INSERT INTO students (
                        student_id, name, cgpa, programming_score, aptitude_score,
                        communication_score, technical_score, interview_score, projects,
                        internship_experience, placement_probability, readiness_category,
                        placement_label
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"DEMO-{index + 1:03d}",
                        f"Sample Student {index + 1:02d}",
                        *[student[feature] for feature in FEATURES],
                        probability,
                        category,
                        int(row["placement_label"]),
                    ),
                )


def add_student(database_path, student, probability, category):
    with get_connection(database_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO students (
                student_id, name, cgpa, programming_score, aptitude_score,
                communication_score, technical_score, interview_score, projects,
                internship_experience, placement_probability, readiness_category
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                student["student_id"],
                student["name"],
                *[student[feature] for feature in FEATURES],
                probability,
                category,
            ),
        )
        return cursor.lastrowid


def list_records(database_path):
    with get_connection(database_path) as connection:
        return [
            dict(row)
            for row in connection.execute(
                "SELECT * FROM students ORDER BY created_at DESC, id DESC"
            ).fetchall()
        ]


def get_record_by_id(database_path, record_id):
    with get_connection(database_path) as connection:
        row = connection.execute(
            "SELECT * FROM students WHERE id = ?", (record_id,)
        ).fetchone()
        return dict(row) if row else None


def record_count(database_path):
    with get_connection(database_path) as connection:
        return connection.execute("SELECT COUNT(*) FROM students").fetchone()[0]


def admin_count(database_path):
    with get_connection(database_path) as connection:
        return connection.execute("SELECT COUNT(*) FROM admins").fetchone()[0]


def get_admin(database_path, username):
    with get_connection(database_path) as connection:
        row = connection.execute(
            "SELECT id, username, password_hash FROM admins WHERE username = ?",
            (username,),
        ).fetchone()
        return dict(row) if row else None


def register_admin(database_path, username, password, invite_code, configured_invite):
    password_hash = generate_password_hash(password)
    with get_connection(database_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        existing_admins = connection.execute(
            "SELECT COUNT(*) FROM admins"
        ).fetchone()[0]
        if existing_admins and (
            not configured_invite
            or not invite_code
            or not hmac.compare_digest(invite_code, configured_invite)
        ):
            raise ValueError("A valid admin invite code is required to register.")
        try:
            cursor = connection.execute(
                "INSERT INTO admins (username, password_hash) VALUES (?, ?)",
                (username, password_hash),
            )
        except sqlite3.IntegrityError:
            raise ValueError("That username is already registered.") from None
        return cursor.lastrowid


def clean_records(records):
    frame = pd.DataFrame(records)
    if frame.empty:
        return pd.DataFrame(columns=RECORD_COLUMNS)
    frame = frame.drop_duplicates(subset=["student_id"], keep="last").copy()
    numeric_columns = [
        "cgpa",
        "programming_score",
        "aptitude_score",
        "communication_score",
        "technical_score",
        "interview_score",
        "projects",
        "internship_experience",
        "placement_probability",
    ]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=numeric_columns)
    frame["cgpa"] = frame["cgpa"].clip(0, 10)
    for column in [
        "programming_score",
        "aptitude_score",
        "communication_score",
        "technical_score",
        "interview_score",
    ]:
        frame[column] = frame[column].clip(0, 100)
    frame["projects"] = frame["projects"].clip(lower=0).astype(int)
    frame["internship_experience"] = frame["internship_experience"].clip(0, 1).astype(int)
    frame["placement_probability"] = frame["placement_probability"].clip(0, 1)
    return frame


def summary_statistics(frame):
    skill_columns = [
        "programming_score",
        "aptitude_score",
        "communication_score",
        "technical_score",
        "interview_score",
    ]
    if frame.empty:
        return {
            "total_students": 0,
            "average_cgpa": 0,
            "average_aptitude": 0,
            "average_programming": 0,
            "readiness": {"Placement Ready": 0, "Developing": 0, "Needs Focus": 0},
            "skill_averages": [0] * len(skill_columns),
            "placement_rate": 0,
        }
    counts = frame["readiness_category"].value_counts()
    total = len(frame)
    return {
        "total_students": total,
        "average_cgpa": round(float(frame["cgpa"].mean()), 2),
        "average_aptitude": round(float(frame["aptitude_score"].mean()), 1),
        "average_programming": round(float(frame["programming_score"].mean()), 1),
        "readiness": {
            category: int(counts.get(category, 0))
            for category in ["Placement Ready", "Developing", "Needs Focus"]
        },
        "skill_averages": [
            round(float(frame[column].mean()), 1) for column in skill_columns
        ],
        "placement_rate": round(
            float(counts.get("Placement Ready", 0) / total * 100), 1
        ),
    }
