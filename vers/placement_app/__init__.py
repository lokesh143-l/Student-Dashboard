import os
import re
import secrets
from pathlib import Path

import pandas as pd
from flask import (
    Flask,
    Response,
    abort,
    flash,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.security import check_password_hash

from .db import (
    add_student,
    admin_count,
    clean_records,
    get_connection,
    get_admin,
    get_record_by_id,
    initialize_database,
    list_records,
    record_count,
    register_admin,
    summary_statistics,
)
from .ml import FEATURES, FEATURE_LABELS, PlacementPredictor, get_recommendations


def create_app(test_config=None):
    app = Flask(
        __name__,
        instance_relative_config=True,
        template_folder="../templates",
        static_folder="../static",
    )
    app.config.from_mapping(
        SECRET_KEY=os.environ.get("SECRET_KEY") or secrets.token_hex(32),
        DATABASE_PATH=os.environ.get(
            "DATABASE_PATH", str(Path(app.instance_path) / "students.sqlite3")
        ),
        ADMIN_USERNAME=os.environ.get("ADMIN_USERNAME", "admin"),
        ADMIN_PASSWORD=os.environ.get("ADMIN_PASSWORD", "change-me"),
        ADMIN_SIGNUP_CODE=os.environ.get("ADMIN_SIGNUP_CODE", ""),
        DEBUG=os.environ.get("FLASK_DEBUG", "").lower() == "true",
    )
    if test_config:
        app.config.update(test_config)
    os.makedirs(app.instance_path, exist_ok=True)

    predictor = PlacementPredictor()
    app.extensions["placement_predictor"] = predictor
    initialize_database(app.config["DATABASE_PATH"], predictor)

    def records_frame():
        return clean_records(list_records(app.config["DATABASE_PATH"]))

    @app.context_processor
    def inject_navigation_state():
        csrf_token = session.get("_csrf_token")
        if not csrf_token:
            csrf_token = secrets.token_urlsafe(32)
            session["_csrf_token"] = csrf_token
        return {
            "is_admin": bool(session.get("admin_id")),
            "csrf_token": csrf_token,
        }

    @app.get("/")
    def home():
        return render_template("home.html", model_count=len(predictor.models))

    @app.get("/dashboard")
    def dashboard():
        frame = records_frame()
        stats = summary_statistics(frame)
        chart_data = {
            "readiness": stats["readiness"],
            "skills": stats["skill_averages"],
            "cgpa": {
                "labels": ["< 5.0", "5.0–5.9", "6.0–6.9", "7.0–7.9", "8.0+"],
                "values": _cgpa_buckets(frame),
            },
            "programming": {
                "labels": ["0–39", "40–59", "60–79", "80–100"],
                "values": _score_buckets(frame, "programming_score"),
            },
        }
        return render_template(
            "dashboard.html",
            stats=stats,
            chart_data=chart_data,
            evaluation=predictor.evaluation,
        )

    @app.get("/analytics")
    def analytics():
        frame = records_frame()
        correlation_columns = FEATURES + ["placement_label"]
        correlations = frame[correlation_columns].corr().round(2)
        heatmap_path = Path(app.static_folder) / "images" / "correlation-heatmap.png"
        heatmap_path.parent.mkdir(parents=True, exist_ok=True)
        _save_correlation_heatmap(correlations, heatmap_path)
        return render_template(
            "analytics.html",
            stats=summary_statistics(frame),
            correlation_image=url_for("static", filename="images/correlation-heatmap.png"),
            chart_data={
                "labels": [FEATURE_LABELS[name] for name in FEATURES],
                "correlations": correlations["placement_label"].iloc[:-1].tolist(),
            },
        )

    @app.route("/predict", methods=["GET", "POST"])
    def predict():
        result = None
        form_data = request.form.to_dict() if request.method == "POST" else {}
        if request.method == "POST":
            try:
                student = _parse_student_form(request.form)
                prediction = predictor.predict(student)
                recommendations = get_recommendations(student)
                record_id = add_student(
                    app.config["DATABASE_PATH"],
                    student,
                    prediction["probability"],
                    prediction["category"],
                )
                result = {
                    **prediction,
                    "student": student,
                    "recommendations": recommendations,
                    "record_id": record_id,
                }
                flash("Prediction completed and student record saved.", "success")
            except ValueError as error:
                flash(str(error), "error")
        return render_template("predict.html", result=result, form_data=form_data)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            if not _valid_csrf_token():
                abort(400, description="The sign-in form expired. Please try again.")
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            administrator = (
                get_admin(app.config["DATABASE_PATH"], username)
                if len(password) <= 128
                else None
            )
            valid_account = len(password) <= 128 and (
                check_password_hash(administrator["password_hash"], password)
                if administrator
                else (
                    admin_count(app.config["DATABASE_PATH"]) == 0
                    and secrets.compare_digest(username, app.config["ADMIN_USERNAME"])
                    and secrets.compare_digest(password, app.config["ADMIN_PASSWORD"])
                )
            )
            if valid_account:
                session.clear()
                if administrator:
                    session["admin_id"] = administrator["id"]
                    session["admin_username"] = administrator["username"]
                else:
                    session["admin_id"] = -1
                    session["admin_username"] = username
                flash("Signed in successfully.", "success")
                return redirect(url_for("admin"))
            flash("Invalid username or password.", "error")
        return render_template(
            "login.html",
            is_signup=False,
            signup_enabled=_signup_enabled(app),
            signup_requires_invite=admin_count(app.config["DATABASE_PATH"]) > 0,
        )

    @app.route("/signup", methods=["GET", "POST"])
    def signup():
        existing_admins = admin_count(app.config["DATABASE_PATH"])
        signup_enabled = _signup_enabled(app)
        if request.method == "POST":
            if not _valid_csrf_token():
                abort(400, description="The sign-up form expired. Please try again.")
            if not signup_enabled:
                flash(
                    "Admin sign-up is closed. Configure an invite code to add an admin.",
                    "error",
                )
                return redirect(url_for("login"))
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            confirm_password = request.form.get("confirm_password", "")
            invite_code = request.form.get("invite_code", "")
            if not re.fullmatch(r"[A-Za-z0-9_-]{3,32}", username):
                flash(
                    "Username must be 3–32 characters: letters, numbers, underscores, or hyphens.",
                    "error",
                )
            elif len(password) < 12:
                flash("Choose a password with at least 12 characters.", "error")
            elif len(password) > 128:
                flash("Password must be 128 characters or fewer.", "error")
            elif password != confirm_password:
                flash("The password confirmation does not match.", "error")
            else:
                try:
                    admin_id = register_admin(
                        app.config["DATABASE_PATH"],
                        username,
                        password,
                        invite_code,
                        app.config["ADMIN_SIGNUP_CODE"],
                    )
                except ValueError as error:
                    flash(str(error), "error")
                else:
                    session.clear()
                    session["admin_id"] = admin_id
                    session["admin_username"] = username
                    flash("Admin account created. You are now signed in.", "success")
                    return redirect(url_for("admin"))
            existing_admins = admin_count(app.config["DATABASE_PATH"])
            signup_enabled = _signup_enabled(app)
        return render_template(
            "login.html",
            is_signup=True,
            signup_enabled=signup_enabled,
            signup_requires_invite=existing_admins > 0,
        )

    @app.post("/logout")
    def logout():
        if not _valid_csrf_token():
            abort(400, description="The sign-out form expired. Please try again.")
        session.clear()
        flash("You have been signed out.", "success")
        return redirect(url_for("home"))

    @app.get("/admin")
    def admin():
        if not session.get("admin_id"):
            flash("Sign in to access the admin panel.", "info")
            return redirect(url_for("login", next=url_for("admin")))
        query = request.args.get("q", "").strip()
        readiness = request.args.get("readiness", "").strip()
        frame = records_frame()
        if query:
            mask = frame["student_id"].str.contains(query, case=False, na=False) | frame[
                "name"
            ].str.contains(query, case=False, na=False)
            frame = frame[mask]
        if readiness in {"Placement Ready", "Developing", "Needs Focus"}:
            frame = frame[frame["readiness_category"] == readiness]
        return render_template(
            "admin.html",
            records=frame.sort_values("created_at", ascending=False).to_dict("records"),
            query=query,
            readiness=readiness,
            total=record_count(app.config["DATABASE_PATH"]),
        )

    @app.get("/admin/export.csv")
    def export_csv():
        if not session.get("admin_id"):
            flash("Sign in to download student records.", "info")
            return redirect(url_for("login"))
        frame = records_frame().drop(columns=["placement_label"], errors="ignore")
        return Response(
            frame.to_csv(index=False),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=student-records.csv"},
        )

    @app.get("/admin/student/<int:record_id>")
    def student_detail(record_id):
        if not session.get("admin_id"):
            flash("Sign in to access student records.", "info")
            return redirect(url_for("login"))
        student = get_record_by_id(app.config["DATABASE_PATH"], record_id)
        if student is None:
            return render_template("not_found.html"), 404
        return render_template(
            "student_detail.html",
            student=student,
            recommendations=get_recommendations(student),
        )

    return app


def _signup_enabled(app):
    return (
        admin_count(app.config["DATABASE_PATH"]) == 0
        or bool(app.config["ADMIN_SIGNUP_CODE"])
    )


def _valid_csrf_token():
    expected = session.get("_csrf_token", "")
    submitted = request.form.get("csrf_token", "")
    return bool(expected and submitted and secrets.compare_digest(expected, submitted))


def _parse_student_form(form):
    student_id = form.get("student_id", "").strip()
    name = form.get("name", "").strip()
    if not student_id or len(student_id) > 40:
        raise ValueError("Enter a student ID between 1 and 40 characters.")
    if not name or len(name) > 100:
        raise ValueError("Enter a student name between 1 and 100 characters.")

    student = {"student_id": student_id, "name": name}
    constraints = {
        "cgpa": (0, 10, "CGPA"),
        "programming_score": (0, 100, "Programming score"),
        "aptitude_score": (0, 100, "Aptitude score"),
        "communication_score": (0, 100, "Communication score"),
        "technical_score": (0, 100, "Technical knowledge score"),
        "interview_score": (0, 100, "Mock interview score"),
        "projects": (0, 100, "Number of projects"),
    }
    for field, (minimum, maximum, label) in constraints.items():
        try:
            value = float(form.get(field, ""))
        except (TypeError, ValueError):
            raise ValueError(f"{label} must be a number.") from None
        if not minimum <= value <= maximum:
            raise ValueError(f"{label} must be between {minimum} and {maximum}.")
        if field == "projects" and not value.is_integer():
            raise ValueError("Number of projects must be a whole number.")
        student[field] = int(value) if field == "projects" else value
    student["internship_experience"] = 1 if form.get("internship_experience") == "1" else 0
    return student


def _cgpa_buckets(frame):
    bins = [0, 5, 6, 7, 8, 10.01]
    return (
        pd.cut(frame["cgpa"], bins=bins, labels=False, right=False)
        .value_counts()
        .reindex(range(5), fill_value=0)
        .sort_index()
        .astype(int)
        .tolist()
    )


def _score_buckets(frame, column):
    bins = [-1, 39, 59, 79, 100]
    return (
        pd.cut(frame[column], bins=bins, labels=False)
        .value_counts()
        .reindex(range(4), fill_value=0)
        .sort_index()
        .astype(int)
        .tolist()
    )


def _save_correlation_heatmap(correlations, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    figure, axis = plt.subplots(figsize=(11, 8))
    sns.heatmap(
        correlations,
        annot=True,
        cmap="crest",
        center=0,
        fmt=".2f",
        linewidths=0.5,
        ax=axis,
    )
    axis.set_title("Student attributes & synthetic placement-label correlation")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
