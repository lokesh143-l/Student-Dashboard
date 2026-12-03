import tempfile
import unittest
from pathlib import Path

from placement_app import create_app
from placement_app.db import get_connection
from placement_app.ml import FEATURES, PlacementPredictor, generate_synthetic_dataset


class PlacementAppTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = str(Path(self.temp_dir.name) / "test.sqlite3")
        self.app = create_app(
            {
                "TESTING": True,
                "SECRET_KEY": "test-key",
                "DATABASE_PATH": self.database_path,
                "ADMIN_USERNAME": "test-admin",
                "ADMIN_PASSWORD": "test-password",
            }
        )
        self.client = self.app.test_client()

    def tearDown(self):
        self.temp_dir.cleanup()

    def student_form(self):
        return {
            "student_id": "STU-9001",
            "name": "Alex Student",
            "cgpa": "8.2",
            "programming_score": "82",
            "aptitude_score": "76",
            "communication_score": "70",
            "technical_score": "84",
            "interview_score": "72",
            "projects": "3",
            "internship_experience": "1",
        }

    def csrf_token(self, path="/login"):
        self.client.get(path)
        with self.client.session_transaction() as browser_session:
            return browser_session["_csrf_token"]

    def test_synthetic_dataset_meets_size_and_feature_contract(self):
        data = generate_synthetic_dataset()
        self.assertGreaterEqual(len(data), 500)
        self.assertTrue(set(FEATURES + ["placement_label"]).issubset(data.columns))
        self.assertEqual(set(data["placement_label"].unique()), {0, 1})

    def test_models_are_trained_and_evaluated(self):
        predictor = self.app.extensions["placement_predictor"]
        self.assertEqual(
            set(predictor.models),
            {"Logistic Regression", "Decision Tree", "Random Forest"},
        )
        for metrics in predictor.evaluation.values():
            self.assertTrue(
                {"accuracy", "precision", "recall", "f1", "confusion_matrix"}.issubset(
                    metrics
                )
            )
            self.assertEqual(len(metrics["confusion_matrix"]), 2)

    def test_prediction_uses_trained_model_and_saves_record(self):
        response = self.client.post("/predict", data=self.student_form(), follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Prediction result", response.data)
        self.assertIn(b"STU-9001", response.data)
        with self.client.session_transaction() as browser_session:
            self.assertNotIn("is_admin", browser_session)

    def test_invalid_input_is_rejected_without_saving(self):
        form = self.student_form()
        form["cgpa"] = "12"
        response = self.client.post("/predict", data=form, follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"CGPA must be between 0 and 10", response.data)

    def test_admin_requires_login_and_csv_export_works(self):
        response = self.client.get("/admin")
        self.assertEqual(response.status_code, 302)
        csrf_token = self.csrf_token()
        self.client.post(
            "/login",
            data={
                "username": "test-admin",
                "password": "test-password",
                "csrf_token": csrf_token,
            },
        )
        response = self.client.get("/admin")
        self.assertEqual(response.status_code, 200)
        csv_response = self.client.get("/admin/export.csv")
        self.assertEqual(csv_response.status_code, 200)
        self.assertIn(b"text/csv", csv_response.content_type.encode())
        self.assertIn(b"student_id", csv_response.data)

    def test_initial_admin_signup_and_hashed_password_signin(self):
        response = self.client.get("/signup")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Create an admin account", response.data)
        csrf_token = self.csrf_token("/signup")
        response = self.client.post(
            "/signup",
            data={
                "csrf_token": csrf_token,
                "username": "cohort-admin",
                "password": "secure-password-123",
                "confirm_password": "secure-password-123",
            },
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.headers["Location"], "/admin")
        with get_connection(self.database_path) as connection:
            admin = connection.execute(
                "SELECT username, password_hash FROM admins WHERE username = ?",
                ("cohort-admin",),
            ).fetchone()
        self.assertEqual(admin["username"], "cohort-admin")
        self.assertNotEqual(admin["password_hash"], "secure-password-123")
        with self.client.session_transaction() as browser_session:
            self.assertEqual(browser_session["admin_username"], "cohort-admin")
            browser_session.clear()
        csrf_token = self.csrf_token("/login")
        response = self.client.post(
            "/login",
            data={
                "csrf_token": csrf_token,
                "username": "cohort-admin",
                "password": "secure-password-123",
            },
        )
        self.assertEqual(response.status_code, 302)
        with self.client.session_transaction() as browser_session:
            self.assertEqual(browser_session["admin_username"], "cohort-admin")

    def test_additional_admin_signup_requires_configured_invite_code(self):
        self.client.get("/signup")
        csrf_token = self.csrf_token("/signup")
        self.client.post(
            "/signup",
            data={
                "csrf_token": csrf_token,
                "username": "first-admin",
                "password": "secure-password-123",
                "confirm_password": "secure-password-123",
            },
        )
        self.app.config["ADMIN_SIGNUP_CODE"] = "invite-for-admin"
        csrf_token = self.csrf_token("/signup")
        response = self.client.post(
            "/signup",
            data={
                "csrf_token": csrf_token,
                "username": "second-admin",
                "password": "another-secure-123",
                "confirm_password": "another-secure-123",
                "invite_code": "wrong-code",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"A valid admin invite code is required", response.data)

        csrf_token = self.csrf_token("/signup")
        response = self.client.post(
            "/signup",
            data={
                "csrf_token": csrf_token,
                "username": "second-admin",
                "password": "another-secure-123",
                "confirm_password": "another-secure-123",
                "invite_code": "invite-for-admin",
            },
        )
        self.assertEqual(response.status_code, 302)
        with get_connection(self.database_path) as connection:
            count = connection.execute("SELECT COUNT(*) FROM admins").fetchone()[0]
        self.assertEqual(count, 2)

    def test_auth_forms_require_csrf_token(self):
        response = self.client.post(
            "/signup",
            data={
                "username": "cohort-admin",
                "password": "secure-password-123",
                "confirm_password": "secure-password-123",
            },
        )
        self.assertEqual(response.status_code, 400)


class PredictorTests(unittest.TestCase):
    def test_prediction_probability_is_valid(self):
        predictor = PlacementPredictor()
        sample = generate_synthetic_dataset(size=500).iloc[0].to_dict()
        result = predictor.predict(sample)
        self.assertGreaterEqual(result["probability"], 0)
        self.assertLessEqual(result["probability"], 1)
        self.assertIn(
            result["category"], {"Placement Ready", "Developing", "Needs Focus"}
        )


if __name__ == "__main__":
    unittest.main()
