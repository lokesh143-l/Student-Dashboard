# AI-Powered Student Performance & Placement Readiness Predictor

A local Flask data-science application for exploring student skills, estimating
placement readiness, and managing student records. It uses Python, Pandas,
NumPy, scikit-learn, Matplotlib, Seaborn, SQLite, and Chart.js.

## Run locally

1. Create and activate a virtual environment (recommended).
2. Install dependencies: `pip install -r requirements.txt`
3. Start the server: `python run.py`
4. Open <http://127.0.0.1:5000>.

Open **Admin login → Sign up** to create the initial administrator account.
Additional administrator registrations require `ADMIN_SIGNUP_CODE`; set this
environment variable and share its value only with trusted administrators.
The initial demo bootstrap login is `admin` / `change-me` until the first
administrator account is registered. Set `ADMIN_USERNAME`, `ADMIN_PASSWORD`,
`ADMIN_SIGNUP_CODE`, and `SECRET_KEY` environment variables before deployment.
The demo credentials and Flask's development server are for local use only;
use a production WSGI server, HTTPS, and securely managed secrets in production.
Passwords for registered admin accounts are stored as hashes in the SQLite database.

Set `DATABASE_PATH` to choose another SQLite database location. The default
database is created under `instance/` and is intentionally excluded from Git.

## Machine-learning methodology

At startup the application creates a reproducible synthetic cohort of 1,200
students. CGPA, skill scores, projects, and internship experience are sampled
as independent student attributes. A placement rubric score is then calculated:

| Input | Weight |
|---|---:|
| CGPA (scaled from 0–10 to 0–100) | 16% |
| Programming | 15% |
| Aptitude | 14% |
| Communication | 12% |
| Technical knowledge | 15% |
| Mock interview | 13% |
| Projects (capped at 6, scaled to 0–100) | 10% |
| Internship experience (0 or 100) | 5% |

Gaussian noise (standard deviation 5 rubric points) represents variation in
employer decisions. The synthetic binary label is 1 when the noisy rubric score
is at least 62, and 0 otherwise. These labels are illustrative—not real hiring
outcomes, guarantees, or claims about any protected group.

Logistic Regression (with standard scaling), Decision Tree, and Random Forest
are trained on the same stratified 80/20 train-test split. The test set is
held out from fitting, and only the eight submitted attributes are model inputs;
the rubric score and label are never features. Accuracy, precision, recall,
F1-score, and confusion matrices are shown for each model. The Random Forest
probability is used for student-facing predictions. Category cutoffs (0.75 and
0.50) are policy presentation bands applied to that probability, not separately
trained labels.

This synthetic setup is for demonstrating a workflow. It must not be used to
make consequential real-world admissions, employment, or placement decisions.

## Project layout

- `run.py` — development server entry point
- `placement_app/ml.py` — synthetic data, training, metrics, and recommendations
- `placement_app/db.py` — SQLite storage and data cleaning/analytics helpers
- `placement_app/__init__.py` — Flask routes and application factory
- `templates/`, `static/` — server-rendered pages, CSS, and Chart.js dashboard
- `tests/` — focused application and ML tests
