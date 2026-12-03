import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

FEATURES = [
    "cgpa",
    "programming_score",
    "aptitude_score",
    "communication_score",
    "technical_score",
    "interview_score",
    "projects",
    "internship_experience",
]

FEATURE_LABELS = {
    "cgpa": "CGPA",
    "programming_score": "Programming",
    "aptitude_score": "Aptitude",
    "communication_score": "Communication",
    "technical_score": "Technical",
    "interview_score": "Mock interview",
    "projects": "Projects",
    "internship_experience": "Internship",
}

SCORE_FIELDS = [
    "programming_score",
    "aptitude_score",
    "communication_score",
    "technical_score",
    "interview_score",
]


def generate_synthetic_dataset(size=1200, seed=42):
    if size < 1:
        raise ValueError("The synthetic dataset must contain at least one record.")
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(
        {
            "cgpa": np.clip(rng.normal(7.0, 1.15, size), 3.0, 10.0),
            "programming_score": rng.integers(25, 101, size),
            "aptitude_score": rng.integers(25, 101, size),
            "communication_score": rng.integers(25, 101, size),
            "technical_score": rng.integers(25, 101, size),
            "interview_score": rng.integers(20, 101, size),
            "projects": rng.integers(0, 9, size),
            "internship_experience": rng.binomial(1, 0.42, size),
        }
    )
    rubric = (
        data["cgpa"] / 10 * 100 * 0.16
        + data["programming_score"] * 0.15
        + data["aptitude_score"] * 0.14
        + data["communication_score"] * 0.12
        + data["technical_score"] * 0.15
        + data["interview_score"] * 0.13
        + np.minimum(data["projects"], 6) / 6 * 100 * 0.10
        + data["internship_experience"] * 100 * 0.05
        + rng.normal(0, 5, size)
    )
    data["placement_label"] = (rubric >= 62).astype(int)
    return data


class PlacementPredictor:
    def __init__(self):
        self.dataset = generate_synthetic_dataset()
        self.models = {
            "Logistic Regression": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
                ]
            ),
            "Decision Tree": DecisionTreeClassifier(
                max_depth=7, min_samples_leaf=8, random_state=42
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=180,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        }
        features_train, features_test, labels_train, labels_test = train_test_split(
            self.dataset[FEATURES],
            self.dataset["placement_label"],
            test_size=0.2,
            random_state=42,
            stratify=self.dataset["placement_label"],
        )
        self.models_test_data = (features_test, labels_test)
        self.evaluation = {}
        for name, model in self.models.items():
            model.fit(features_train, labels_train)
            predictions = model.predict(features_test)
            self.evaluation[name] = {
                "accuracy": accuracy_score(labels_test, predictions),
                "precision": precision_score(labels_test, predictions, zero_division=0),
                "recall": recall_score(labels_test, predictions, zero_division=0),
                "f1": f1_score(labels_test, predictions, zero_division=0),
                "confusion_matrix": confusion_matrix(
                    labels_test, predictions, labels=[0, 1]
                ).tolist(),
            }

    def predict(self, student):
        features = pd.DataFrame(
            [{feature: student[feature] for feature in FEATURES}], columns=FEATURES
        )
        probability = float(self.models["Random Forest"].predict_proba(features)[0, 1])
        category = (
            "Placement Ready"
            if probability >= 0.75
            else "Developing"
            if probability >= 0.50
            else "Needs Focus"
        )
        return {"probability": probability, "category": category}


def get_recommendations(student):
    recommendations = []
    suggestions = {
        "programming_score": (
            "Build a weekly coding routine: solve problems, review complexity, and "
            "publish one polished project."
        ),
        "aptitude_score": (
            "Practice timed quantitative, logical-reasoning, and verbal aptitude sets; "
            "review every incorrect answer."
        ),
        "communication_score": (
            "Rehearse concise project explanations and join regular peer presentation "
            "or mock group-discussion practice."
        ),
        "technical_score": (
            "Choose a target role and strengthen its core concepts with hands-on "
            "exercises and revision notes."
        ),
        "interview_score": (
            "Schedule mock interviews and practise structured answers with specific "
            "examples of your contributions."
        ),
    }
    for field, message in suggestions.items():
        score = float(student.get(field, 0))
        if score < 65:
            recommendations.append(
                {"area": FEATURE_LABELS[field], "score": score, "message": message}
            )
    if int(student.get("projects", 0)) < 2:
        recommendations.append(
            {
                "area": "Projects",
                "score": int(student.get("projects", 0)),
                "message": (
                    "Complete at least two end-to-end projects and document the problem, "
                    "your approach, and measurable results."
                ),
            }
        )
    if not int(student.get("internship_experience", 0)):
        recommendations.append(
            {
                "area": "Experience",
                "score": 0,
                "message": (
                    "Seek an internship, volunteer assignment, or collaborative project "
                    "to gain practical team experience."
                ),
            }
        )
    if not recommendations:
        recommendations.append(
            {
                "area": "Keep progressing",
                "score": 100,
                "message": (
                    "Your profile is strong across the tracked skills. Keep practising "
                    "interviews and tailor your portfolio to each role."
                ),
            }
        )
    return recommendations
