"""Train and persist the TF-IDF + Stacking Ensemble disease prediction pipeline."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict

import joblib
import numpy as np
from sklearn.ensemble import StackingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import ComplementNB

from config import (
    CV_FOLDS,
    DATASET_PATH,
    MODEL_ARTIFACT_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    TOP_K_PREDICTIONS,
)
from modules.data_preprocessing import get_dataset_summary, load_and_preprocess_dataset

logger = logging.getLogger(__name__)


def _top_k_accuracy(y_true_idx: np.ndarray, probs: np.ndarray, k: int = TOP_K_PREDICTIONS) -> float:
    k_eff = min(k, probs.shape[1])
    top_k_idx = np.argsort(probs, axis=1)[:, -k_eff:]
    hits = [y_true_idx[i] in top_k_idx[i] for i in range(len(y_true_idx))]
    return float(np.mean(hits))


def build_vectorizer() -> TfidfVectorizer:
    """Create the TF-IDF feature extractor with unigrams and bigrams."""
    return TfidfVectorizer(
        ngram_range=(1, 2),
        lowercase=True,
        stop_words="english",
        sublinear_tf=True,
    )


def build_stacking_classifier(cv: StratifiedKFold) -> StackingClassifier:
    """Construct the required StackingClassifier ensemble."""
    base_estimators = [
        ("complement_nb", ComplementNB()),
        ("logistic_regression", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ("sgd_classifier", SGDClassifier(loss="log_loss", max_iter=1000, random_state=RANDOM_STATE)),
    ]
    meta_learner = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    return StackingClassifier(
        estimators=base_estimators,
        final_estimator=meta_learner,
        cv=cv,
        n_jobs=-1,
    )


def train_and_save_model(force_retrain: bool = False) -> Dict[str, Any]:
    """Train the stacking model on ayurveda_dataset.csv and save artifact to disk."""
    if MODEL_ARTIFACT_PATH.exists() and not force_retrain:
        logger.info("Loading existing model artifact from %s", MODEL_ARTIFACT_PATH)
        return joblib.load(MODEL_ARTIFACT_PATH)

    start_time = time.time()
    df = load_and_preprocess_dataset(DATASET_PATH)
    dataset_summary = get_dataset_summary(df)

    vectorizer = build_vectorizer()
    X = vectorizer.fit_transform(df["Clean_Symptoms"])
    y = df["Target_Class"].values

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # Evaluate individual base classifiers with 3-fold stratified CV
    classes = np.unique(y)
    y_idx = np.searchsorted(classes, y)
    base_metrics: Dict[str, Dict[str, float]] = {}

    eval_estimators = {
        "Complement Naive Bayes": ComplementNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "SGD Classifier": SGDClassifier(loss="log_loss", max_iter=1000, random_state=RANDOM_STATE),
    }
    for name, est in eval_estimators.items():
        probs = cross_val_predict(est, X, y, cv=cv, method="predict_proba", n_jobs=-1)
        pred_idx = probs.argmax(axis=1)
        base_metrics[name] = {
            "top1_accuracy": round(float(np.mean(pred_idx == y_idx)), 4),
            "top5_accuracy": round(_top_k_accuracy(y_idx, probs, TOP_K_PREDICTIONS), 4),
            "weighted_f1": round(float(f1_score(y_idx, pred_idx, average="weighted")), 4),
        }

    # Train final StackingClassifier using 3-fold stratified CV
    stacking_model = build_stacking_classifier(cv=cv)
    stacking_model.fit(X, y)

    # Compute in-sample / stacked top-k fit metrics on full ensemble
    train_probs = stacking_model.predict_proba(X)
    model_classes = stacking_model.classes_
    y_model_idx = np.searchsorted(model_classes, y)
    train_pred_idx = train_probs.argmax(axis=1)

    metrics = {
        "cv_folds": CV_FOLDS,
        "training_seconds": round(time.time() - start_time, 2),
        "tfidf_features": int(len(vectorizer.vocabulary_)),
        "ngram_range": "1-2 (unigrams & bigrams)",
        "ensemble_architecture": (
            "StackingClassifier(ComplementNB + LogisticRegression + SGDClassifier -> LogisticRegression)"
        ),
        "base_estimators_cv": base_metrics,
        "stacking_top1_fit": round(float(np.mean(train_pred_idx == y_model_idx)), 4),
        "stacking_top5_fit": round(_top_k_accuracy(y_model_idx, train_probs, TOP_K_PREDICTIONS), 4),
        "stacking_weighted_f1_fit": round(
            float(f1_score(y_model_idx, train_pred_idx, average="weighted")), 4
        ),
    }

    # Build lightweight base-condition metadata lookup for quick card enrichment
    condition_meta: Dict[str, Dict[str, Any]] = {}
    for target, grp in df.groupby("Target_Class"):
        condition_meta[str(target)] = {
            "base_condition": str(grp["Base_Condition"].mode().iloc[0]),
            "primary_dosha": str(grp["Dosha Type"].mode().iloc[0]),
            "body_system": str(grp["Body System"].mode().iloc[0]),
            "chronic_acute": str(grp["Chronic/Acute"].mode().iloc[0]),
            "record_count": int(len(grp)),
            "avg_confidence": round(float(grp["Confidence"].mean()), 2),
        }

    artifact = {
        "vectorizer": vectorizer,
        "model": stacking_model,
        "classes": model_classes,
        "metrics": metrics,
        "dataset_summary": dataset_summary,
        "condition_meta": condition_meta,
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_ARTIFACT_PATH)
    logger.info(
        "Saved trained stacking model (%d classes, %d TF-IDF features) to %s in %.2fs",
        len(model_classes),
        len(vectorizer.vocabulary_),
        MODEL_ARTIFACT_PATH,
        metrics["training_seconds"],
    )
    return artifact


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    result = train_and_save_model(force_retrain=True)
    print("Dataset summary:", result["dataset_summary"])
    print("Model metrics:", result["metrics"])
