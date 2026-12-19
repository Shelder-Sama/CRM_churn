"""Suivi des expériences avec MLflow.

Ce module n'est importé que lorsque `src/pipeline.py` est lancé avec `--mlflow` :
l'application Streamlit et le pipeline par défaut n'ont pas besoin de MLflow.
"""
from __future__ import annotations

import inspect
import subprocess
from pathlib import Path

import mlflow
import mlflow.data
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature


def _git_commit(repo_dir: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


# Types XGBoost à autoriser explicitement quand MLflow sérialise le modèle avec skops
# (format par défaut des versions récentes de MLflow).
SKOPS_TRUSTED_TYPES = [
    "numpy.dtype",
    "xgboost.core.Booster",
    "xgboost.sklearn.XGBClassifier",
]


def log_run(
    *,
    tracking_uri: str,
    experiment: str,
    run_name: str | None,
    dataset: pd.DataFrame,
    dataset_source: Path,
    metrics: dict,
    run_details: dict,
    scored_csv: Path,
    registered_model_name: str | None = None,
) -> str:
    """Enregistre un run complet : paramètres, métriques, jeu de données, modèle et artefacts."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)

    pipeline = run_details["pipeline"]
    X_sample = run_details["X_sample"]

    with mlflow.start_run(run_name=run_name) as run:
        tags = {
            "projet": "churn-telco",
            "modele": "XGBClassifier",
            "dataset": dataset_source.name,
        }
        commit = _git_commit(dataset_source.parent)
        if commit:
            tags["mlflow.source.git.commit"] = commit
        mlflow.set_tags(tags)

        mlflow.log_params(run_details["params"])
        mlflow.log_metrics(metrics)

        mlflow.log_input(
            mlflow.data.from_pandas(
                dataset,
                source=str(dataset_source),
                name="telco-customer-churn",
                targets="Churn_Flag",
            ),
            context="training",
        )

        # Pipeline complet (prétraitement + XGBoost), rechargeable avec mlflow.sklearn.load_model
        # (en service, le modèle renvoie les probabilités grâce à pyfunc_predict_fn)
        signature = infer_signature(X_sample, pipeline.predict_proba(X_sample))
        extra = {}
        if "skops_trusted_types" in inspect.signature(mlflow.sklearn.log_model).parameters:
            extra["skops_trusted_types"] = SKOPS_TRUSTED_TYPES
        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            signature=signature,
            input_example=X_sample,
            pyfunc_predict_fn="predict_proba",
            registered_model_name=registered_model_name,
            **extra,
        )

        mlflow.log_table(run_details["feature_importance"], artifact_file="feature_importance.json")
        mlflow.log_artifact(str(scored_csv), artifact_path="scores")

        return run.info.run_id
