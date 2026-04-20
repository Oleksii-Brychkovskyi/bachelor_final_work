from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import ParameterSampler
from sklearn.neural_network import MLPRegressor

warnings.filterwarnings("ignore")


BASE_ARTIFACTS_DIR = Path("artifacts")
ANOMALY_DIR = BASE_ARTIFACTS_DIR / "anomaly"
SUPERVISED_DIR = BASE_ARTIFACTS_DIR / "supervised"

MODELS_DIR = BASE_ARTIFACTS_DIR / "trained_models"
RESULTS_DIR = BASE_ARTIFACTS_DIR / "results"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_prepared_data(artifacts_dir: Path):
    """
    Load prepared train/validation/test splits and feature metadata.

    Parameters
    ----------
    artifacts_dir : Path
        Path to the directory containing saved datasets and metadata.

    Returns
    -------
    tuple
        X_train, X_val, X_test, y_train, y_val, y_test, meta
    """
    X_train = pd.read_parquet(artifacts_dir / "X_train.parquet")
    X_val = pd.read_parquet(artifacts_dir / "X_val.parquet")
    X_test = pd.read_parquet(artifacts_dir / "X_test.parquet")

    y_train = pd.read_parquet(artifacts_dir / "y_train.parquet")["is_fraud"]
    y_val = pd.read_parquet(artifacts_dir / "y_val.parquet")["is_fraud"]
    y_test = pd.read_parquet(artifacts_dir / "y_test.parquet")["is_fraud"]

    with open(artifacts_dir / "feature_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    return X_train, X_val, X_test, y_train, y_val, y_test, meta


def ensure_train_is_normal_only(y_train: pd.Series) -> None:
    """
    Validate that the anomaly-detection training target contains only normal samples.

    Parameters
    ----------
    y_train : pd.Series
        Training target labels where 0 means normal and 1 means fraud.

    Raises
    ------
    ValueError
        If y_train is empty or contains labels other than 0.
    """
    if len(y_train) == 0:
        raise ValueError("y_train порожній.")

    if y_train.nunique() != 1 or int(y_train.iloc[0]) != 0:
        raise ValueError(
            "Очікується, що y_train містить тільки normal class (0). "
            "Перевір split для anomaly detection."
        )


def align_columns(X: pd.DataFrame, expected_columns: List[str]) -> pd.DataFrame:
    """
    Align a DataFrame to the expected training feature order.

    Missing columns are added with zeros, and extra columns are dropped.

    Parameters
    ----------
    X : pd.DataFrame
        Input feature matrix.
    expected_columns : list[str]
        Expected feature names in the correct order.

    Returns
    -------
    pd.DataFrame
        Reindexed DataFrame with the same feature structure as training data.
    """
    return X.reindex(columns=expected_columns, fill_value=0)


def apply_saved_scaler(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    artifacts_dir: Path,
    meta: dict,
):
    """
    Apply the previously saved StandardScaler to selected numeric columns.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training features.
    X_val : pd.DataFrame
        Validation features.
    X_test : pd.DataFrame
        Test features.
    artifacts_dir : Path
        Directory containing the saved scaler.
    meta : dict
        Metadata dictionary containing 'scale_cols'.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        Scaled versions of X_train, X_val, and X_test.
    """
    scaler = joblib.load(artifacts_dir / "standard_scaler.joblib")
    scale_cols = meta.get("scale_cols", [])

    missing_scale_cols = [c for c in scale_cols if c not in X_train.columns]
    if missing_scale_cols:
        raise ValueError(f"У train немає scale_cols: {missing_scale_cols[:10]}")

    X_train_scaled = X_train.copy()
    X_val_scaled = X_val.copy()
    X_test_scaled = X_test.copy()

    if scale_cols:
        train_scaled_values = pd.DataFrame(
            scaler.transform(X_train[scale_cols]),
            columns=scale_cols,
            index=X_train.index,
        )
        val_scaled_values = pd.DataFrame(
            scaler.transform(X_val[scale_cols]),
            columns=scale_cols,
            index=X_val.index,
        )
        test_scaled_values = pd.DataFrame(
            scaler.transform(X_test[scale_cols]),
            columns=scale_cols,
            index=X_test.index,
        )

        X_train_scaled[scale_cols] = train_scaled_values.astype(float)
        X_val_scaled[scale_cols] = val_scaled_values.astype(float)
        X_test_scaled[scale_cols] = test_scaled_values.astype(float)

    return X_train_scaled, X_val_scaled, X_test_scaled


def pr_based_best_threshold(y_true: pd.Series, scores: np.ndarray):
    """
    Select the anomaly score threshold that maximizes F1 on the validation set.

    Parameters
    ----------
    y_true : pd.Series
        Ground-truth labels where 0 means normal and 1 means fraud/anomaly.
    scores : np.ndarray
        Continuous anomaly scores where larger values indicate more anomalous samples.

    Returns
    -------
    tuple[float, float]
        Best threshold and corresponding F1 score on validation data.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, scores)

    if len(thresholds) == 0:
        return float(np.median(scores)), 0.0

    f1_values = []
    for p, r in zip(precision[:-1], recall[:-1]):
        denom = p + r
        f1_values.append((2 * p * r / denom) if denom > 0 else 0.0)

    best_idx = int(np.argmax(f1_values))
    return float(thresholds[best_idx]), float(f1_values[best_idx])


def classification_metrics_from_scores(
    y_true: pd.Series,
    scores: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    """
    Compute classification metrics from scores and a chosen threshold.

    Parameters
    ----------
    y_true : pd.Series
        Ground-truth labels where 0 means normal and 1 means fraud/anomaly.
    scores : np.ndarray
        Continuous scores where larger values indicate higher fraud probability
        or stronger anomaly likelihood.
    threshold : float
        Threshold above which a sample is classified as fraud/anomaly.

    Returns
    -------
    dict[str, float]
        ROC-AUC, PR-AUC, precision, recall, and F1 score.
    """
    y_pred = (scores >= threshold).astype(int)

    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


@dataclass
class SklearnAutoencoder:
    """
    Lightweight autoencoder-like reconstruction model based on sklearn MLPRegressor.

    The model is trained to reconstruct the input features. Reconstruction error
    is then used as an anomaly score.
    """

    hidden_layers: Tuple[int, ...]
    alpha: float = 1e-4
    learning_rate_init: float = 1e-3
    max_iter: int = 200
    random_state: int = 42

    def __post_init__(self) -> None:
        """Initialize the underlying MLPRegressor."""
        self.model = MLPRegressor(
            hidden_layer_sizes=self.hidden_layers,
            activation="relu",
            solver="adam",
            alpha=self.alpha,
            learning_rate_init=self.learning_rate_init,
            max_iter=self.max_iter,
            random_state=self.random_state,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=15,
        )

    def fit(self, X: pd.DataFrame):
        """
        Fit the reconstruction model on input features.

        Parameters
        ----------
        X : pd.DataFrame
            Training feature matrix containing only normal observations.

        Returns
        -------
        SklearnAutoencoder
            Fitted instance.
        """
        self.model.fit(X, X)
        return self

    def reconstruction_error(self, X: pd.DataFrame) -> np.ndarray:
        """
        Compute per-row mean squared reconstruction error.

        Parameters
        ----------
        X : pd.DataFrame
            Input feature matrix.

        Returns
        -------
        np.ndarray
            Reconstruction error for each sample.
        """
        X_pred = self.model.predict(X)
        X_true = X.to_numpy(dtype=float)
        X_pred = np.asarray(X_pred, dtype=float)
        return np.mean((X_true - X_pred) ** 2, axis=1)


def isolation_forest_scores(model: IsolationForest, X: pd.DataFrame) -> np.ndarray:
    """
    Convert IsolationForest outputs into anomaly scores.

    Parameters
    ----------
    model : IsolationForest
        Fitted IsolationForest model.
    X : pd.DataFrame
        Input features.

    Returns
    -------
    np.ndarray
        Anomaly scores where larger values indicate more anomalous samples.
    """
    return -model.score_samples(X).ravel()


def autoencoder_scores(model: SklearnAutoencoder, X: pd.DataFrame) -> np.ndarray:
    """
    Compute anomaly scores from autoencoder reconstruction error.

    Parameters
    ----------
    model : SklearnAutoencoder
        Fitted reconstruction model.
    X : pd.DataFrame
        Input features.

    Returns
    -------
    np.ndarray
        Anomaly scores where larger values indicate more anomalous samples.
    """
    return model.reconstruction_error(X)


def supervised_best_threshold(y_true: pd.Series, scores: np.ndarray):
    """
    Select probability threshold that maximizes F1 on validation data.

    Parameters
    ----------
    y_true : pd.Series
        Ground-truth binary labels.
    scores : np.ndarray
        Predicted fraud probabilities.

    Returns
    -------
    tuple[float, float]
        Best threshold and corresponding F1 score.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, scores)

    if len(thresholds) == 0:
        return 0.5, 0.0

    f1_values = []
    for p, r in zip(precision[:-1], recall[:-1]):
        denom = p + r
        f1_values.append((2 * p * r / denom) if denom > 0 else 0.0)

    best_idx = int(np.argmax(f1_values))
    return float(thresholds[best_idx]), float(f1_values[best_idx])


def tune_isolation_forest(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_iter: int = 20,
    random_state: int = 42,
):
    """
    Tune IsolationForest with randomized hyperparameter search on validation data.

    Model selection is based primarily on validation PR-AUC, with validation F1
    used as a tie-breaker. The anomaly threshold is selected on validation data.
    """
    param_dist = {
        "n_estimators": randint(100, 500),
        "max_samples": ["auto", 0.6, 0.8, 1.0],
        "contamination": uniform(0.005, 0.095),
        "max_features": uniform(0.5, 0.5),
        "bootstrap": [False, True],
        "random_state": [random_state],
        "n_jobs": [-1],
    }

    sampler = ParameterSampler(
        param_distributions=param_dist,
        n_iter=n_iter,
        random_state=random_state,
    )

    best_model = None
    best_params = None
    best_threshold = None
    best_pr_auc = -1.0
    best_f1 = -1.0

    for params in sampler:
        model = IsolationForest(**params)
        model.fit(X_train)

        val_scores = isolation_forest_scores(model, X_val)
        threshold, val_f1 = pr_based_best_threshold(y_val, val_scores)
        val_pr_auc = average_precision_score(y_val, val_scores)

        if (val_pr_auc > best_pr_auc) or (val_pr_auc == best_pr_auc and val_f1 > best_f1):
            best_pr_auc = val_pr_auc
            best_f1 = val_f1
            best_model = model
            best_params = params
            best_threshold = threshold

    final_val_scores = isolation_forest_scores(best_model, X_val)
    return best_model, best_params, best_threshold, final_val_scores


def tune_autoencoder(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_iter: int = 15,
    random_state: int = 42,
):
    """
    Tune the sklearn-based autoencoder using randomized hyperparameter search.

    Model selection is based primarily on validation PR-AUC, with validation F1
    used as a tie-breaker. The anomaly threshold is selected on validation data.
    """
    param_dist = {
        "hidden_layers": [
            (32, 8, 32),
            (64, 16, 64),
            (64, 8, 64),
            (128, 32, 128),
            (128, 16, 128),
        ],
        "alpha": loguniform(1e-5, 1e-2),
        "learning_rate_init": loguniform(1e-4, 1e-2),
        "max_iter": randint(150, 350),
        "random_state": [random_state],
    }

    sampler = ParameterSampler(
        param_distributions=param_dist,
        n_iter=n_iter,
        random_state=random_state,
    )

    best_model = None
    best_params = None
    best_threshold = None
    best_pr_auc = -1.0
    best_f1 = -1.0

    for params in sampler:
        model = SklearnAutoencoder(**params)
        model.fit(X_train)

        val_scores = autoencoder_scores(model, X_val)
        threshold, val_f1 = pr_based_best_threshold(y_val, val_scores)
        val_pr_auc = average_precision_score(y_val, val_scores)

        if (val_pr_auc > best_pr_auc) or (val_pr_auc == best_pr_auc and val_f1 > best_f1):
            best_pr_auc = val_pr_auc
            best_f1 = val_f1
            best_model = model
            best_params = params
            best_threshold = threshold

    final_val_scores = autoencoder_scores(best_model, X_val)
    return best_model, best_params, best_threshold, final_val_scores


def tune_logistic_regression(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    n_iter: int = 12,
    random_state: int = 42,
):
    """
    Tune LogisticRegression with randomized hyperparameter search.

    Model selection is based primarily on validation PR-AUC, with validation F1
    used as a tie-breaker. The probability threshold is selected on validation data.
    """
    param_dist = {
        "C": loguniform(1e-3, 1e2),
        "solver": ["liblinear", "lbfgs"],
        "class_weight": ["balanced"],
        "max_iter": [1000, 2000],
        "random_state": [random_state],
    }

    sampler = ParameterSampler(
        param_distributions=param_dist,
        n_iter=n_iter,
        random_state=random_state,
    )

    best_model = None
    best_params = None
    best_threshold = None
    best_pr_auc = -1.0
    best_f1 = -1.0

    for params in sampler:
        model = LogisticRegression(**params)
        model.fit(X_train, y_train)

        val_scores = model.predict_proba(X_val)[:, 1]
        threshold, val_f1 = supervised_best_threshold(y_val, val_scores)
        val_pr_auc = average_precision_score(y_val, val_scores)

        if (val_pr_auc > best_pr_auc) or (val_pr_auc == best_pr_auc and val_f1 > best_f1):
            best_pr_auc = val_pr_auc
            best_f1 = val_f1
            best_model = model
            best_params = params
            best_threshold = threshold

    final_val_scores = best_model.predict_proba(X_val)[:, 1]
    return best_model, best_params, best_threshold, final_val_scores


def tune_lightgbm(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    n_iter: int = 20,
    random_state: int = 42,
):
    """
    Tune LightGBM with randomized hyperparameter search.

    Model selection is based primarily on validation PR-AUC, with validation F1
    used as a tie-breaker. The probability threshold is selected on validation data.
    """
    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    scale_pos_weight = (neg / pos) if pos > 0 else 1.0

    param_dist = {
        "num_leaves": randint(15, 128),
        "learning_rate": loguniform(1e-2, 2e-1),
        "n_estimators": randint(100, 500),
        "max_depth": [-1, 3, 5, 7, 10],
        "min_child_samples": randint(10, 100),
        "subsample": uniform(0.6, 0.4),
        "colsample_bytree": uniform(0.6, 0.4),
        "reg_alpha": loguniform(1e-4, 1e1),
        "reg_lambda": loguniform(1e-4, 1e1),
    }

    sampler = ParameterSampler(
        param_distributions=param_dist,
        n_iter=n_iter,
        random_state=random_state,
    )

    best_model = None
    best_params = None
    best_threshold = None
    best_pr_auc = -1.0
    best_f1 = -1.0

    for params in sampler:
        model = LGBMClassifier(
            objective="binary",
            class_weight=None,
            scale_pos_weight=scale_pos_weight,
            random_state=random_state,
            n_jobs=-1,
            verbosity=-1,
            **params,
        )

        model.fit(X_train, y_train)

        val_scores = model.predict_proba(X_val)[:, 1]
        threshold, val_f1 = supervised_best_threshold(y_val, val_scores)
        val_pr_auc = average_precision_score(y_val, val_scores)

        if (val_pr_auc > best_pr_auc) or (val_pr_auc == best_pr_auc and val_f1 > best_f1):
            best_pr_auc = val_pr_auc
            best_f1 = val_f1
            best_model = model
            best_params = params
            best_threshold = threshold

    final_val_scores = best_model.predict_proba(X_val)[:, 1]
    return best_model, best_params, best_threshold, final_val_scores


def main() -> None:
    """
    Train and compare anomaly-detection and supervised models.

    The script:
    1. Loads anomaly and supervised datasets from separate artifact folders
    2. Aligns feature columns
    3. Applies saved scalers
    4. Tunes anomaly-detection models on anomaly splits
    5. Tunes supervised models on supervised splits
    6. Evaluates all models on validation and test sets
    7. Saves trained models and one comparison table
    """
    print("Loading anomaly artifacts...")
    X_train_an, X_val_an, X_test_an, y_train_an, y_val_an, y_test_an, meta_an = load_prepared_data(ANOMALY_DIR)
    ensure_train_is_normal_only(y_train_an)

    train_columns_an = joblib.load(ANOMALY_DIR / "train_columns.joblib")
    X_train_an = align_columns(X_train_an, train_columns_an)
    X_val_an = align_columns(X_val_an, train_columns_an)
    X_test_an = align_columns(X_test_an, train_columns_an)

    print("Applying anomaly scaler...")
    X_train_an_scaled, X_val_an_scaled, X_test_an_scaled = apply_saved_scaler(
        X_train=X_train_an,
        X_val=X_val_an,
        X_test=X_test_an,
        artifacts_dir=ANOMALY_DIR,
        meta=meta_an,
    )

    print("Loading supervised artifacts...")
    X_train_sup, X_val_sup, X_test_sup, y_train_sup, y_val_sup, y_test_sup, meta_sup = load_prepared_data(SUPERVISED_DIR)

    train_columns_sup = joblib.load(SUPERVISED_DIR / "train_columns.joblib")
    X_train_sup = align_columns(X_train_sup, train_columns_sup)
    X_val_sup = align_columns(X_val_sup, train_columns_sup)
    X_test_sup = align_columns(X_test_sup, train_columns_sup)

    print("Applying supervised scaler...")
    X_train_sup_scaled, X_val_sup_scaled, X_test_sup_scaled = apply_saved_scaler(
        X_train=X_train_sup,
        X_val=X_val_sup,
        X_test=X_test_sup,
        artifacts_dir=SUPERVISED_DIR,
        meta=meta_sup,
    )

    results_rows = []

    print("\nTuning IsolationForest...")
    if_model, if_params, if_threshold, if_val_scores = tune_isolation_forest(
        X_train_an_scaled, X_val_an_scaled, y_val_an, n_iter=5, random_state=42
    )
    if_test_scores = isolation_forest_scores(if_model, X_test_an_scaled)
    if_val_metrics = classification_metrics_from_scores(y_val_an, if_val_scores, if_threshold)
    if_test_metrics = classification_metrics_from_scores(y_test_an, if_test_scores, if_threshold)

    joblib.dump(
        {
            "model": if_model,
            "threshold": if_threshold,
            "params": if_params,
            "feature_names": X_train_an_scaled.columns.tolist(),
            "problem_type": "anomaly_detection",
        },
        MODELS_DIR / "isolation_forest.joblib",
    )

    results_rows.append(
        {
            "model": "IsolationForest",
            "family": "anomaly_detection",
            "best_params": json.dumps(if_params, ensure_ascii=False, default=str),
            "threshold": if_threshold,
            "val_roc_auc": if_val_metrics["roc_auc"],
            "val_pr_auc": if_val_metrics["pr_auc"],
            "val_precision": if_val_metrics["precision"],
            "val_recall": if_val_metrics["recall"],
            "val_f1": if_val_metrics["f1"],
            "test_roc_auc": if_test_metrics["roc_auc"],
            "test_pr_auc": if_test_metrics["pr_auc"],
            "test_precision": if_test_metrics["precision"],
            "test_recall": if_test_metrics["recall"],
            "test_f1": if_test_metrics["f1"],
        }
    )

    print("Tuning Autoencoder...")
    ae_model, ae_params, ae_threshold, ae_val_scores = tune_autoencoder(
        X_train_an_scaled, X_val_an_scaled, y_val_an, n_iter=5, random_state=42
    )
    ae_test_scores = autoencoder_scores(ae_model, X_test_an_scaled)
    ae_val_metrics = classification_metrics_from_scores(y_val_an, ae_val_scores, ae_threshold)
    ae_test_metrics = classification_metrics_from_scores(y_test_an, ae_test_scores, ae_threshold)

    joblib.dump(
        {
            "model": ae_model,
            "threshold": ae_threshold,
            "params": ae_params,
            "feature_names": X_train_an_scaled.columns.tolist(),
            "problem_type": "anomaly_detection",
        },
        MODELS_DIR / "autoencoder.joblib",
    )

    results_rows.append(
        {
            "model": "Autoencoder",
            "family": "anomaly_detection",
            "best_params": json.dumps(ae_params, ensure_ascii=False, default=str),
            "threshold": ae_threshold,
            "val_roc_auc": ae_val_metrics["roc_auc"],
            "val_pr_auc": ae_val_metrics["pr_auc"],
            "val_precision": ae_val_metrics["precision"],
            "val_recall": ae_val_metrics["recall"],
            "val_f1": ae_val_metrics["f1"],
            "test_roc_auc": ae_test_metrics["roc_auc"],
            "test_pr_auc": ae_test_metrics["pr_auc"],
            "test_precision": ae_test_metrics["precision"],
            "test_recall": ae_test_metrics["recall"],
            "test_f1": ae_test_metrics["f1"],
        }
    )

    print("Tuning LogisticRegression...")
    lr_model, lr_params, lr_threshold, lr_val_scores = tune_logistic_regression(
        X_train_sup_scaled, X_val_sup_scaled, y_train_sup, y_val_sup, n_iter=5, random_state=42
    )
    lr_test_scores = lr_model.predict_proba(X_test_sup_scaled)[:, 1]
    lr_val_metrics = classification_metrics_from_scores(y_val_sup, lr_val_scores, lr_threshold)
    lr_test_metrics = classification_metrics_from_scores(y_test_sup, lr_test_scores, lr_threshold)

    joblib.dump(
        {
            "model": lr_model,
            "threshold": lr_threshold,
            "params": lr_params,
            "feature_names": X_train_sup_scaled.columns.tolist(),
            "problem_type": "supervised_classification",
        },
        MODELS_DIR / "logistic_regression.joblib",
    )

    results_rows.append(
        {
            "model": "LogisticRegression",
            "family": "supervised",
            "best_params": json.dumps(lr_params, ensure_ascii=False, default=str),
            "threshold": lr_threshold,
            "val_roc_auc": lr_val_metrics["roc_auc"],
            "val_pr_auc": lr_val_metrics["pr_auc"],
            "val_precision": lr_val_metrics["precision"],
            "val_recall": lr_val_metrics["recall"],
            "val_f1": lr_val_metrics["f1"],
            "test_roc_auc": lr_test_metrics["roc_auc"],
            "test_pr_auc": lr_test_metrics["pr_auc"],
            "test_precision": lr_test_metrics["precision"],
            "test_recall": lr_test_metrics["recall"],
            "test_f1": lr_test_metrics["f1"],
        }
    )

    print("Tuning LightGBM...")
    lgbm_model, lgbm_params, lgbm_threshold, lgbm_val_scores = tune_lightgbm(
        X_train_sup, X_val_sup, y_train_sup, y_val_sup, n_iter=5, random_state=42
    )
    lgbm_test_scores = lgbm_model.predict_proba(X_test_sup)[:, 1]
    lgbm_val_metrics = classification_metrics_from_scores(y_val_sup, lgbm_val_scores, lgbm_threshold)
    lgbm_test_metrics = classification_metrics_from_scores(y_test_sup, lgbm_test_scores, lgbm_threshold)

    joblib.dump(
        {
            "model": lgbm_model,
            "threshold": lgbm_threshold,
            "params": lgbm_params,
            "feature_names": X_train_sup.columns.tolist(),
            "problem_type": "supervised_classification",
        },
        MODELS_DIR / "lightgbm.joblib",
    )

    results_rows.append(
        {
            "model": "LightGBM",
            "family": "supervised",
            "best_params": json.dumps(lgbm_params, ensure_ascii=False, default=str),
            "threshold": lgbm_threshold,
            "val_roc_auc": lgbm_val_metrics["roc_auc"],
            "val_pr_auc": lgbm_val_metrics["pr_auc"],
            "val_precision": lgbm_val_metrics["precision"],
            "val_recall": lgbm_val_metrics["recall"],
            "val_f1": lgbm_val_metrics["f1"],
            "test_roc_auc": lgbm_test_metrics["roc_auc"],
            "test_pr_auc": lgbm_test_metrics["pr_auc"],
            "test_precision": lgbm_test_metrics["precision"],
            "test_recall": lgbm_test_metrics["recall"],
            "test_f1": lgbm_test_metrics["f1"],
        }
    )

    results_df = pd.DataFrame(results_rows)
    results_df = results_df.sort_values(
        by=["test_pr_auc", "test_f1"],
        ascending=False,
    ).reset_index(drop=True)

    results_df.to_csv(
        RESULTS_DIR / "model_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    results_df.to_parquet(
        RESULTS_DIR / "model_comparison.parquet",
        index=False,
    )

    print("\nComparison table:")
    print(
        results_df[
            [
                "model",
                "family",
                "val_pr_auc",
                "val_f1",
                "test_roc_auc",
                "test_pr_auc",
                "test_precision",
                "test_recall",
                "test_f1",
            ]
        ].to_string(index=False)
    )

    print("\nSaved models:")
    for path in sorted(MODELS_DIR.iterdir()):
        print(f"- {path}")

    print("\nSaved results:")
    for path in sorted(RESULTS_DIR.iterdir()):
        print(f"- {path}")


if __name__ == "__main__":
    main()