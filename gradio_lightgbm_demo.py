from __future__ import annotations

import random
from pathlib import Path
from typing import Any, List

import gradio as gr
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BASE_DIR = Path("artifacts")
SUPERVISED_DIR = BASE_DIR / "supervised"
MODELS_DIR = BASE_DIR / "trained_models"
RESULTS_PATH = BASE_DIR / "results" / "model_comparison.csv"


def load_artifacts() -> tuple[pd.DataFrame, pd.Series, Any, float, List[str]]:
    """
    Load test data and the trained LightGBM model artifacts.

    Expected files:
    - artifacts/supervised/X_val.parquet
    - artifacts/supervised/y_val.parquet
    - artifacts/trained_models/lightgbm.joblib

    Returns
    -------
    tuple
        X_val, y_val, model, threshold, feature_names
    """
    x_path = SUPERVISED_DIR / "X_test.parquet"
    y_path = SUPERVISED_DIR / "y_test.parquet"
    model_path = MODELS_DIR / "lightgbm.joblib"

    if not x_path.exists():
        raise FileNotFoundError(f"Missing file: {x_path}")
    if not y_path.exists():
        raise FileNotFoundError(f"Missing file: {y_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Missing file: {model_path}")

    X_val = pd.read_parquet(x_path)
    y_val = pd.read_parquet(y_path)["is_fraud"].astype(int)

    model_bundle = joblib.load(model_path)

    if isinstance(model_bundle, dict):
        model = model_bundle["model"]
        threshold = float(model_bundle.get("threshold", 0.5))
        feature_names = model_bundle.get("feature_names", X_val.columns.tolist())
    else:
        model = model_bundle
        threshold = 0.5
        feature_names = X_val.columns.tolist()

    X_val = X_val.reindex(columns=feature_names, fill_value=0)

    return X_val, y_val, model, threshold, feature_names


X_VAL, Y_VAL, MODEL, THRESHOLD, FEATURE_NAMES = load_artifacts()


def load_metrics():
    if not RESULTS_PATH.exists():
        return None

    df = pd.read_csv(RESULTS_PATH)

    row = df[df["model"] == "LightGBM"]
    if len(row) == 0:
        return None

    return row.iloc[0].to_dict()

def metrics_markdown(metrics: dict | None) -> str:
    if metrics is None:
        return "Metrics file not found."

    return f"""
            ### Model performance (test set)
            
            - **ROC-AUC:** {metrics['test_roc_auc']:.4f}
            - **PR-AUC:** {metrics['test_pr_auc']:.4f}
            - **Precision:** {metrics['test_precision']:.4f}
            - **Recall:** {metrics['test_recall']:.4f}
            - **F1-score:** {metrics['test_f1']:.4f}
            """


def summarize_dataset(X_val: pd.DataFrame, y_val: pd.Series, threshold: float) -> str:
    """
    Build a compact markdown summary for the top of the demo.
    """
    fraud_rate = float(y_val.mean())
    fraud_count = int(y_val.sum())
    total_count = int(len(y_val))
    normal_count = total_count - fraud_count

    return f"""
# Fraud Detection Demo — LightGBM

This demo loads the trained **LightGBM** model and scores records from the **test split**.

**Test set**
- Rows: **{total_count:,}**
- Normal transactions: **{normal_count:,}**
- Fraud transactions: **{fraud_count:,}**
- Fraud rate: **{fraud_rate:.2%}**

**Model decision threshold**
- Fraud if probability ≥ **{threshold:.4f}**
"""


def prediction_card(probability: float, threshold: float, actual_label: int | None = None) -> str:
    """
    Build a markdown card with prediction details.
    """
    pred_label = int(probability >= threshold)
    pred_name = "Fraud" if pred_label == 1 else "Normal"
    actual_name = "Unknown"
    if actual_label is not None:
        actual_name = "Fraud" if int(actual_label) == 1 else "Normal"

    delta = probability - threshold

    return f"""
### Prediction
- **Predicted class:** {pred_name}
- **Fraud probability:** {probability:.4f}
- **Threshold:** {threshold:.4f}
- **Margin vs threshold:** {delta:+.4f}
- **Actual label:** {actual_name}
"""


def get_row_by_index(index: int) -> tuple[pd.DataFrame, int]:
    """
    Return one test record and its true label by row index.
    """
    idx = int(index)
    idx = max(0, min(idx, len(X_VAL) - 1))
    row = X_VAL.iloc[[idx]].copy()
    label = int(Y_VAL.iloc[idx])
    return row, label


def random_index_by_label(label: int | None = None) -> int:
    """
    Pick a random test index. If label is given, sample only from that class.
    """
    if label is None:
        return random.randrange(len(X_VAL))

    candidates = np.where(Y_VAL.to_numpy() == label)[0]
    if len(candidates) == 0:
        return random.randrange(len(X_VAL))
    return int(np.random.choice(candidates))


def get_contributions(row_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute LightGBM feature contributions for a single row.

    Uses SHAP-style contributions from the underlying booster.
    """
    booster = getattr(MODEL, "booster_", None)
    if booster is None:
        return pd.DataFrame(columns=["feature", "contribution", "abs_contribution"])

    contrib = booster.predict(row_df, pred_contrib=True)

    if isinstance(contrib, list):
        contrib = np.asarray(contrib)

    contrib = np.asarray(contrib)

    if contrib.ndim == 1:
        contrib = contrib.reshape(1, -1)

    feature_contribs = contrib[0, :-1]
    df = pd.DataFrame({
        "feature": FEATURE_NAMES,
        "contribution": feature_contribs,
    })
    df["abs_contribution"] = df["contribution"].abs()
    df = df.sort_values("abs_contribution", ascending=False).reset_index(drop=True)
    return df


def build_contrib_plot(contrib_df: pd.DataFrame, top_k: int = 12):
    """
    Create a horizontal bar chart with top feature contributions.
    """
    top_df = contrib_df.head(top_k).sort_values("contribution")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top_df["feature"], top_df["contribution"])
    ax.set_title("Top feature contributions")
    ax.set_xlabel("Contribution to LightGBM score")
    ax.set_ylabel("Feature")
    plt.tight_layout()
    return fig


def score_row(row_df: pd.DataFrame, actual_label: int | None = None):
    """
    Score one row and return all UI outputs.
    """
    row_df = row_df.reindex(columns=FEATURE_NAMES, fill_value=0)
    probability = float(MODEL.predict_proba(row_df)[0, 1])
    card_md = prediction_card(probability, THRESHOLD, actual_label)

    contrib_df = get_contributions(row_df)
    plot = build_contrib_plot(contrib_df)

    preview_df = row_df.T.reset_index()
    preview_df.columns = ["feature", "value"]

    top_contrib = contrib_df.head(12)[["feature", "contribution"]].copy()

    return card_md, top_contrib, plot, preview_df


def load_selected_index(index: int):
    """
    Load and score a chosen test sample by index.
    """
    row_df, actual = get_row_by_index(index)
    card_md, top_contrib, plot, preview_df = score_row(row_df, actual)
    return row_df, card_md, top_contrib, plot, preview_df


def load_random_any():
    """
    Load and score a random test sample.
    """
    idx = random_index_by_label(None)
    row_df, actual = get_row_by_index(idx)
    card_md, top_contrib, plot, preview_df = score_row(row_df, actual)
    return idx, row_df, card_md, top_contrib, plot, preview_df


def load_random_fraud():
    """
    Load and score a random fraud sample from test.
    """
    idx = random_index_by_label(1)
    row_df, actual = get_row_by_index(idx)
    card_md, top_contrib, plot, preview_df = score_row(row_df, actual)
    return idx, row_df, card_md, top_contrib, plot, preview_df


def load_random_normal():
    """
    Load and score a random normal sample from test sample.
    """
    idx = random_index_by_label(0)
    row_df, actual = get_row_by_index(idx)
    card_md, top_contrib, plot, preview_df = score_row(row_df, actual)
    return idx, row_df, card_md, top_contrib, plot, preview_df


def score_edited_row(edited_df: pd.DataFrame):
    """
    Score a manually edited one-row dataframe.

    The dataframe is expected to have one row and the same columns as the model features.
    """
    if edited_df is None or len(edited_df) == 0:
        raise gr.Error("Table is empty.")

    row_df = pd.DataFrame(edited_df)

    if len(row_df) != 1:
        row_df = row_df.head(1)

    for col in row_df.columns:
        row_df[col] = pd.to_numeric(row_df[col], errors="coerce")

    row_df = row_df.reindex(columns=FEATURE_NAMES, fill_value=0).fillna(0)

    card_md, top_contrib, plot, preview_df = score_row(row_df, actual_label=None)
    return card_md, top_contrib, plot, preview_df


intro_md = summarize_dataset(X_VAL, Y_VAL, THRESHOLD)
default_idx = random_index_by_label(1 if int(Y_VAL.sum()) > 0 else None)
default_row, default_actual = get_row_by_index(default_idx)
default_card, default_top_contrib, default_plot, default_preview = score_row(default_row, default_actual)

custom_css = """
.gradio-container {
    max-width: 1700px !important;
}
"""


with gr.Blocks(theme=gr.themes.Soft(), css=custom_css, title="Fraud Detection Demo") as demo:
    gr.Markdown(intro_md)

    with gr.Tab("Test demo"):
        with gr.Row():
            with gr.Column(scale=2):
                sample_index = gr.Number(value=default_idx, precision=0, label="Test row index")

            with gr.Column(scale=3):
                with gr.Row():
                    btn_load = gr.Button("Load selected row", variant="primary")
                    btn_random = gr.Button("Random row")
                    btn_fraud = gr.Button("Random fraud")
                    btn_normal = gr.Button("Random normal")

        with gr.Row():
            with gr.Column(scale=2):
                prediction_md = gr.Markdown(default_card)

            with gr.Column(scale=3):
                with gr.Accordion("How to use this demo", open=False):
                    gr.Markdown(
                        """
1. Choose a test row or load a random example.  
2. Inspect the predicted fraud probability.  
3. Review the strongest feature contributions.  
4. Edit the row manually and score it again.
                        """
                    )

        gr.Markdown("### Selected row")
        row_editor = gr.Dataframe(
            value=default_row,
            headers=FEATURE_NAMES,
            row_count=(1, "fixed"),
            col_count=(len(FEATURE_NAMES), "fixed"),
            interactive=True,
            wrap=False,
            label="Editable one-row input",
        )

        with gr.Row():
            btn_score_edited = gr.Button("Score edited row", variant="primary")

        with gr.Row():
            with gr.Column(scale=2):
                top_contrib_df = gr.Dataframe(
                    value=default_top_contrib,
                    interactive=False,
                    label="Top feature contributions",
                )

            with gr.Column(scale=3):
                contrib_plot = gr.Plot(value=default_plot, label="Feature contribution plot")

        with gr.Accordion("All feature values", open=False):
            feature_preview = gr.Dataframe(
                value=default_preview,
                interactive=False,
                label="Feature values (selected row)",
            )

    with gr.Tab("About model"):
        metrics = load_metrics()
        gr.Markdown(
            f"""
            ### Model artifact
            - Model file: `artifacts/trained_models/lightgbm.joblib`
            - Test data: `artifacts/supervised/X_test.parquet`
            - Threshold: **{THRESHOLD:.4f}**
            - Number of features: **{len(FEATURE_NAMES)}**
            
            {metrics_markdown(metrics)}
            """
        )

    btn_load.click(
        fn=load_selected_index,
        inputs=[sample_index],
        outputs=[row_editor, prediction_md, top_contrib_df, contrib_plot, feature_preview],
    )

    btn_random.click(
        fn=load_random_any,
        inputs=[],
        outputs=[sample_index, row_editor, prediction_md, top_contrib_df, contrib_plot, feature_preview],
    )

    btn_fraud.click(
        fn=load_random_fraud,
        inputs=[],
        outputs=[sample_index, row_editor, prediction_md, top_contrib_df, contrib_plot, feature_preview],
    )

    btn_normal.click(
        fn=load_random_normal,
        inputs=[],
        outputs=[sample_index, row_editor, prediction_md, top_contrib_df, contrib_plot, feature_preview],
    )

    btn_score_edited.click(
        fn=score_edited_row,
        inputs=[row_editor],
        outputs=[prediction_md, top_contrib_df, contrib_plot, feature_preview],
    )


if __name__ == "__main__":
    demo.launch()