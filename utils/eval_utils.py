# utils/eval_utils.py
# version 1.4  
# updated 14July2026
import os
import mlflow
import config
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_val_score, StratifiedKFold
from utils.text_utils import extract_hashtags

def run_cv(pipeline, X_train, y_train, n_splits=5, random_state=53):
    """Returns CV F1 scores array for a given pipeline."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='f1', n_jobs=-1)

def log_run(run_name, params: dict, metrics: dict):
    """Logs a single MLflow run with given params and metrics."""
    with mlflow.start_run(run_name=run_name):
        for k, v in params.items():
            mlflow.log_param(k, v)
        for k, v in metrics.items():
            mlflow.log_metric(k, v)


def inspect_decision_boundary(pipeline, X, y_true, n=20):
    preds = pipeline.predict(X)
    clf = pipeline.named_steps['classifier']

    if hasattr(clf, 'predict_proba'):
        conf = pipeline.predict_proba(X)[:, 1]
    else:
        conf = pipeline.decision_function(X)

    df = pd.DataFrame({
        'text': X[config.TEXT_COLUMN],
        'keyword': X[config.KEYWORD_COLUMN],
        'hashtags': X[config.TEXT_COLUMN].apply(extract_hashtags),
        'true_label': y_true,
        'predicted_label': preds,
        'confidence': conf,
        'correct': preds == y_true
    })
    dist_from_center = 0.5 if hasattr(clf, 'predict_proba') else 0
    return df.sort_values('confidence', key=lambda s: np.abs(s - dist_from_center)).head(n)


# def sample_errors(pipeline, X, y_true, n=10):
#     """Returns FP and FN DataFrames from held-out predictions."""
#     preds = pipeline.predict(X)
#     df = pd.DataFrame({'text': X[config.TEXT_COLUMN], 'true_label': y_true, 'predicted_label': preds})
#     fp = df[(df.predicted_label == 1) & (df.true_label == 0)].head(n)
#     fn = df[(df.predicted_label == 0) & (df.true_label == 1)].head(n)
#     return fp, fn            

# def sample_errors(pipeline, X, y_true, n=10):
#     preds = pipeline.predict(X)
#     df = pd.DataFrame({
#         'text': X[config.TEXT_COLUMN],
#         'keyword': X[config.KEYWORD_COLUMN],
#         'hashtags': X[config.TEXT_COLUMN].apply(extract_hashtags),
#         'true_label': y_true,
#         'predicted_label': preds
#     })
#     fp = df[(df.predicted_label == 1) & (df.true_label == 0)].head(n)
#     fn = df[(df.predicted_label == 0) & (df.true_label == 1)].head(n)
#     return fp, fn


def sample_errors(pipeline, X, y_true, n=10):
    """Returns TP, TN, FP, FN DataFrames from held-out predictions."""
    preds = pipeline.predict(X)
    df = pd.DataFrame({
        'text': X[config.TEXT_COLUMN],
        'keyword': X[config.KEYWORD_COLUMN],
        'hashtags': X[config.TEXT_COLUMN].apply(extract_hashtags),
        'true_label': y_true,
        'predicted_label': preds
    })
    tp = df[(df.predicted_label == 1) & (df.true_label == 1)].head(n)
    tn = df[(df.predicted_label == 0) & (df.true_label == 0)].head(n)
    fp = df[(df.predicted_label == 1) & (df.true_label == 0)].head(n)
    fn = df[(df.predicted_label == 0) & (df.true_label == 1)].head(n)
    return tp, tn, fp, fn


def export_eval_results(boundary_df, tp_df, tn_df, fp_df, fn_df, run_name=None):
    """Writes decision boundary and error samples to a timestamped text file in 'EXPORTS_PATH'."""
    import config
    from datetime import datetime

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    label = run_name or config.EXPERIMENT
    filename = f"{label}_eval_{timestamp}.txt"
    export_path = os.path.join(config.EXPORTS_PATH, filename)

    with open(export_path, 'w', encoding='utf-8') as f:
        f.write(f"Evaluation Export -- {label} -- {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        f.write("=" * 60 + "\n\n")
        f.write("DECISION BOUNDARY (closest to threshold)\n" + "-" * 60 + "\n")
        f.write(boundary_df.to_string() + "\n\n")
        f.write("TRUE POSITIVES\n" + "-" * 60 + "\n")
        f.write(tp_df.to_string() + "\n\n")
        f.write("TRUE NEGATIVES\n" + "-" * 60 + "\n")
        f.write(tn_df.to_string() + "\n\n")
        f.write("FALSE POSITIVES\n" + "-" * 60 + "\n")
        f.write(fp_df.to_string() + "\n\n")
        f.write("FALSE NEGATIVES\n" + "-" * 60 + "\n")
        f.write(fn_df.to_string() + "\n")
    print(f"Exported to: {export_path}")

def confusion_compare_hashtag(pipeline, X, y_true, config):
    """Splits predictions into has-hashtag vs no-hashtag subsets, returns each y_true/y_pred pair."""
    has_hashtag = X[config.TEXT_COLUMN].apply(extract_hashtags).str.len() > 0
    preds = pipeline.predict(X)

    results = {}
    for label, mask in [('has_hashtag', has_hashtag), ('no_hashtag', ~has_hashtag)]:
        results[label] = {
            'y_true': y_true[mask],
            'y_pred': preds[mask],
            'n': mask.sum()
        }
    return results