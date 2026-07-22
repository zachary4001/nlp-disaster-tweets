# viz_utils.py
# version 1.3 | updated 13 July 2026

import os
import pandas as pd
import config
from wordcloud import WordCloud
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix

def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix"):
    """Plots a labeled confusion matrix and saves it to OUTPUTS_PATH."""
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(title)
    plt.tight_layout()

    safe_name = title.lower().replace(' ', '_').replace('--', '').replace('+', 'and').replace('__', '_')
    out_path = os.path.join(config.OUTPUTS_PATH, f"confusion_matrix_{safe_name}.png")
    plt.savefig(out_path, dpi=150)
    plt.show()
    print(f"Saved: {out_path}")

def plot_cv_f1(cv_scores, title="CV F1 Scores per Fold"):
    """Bar chart of F1 score per CV fold with mean line."""
    folds = [f"Fold {i+1}" for i in range(len(cv_scores))]
    plt.bar(folds, cv_scores, color='steelblue')
    plt.axhline(y=cv_scores.mean(), color='red', linestyle='--', label=f'Mean: {cv_scores.mean():.4f}')
    plt.ylabel('F1 Score')
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()


def generate_comparison_wordclouds(X_train, y_train, custom_stopwords, config,
                                    fitted_pipeline_ext=None, methods=None,
                                    label_names=None):
    """Generates a 2x(len(methods)) word cloud grid: methods x label_names).
    Marks the method actually used in fitted_pipeline_ext, if provided.
    * label_names: dict mapping label value -> display name, e.g. {0: 'Not Disaster', 1: 'Disaster'}.
    Defaults to raw label values if not provided."""
    from utils.stack_utils import TextPreprocessor
    
    deployed_method = None
    if fitted_pipeline_ext is not None:
        deployed_method = fitted_pipeline_ext.named_steps['preprocessor'] \
            .transformers_[0][1].named_steps['clean'].method

    fig, axes = plt.subplots(len(methods), 2, figsize=(14, 6 * len(methods)))
    for row, method in enumerate(methods):
        tp = TextPreprocessor(method=method, custom_stopwords=custom_stopwords)
        cleaned = tp.transform(X_train[config.TEXT_COLUMN])

        for col, label in enumerate(sorted(y_train.unique())):
            text_subset = ' '.join(cleaned[y_train == label])
            wc = WordCloud(width=600, height=400, background_color='white').generate(text_subset)
            ax = axes[row, col]
            ax.imshow(wc, interpolation='bilinear')
            ax.axis('off')
            class_name = label_names[label] if label_names else str(label)
            title = f"{method} -- {class_name}"
            if method == deployed_method:
                title += "  ★ deployed in best_pipeline_ext"
            ax.set_title(title, fontsize=11)

    plt.tight_layout()
    out_path = os.path.join(config.OUTPUTS_PATH, 'wordcloud_comparison_stem_lemma.png')
    plt.savefig(out_path, dpi=150)
    plt.show()
    print(f"Saved: {out_path}")


def plot_top_words_comparison(X_train, y_train, custom_stopwords, config,
                               fitted_pipeline_ext=None, methods=('stem', 'lemma'), 
                               label_names=None, top_n=None):
    """Grouped bar chart of top-N word frequencies per class, per preprocessing method."""
    from utils.stack_utils import TextPreprocessor
        
    deployed_method = None
    if fitted_pipeline_ext is not None:
        deployed_method = fitted_pipeline_ext.named_steps['preprocessor'] \
            .transformers_[0][1].named_steps['clean'].method

    fig, axes = plt.subplots(len(methods), 2, figsize=(14, 5 * len(methods)))
    for row, method in enumerate(methods):
        tp = TextPreprocessor(method=method, custom_stopwords=custom_stopwords)
        cleaned = tp.transform(X_train[config.TEXT_COLUMN])

        for col, label in enumerate([0, 1]):
            words = ' '.join(cleaned[y_train == label]).split()
            counts = Counter(words).most_common(top_n)
            terms, freqs = zip(*counts)

            ax = axes[row, col]
            ax.barh(terms[::-1], freqs[::-1], color='steelblue')
            class_name = label_names[label] if label_names else str(label)        
            title = f"{method} -- {class_name} (top {top_n})"
            if method == deployed_method:
                title += "  ★ deployed"
            ax.set_title(title, fontsize=11)
            ax.set_xlabel('Frequency')

    plt.tight_layout()
    out_path = os.path.join(config.OUTPUTS_PATH, 'top_words_comparison_stem_lemma.png')
    plt.savefig(out_path, dpi=150)
    plt.show()
    print(f"Saved: {out_path}")


def plot_word_indicator_reliability(X_train, y_train, custom_stopwords, config,
                                     fitted_pipeline_ext=None, methods=('stem', 'lemma'),
                                     top_n=None, label_names=None):
    """For top_n words per class per method, shows the error rate if that word
    were used alone as a deterministic class indicator."""
    from utils.stack_utils import TextPreprocessor

    deployed_method = None
    if fitted_pipeline_ext is not None:
        deployed_method = fitted_pipeline_ext.named_steps['preprocessor'] \
            .transformers_[0][1].named_steps['clean'].method

    unique_labels = sorted(y_train.unique())
    fig, axes = plt.subplots(len(methods), len(unique_labels),
                              figsize=(7 * len(unique_labels), 6 * len(methods)))

    for row, method in enumerate(methods):
        tp = TextPreprocessor(method=method, custom_stopwords=custom_stopwords)
        cleaned = tp.transform(X_train[config.TEXT_COLUMN])

        for col, label in enumerate(unique_labels):
            words = ' '.join(cleaned[y_train == label]).split()
            top_words = [w for w, _ in Counter(words).most_common(top_n)]

            error_rates = []
            for word in top_words:
                contains = cleaned.str.contains(rf'\b{word}\b', regex=True)
                matches_label = (y_train[contains] == label).mean() if contains.sum() > 0 else 0
                error_rates.append(1 - matches_label)

            ax = axes[row, col]
            class_name = label_names[label] if label_names else str(label)
            title = f"{method} -- {class_name}"
            if method == deployed_method:
                title += "  ★ deployed"
            ax.barh(top_words[::-1], [e * 100 for e in error_rates[::-1]], color='indianred')
            ax.set_xlabel('Error Rate (%) if used as sole indicator')
            ax.set_title(title)

    plt.tight_layout()
    out_path = os.path.join(config.OUTPUTS_PATH, 'word_indicator_reliability_stem_lemma.png')
    plt.savefig(out_path, dpi=150)
    plt.show()
    print(f"Saved: {out_path}")