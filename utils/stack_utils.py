# utils/stack_utils.py
# SVD stacking utilities for NLP Disaster Tweets -- Phase 3
# version 2.1 | updated 12 July 2026

import numpy as np
import pandas as pd
from collections import Counter
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from utils.text_utils import clean_text, clean_keyword, clean_text_stemmed


def build_shared_svd(X_text, X_keyword, n_components, random_state):
    """
    Combines cleaned text and keyword into a single string per row,
    fits TfidfVectorizer + TruncatedSVD, and returns the SVD matrix
    along with the fitted objects for reuse on val/test sets.

    Parameters
    ----------
    X_text : pd.Series  -- raw tweet text
    X_keyword : pd.Series  -- raw keyword values (may contain NaN or URL encoding)
    n_components : int  -- number of SVD dimensions
    random_state : int  -- for TruncatedSVD reproducibility

    Returns
    -------
    svd_matrix : np.ndarray, shape (n_samples, n_components)
    fitted_tfidf : TfidfVectorizer
    fitted_svd : TruncatedSVD
    """
    combined = X_text.apply(clean_text) + ' ' + X_keyword.apply(clean_keyword)
    tfidf = TfidfVectorizer()
    tfidf_matrix = tfidf.fit_transform(combined)
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    svd_matrix = svd.fit_transform(tfidf_matrix)
    return svd_matrix, tfidf, svd


def compute_elementwise_product(svd_matrix_text, svd_matrix_keyword):
    """
    Element-wise product of two SVD matrices of equal shape.
    Useful for capturing interaction signal between text and keyword embeddings.

    Parameters
    ----------
    svd_matrix_text : np.ndarray
    svd_matrix_keyword : np.ndarray

    Returns
    -------
    np.ndarray -- element-wise product, same shape as inputs

    Raises
    ------
    ValueError if shapes do not match
    """
    if svd_matrix_text.shape != svd_matrix_keyword.shape:
        raise ValueError(
            f"Shape mismatch: svd_matrix_text {svd_matrix_text.shape} "
            f"!= svd_matrix_keyword {svd_matrix_keyword.shape}"
        )
    return np.multiply(svd_matrix_text, svd_matrix_keyword)


def build_separate_svds(X_text, X_keyword, n_components, random_state):
    """
    Fits independent TfidfVectorizer + TruncatedSVD pipelines on text and
    keyword separately. Returns both SVD matrices and all four fitted objects.

    Parameters
    ----------
    X_text : pd.Series
    X_keyword : pd.Series
    n_components : int
    random_state : int

    Returns
    -------
    text_svd_matrix : np.ndarray
    keyword_svd_matrix : np.ndarray
    text_tfidf : TfidfVectorizer
    text_svd : TruncatedSVD
    kw_tfidf : TfidfVectorizer
    kw_svd : TruncatedSVD
    """
    # Step 1: text branch
    clean_texts = X_text.apply(clean_text)
    text_tfidf = TfidfVectorizer()
    text_tfidf_matrix = text_tfidf.fit_transform(clean_texts)
    text_svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    text_svd_matrix = text_svd.fit_transform(text_tfidf_matrix)

    # Step 2: keyword branch
    clean_kws = X_keyword.apply(clean_keyword)
    kw_tfidf = TfidfVectorizer()
    kw_tfidf_matrix = kw_tfidf.fit_transform(clean_kws)
    kw_n_components = min(n_components, kw_tfidf_matrix.shape[1] - 1)
    kw_svd = TruncatedSVD(n_components=kw_n_components, random_state=random_state)
    print(f"  keyword SVD capped at {kw_n_components} components (vocab size: {kw_tfidf_matrix.shape[1]})")
    keyword_svd_matrix = kw_svd.fit_transform(kw_tfidf_matrix)

    return text_svd_matrix, keyword_svd_matrix, text_tfidf, text_svd, kw_tfidf, kw_svd


def compute_cosine_scalars(svd_matrix, y_train, cluster_labels=None, disaster_label=1):
    """
    Computes cosine similarity scores against disaster-region centroid in SVD space.

    If cluster_labels provided (e.g. from DBSCAN), identifies disaster-majority
    clusters, computes combined centroid from those clusters only, returns scorer.
    If cluster_labels is None, falls back to centroid of all disaster-class vectors.

    Parameters
    ----------
    svd_matrix : np.ndarray -- training SVD matrix
    y_train : array-like -- training labels aligned with svd_matrix rows
    cluster_labels : array-like or None -- DBSCAN/KMeans labels (default None)
        Use -1 for noise points (DBSCAN convention); noise excluded automatically.
    disaster_label : int -- label value for disaster class (default 1)

    Returns
    -------
    scorer : callable
        Accepts new SVD matrix, returns 1-D array of cosine similarities to
        disaster centroid, one per row.
    """
    y_arr = np.array(y_train)

    if cluster_labels is not None:
        cluster_labels = np.array(cluster_labels)
        unique_clusters = [c for c in np.unique(cluster_labels) if c != -1]

        disaster_clusters = []
        for c in unique_clusters:
            mask = cluster_labels == c
            if y_arr[mask].mean() >= 0.5:
                disaster_clusters.append(c)

        if len(disaster_clusters) == 0:
            centroid = svd_matrix[y_arr == disaster_label].mean(axis=0, keepdims=True)
        else:
            disaster_mask = np.isin(cluster_labels, disaster_clusters)
            centroid = svd_matrix[disaster_mask].mean(axis=0, keepdims=True)

        print(f"  Disaster-majority clusters: {disaster_clusters} "
              f"({len(disaster_clusters)}/{len(unique_clusters)} total)")
    else:
        centroid = svd_matrix[y_arr == disaster_label].mean(axis=0, keepdims=True)

    def scorer(new_svd_matrix):
        return cosine_similarity(new_svd_matrix, centroid).ravel()

    return scorer


class KeywordRateEncoder(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible transformer that encodes keyword values as their
    empirical disaster probability derived from training labels.

    Leakage-safe: fit() computes lookup from training data only.
    transform() applies lookup to any split, using global_mean_ as fallback
    for unseen or NaN keywords.

    Returns (n_samples, 1) float array -- directly consumable by ColumnTransformer.

    Parameters
    ----------
    None -- stateless at init; all state derived during fit()

    Attributes (set during fit)
    ---------------------------
    lookup_ : dict -- cleaned keyword -> mean disaster rate
    global_mean_ : float -- fallback rate for unseen/NaN keywords

    GridSearchCV compatible via BaseEstimator.get_params().
    """

    def fit(self, X, y):
        """
        Computes keyword -> disaster rate lookup from training data.

        Parameters
        ----------
        X : pd.Series -- raw keyword values (may contain NaN or URL encoding)
        y : array-like -- training labels aligned with X
        """
        y_arr = np.array(y)
        cleaned = pd.Series(X).apply(clean_keyword)
        self.global_mean_ = float(y_arr.mean())

        buckets = {}
        for kw, label in zip(cleaned, y_arr):
            if kw not in buckets:
                buckets[kw] = []
            buckets[kw].append(label)
        self.lookup_ = {kw: float(np.mean(vals)) for kw, vals in buckets.items()}
        return self

    def transform(self, X):
        """
        Maps each keyword to its fitted disaster rate.
        Unseen or NaN keywords receive global_mean_ as fallback.

        Parameters
        ----------
        X : pd.Series -- raw keyword values

        Returns
        -------
        np.ndarray, shape (n_samples, 1) -- disaster rate per row
        """
        cleaned = pd.Series(X).apply(clean_keyword)
        rates = np.array([self.lookup_.get(kw, self.global_mean_) for kw in cleaned])
        return rates.reshape(-1, 1)


class CustomStopwordsBuilder(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible transformer that identifies and removes uninformative words --
    those appearing in the top_n most frequent tokens of BOTH classes.

    Leakage-safe: fit() derives stopword list from training labels only.
    transform() applies clean_text() with the fitted custom stopword list,
    returning cleaned strings ready for downstream vectorization.

    Parameters
    ----------
    top_n : int, default=20
        Number of top-frequency words per class to compare.
        Words appearing in both classes' top_n are added to custom stopwords.
        Configurable via GridSearchCV param grid.

    Attributes (set during fit)
    ---------------------------
    custom_stopwords_ : set -- words found uninformative across both classes
    """

    def __init__(self, top_n=20):
        self.top_n = top_n

    def fit(self, X, y):
        """
        Identifies words appearing in top_n of both disaster and non-disaster classes.

        Parameters
        ----------
        X : pd.Series -- raw tweet text (training split only)
        y : array-like -- training labels aligned with X
        """
        y_arr = np.array(y)
        X_series = pd.Series(X)

        # split by class
        disaster_texts     = X_series[y_arr == 1]
        non_disaster_texts = X_series[y_arr == 0]

        def top_words(texts, n):
            all_tokens = []
            for text in texts:
                if isinstance(text, str):
                    all_tokens.extend(text.lower().split())
            return set(w for w, _ in Counter(all_tokens).most_common(n))

        disaster_top     = top_words(disaster_texts,     self.top_n)
        non_disaster_top = top_words(non_disaster_texts, self.top_n)

        # words appearing in both class top_n are uninformative
        self.custom_stopwords_ = disaster_top & non_disaster_top
        return self

    def transform(self, X):
        """
        Applies clean_text() with fitted custom stopwords to each row.

        Parameters
        ----------
        X : pd.Series -- raw tweet text

        Returns
        -------
        pd.Series -- cleaned strings ready for downstream vectorization
        """
        return pd.Series(X).apply(
            lambda t: clean_text(t, custom_stopwords=self.custom_stopwords_)
        )


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible text preprocessor supporting lemmatization or stemming.
    Stateless -- no fit() computation needed; passes through y unchanged.

    Parameters
    ----------
    method : str, default='lemma'
        'lemma' -- uses clean_text() with POS-tagged lemmatization
        'stem'  -- uses clean_text_stemmed() with PorterStemmer custom_stopwords: set or None, default=None
        Additional stopwords passed to clean_text(). Only applies when method='lemma'.

    GridSearchCV compatible via BaseEstimator.get_params().
    """
    def __init__(self, method='lemma', custom_stopwords=None):
        self.method = method
        self.custom_stopwords = custom_stopwords

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if self.method == 'stem':
            return pd.Series(X).apply(clean_text_stemmed)
        return pd.Series(X).apply(
            lambda t: clean_text(t, custom_stopwords=self.custom_stopwords)
        )


def build_meta_features(components: dict) -> np.ndarray:
    """
    Concatenates feature components column-wise into a single meta-feature matrix.

    Parameters
    ----------
    components : dict with optional keys:
        'elementwise'    -- np.ndarray (n, k)
        'cosine_text'    -- np.ndarray (n,) or (n, 1)
        'cosine_keyword' -- np.ndarray (n,) or (n, 1)
        'base_proba'     -- np.ndarray (n,) or (n, 1)

    Returns
    -------
    np.ndarray -- horizontally stacked feature matrix (n, total_features)
    """
    parts = []
    for key in ('elementwise', 'cosine_text', 'cosine_keyword', 'base_proba'):
        if key not in components:
            continue
        arr = np.array(components[key])
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        parts.append(arr)
    return np.hstack(parts)
