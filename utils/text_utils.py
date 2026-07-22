# utils/text_utils.py
# Text preprocessing utilities for NLP Disaster Tweets project
# version 2.2 | updated 13 July 2026

import pandas as pd
import re
import string
from nltk.corpus import stopwords, wordnet, words as nltk_words
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import TweetTokenizer
import nltk

# Initialize once at module level -- avoids re-initializing on every function call
_stemmer      = PorterStemmer()
_lemmatizer   = WordNetLemmatizer()
_tokenizer    = TweetTokenizer(preserve_case=False, strip_handles=True, reduce_len=True)
_stopwords    = set(stopwords.words('english'))
_english_words = set(w.lower() for w in nltk_words.words())


def _get_wordnet_pos(nltk_tag: str):
    """
    Converts NLTK POS tag to WordNet format for use with WordNetLemmatizer.
    Defaults to NOUN when tag is unrecognised -- conservative and safe.

    J -> ADJ | V -> VERB | R -> ADV | * -> NOUN (default)
    """
    if nltk_tag.startswith('J'):
        return wordnet.ADJ
    elif nltk_tag.startswith('V'):
        return wordnet.VERB
    elif nltk_tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN


# Text string cleaning
def clean_text(text: str, custom_stopwords: set = None) -> str:
    """
    Cleans a raw tweet string for vectorization.
    Primary method: TweetTokenizer + POS-tagged lemmatization + English vocab filter.

    Order matters -- TweetTokenizer runs first on raw text for structural awareness.
    Redundant regex steps commented out where TweetTokenizer handles natively.

    Parameters
    ----------
    text : str -- raw tweet text
    custom_stopwords : set or None -- additional stopwords from Group B builder.
        If None, only NLTK English stopwords are applied.

    Returns
    -------
    str -- cleaned, lemmatized, filtered token string ready for vectorization
    """
    # Step 1: TweetTokenizer = URLs, @mentions, hashtag structure
    # preserve_case=False, strip_handles=True, reduce_len=True (elongated words) 
    # ... updated command from prev ntlk version
    tokens = _tokenizer.tokenize(text)

    # Step 2: remove non-ASCII / mojibake per token
    tokens = [t.encode('ascii', 'ignore').decode() for t in tokens]
    tokens = [t for t in tokens if t]  # drop any empty strings post-encoding

    # Step 3: [COMMENT -- lowercase handled by TweetTokenizer preserve_case=False]

    # Step 4: remove punctuation per token
    tokens = [t.translate(str.maketrans('', '', string.punctuation)) for t in tokens]
    tokens = [t for t in tokens if t]  # drop tokens that were purely punctuation

    # Step 5: remove digits per token
    tokens = [re.sub(r'\d+', '', t) for t in tokens]
    tokens = [t for t in tokens if t]  # drop tokens that were purely numeric

    # Step 6: [removed -- @mentions handled by TweetTokenizer strip_handles=True]

    # Step 7: [removed -- # symbol handled by TweetTokenizer; hashtag word preserved]

    # Step 8: [removed -- URLs handled by TweetTokenizer; preserved as single token then dropped]
    # Drop any residual URL tokens TweetTokenizer preserved as single units
    tokens = [t for t in tokens if not t.startswith('http') and t != 'url']

    # Step 9: POS tag BEFORE stopword removal -- more context = more accurate tags
    pos_tags = nltk.pos_tag(tokens)

    # Step 10: remove stopwords (NLTK + custom if provided)
    active_stopwords = _stopwords.copy()
    if custom_stopwords:
        active_stopwords.update(custom_stopwords)
    pos_tags = [(t, tag) for t, tag in pos_tags if t not in active_stopwords]

    # Step 11: lemmatize with POS tags
    tokens = [_lemmatizer.lemmatize(t, _get_wordnet_pos(tag)) for t, tag in pos_tags]

    # Step 12: English vocabulary filter -- lemma OR raw token must be valid English
    # Fallback preserves domain-specific terms that may not lemmatize to corpus form
    tokens = [
        t for t in tokens
        if t in _english_words or _lemmatizer.lemmatize(t) in _english_words
    ]

    # Step 13: rejoin for vectorizer
    return ' '.join(tokens)


def clean_text_stemmed(text: str) -> str:
    """
    PorterStemmer variant of clean_text -- preserved for P5 comparison reporting.
    Replicates original P2 preprocessing exactly.
    Do NOT modify this function.

    Returns
    -------
    str -- cleaned, stemmed token string (P2 baseline preprocessing)
    """
    text = text.encode('ascii', 'ignore').decode()
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#', '', text)
    text = re.sub(r'http\S+|www\S+', '', text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in _stopwords]
    tokens = [_stemmer.stem(t) for t in tokens]
    return ' '.join(tokens)


def extract_hashtags(text: str) -> str:
    """
    Extracts hashtag tokens from raw tweet text.
    Must receive raw text BEFORE clean_text -- hashtag structure is lost after cleaning.

    Strips the '#' symbol, lowercases all tokens, returns as a single joined string.
    Returns empty string if no hashtags present.

    Stateless and domain-agnostic -- safe for reuse across projects.

    Parameters
    ----------
    text : str -- raw tweet text

    Returns
    -------
    str -- space-joined lowercased hashtag words, or '' if none found
    """
    if not isinstance(text, str):
        return ''
    tokens = text.split()
    hashtags = [t.lstrip('#').lower() for t in tokens if t.startswith('#')]
    return ' '.join(hashtags)


# Keyword string cleaning
from urllib.parse import unquote

def clean_keyword(keyword) -> str:
    """
    Decodes URL-encoded keyword values (e.g. %20 -> space).
    Returns empty string for nulls.
    """
    if pd.isna(keyword):
        return ''
    return unquote(str(keyword))

def series_clean_text(series):
    """FunctionTransformer-compatible Series adapter for clean_text (picklable)."""
    return series.apply(clean_text)

def series_clean_keyword(series):
    """FunctionTransformer-compatible Series adapter for clean_keyword (picklable)."""
    return series.apply(clean_keyword)

def series_extract_hashtags(series):
    """FunctionTransformer-compatible Series adapter for extract_hashtags (picklable)."""
    return series.apply(extract_hashtags)