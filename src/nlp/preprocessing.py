"""Text preprocessing pipeline for Enron emails using NLTK and regex."""

import re
from typing import List, Set
from nltk.stem import PorterStemmer

try:
    from nltk.corpus import stopwords as nltk_stopwords
    _NLTK_STOPWORDS: Set[str] = set(nltk_stopwords.words("english"))
except Exception:
    _NLTK_STOPWORDS = set()

# Fallback stopword list + email boilerplate noise words
_FALLBACK_STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "did", "do", "does", "doing", "down",
    "during", "each", "few", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me",
    "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "on",
    "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over",
    "own", "same", "she", "should", "so", "some", "such", "than", "that", "the",
    "their", "theirs", "them", "themselves", "then", "there", "these", "they",
    "this", "those", "through", "to", "too", "under", "until", "up", "very",
    "was", "we", "were", "what", "when", "where", "which", "while", "who",
    "whom", "why", "will", "with", "you", "your", "yours", "yourself",
    "yourselves",
}

_EMAIL_BOILERPLATE_STOPWORDS: Set[str] = {
    "ect", "hou", "enron", "cc", "bcc", "subject", "sent", "forwarded",
    "original", "message", "pm", "am", "com", "www", "http", "https",
    "mailto", "re", "fw", "fwd", "please", "thanks", "thank", "regards",
}

STOPWORDS: Set[str] = (_NLTK_STOPWORDS or _FALLBACK_STOPWORDS) | _EMAIL_BOILERPLATE_STOPWORDS

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_ADDR_RE = re.compile(r"\b[\w.%+\-]+@[\w.\-]+\.[a-zA-Z]{2,}\b")
_QUOTED_SPLIT_RE = re.compile(
    r"(-{2,}\s*Original Message\s*-{2,}|-{2,}\s*Forwarded by.*)",
    re.IGNORECASE,
)
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_WHITESPACE_RE = re.compile(r"\s+")

_STEMMER = PorterStemmer()


def strip_quoted_threads(text: str) -> str:
    """Remove forwarded/replied boilerplate sections that distort corpus frequencies."""
    if not text:
        return ""
    head = _QUOTED_SPLIT_RE.split(text, maxsplit=1)[0]
    lines = [ln for ln in head.splitlines() if not ln.lstrip().startswith(">")]
    return " ".join(lines)


def preprocess_text(text: str, use_stemming: bool = False) -> str:
    """
    Clean and tokenize email text:
    1. Strip quoted email threads
    2. Lowercase
    3. Remove URLs and email addresses
    4. Remove punctuation/numbers
    5. Tokenize, remove stopwords & short tokens
    6. Optional Porter stemming
    """
    if not text or not isinstance(text, str):
        return ""
    cleaned = strip_quoted_threads(text).lower()
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _EMAIL_ADDR_RE.sub(" ", cleaned)
    cleaned = _NON_ALPHA_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()

    tokens: List[str] = []
    for tok in cleaned.split():
        if len(tok) < 3 or tok in STOPWORDS:
            continue
        if use_stemming:
            tok = _STEMMER.stem(tok)
        tokens.append(tok)
    return " ".join(tokens)
