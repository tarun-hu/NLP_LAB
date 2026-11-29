"""
Text Preprocessing Pipeline for Traditional NLP Sentiment & Emotion Analysis.
Includes:
- Text normalization (HTML stripping, lowercasing, contraction handling, special char removal)
- Tokenization
- Stop-word removal (with sentiment negation preservation)
- Stemming (PorterStemmer)
- Lemmatization (WordNetLemmatizer)
"""

import re
import html
import unicodedata
from typing import List, Optional, Set
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Ensure required NLTK resources are downloaded
def ensure_nltk_resources():
    resources = ["stopwords", "punkt", "punkt_tab", "wordnet", "omw-1.4"]
    for r in resources:
        try:
            nltk.data.find(f"tokenizers/{r}" if "punkt" in r else f"corpora/{r}")
        except (LookupError, IndexError):
            try:
                nltk.download(r, quiet=True)
            except Exception:
                pass


# Pre-initialize tools
ensure_nltk_resources()
try:
    _STOPWORDS = set(stopwords.words("english"))
except Exception:
    _STOPWORDS = set()

# Negation words to keep so sentiment is not reversed
_NEGATION_WORDS = {
    "not", "no", "nor", "neither", "never", "none", "hardly", "scarcely",
    "barely", "doesn't", "isnt", "isn't", "wasnt", "wasn't", "shouldnt",
    "shouldn't", "won't", "wont", "wouldnt", "wouldn't", "cant", "can't",
    "couldnt", "couldn't", "dont", "don't", "didnt", "didn't"
}

_EFFECTIVE_STOPWORDS = _STOPWORDS - _NEGATION_WORDS

_STEMMER = PorterStemmer()
_LEMMATIZER = WordNetLemmatizer()


def strip_html_tags(text: str) -> str:
    """Remove HTML tags like <br />, <p>, etc."""
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    clean = re.compile(r"<[^>]+>")
    return clean.sub(" ", text)


def normalize_text(text: str) -> str:
    """Normalize text: unicode normalization, strip HTML, remove URLs, keep letters/spaces."""
    if not isinstance(text, str):
        return ""
    # Strip HTML
    text = strip_html_tags(text)
    # Unicode normalize
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("utf-8", "ignore")
    # Lowercase
    text = text.lower()
    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    # Keep only alphabetic characters, apostrophes (for contractions), and spaces
    text = re.sub(r"[^a-z\s']", " ", text)
    # Collapse multiple whitespaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_text(text: str) -> List[str]:
    """Tokenize normalized string into words efficiently."""
    if not text:
        return []
    # Fast regex tokenizer extracts word tokens and contracted words
    tokens = re.findall(r"\b[a-z]+(?:'[a-z]+)?\b", text)
    return tokens


def remove_stopwords(tokens: List[str], preserve_negations: bool = True) -> List[str]:
    """Remove stop words from tokens."""
    sw = _EFFECTIVE_STOPWORDS if preserve_negations else _STOPWORDS
    return [t for t in tokens if t not in sw and len(t) > 1]


def stem_tokens(tokens: List[str]) -> List[str]:
    """Apply Porter Stemming to token list."""
    return [_STEMMER.stem(t) for t in tokens]


def lemmatize_tokens(tokens: List[str]) -> List[str]:
    """Apply WordNet Lemmatization to token list."""
    return [_LEMMATIZER.lemmatize(t) for t in tokens]


class TextPreprocessor:
    """
    Configurable text preprocessing pipeline for Sentiment Analysis.
    """
    def __init__(
        self,
        do_normalize: bool = True,
        remove_stops: bool = True,
        preserve_negations: bool = True,
        stem: bool = False,
        lemmatize: bool = True,
    ):
        self.do_normalize = do_normalize
        self.remove_stops = remove_stops
        self.preserve_negations = preserve_negations
        self.stem = stem
        self.lemmatize = lemmatize

    def preprocess_tokens(self, text: str) -> List[str]:
        """Convert raw text to list of processed tokens."""
        if not text or not isinstance(text, str):
            return []
        
        normalized = normalize_text(text) if self.do_normalize else text.lower()
        tokens = tokenize_text(normalized)

        if self.remove_stops:
            tokens = remove_stopwords(tokens, preserve_negations=self.preserve_negations)

        if self.lemmatize:
            tokens = lemmatize_tokens(tokens)
        elif self.stem:
            tokens = stem_tokens(tokens)

        return tokens

    def preprocess(self, text: str) -> str:
        """Process raw text and return clean string of space-separated tokens."""
        tokens = self.preprocess_tokens(text)
        return " ".join(tokens)

    def transform(self, texts: List[str]) -> List[str]:
        """Transform a list of texts."""
        return [self.preprocess(t) for t in texts]
