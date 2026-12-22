"""Text preprocessing preserved from the original Sentiment Analysis System.

Includes safe NLTK resource loading, exact `clean_text()` normalization with
negation preservation, sentence/clause splitting for aspect analysis, and
corpus-level topic extraction.
"""

from __future__ import annotations

import re
import shutil
import zipfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

import nltk
from nltk.corpus import stopwords

# Private NLTK data directory (avoids NLTK 3.10+ refusal on world-writable /tmp)
NLTK_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "nltk_data"
NLTK_DATA_DIR.mkdir(parents=True, exist_ok=True)
try:
    NLTK_DATA_DIR.chmod(0o700)
except OSError:
    pass
if str(NLTK_DATA_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(NLTK_DATA_DIR))

NEGATION_WORDS = frozenset({"no", "not", "nor", "never"})

# Minimal fallback stopword list used only if NLTK stopwords cannot be downloaded (e.g. offline)
_FALLBACK_STOPWORDS = frozenset(
    {
        "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
        "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she",
        "her", "hers", "herself", "it", "its", "itself", "they", "them", "their",
        "theirs", "themselves", "what", "which", "who", "whom", "this", "that",
        "these", "those", "am", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
        "the", "and", "but", "if", "or", "because", "as", "until", "while", "of",
        "at", "by", "for", "with", "about", "against", "between", "into", "through",
        "during", "before", "after", "above", "below", "to", "from", "up", "down",
        "in", "out", "on", "off", "over", "under", "again", "further", "then",
        "once", "here", "there", "when", "where", "why", "how", "all", "any",
        "both", "each", "few", "more", "most", "other", "some", "such", "only",
        "own", "same", "so", "than", "too", "very", "s", "t", "can", "will",
        "just", "don", "should", "now", "d", "ll", "m", "o", "re", "ve", "y",
    }
)

# Discourse/contrast markers for splitting multi-aspect sentences into clauses
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;\n])\s+|\n+")
_CONTRAST_SPLIT_RE = re.compile(
    r",?\s+\b(?:but|however|although|though|yet|whereas|while|except|despite)\b\s+",
    flags=re.IGNORECASE,
)
_AND_CLAUSE_SPLIT_RE = re.compile(
    r",\s+and\s+(?=(?:the\s+|its\s+|their\s+|this\s+)?[a-z][a-z\s]{1,28}\b(?:is|are|was|were|feels|looks|sounds|performs|runs|lasts|works|charges|heats|lags|crashes|gets|has|have|remains|seems|becomes)\b)",
    flags=re.IGNORECASE,
)
_COMMA_CLAUSE_SPLIT_RE = re.compile(
    r",\s+(?=(?:the\s+|its\s+)?[a-z][a-z\s]{1,24}\b(?:is|are|was|were|feels|looks|sounds|performs|runs|lasts|works)\b)",
    flags=re.IGNORECASE,
)


def _ensure_nltk_resource(resource_path: str, download_name: str) -> bool:
    """Safely check and download an NLTK resource, returning True if available."""
    try:
        nltk.data.find(resource_path)
        return True
    except LookupError:
        pass

    zip_file = NLTK_DATA_DIR / f"{resource_path}.zip"
    corpus_dir = NLTK_DATA_DIR / resource_path

    for attempt in range(2):
        try:
            if attempt == 1:
                shutil.rmtree(corpus_dir, ignore_errors=True)
                if zip_file.exists():
                    zip_file.unlink()
            downloaded = nltk.download(
                download_name,
                download_dir=str(NLTK_DATA_DIR),
                quiet=True,
                force=(attempt == 1),
                raise_on_error=True,
            )
            if downloaded:
                nltk.data.find(resource_path)
                return True
        except (EOFError, zipfile.BadZipFile, LookupError, OSError, RuntimeError):
            shutil.rmtree(corpus_dir, ignore_errors=True)
            if zip_file.exists():
                zip_file.unlink()
    return False


@lru_cache(maxsize=1)
def load_stopwords() -> frozenset[str]:
    """Load English stopwords safely while preserving negation words.

    Preserves the exact behavior of the original `app.py` implementation.
    """
    try:
        words = set(stopwords.words("english"))
    except LookupError:
        if _ensure_nltk_resource("corpora/stopwords", "stopwords"):
            try:
                words = set(stopwords.words("english"))
            except LookupError:
                words = set(_FALLBACK_STOPWORDS)
        else:
            words = set(_FALLBACK_STOPWORDS)

    words -= NEGATION_WORDS
    return frozenset(words)


@lru_cache(maxsize=1)
def ensure_pos_resources() -> bool:
    """Ensure NLTK tokenizer and POS tagger are available for aspect extraction."""
    tok_ok = _ensure_nltk_resource("tokenizers/punkt_tab", "punkt_tab") or _ensure_nltk_resource(
        "tokenizers/punkt", "punkt"
    )
    tag_ok = _ensure_nltk_resource(
        "taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"
    ) or _ensure_nltk_resource(
        "taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"
    )
    return tok_ok and tag_ok


def clean_text(text: str) -> str:
    """Normalize text identically to the original training and Streamlit pipeline."""
    if text is None:
        return ""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)

    stop_words = load_stopwords()
    words = [word for word in text.split() if word not in stop_words]
    return " ".join(words).strip()


def split_into_sentences(text: str) -> list[str]:
    """Split input text into non-empty sentences."""
    if not text or not str(text).strip():
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(str(text).strip())]
    return [p for p in parts if p]


def split_into_clauses(text: str) -> list[str]:
    """Split text into opinion clauses across sentences and contrast conjunctions.

    Example:
        "The camera performs well, but charging is slow."
        -> ["The camera performs well", "charging is slow"]
    """
    clauses: list[str] = []
    for sentence in split_into_sentences(text):
        cleaned_sentence = sentence.strip().rstrip(".!?;,")
        if not cleaned_sentence:
            continue
        stage1 = _CONTRAST_SPLIT_RE.split(cleaned_sentence)
        for seg in stage1:
            stage2 = _AND_CLAUSE_SPLIT_RE.split(seg)
            for sub in stage2:
                stage3 = _COMMA_CLAUSE_SPLIT_RE.split(sub)
                for leaf in stage3:
                    piece = leaf.strip(" ,;:.-")
                    if len(piece) >= 3:
                        clauses.append(piece)
    return clauses


def extract_top_topics(texts: list[str], top_n: int = 12) -> list[tuple[str, int]]:
    """Extract most frequently discussed meaningful terms/topics from cleaned reviews."""
    counter: Counter[str] = Counter()
    extra_ignore = {
        "not", "no", "nor", "never", "im", "ive", "dont", "cant", "wont",
        "didnt", "isnt", "wasnt", "very", "really", "also", "even", "just",
        "get", "got", "one", "would", "could", "like", "much", "many",
        "good", "great", "bad", "worst", "best", "well", "still", "back",
        "make", "made", "feel", "feels", "looks", "look", "thing", "things",
        "lot", "bit", "use", "using", "used", "product", "phone", "item",
        "buy", "bought", "worth", "overall", "pretty", "quite", "always",
    }
    for raw in texts:
        cleaned = clean_text(raw)
        if not cleaned:
            continue
        seen_in_doc: set[str] = set()
        for word in cleaned.split():
            if len(word) < 3 or word in extra_ignore:
                continue
            seen_in_doc.add(word)
        for word in seen_in_doc:
            counter[word] += 1
    return counter.most_common(top_n)
