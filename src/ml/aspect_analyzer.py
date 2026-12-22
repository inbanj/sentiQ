"""Open-domain Aspect-Based Sentiment Analysis (ABSA) engine.

How it works:
1. Splits each review into sentences and opinion clauses across punctuation
   and discourse/contrast conjunctions (e.g., "but", "however", "while").
2. Automatically extracts product/service aspect terms using NLTK POS tagging
   (noun-phrase chunking on JJ/NN patterns with a structural copula-subject
   fallback when tagger corpora are unavailable). No hardcoded product-aspect
   whitelist is used — works across phones, laptops, software, services, etc.
3. Classifies each `(clause, aspect)` pair as Positive, Negative, or Neutral:
   - Primary backend: Pretrained Hugging Face ABSA transformer
     (`yangheng/deberta-v3-base-absa-v1.1`, configurable via `ABSA_MODEL`).
   - Fallback backend: The project's existing TF-IDF + Logistic Regression model
     (`sentiment_model.pkl`) applied to the isolated aspect clause (transparently
     labeled in the UI so users always know which backend ran).
"""

from __future__ import annotations

import importlib.util
import re
from dataclasses import dataclass
from functools import lru_cache

import nltk

from app_config.settings import load_settings
from src.ml.preprocessing import ensure_pos_resources, split_into_clauses
from src.ml.sentiment_model import get_sentiment_service

# Generic noun-phrase trailing modifiers stripped to group equivalent aspects
# (e.g., "camera quality" -> "Camera", "battery backup" -> "Battery",
# "charging speed" -> "Charging"). Purely linguistic, not domain-specific.
_HEAD_QUALIFIERS = frozenset(
    {
        "quality", "life", "backup", "speed", "performance", "level",
        "experience", "ability", "issue", "issues", "problem", "problems",
        "time", "rate", "score", "clarity", "sharpness", "brightness",
        "output", "system", "feature", "features", "mode", "option",
        "response", "feel", "aspect", "part", "side",
    }
)

# Non-aspect generic nouns/pronouns ignored as aspect candidates
_GENERIC_STOP_NOUNS = frozenset(
    {
        "it", "its", "this", "that", "these", "those", "they", "them", "their",
        "i", "me", "my", "we", "us", "our", "you", "your", "he", "she", "him",
        "her", "one", "ones", "thing", "things", "stuff", "something", "nothing",
        "everything", "anything", "someone", "anyone", "everyone", "people",
        "user", "users", "customer", "customers", "person", "guy", "guys",
        "review", "reviews", "comment", "comments", "feedback", "opinion",
        "lot", "lots", "bit", "way", "ways", "day", "days", "week", "weeks",
        "month", "months", "year", "years", "today", "yesterday", "tomorrow",
        "time", "times", "moment", "point", "reason", "fact", "case", "kind",
        "sort", "type", "result", "results", "money", "dollar", "dollars",
        "product", "products", "item", "items", "unit", "device", "overall",
        "job", "work", "use", "usage", "end", "start", "beginning",
        "good", "bad", "great", "best", "worst", "nice", "fine", "okay", "ok",
        "well", "slow", "fast", "poor", "terrible", "awesome", "amazing",
        "excellent", "beautiful", "horrible", "awful", "love", "hate",
        "really", "very", "pretty", "quite", "super", "extremely", "totally",
        "not", "no", "never", "nor", "but", "and", "or", "also", "just",
        "still", "even", "much", "many", "more", "less", "most", "least",
        "here", "there", "now", "then", "always", "sometimes", "often",
    }
)

# Structural regex fallback for subject noun phrases when NLTK tagger is unavailable
_COPULA_SUBJECT_RE = re.compile(
    r"^(?:(?:the|my|its|their|this|that|an|a|overall|even)\s+)*"
    r"([a-z][a-z\-]*(?:\s+[a-z][a-z\-]*)?)\s+"
    r"(?:is|are|was|were|feels?|looks?|sounds?|performs?|runs?|lasts?|works?|seems?|gets?|stays?|becomes?|remains?|turned\s+out|has\s+been|have\s+been)\b",
    flags=re.IGNORECASE,
)
_PREPOSITION_ASPECT_RE = re.compile(
    r"\b(?:for|about|with|regarding|on)\s+(?:the\s+|its\s+|my\s+)?([a-z][a-z\-]{2,20})\b",
    flags=re.IGNORECASE,
)
_LEADS_DETERMINER_RE = re.compile(
    r"^(?:the|a|an|my|our|your|their|its|his|her|this|that|these|those|some|any|no)\s+",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class AspectSentiment:
    aspect: str
    raw_mention: str
    clause: str
    sentiment: str
    confidence: float
    probabilities: dict[str, float]
    backend: str


def _canonicalize_aspect(phrase: str) -> str:
    """Normalize an extracted aspect noun phrase into a clean display label."""
    cleaned = re.sub(r"[^a-zA-Z0-9\s\-]", " ", phrase).strip().lower()
    cleaned = _LEADS_DETERMINER_RE.sub("", cleaned).strip()
    tokens = [t for t in cleaned.split() if len(t) >= 2]
    if not tokens:
        return ""

    # Strip trailing generic qualifiers when a specific head noun precedes them
    # e.g. "camera quality" -> "camera", "battery backup" -> "battery"
    while len(tokens) > 1 and tokens[-1] in _HEAD_QUALIFIERS:
        tokens.pop()

    # Keep concise aspect label (at most 2 words)
    if len(tokens) > 2:
        tokens = tokens[-2:]

    # Filter out generic stop nouns
    if all(t in _GENERIC_STOP_NOUNS for t in tokens):
        return ""
    if len(tokens) == 1 and tokens[0] in _GENERIC_STOP_NOUNS:
        return ""
    if tokens[0] in _GENERIC_STOP_NOUNS and len(tokens) == 2:
        tokens = [tokens[1]]
    if len(tokens) == 1 and len(tokens[0]) < 3:
        return ""

    return " ".join(t.capitalize() for t in tokens)


def _extract_aspects_nltk(clause: str) -> list[tuple[str, str]]:
    """Extract (canonical_aspect, raw_mention) pairs from a clause using NLTK POS tags."""
    try:
        tokens = nltk.word_tokenize(clause)
        tagged = nltk.pos_tag(tokens)
    except LookupError:
        return []

    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    i = 0
    n = len(tagged)

    # Identify noun sequences (NN/NNS/NNP/NNPS, plus gerund subjects like "charging" before copula/verb)
    while i < n:
        word, tag = tagged[i]
        is_noun = tag in {"NN", "NNS", "NNP", "NNPS"}
        is_gerund_subject = (
            tag == "VBG"
            and i + 1 < n
            and tagged[i + 1][1] in {"VBZ", "VBP", "VBD", "MD", "RB", "NN", "NNS"}
        )
        if is_noun or is_gerund_subject:
            phrase_words = [word]
            j = i + 1
            while j < n and tagged[j][1] in {"NN", "NNS", "NNP", "NNPS"} and len(phrase_words) < 3:
                phrase_words.append(tagged[j][0])
                j += 1
            raw_mention = " ".join(phrase_words)
            canonical = _canonicalize_aspect(raw_mention)
            if canonical and canonical.lower() not in seen:
                # Skip trailing nouns that look like pure exclamations after "what a"
                found.append((canonical, raw_mention))
                seen.add(canonical.lower())
            i = j
        else:
            i += 1

    # Prefer subject/first meaningful noun phrase in a single clause, unless it's clearly multi-noun
    return found[:2]


def _extract_aspects_structural(clause: str) -> list[tuple[str, str]]:
    """Fallback syntactic aspect extractor when NLTK POS corpora are unavailable."""
    found: list[tuple[str, str]] = []
    seen: set[str] = set()

    match = _COPULA_SUBJECT_RE.match(clause.strip())
    if match:
        raw = match.group(1).strip()
        canonical = _canonicalize_aspect(raw)
        if canonical and canonical.lower() not in seen:
            found.append((canonical, raw))
            seen.add(canonical.lower())

    if not found:
        for pmatch in _PREPOSITION_ASPECT_RE.finditer(clause):
            raw = pmatch.group(1).strip()
            canonical = _canonicalize_aspect(raw)
            if canonical and canonical.lower() not in seen:
                found.append((canonical, raw))
                seen.add(canonical.lower())
                if len(found) >= 1:
                    break

    return found


def extract_clause_aspects(clause: str, product_name: str | None = None) -> list[tuple[str, str]]:
    """Extract aspect terms from a clause, excluding the product's own name."""
    if ensure_pos_resources():
        candidates = _extract_aspects_nltk(clause)
        if not candidates:
            candidates = _extract_aspects_structural(clause)
    else:
        candidates = _extract_aspects_structural(clause)

    if not product_name:
        return candidates

    product_tokens = {
        t.lower() for t in re.findall(r"[a-zA-Z0-9]+", product_name) if len(t) >= 3
    }
    filtered: list[tuple[str, str]] = []
    for canonical, raw in candidates:
        cand_tokens = {t.lower() for t in re.findall(r"[a-zA-Z0-9]+", canonical)}
        if cand_tokens and cand_tokens.issubset(product_tokens):
            continue
        filtered.append((canonical, raw))
    return filtered


def _is_package_installed(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


class HuggingFaceABSAClassifier:
    """Wrapper around a pretrained Hugging Face ABSA model (e.g., DeBERTa-v3-base-absa)."""

    def __init__(self, model_name: str) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        import torch

        self.model_name = model_name
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()

        id2label = getattr(self.model.config, "id2label", {}) or {}
        self.label_map = {int(k): str(v).capitalize() for k, v in id2label.items()}

    def classify(self, clause: str, aspect: str) -> tuple[str, float, dict[str, float]]:
        torch = self._torch
        inputs = self.tokenizer(
            clause,
            aspect,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        )
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs_tensor = torch.nn.functional.softmax(outputs.logits[0], dim=-1)
        raw_probs = probs_tensor.cpu().tolist()

        probs: dict[str, float] = {"Negative": 0.0, "Neutral": 0.0, "Positive": 0.0}
        for idx, p in enumerate(raw_probs):
            lbl = self.label_map.get(idx, "Neutral")
            if "neg" in lbl.lower():
                probs["Negative"] = round(float(p), 4)
            elif "pos" in lbl.lower():
                probs["Positive"] = round(float(p), 4)
            else:
                probs["Neutral"] = round(float(p), 4)

        best_label = max(probs, key=lambda k: probs[k])
        return best_label, probs[best_label], probs


class AspectAnalyzerService:
    """Coordinates aspect extraction and model-driven aspect sentiment classification."""

    def __init__(self) -> None:
        self.settings = load_settings()
        self._hf_classifier: HuggingFaceABSAClassifier | None = None
        self._hf_error: str | None = None
        self._hf_attempted = False

    @property
    def hf_dependencies_installed(self) -> bool:
        return _is_package_installed("transformers") and _is_package_installed("torch")

    def _get_hf_classifier(self) -> HuggingFaceABSAClassifier | None:
        if self.settings.absa_backend == "tfidf_clause":
            return None
        if not self.hf_dependencies_installed:
            self._hf_error = (
                "Optional packages `transformers` and `torch` are not installed. "
                "Using the project's existing TF-IDF + Logistic Regression model on isolated clauses."
            )
            return None
        if not self._hf_attempted:
            self._hf_attempted = True
            try:
                self._hf_classifier = HuggingFaceABSAClassifier(self.settings.absa_model)
            except Exception as exc:
                self._hf_error = f"Could not load Hugging Face model '{self.settings.absa_model}': {exc}"
                self._hf_classifier = None
        return self._hf_classifier

    def get_backend_status(self) -> dict:
        hf_ready = self._hf_classifier is not None
        if self.settings.absa_backend == "tfidf_clause":
            active = "Existing TF-IDF + Logistic Regression (clause-level)"
        elif hf_ready:
            active = f"Hugging Face Transformer ({self.settings.absa_model})"
        elif self.hf_dependencies_installed:
            active = f"Hugging Face Ready ({self.settings.absa_model}, loads on first analysis)"
        else:
            active = "Existing TF-IDF + Logistic Regression (clause-level)"

        return {
            "configured_mode": self.settings.absa_backend,
            "configured_model": self.settings.absa_model,
            "hf_dependencies_installed": self.hf_dependencies_installed,
            "hf_loaded": hf_ready,
            "pos_tagger_available": ensure_pos_resources(),
            "active_backend": active,
            "note": self._hf_error,
        }

    def analyze_text(self, text: str, product_name: str | None = None) -> list[AspectSentiment]:
        """Extract all (aspect, sentiment) pairs from a single review text."""
        if not text or not str(text).strip():
            return []

        clauses = split_into_clauses(str(text))
        if not clauses:
            return []

        hf = self._get_hf_classifier()
        tfidf_svc = get_sentiment_service() if hf is None else None

        results: list[AspectSentiment] = []
        seen_pairs: set[tuple[str, str]] = set()

        for clause in clauses:
            aspects = extract_clause_aspects(clause, product_name=product_name)
            if not aspects:
                continue

            for canonical, raw_mention in aspects:
                dedup_key = (canonical.lower(), clause.lower())
                if dedup_key in seen_pairs:
                    continue
                seen_pairs.add(dedup_key)

                if hf is not None:
                    label, conf, probs = hf.classify(clause, raw_mention)
                    backend_label = f"hf:{self.settings.absa_model}"
                else:
                    assert tfidf_svc is not None
                    pred = tfidf_svc.predict_single(clause, include_explanation=False)
                    if not pred.valid:
                        continue
                    label = pred.sentiment
                    conf = pred.confidence
                    probs = pred.probabilities
                    backend_label = "tfidf_clause"

                results.append(
                    AspectSentiment(
                        aspect=canonical,
                        raw_mention=raw_mention,
                        clause=clause,
                        sentiment=label,
                        confidence=conf,
                        probabilities=probs,
                        backend=backend_label,
                    )
                )

        return results

    def analyze_batch(self, texts: list[str], product_name: str | None = None) -> list[list[AspectSentiment]]:
        """Run aspect-based sentiment analysis across a batch of review strings."""
        return [self.analyze_text(t, product_name=product_name) for t in texts]


@lru_cache(maxsize=1)
def get_aspect_service() -> AspectAnalyzerService:
    """Return a cached singleton AspectAnalyzerService."""
    return AspectAnalyzerService()
