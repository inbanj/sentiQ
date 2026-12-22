"""Groq API service for AI review summaries and qualitative prediction checks.

Credentials are read strictly server-side from environment variables (or a
gitignored legacy `config.py`). Never exposes API keys to the frontend.
Includes a graceful local extractive fallback computed strictly from real
analyzed review and aspect statistics when Groq is unavailable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from app_config.settings import load_settings


@dataclass(frozen=True)
class SummaryResult:
    summary_text: str
    positive_highlights: list[str]
    complaints: list[str]
    recommendations: list[str]
    provider: str  # "groq" | "local_fallback"
    model_name: str
    warning: str = ""


def _build_local_fallback(
    product_name: str,
    overview: dict,
    aspect_summary: list[dict],
    negative_reviews: list[str],
    warning: str = "",
) -> SummaryResult:
    """Generate an honest, data-derived summary when Groq API is unavailable."""
    total = int(overview.get("total", 0))
    if total == 0:
        return SummaryResult(
            summary_text="No analyzed reviews are available yet to summarize.",
            positive_highlights=[],
            complaints=[],
            recommendations=[],
            provider="local_fallback",
            model_name="extractive-stats",
            warning=warning,
        )

    pos_pct = overview.get("positive_pct", 0.0)
    neg_pct = overview.get("negative_pct", 0.0)
    neu_pct = overview.get("neutral_pct", 0.0)
    score = overview.get("overall_score", 0.0)

    appreciated = [a for a in aspect_summary if a["net_score"] > 0.15 and a["mentions"] >= 1]
    appreciated.sort(key=lambda x: (x["net_score"], x["mentions"]), reverse=True)

    criticized = [a for a in aspect_summary if a["net_score"] < -0.15 and a["mentions"] >= 1]
    criticized.sort(key=lambda x: (x["net_score"], -x["mentions"]))

    pos_labels = [a["aspect"] for a in appreciated[:3]]
    neg_labels = [a["aspect"] for a in criticized[:3]]

    label_phrase = f"for {product_name}" if product_name and product_name != "All Products" else "across analyzed reviews"
    parts = [
        f"Based on {total} analyzed review{'s' if total != 1 else ''} {label_phrase}, "
        f"{pos_pct:.1f}% are positive, {neu_pct:.1f}% are neutral, and {neg_pct:.1f}% are negative "
        f"(overall sentiment score: {score:+.2f} on a -1.0 to +1.0 scale)."
    ]
    if pos_labels:
        parts.append(f"Customers generally appreciate {', '.join(pos_labels)}.")
    if neg_labels:
        parts.append(f"However, {', '.join(neg_labels)} are frequently criticized.")
    if not pos_labels and not neg_labels:
        parts.append("No strongly polarized product aspects stood out yet; add more aspect-rich reviews for deeper insights.")

    positive_highlights = [
        f"{a['aspect']}: {a['positive_pct']:.0f}% positive ({a['mentions']} mention{'s' if a['mentions'] != 1 else ''})"
        for a in appreciated[:4]
    ]
    complaints = [
        f"{a['aspect']}: {a['negative_pct']:.0f}% negative ({a['mentions']} mention{'s' if a['mentions'] != 1 else ''})"
        for a in criticized[:4]
    ]
    if not complaints and negative_reviews:
        complaints = [txt[:140].strip() + ("…" if len(txt) > 140 else "") for txt in negative_reviews[:3]]

    recommendations: list[str] = []
    for a in criticized[:3]:
        recommendations.append(
            f"Prioritize investigating {a['aspect'].lower()} feedback ({a['negative']} negative of {a['mentions']} mentions)."
        )
    for a in appreciated[:1]:
        recommendations.append(
            f"Highlight {a['aspect'].lower()} strengths in product messaging ({a['positive_pct']:.0f}% positive)."
        )
    if not recommendations:
        recommendations.append("Collect additional reviews with specific product-aspect details to unlock targeted action items.")

    return SummaryResult(
        summary_text=" ".join(parts),
        positive_highlights=positive_highlights,
        complaints=complaints,
        recommendations=recommendations,
        provider="local_fallback",
        model_name="extractive-stats",
        warning=warning,
    )


def generate_review_summary(
    *,
    product_name: str,
    overview: dict,
    aspect_summary: list[dict],
    sample_positive: list[str],
    sample_negative: list[str],
    sample_neutral: list[str],
) -> SummaryResult:
    """Generate an executive review summary using Groq, falling back gracefully."""
    settings = load_settings()
    if overview.get("total", 0) == 0:
        return _build_local_fallback(product_name, overview, aspect_summary, sample_negative)

    if not settings.groq_configured:
        return _build_local_fallback(
            product_name,
            overview,
            aspect_summary,
            sample_negative,
            warning="Groq API key is not configured (set GROQ_API_KEY in .env). Showing local data-driven summary.",
        )

    try:
        from groq import Groq

        client = Groq(api_key=settings.groq_api_key)
        aspect_lines = [
            f"- {a['aspect']}: {a['positive']} pos, {a['neutral']} neu, {a['negative']} neg (net {a['net_score']:+.2f})"
            for a in aspect_summary[:12]
        ] or ["- No aspects extracted"]

        prompt = f"""You are a senior product intelligence analyst. Analyze ONLY the verified review data below for "{product_name}".
Do NOT invent facts or numbers not present in the data.

Stats:
- Total reviews: {overview['total']}
- Positive: {overview['positive']} ({overview['positive_pct']:.1f}%)
- Neutral: {overview['neutral']} ({overview['neutral_pct']:.1f}%)
- Negative: {overview['negative']} ({overview['negative_pct']:.1f}%)
- Overall sentiment score (-1 to +1): {overview['overall_score']:+.2f}

Aspect breakdown:
{chr(10).join(aspect_lines)}

Sample Positive Reviews:
{chr(10).join(f'- {t[:220]}' for t in sample_positive[:6]) or '- None'}

Sample Negative Reviews:
{chr(10).join(f'- {t[:220]}' for t in sample_negative[:6]) or '- None'}

Sample Neutral Reviews:
{chr(10).join(f'- {t[:220]}' for t in sample_neutral[:4]) or '- None'}

Respond strictly as valid JSON with these exact keys:
{{
  "summary": "2-3 concise sentences summarizing overall sentiment, appreciated aspects, and complaints.",
  "positive_highlights": ["up to 4 concise bullet points"],
  "complaints": ["up to 4 concise bullet points"],
  "recommendations": ["up to 3 concise actionable insights"]
}}"""

        completion = client.chat.completions.create(
            model=settings.groq_model,
            messages=[
                {
                    "role": "system",
                    "content": "You return concise, accurate JSON product-review intelligence strictly grounded in supplied data.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
        )
        content = completion.choices[0].message.content or "{}"
        parsed = json.loads(content)
        return SummaryResult(
            summary_text=str(parsed.get("summary", "")).strip() or "Summary generated.",
            positive_highlights=[str(x) for x in parsed.get("positive_highlights", [])][:5],
            complaints=[str(x) for x in parsed.get("complaints", [])][:5],
            recommendations=[str(x) for x in parsed.get("recommendations", [])][:4],
            provider="groq",
            model_name=settings.groq_model,
        )
    except Exception as exc:
        return _build_local_fallback(
            product_name,
            overview,
            aspect_summary,
            sample_negative,
            warning=f"Groq API call unavailable ({type(exc).__name__}). Showing local data-driven summary.",
        )


def test_groq_connection() -> tuple[bool, str]:
    """Safely verify Groq connectivity without exposing secrets."""
    settings = load_settings()
    if not settings.groq_configured:
        return False, "GROQ_API_KEY is not set in environment or .env."
    try:
        from groq import Groq

        client = Groq(api_key=settings.groq_api_key)
        client.chat.completions.create(
            model=settings.groq_model,
            messages=[{"role": "user", "content": "Reply with OK"}],
            max_tokens=5,
        )
        return True, f"Connected successfully to Groq ({settings.groq_model})."
    except Exception as exc:
        return False, f"Connection failed: {type(exc).__name__}: {exc}"


def validate_prediction_with_groq(review_text: str, ml_prediction: str) -> tuple[bool, str]:
    """Qualitative LLM validation matching the original notebook's Groq check."""
    settings = load_settings()
    if not settings.groq_configured:
        return False, "GROQ_API_KEY is not configured. Set it in .env to run qualitative LLM validation."
    try:
        from groq import Groq

        client = Groq(api_key=settings.groq_api_key)
        prompt = (
            f'Review: "{review_text}"\n'
            f"Machine Learning Model Prediction: {ml_prediction}\n\n"
            "Is this sentiment prediction reasonable?\n"
            "Answer concisely with:\n- Verdict: Correct or Questionable\n- Brief explanation (1-2 sentences)"
        )
        resp = client.chat.completions.create(
            model=settings.groq_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=160,
        )
        return True, (resp.choices[0].message.content or "").strip()
    except Exception as exc:
        return False, f"Groq validation unavailable ({type(exc).__name__}: {exc})."
