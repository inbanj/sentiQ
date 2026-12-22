"""Interactive Plotly visualizations matching the clean light SaaS palette."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from src.ui.styles import COLORS

_BASE_LAYOUT = dict(
    font=dict(family="Inter, -apple-system, sans-serif", color="#0F172A", size=12),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=12, r=12, t=12, b=12),
)


def make_sentiment_donut(positive: int, neutral: int, negative: int) -> go.Figure:
    """Create a clean sentiment distribution donut chart."""
    total = positive + neutral + negative
    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Positive", "Neutral", "Negative"],
                values=[positive, neutral, negative],
                hole=0.62,
                marker=dict(
                    colors=[COLORS["positive"], COLORS["neutral"], COLORS["negative"]],
                    line=dict(color="#FFFFFF", width=2),
                ),
                textinfo="percent",
                textposition="inside",
                hovertemplate="<b>%{label}</b><br>%{value} reviews (%{percent})<extra></extra>",
                sort=False,
            )
        ]
    )
    fig.update_layout(
        **_BASE_LAYOUT,
        height=290,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
        annotations=[
            dict(
                text=f"<b>{total}</b><br><span style='font-size:11px;color:#64748B;'>reviews</span>",
                x=0.5,
                y=0.5,
                font_size=20,
                showarrow=False,
            )
        ],
    )
    return fig


def make_trend_line_chart(trend_df: pd.DataFrame) -> go.Figure:
    """Create a multi-series sentiment trend line chart by date."""
    fig = go.Figure()
    for col, color in [
        ("Positive", COLORS["positive"]),
        ("Neutral", COLORS["neutral"]),
        ("Negative", COLORS["negative"]),
    ]:
        fig.add_trace(
            go.Scatter(
                x=trend_df["Date"],
                y=trend_df[col],
                mode="lines+markers",
                name=col,
                line=dict(color=color, width=2.4),
                marker=dict(size=6, color=color),
                hovertemplate=f"<b>{col}</b><br>%{{x}}: %{{y}}<extra></extra>",
            )
        )

    fig.update_layout(
        **_BASE_LAYOUT,
        height=290,
        hovermode="x unified",
        xaxis=dict(showgrid=False, linecolor="#E2E8F0", tickfont=dict(color="#64748B")),
        yaxis=dict(
            gridcolor="#F1F5F9",
            zeroline=False,
            tickfont=dict(color="#64748B"),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
    )
    return fig


def make_topics_bar_chart(topics: list[tuple[str, int]]) -> go.Figure:
    """Horizontal bar chart of most frequently discussed topics."""
    ordered = list(reversed(topics))
    labels = [t[0].capitalize() for t in ordered]
    counts = [t[1] for t in ordered]

    fig = go.Figure(
        go.Bar(
            x=counts,
            y=labels,
            orientation="h",
            marker=dict(color=COLORS["primary"], line=dict(width=0), cornerradius=4),
            hovertemplate="<b>%{y}</b>: %{x} review mentions<extra></extra>",
        )
    )
    fig.update_layout(
        **_BASE_LAYOUT,
        height=max(240, 28 * len(labels) + 40),
        xaxis=dict(gridcolor="#F1F5F9", zeroline=False, title="Review Mentions", tickfont=dict(color="#64748B")),
        yaxis=dict(showgrid=False, tickfont=dict(color="#334155")),
    )
    return fig


def make_aspect_stacked_bar(aspect_summary: list[dict], max_items: int = 12) -> go.Figure:
    """Stacked horizontal bar showing Positive / Neutral / Negative mentions per aspect."""
    items = list(reversed(aspect_summary[:max_items]))
    aspects = [a["aspect"] for a in items]

    fig = go.Figure()
    for key, label, color in [
        ("positive", "Positive", COLORS["positive"]),
        ("neutral", "Neutral", COLORS["neutral"]),
        ("negative", "Negative", COLORS["negative"]),
    ]:
        fig.add_trace(
            go.Bar(
                name=label,
                y=aspects,
                x=[a[key] for a in items],
                orientation="h",
                marker=dict(color=color),
                hovertemplate=f"<b>%{{y}}</b><br>{label}: %{{x}} mention(s)<extra></extra>",
            )
        )

    fig.update_layout(
        **_BASE_LAYOUT,
        barmode="stack",
        height=max(270, 34 * len(aspects) + 60),
        xaxis=dict(gridcolor="#F1F5F9", zeroline=False, title="Mentions", tickfont=dict(color="#64748B")),
        yaxis=dict(showgrid=False, tickfont=dict(color="#334155")),
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5),
    )
    return fig


def make_probability_bar(probabilities: dict[str, float]) -> go.Figure:
    """Compact horizontal bar showing class probabilities for a single prediction."""
    classes = ["Positive", "Neutral", "Negative"]
    vals = [probabilities.get(c, 0.0) * 100.0 for c in classes]
    colors = [COLORS["positive"], COLORS["neutral"], COLORS["negative"]]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=classes,
            orientation="h",
            marker=dict(color=colors, cornerradius=4),
            text=[f"{v:.1f}%" for v in vals],
            textposition="outside",
            hovertemplate="<b>%{y}</b>: %{x:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        **_BASE_LAYOUT,
        height=170,
        xaxis=dict(range=[0, 118], showgrid=True, gridcolor="#F1F5F9", ticksuffix="%"),
        yaxis=dict(autorange="reversed", showgrid=False),
        showlegend=False,
    )
    return fig


def make_token_contribution_chart(contributions: list) -> go.Figure:
    """Bar chart showing exact Logistic Regression feature contributions."""
    ordered = list(reversed(contributions))
    tokens = [c.token for c in ordered]
    weights = [c.weight for c in ordered]
    colors = [COLORS["primary"] if w >= 0 else "#94A3B8" for w in weights]

    fig = go.Figure(
        go.Bar(
            x=weights,
            y=tokens,
            orientation="h",
            marker=dict(color=colors, cornerradius=4),
            hovertemplate="<b>%{y}</b>: %{x:+.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        **_BASE_LAYOUT,
        height=max(180, 28 * len(tokens) + 36),
        xaxis=dict(gridcolor="#F1F5F9", zeroline=True, zerolinecolor="#CBD5E1", title="Contribution to Predicted Class"),
        yaxis=dict(showgrid=False),
        showlegend=False,
    )
    return fig


def make_comparison_overall_chart(
    product_a: str, ov_a: dict, product_b: str, ov_b: dict
) -> go.Figure:
    """Grouped bar chart comparing sentiment class percentages between two products."""
    categories = ["Positive %", "Neutral %", "Negative %"]
    fig = go.Figure(
        data=[
            go.Bar(
                name=product_a,
                x=categories,
                y=[ov_a["positive_pct"], ov_a["neutral_pct"], ov_a["negative_pct"]],
                marker=dict(color=COLORS["primary"], cornerradius=4),
                text=[f"{ov_a['positive_pct']:.1f}%", f"{ov_a['neutral_pct']:.1f}%", f"{ov_a['negative_pct']:.1f}%"],
                textposition="outside",
            ),
            go.Bar(
                name=product_b,
                x=categories,
                y=[ov_b["positive_pct"], ov_b["neutral_pct"], ov_b["negative_pct"]],
                marker=dict(color="#0EA5E9", cornerradius=4),
                text=[f"{ov_b['positive_pct']:.1f}%", f"{ov_b['neutral_pct']:.1f}%", f"{ov_b['negative_pct']:.1f}%"],
                textposition="outside",
            ),
        ]
    )
    fig.update_layout(
        **_BASE_LAYOUT,
        barmode="group",
        height=310,
        yaxis=dict(range=[0, 115], gridcolor="#F1F5F9", ticksuffix="%"),
        xaxis=dict(showgrid=False),
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
    )
    return fig


def make_comparison_aspect_chart(
    product_a: str, product_b: str, aspect_rows: list[dict]
) -> go.Figure:
    """Grouped bar chart comparing net aspect sentiment scores (-1 to +1) for two products."""
    labels = [r["aspect"] for r in aspect_rows[:10]]
    a_vals = [r["a_net_score"] if r["a_net_score"] is not None else 0.0 for r in aspect_rows[:10]]
    b_vals = [r["b_net_score"] if r["b_net_score"] is not None else 0.0 for r in aspect_rows[:10]]

    fig = go.Figure(
        data=[
            go.Bar(
                name=product_a,
                x=labels,
                y=a_vals,
                marker=dict(color=COLORS["primary"], cornerradius=4),
            ),
            go.Bar(
                name=product_b,
                x=labels,
                y=b_vals,
                marker=dict(color="#0EA5E9", cornerradius=4),
            ),
        ]
    )
    fig.update_layout(
        **_BASE_LAYOUT,
        barmode="group",
        height=320,
        yaxis=dict(range=[-1.15, 1.15], gridcolor="#F1F5F9", zeroline=True, zerolinecolor="#CBD5E1", title="Net Aspect Score"),
        xaxis=dict(showgrid=False),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
    )
    return fig
