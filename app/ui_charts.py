"""Charts for the Results page: one series each, so one colour and no legend."""

from __future__ import annotations

import altair as alt

_TICKS = alt.Axis(tickCount=5)


def _base(rows: list[dict], tooltips: list) -> alt.Chart:
    order = [r["label"] for r in rows]
    return alt.Chart(alt.Data(values=rows)).encode(
        y=alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=150)),
        tooltip=[alt.Tooltip("label:N", title="Name"), *tooltips],
    )


def interval_chart(rows: list[dict], title: str, colour: str) -> alt.LayerChart:
    """A dot for the estimate with a whisker for the 95 % interval."""
    base = _base(
        rows,
        [
            alt.Tooltip("mean:Q", title=title, format=".3f"),
            alt.Tooltip("lo:Q", title="Lower 95 %", format=".3f"),
            alt.Tooltip("hi:Q", title="Upper 95 %", format=".3f"),
        ],
    )
    dot = base.mark_point(color=colour, filled=True, size=90, opacity=1).encode(
        x=alt.X("mean:Q", title=title, scale=alt.Scale(zero=True), axis=_TICKS)
    )
    whisker = base.mark_rule(strokeWidth=2, color=colour).encode(x="lo:Q", x2="hi:Q")
    return alt.layer(whisker, dot).properties(height=alt.Step(34))


def bar_chart(rows: list[dict], title: str, colour: str) -> alt.Chart:
    """Bars from zero; a negative value points left."""
    base = _base(rows, [alt.Tooltip("mean:Q", title=title, format=".3f")])
    bars = base.mark_bar(color=colour, size=16, cornerRadiusEnd=4)
    return bars.encode(x=alt.X("mean:Q", title=title, axis=_TICKS)).properties(height=alt.Step(34))
