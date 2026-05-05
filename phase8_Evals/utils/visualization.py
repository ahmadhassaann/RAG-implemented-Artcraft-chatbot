"""Minimal SVG visual helpers for evaluation artifacts."""

from __future__ import annotations

from math import ceil
from typing import Mapping


def _escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def make_bar_chart_svg(
    title: str,
    series: Mapping[str, float],
    *,
    units: str = "",
    width: int = 980,
    height: int = 360,
    max_value: float | None = None,
    color: str = "#c67d32",
    background: str = "#fffaf4",
    secondary_color: str = "#8a4b2b",
) -> str:
    """Build a small self-contained SVG bar chart.

    The chart is intentionally dependency-free so phase 8 can generate visuals
    without adding plotting packages.
    """
    values = list(series.items())
    chart_width = width - 120
    chart_height = height - 110
    top = 60
    left = 70
    bar_gap = 14
    bar_count = max(len(values), 1)
    bar_width = max(24, int((chart_width - (bar_gap * (bar_count - 1))) / bar_count))
    scale_max = max_value if max_value is not None else max((float(value) for _, value in values), default=1.0)
    scale_max = scale_max if scale_max > 0 else 1.0

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="20" fill="{background}"/>',
        f'<text x="{left}" y="34" font-family="Segoe UI, Arial, sans-serif" font-size="22" font-weight="700" fill="{secondary_color}">{_escape(title)}</text>',
        f'<text x="{left}" y="52" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#6d5747">Values shown as {_escape(units or "raw units")}</text>',
        f'<line x1="{left}" y1="{top + chart_height}" x2="{left + chart_width}" y2="{top + chart_height}" stroke="#cfb8a4" stroke-width="1.5"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + chart_height}" stroke="#cfb8a4" stroke-width="1.5"/>',
    ]

    if not values:
        lines.append(
            f'<text x="{left + 10}" y="{top + chart_height / 2}" font-family="Segoe UI, Arial, sans-serif" font-size="14" fill="#8b6d56">No data available</text>'
        )
    else:
        for index, (label, raw_value) in enumerate(values):
            value = float(raw_value)
            bar_height = int((value / scale_max) * (chart_height - 25))
            bar_height = max(bar_height, 2)
            x = left + index * (bar_width + bar_gap)
            y = top + chart_height - bar_height
            fill = color if index % 2 == 0 else secondary_color
            pct = 0 if scale_max == 0 else round((value / scale_max) * 100)
            lines.append(
                f'<rect x="{x}" y="{y}" width="{bar_width}" height="{bar_height}" rx="8" fill="{fill}" opacity="0.95"/>'
            )
            lines.append(
                f'<text x="{x + bar_width / 2}" y="{y - 8}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="12" font-weight="700" fill="#5b3f2e">{value:.2f}{_escape(units)}</text>'
            )
            lines.append(
                f'<text x="{x + bar_width / 2}" y="{top + chart_height + 18}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="#5b3f2e">{_escape(label)}</text>'
            )
            lines.append(
                f'<text x="{x + bar_width / 2}" y="{top + chart_height + 34}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="10" fill="#8b6d56">{pct}%</text>'
            )

    tick_count = 4
    for tick_index in range(tick_count + 1):
        tick_value = scale_max * tick_index / tick_count
        y = top + chart_height - int((tick_value / scale_max) * (chart_height - 25))
        lines.append(f'<line x1="{left - 4}" y1="{y}" x2="{left}" y2="{y}" stroke="#cfb8a4" stroke-width="1"/>')
        lines.append(
            f'<text x="{left - 10}" y="{y + 4}" text-anchor="end" font-family="Segoe UI, Arial, sans-serif" font-size="10" fill="#8b6d56">{tick_value:.0f}</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines)


def make_status_summary_svg(title: str, passed: int, failed: int) -> str:
    total = max(passed + failed, 1)
    return make_bar_chart_svg(
        title,
        {"Passed": passed, "Failed": failed},
        units="",
        max_value=max(total, 1),
        color="#24734a",
        secondary_color="#ba3c2d",
    )
