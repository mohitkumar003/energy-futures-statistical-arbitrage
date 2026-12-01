"""Pure-Python SVG chart rendering for reproducible synthetic cointegration reports."""

from __future__ import annotations

from html import escape
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def _polyline_points(
    values: FloatArray,
    *,
    x_left: float,
    x_right: float,
    y_top: float,
    y_bottom: float,
    y_min: float,
    y_max: float,
) -> str:
    n = values.size
    span_y = max(y_max - y_min, 1e-12)
    pts: list[str] = []
    for idx, val in enumerate(values):
        x_px = x_left + (idx / max(n - 1, 1)) * (x_right - x_left)
        y_px = y_bottom - ((float(val) - y_min) / span_y) * (y_bottom - y_top)
        pts.append(f"{x_px:.2f},{y_px:.2f}")
    return " ".join(pts)


def render_cointegration_svg(
    *,
    x_series: FloatArray,
    y_series: FloatArray,
    alpha: float,
    beta: float,
    residuals: FloatArray,
    title: str,
    subtitle: str,
    output_path: Path,
) -> Path:
    """Render a clean two-panel SVG comparing levels/fitted hedge and residual spread."""
    width = 920.0
    height = 560.0
    left = 72.0
    right = 885.0
    plot_w = right - left

    p1_top, p1_bot = 68.0, 268.0
    fitted_y = alpha + beta * x_series
    y_min = float(min(np.min(y_series), np.min(fitted_y)))
    y_max = float(max(np.max(y_series), np.max(fitted_y)))
    pad1 = 0.08 * max(y_max - y_min, 1.0)
    y_min -= pad1
    y_max += pad1

    pts_y = _polyline_points(
        y_series,
        x_left=left,
        x_right=right,
        y_top=p1_top,
        y_bottom=p1_bot,
        y_min=y_min,
        y_max=y_max,
    )
    pts_fit = _polyline_points(
        fitted_y,
        x_left=left,
        x_right=right,
        y_top=p1_top,
        y_bottom=p1_bot,
        y_min=y_min,
        y_max=y_max,
    )

    p2_top, p2_bot = 330.0, 515.0
    r_mean = float(np.mean(residuals))
    r_std = float(np.std(residuals, ddof=1))
    upper = r_mean + 2.0 * r_std
    lower = r_mean - 2.0 * r_std
    r_min = float(min(np.min(residuals), lower))
    r_max = float(max(np.max(residuals), upper))
    pad2 = 0.10 * max(r_max - r_min, 1.0)
    r_min -= pad2
    r_max += pad2

    pts_res = _polyline_points(
        residuals,
        x_left=left,
        x_right=right,
        y_top=p2_top,
        y_bottom=p2_bot,
        y_min=r_min,
        y_max=r_max,
    )

    def y2_px(val: float) -> float:
        return p2_bot - ((val - r_min) / max(r_max - r_min, 1e-12)) * (p2_bot - p2_top)

    lines = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(width)}" '
            f'height="{int(height)}" viewBox="0 0 {int(width)} {int(height)}">'
        ),
        '  <rect width="100%" height="100%" fill="#ffffff"/>',
        "  <style>",
        '    .title { font: 700 16px "Segoe UI", Arial, sans-serif; fill: #111827; }',
        '    .sub { font: 400 12px "Segoe UI", Arial, sans-serif; fill: #4b5563; }',
        '    .lbl { font: 600 11px "Segoe UI", Arial, sans-serif; fill: #374151; }',
        "    .tick { font: 400 10px monospace; fill: #6b7280; }",
        "  </style>",
        f'  <text x="{left}" y="28" class="title">{escape(title)}</text>',
        f'  <text x="{left}" y="47" class="sub">{escape(subtitle)}</text>',
        (
            f'  <rect x="{left}" y="{p1_top}" width="{plot_w}" '
            f'height="{p1_bot - p1_top}" fill="#f9fafb" stroke="#d1d5db"/>'
        ),
        (
            f'  <text x="{left + 8}" y="{p1_top + 16}" class="lbl">'
            "Series Y_t (blue) vs. OLS Fitted Hedge alpha + beta*X_t (amber)</text>"
        ),
        f'  <text x="12" y="{p1_top + 12}" class="tick">{y_max:.1f}</text>',
        f'  <text x="12" y="{p1_bot}" class="tick">{y_min:.1f}</text>',
        f'  <polyline fill="none" stroke="#1d4ed8" stroke-width="1.8" points="{pts_y}"/>',
        (
            '  <polyline fill="none" stroke="#d97706" stroke-width="1.5" '
            f'stroke-dasharray="5,3" points="{pts_fit}"/>'
        ),
        (
            f'  <rect x="{left}" y="{p2_top}" width="{plot_w}" '
            f'height="{p2_bot - p2_top}" fill="#f9fafb" stroke="#d1d5db"/>'
        ),
        (
            f'  <text x="{left + 8}" y="{p2_top + 16}" class="lbl">'
            "OLS Residual Spread u_t (teal) with Mean and +/- 2 sigma Bands</text>"
        ),
        f'  <text x="12" y="{p2_top + 12}" class="tick">{r_max:.2f}</text>',
        f'  <text x="12" y="{p2_bot}" class="tick">{r_min:.2f}</text>',
        (
            f'  <line x1="{left}" y1="{y2_px(r_mean):.2f}" x2="{right}" '
            f'y2="{y2_px(r_mean):.2f}" stroke="#6b7280" stroke-dasharray="4,4"/>'
        ),
        (
            f'  <line x1="{left}" y1="{y2_px(upper):.2f}" x2="{right}" '
            f'y2="{y2_px(upper):.2f}" stroke="#dc2626" stroke-dasharray="3,3"/>'
        ),
        (
            f'  <line x1="{left}" y1="{y2_px(lower):.2f}" x2="{right}" '
            f'y2="{y2_px(lower):.2f}" stroke="#dc2626" stroke-dasharray="3,3"/>'
        ),
        f'  <polyline fill="none" stroke="#0f766e" stroke-width="1.7" points="{pts_res}"/>',
        (
            f'  <text x="{left}" y="542" class="tick">'
            f"t = 0..{x_series.size - 1} (Synthetic Demonstration - Not Real Market Data)</text>"
        ),
        "</svg>",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path
