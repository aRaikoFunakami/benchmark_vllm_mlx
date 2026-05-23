#!/usr/bin/env python3
"""Create Qiita-ready benchmark graphs for the vllm-mlx Qwen article."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


OUT_DIR = Path("docs/assets/vllm-mlx-qwen-benchmark-results")


@dataclass(frozen=True)
class SpeedResult:
    label: str
    speed: float
    ttft: float


@dataclass(frozen=True)
class QualityResult:
    label: str
    accuracy: float
    speed: float | None = None


SPEED_RESULTS = [
    SpeedResult("Qwen3.5-9B-MLX\n4bit", 114.77, 128.0),
    SpeedResult("Qwen3.6-35B-A3B\nnvfp4", 103.47, 129.9),
    SpeedResult("Qwen3.6-35B-A3B\n8bit", 87.73, 142.5),
    SpeedResult("Qwen3.6-35B-A3B\nbf16", 73.85, 152.5),
    SpeedResult("Qwen3.5-122B-A10B\nmxfp4", 61.18, 163.1),
    SpeedResult("Qwen3.5-122B-A10B\n8bit", 46.12, 201.7),
    SpeedResult("Qwen3.5-9B\nbf16", 42.56, 179.1),
    SpeedResult("Qwen3.6-27B\nmxfp4", 41.79, 188.6),
    SpeedResult("Qwen3.5-397B-A17B\n4bit", 41.14, 197.0),
    SpeedResult("Qwen3.6-27B\nOptiQ-4bit", 37.08, 207.8),
    SpeedResult("Qwen3.6-27B\n8bit", 23.67, 251.1),
    SpeedResult("Qwen3.6-27B\nbf16", 13.58, 376.0),
]


QUALITY_RESULTS = [
    QualityResult("Qwen3.5-122B-A10B\nmxfp4", 97.0, 61.18),
    QualityResult("Qwen3.6-27B\nmxfp4", 96.2, 41.79),
    QualityResult("Qwen3.5-122B-A10B\n8bit", 96.0, 46.12),
    QualityResult("Qwen3.6-27B\n8bit", 95.8, 23.67),
    QualityResult("Qwen3.6-27B\nbf16", 95.5, 13.58),
    QualityResult("Qwen3.6-27B\nOptiQ-4bit", 94.5, 37.08),
    QualityResult("Qwen3.6-35B-A3B\nbf16", 94.2, 73.85),
    QualityResult("Qwen3.6-35B-A3B\n8bit", 94.0, 87.73),
    QualityResult("Qwen3.6-35B-A3B\nnvfp4", 93.8, 103.47),
    QualityResult("Qwen3.5-9B-MLX\n4bit", 93.2, 114.77),
    QualityResult("Qwen3.5-9B\nbf16", 69.5, 42.56),
]


JP_FONT_CANDIDATES = [
    "Hiragino Sans",
    "Hiragino Kaku Gothic ProN",
    "Yu Gothic",
    "YuGothic",
    "Noto Sans CJK JP",
    "Noto Sans JP",
    "IPAexGothic",
    "IPAGothic",
    "TakaoGothic",
]


def pick_font() -> tuple[bool, str]:
    available = {font.name for font in fm.fontManager.ttflist}
    for name in JP_FONT_CANDIDATES:
        if name in available:
            return True, name
    return False, "DejaVu Sans"


def text(japanese: bool, ja: str, en: str) -> str:
    return ja if japanese else en


def setup_style(font_name: str) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": font_name,
            "axes.edgecolor": "#333333",
            "axes.labelcolor": "#222222",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "text.color": "#222222",
            "axes.titleweight": "bold",
            "axes.unicode_minus": False,
        }
    )


def save(fig: plt.Figure, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "png"):
        fig.savefig(
            OUT_DIR / f"{name}.{ext}",
            bbox_inches="tight",
            dpi=180,
            metadata={"Creator": "matplotlib"},
        )
    plt.close(fig)


def horizontal_bar(
    filename: str,
    labels: list[str],
    values: list[float],
    title: str,
    xlabel: str,
    color: str,
    value_format: str,
) -> None:
    fig_height = max(6.0, 0.48 * len(labels) + 1.8)
    fig, ax = plt.subplots(figsize=(11, fig_height))
    positions = range(len(labels))
    ax.barh(positions, values, color=color)
    ax.set_yticks(list(positions), labels)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=16, pad=14)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.grid(axis="x", color="#dddddd", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))

    max_value = max(values)
    ax.set_xlim(0, max_value * 1.16)
    for y, value in zip(positions, values):
        ax.text(value + max_value * 0.015, y, value_format.format(value), va="center", fontsize=10)

    fig.tight_layout()
    save(fig, filename)


def plot_speed(japanese: bool) -> None:
    horizontal_bar(
        "generation-speed",
        [r.label for r in SPEED_RESULTS],
        [r.speed for r in SPEED_RESULTS],
        text(japanese, "vllm-mlx Qwen 系モデル 生成速度", "vllm-mlx Qwen Generation Speed"),
        text(japanese, "生成速度 (tok/s)", "Generation speed (tok/s)"),
        "#4C78A8",
        "{:.2f}",
    )


def plot_ttft(japanese: bool) -> None:
    results = sorted(SPEED_RESULTS, key=lambda r: r.ttft)
    horizontal_bar(
        "ttft",
        [r.label for r in results],
        [r.ttft for r in results],
        text(japanese, "vllm-mlx Qwen 系モデル TTFT", "vllm-mlx Qwen TTFT"),
        text(japanese, "TTFT (ms)", "TTFT (ms)"),
        "#F58518",
        "{:.1f}",
    )


def plot_accuracy(japanese: bool) -> None:
    horizontal_bar(
        "bfcl-simple-python-accuracy",
        [r.label for r in QUALITY_RESULTS],
        [r.accuracy for r in QUALITY_RESULTS],
        text(
            japanese,
            "BFCL simple_python Function Calling 精度",
            "BFCL simple_python Function Calling Accuracy",
        ),
        text(japanese, "精度 (%)", "Accuracy (%)"),
        "#54A24B",
        "{:.1f}%",
    )


def plot_speed_vs_accuracy(japanese: bool) -> None:
    points = [r for r in QUALITY_RESULTS if r.speed is not None]
    fig, ax = plt.subplots(figsize=(11, 7))
    speeds = [r.speed for r in points if r.speed is not None]
    accuracies = [r.accuracy for r in points]

    ax.scatter(speeds, accuracies, s=90, color="#E45756", edgecolor="white", linewidth=1.2, zorder=3)
    for r in points:
        assert r.speed is not None
        ax.annotate(
            r.label.replace("\n", " "),
            (r.speed, r.accuracy),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=8.5,
        )

    ax.set_title(
        text(
            japanese,
            "生成速度と BFCL simple_python 精度",
            "Generation Speed vs BFCL simple_python Accuracy",
        ),
        fontsize=16,
        pad=14,
    )
    ax.set_xlabel(text(japanese, "生成速度 (tok/s)", "Generation speed (tok/s)"), fontsize=12)
    ax.set_ylabel(text(japanese, "BFCL 精度 (%)", "BFCL accuracy (%)"), fontsize=12)
    ax.set_xlim(0, 125)
    ax.set_ylim(65, 100)
    ax.grid(color="#dddddd", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "speed-vs-bfcl-accuracy")


def main() -> None:
    japanese, font_name = pick_font()
    setup_style(font_name)
    print(f"Using font: {font_name}")
    print(f"Labels: {'Japanese' if japanese else 'English'}")

    plot_speed(japanese)
    plot_ttft(japanese)
    plot_accuracy(japanese)
    plot_speed_vs_accuracy(japanese)

    print(f"Wrote graphs to {OUT_DIR}")


if __name__ == "__main__":
    main()
