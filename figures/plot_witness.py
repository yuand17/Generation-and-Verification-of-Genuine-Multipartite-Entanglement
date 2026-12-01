"""Plot the historical four-qubit simulation. Requires Matplotlib and a CJK font."""

import json
from pathlib import Path
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, RULE = "#152e40", "#445c6c", "#cad5dc"
TEAL, BLUE, ORANGE = "#12695e", "#2b5598", "#a34b26"


def set_fonts():
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    for family in ("Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei",
                   "PingFang SC", "WenQuanYi Zen Hei", "SimHei"):
        if family in fonts:
            plt.rcParams.update({
                "font.family": ["DejaVu Sans", family],
                "font.size": 10, "text.color": INK,
                "axes.labelcolor": INK, "xtick.color": MUTED,
            })
            return
    raise RuntimeError("Install a Chinese font such as Noto Sans CJK SC, then rerun.")


def measurement_diagram(fig):
    ax = fig.add_axes([0.05, 0.59, 0.90, 0.24])
    ax.set(xlim=(-1.95, 3.7), ylim=(-0.55, 1.76))
    ax.axis("off")
    ax.text(-1.9, 1.50, "Qubit / 比特", color=MUTED)
    for site in range(4):
        ax.text(site, 1.50, str(site), ha="center", color=MUTED)
    for y, label, pattern in ((1, "Even / 偶数位", "XZXZ"), (0, "Odd / 奇数位", "ZXZX")):
        ax.plot([0, 3], [y, y], color=RULE, linewidth=2)
        ax.text(-1.9, y, label, va="center")
        for site, basis in enumerate(pattern):
            color, fill = (TEAL, "#e6f1ed") if basis == "X" else (BLUE, "#e9eff9")
            ax.scatter(site, y, s=530, c=fill, edgecolors=color, linewidths=1.2, zorder=2)
            ax.text(site, y, basis, color=color, ha="center", va="center",
                    fontsize=13, weight="bold")


def witness_plot(fig, estimates):
    ax = fig.add_axes([0.31, 0.17, 0.63, 0.29])
    channels = [
        ("before_readout", "Before readout / 读出前", INK),
        ("after_readout", "Noisy readout / 加入读出噪声", ORANGE),
        ("exact", "Exact correction / 精确校正", TEAL),
        ("approximate", "Approx. correction / 近似校正", TEAL),
    ]
    ax.set(xlim=(-0.5, 0.015), ylim=(-0.55, 3.65), yticks=[])
    ax.set_xticks([-.5, -.4, -.3, -.2, -.1, 0])
    ax.grid(axis="x", linewidth=.7, color="#e2e9ed")
    ax.axvline(0, color=MUTED, linewidth=1.1)
    ax.tick_params(axis="x", length=0, pad=7)
    ax.spines[:].set_visible(False)
    for y, (key, label, color) in zip(range(3, -1, -1), channels):
        value = estimates[key]["witness_estimate"]
        ax.text(-.03, y, label, transform=ax.get_yaxis_transform(), ha="right", va="center")
        ax.plot([value, 0], [y, y], color=RULE, linewidth=1.5)
        ax.scatter(value, y, c=color, s=44, zorder=3)
        ax.annotate(f"{value:.3f}".replace("-", "−"), (value, y),
                    xytext=(10, 0), textcoords="offset points", va="center",
                    color=color, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))


def main():
    set_fonts()
    archive = subprocess.check_output(
        [sys.executable, "-B", str(ROOT / "scripts" / "analyze_archive.py"), "--json"], text=True
    )
    result = json.loads(archive)
    fig = plt.figure(figsize=(8.2, 5.95), facecolor="white")
    fig.text(.05, .94, "Four-qubit cluster state / 四比特簇态", fontsize=18, weight="bold")
    fig.text(.05, .86, "Two measurement settings / 两种测量设置", fontsize=13, weight="bold")
    measurement_diagram(fig)
    fig.text(.05, .52, "Witness estimate / 纠缠见证估计值", fontsize=13, weight="bold")
    witness_plot(fig, result["estimates"])
    shots = result["shots_per_setting"]
    fig.text(.05, .055, f"Archived simulation, {shots:,} shots per setting."
             f"   数值模拟，每种设置测量 {shots:,} 次。", color=MUTED)
    fig.savefig(Path(__file__).with_name("four-qubit-witness.png"), dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
