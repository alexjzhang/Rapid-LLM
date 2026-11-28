"""Draw the Project 1 presentation charts from the saved results."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

ROOT = Path(__file__).resolve().parent
INK, NAVY, SLATE, GRID = "#112F39", "#0D3543", "#48626D", "#CDDBDC"
TEAL, LIGHT_TEAL, BLUE, ORANGE = "#007E77", "#81B3AC", "#416CA5", "#A65C23"


def read(folder: Path, name: str) -> list[dict]:
    with (folder / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def chart(height: float):
    fig, ax = plt.subplots(figsize=(11.83, height))
    fig.subplots_adjust(left=.1, right=.98, bottom=.17, top=.88)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.8)
    ax.tick_params(length=0, pad=8)
    return fig, ax


def break_even(folder: Path, out: Path) -> None:
    rows = sorted(read(folder, "fabric_crossover.csv"), key=lambda r: float(r["bandwidth_gb_s"]))
    unified = json.loads((folder / "model_checks.json").read_text())["crossover_unified_tokens_s"]
    rates = [float(r["end_to_end_tokens_s"]) for r in rows]
    below = max(i for i, rate in enumerate(rates) if rate < unified)
    x = list(range(len(rows)))
    fig, ax = chart(3.8)
    ax.axhline(unified, color=NAVY, linewidth=1.9, linestyle="--", label="Unified")
    ax.bar(x, rates, width=.57, label="P/A/F serial",
           color=[TEAL if i in (below, below + 1) else LIGHT_TEAL for i in x])
    for i, shift, text in ((below, -.15, "Below unified"), (below + 1, .15, "Above unified")):
        ax.text(i + shift, max(rates[i], unified) + 150, text, ha="center", va="bottom", fontsize=12.5)
    ax.set_xticks(x, [f"{float(r['bandwidth_gb_s']):g}" for r in rows])
    ax.set_xlabel("Sampled bandwidth (GB/s)")
    ax.set_ylim(0, max(rates) * 1.15)
    ax.yaxis.set_major_locator(MultipleLocator(2000))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:,.0f}"))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False, ncols=2, borderaxespad=0)
    fig.savefig(out / "bandwidth_break_even.png", dpi=200)
    plt.close(fig)


def output_length(folder: Path, out: Path) -> None:
    rate = {(int(r["output"]), r["layout"], r["mode"]): float(r["end_to_end_tokens_s"])
            for r in read(folder, "output_length_ablation.csv") if r["prompt"] == "32768"}
    outputs = sorted({o for o, _, _ in rate})
    x = list(range(len(outputs)))
    label_x = len(outputs) - .8
    fig, ax = chart(3.9)
    ax.axhline(1, color=NAVY, linewidth=1.65, linestyle="--")
    ax.annotate("Unified 1.00×", xy=(x[-1], 1), xytext=(label_x, .78), color=NAVY, va="center",
                arrowprops={"arrowstyle": "-", "color": NAVY, "lw": .8})
    # Label nudges keep the close P/D and two-microbatch labels apart.
    for layout, mode, label, color, marker, nudge in (
            ("P/D", "serial", "P/D", BLUE, "s", -.035),
            ("P/A/F", "two_microbatches", "P/A/F two microbatches", ORANGE, "^", .15),
            ("P/A/F", "serial", "P/A/F serial", TEAL, "o", 0)):
        relative = [rate[o, layout, mode] / rate[o, "Unified", "serial"] for o in outputs]
        ax.plot(x, relative, color=color, marker=marker, markersize=6.5, linewidth=2.2)
        ax.annotate(f"{label} {relative[-1]:.2f}×", xy=(x[-1], relative[-1]),
                    xytext=(label_x, relative[-1] + nudge), color=color, va="center", fontsize=13,
                    weight="bold", arrowprops={"arrowstyle": "-", "color": color, "lw": .8})
    ax.set_xticks(x, [f"{o:,}" for o in outputs])
    ax.set_xlabel("Generated tokens per request (log scale)")
    ax.set_xlim(-.14, len(outputs) + .85)
    ax.set_ylim(0, 2.4)
    ax.yaxis.set_major_locator(MultipleLocator(.5))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}×"))
    fig.savefig(out / "output_length.png", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT / "results")
    folder = parser.parse_args().folder.resolve()
    out = folder / "figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 15, "text.color": INK,
        "axes.labelcolor": SLATE, "xtick.color": INK, "ytick.color": SLATE,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": GRID, "figure.facecolor": "white",
    })
    break_even(folder, out)
    output_length(folder, out)


if __name__ == "__main__":
    main()
