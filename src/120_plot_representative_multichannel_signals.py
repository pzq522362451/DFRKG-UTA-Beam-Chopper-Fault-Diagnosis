"""Plot representative four-channel S1 vibration windows for all fault classes.

For each class, the selected test window has a four-channel RMS nearest to the
class median, avoiding arbitrary selection of an unusually weak or strong case.
"""

from __future__ import annotations

import importlib
import pickle
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


cfg = importlib.import_module("00_frkg_config")

CLASS_TITLES = {
    "A": "Healthy",
    "B-4": "Outer pitting",
    "D-4": "Outer spalling",
    "E-3": "Outer crack",
    "F": "Multi-pitting",
    "J-5": "Single pitting",
    "K-1": "Roller spalling",
    "L-2": "Cage fracture",
}


def _numpy_frombuffer_compat(buf, dtype, shape, order, axis_order=None):
    array = np.frombuffer(buf, dtype=dtype)
    if order == "K" and axis_order is not None:
        return array.reshape(shape, order="C").transpose(axis_order)
    return array.reshape(shape, order=order)


class NumpyCompatUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ("numpy._core.numeric", "numpy.core.numeric") and name == "_frombuffer":
            return _numpy_frombuffer_compat
        return super().find_class(module, name)


def load_representative_window(code: str, name: str, processed_root: Path, condition: str = "S1") -> np.ndarray:
    path = processed_root / code / f"{code}{condition}L3P1R01" / "zd" / "test.pkl"
    with path.open("rb") as handle:
        windows = np.asarray(NumpyCompatUnpickler(handle).load(), dtype=np.float32)
    rms = np.sqrt(np.mean(windows**2, axis=(1, 2)))
    index = int(np.argmin(np.abs(rms - np.median(rms))))
    return windows[index]


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot representative multichannel windows for the eight fault classes.")
    parser.add_argument("--condition", default="S1", choices=cfg.CONDITIONS)
    parser.add_argument("--processed-root", type=Path, default=cfg.DATA_ROOT)
    args = parser.parse_args()
    output = cfg.PROJECT_ROOT / "results" / "figures"
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9})
    fig, axes = plt.subplots(2, 4, figsize=(7.25, 5.15), sharex=True)
    colors = ("#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd")
    letters = "abcdefgh"

    for ax, letter, (code, name) in zip(axes.flat, letters, cfg.FAULTS):
        signal = load_representative_window(code, name, args.processed_root, args.condition)
        for channel, (trace, color) in enumerate(zip(signal, colors)):
            scale = max(float(np.max(np.abs(trace))), 1e-8)
            normalized = trace / scale
            offset = 3 - channel
            ax.plot(np.arange(len(trace)), normalized * 0.38 + offset, lw=0.45, color=color)
            ax.text(-32, offset, f"CH{channel + 1}", ha="right", va="center", fontsize=5.8, color=color)
        ax.set_title(f"({letter}) {code}: {CLASS_TITLES[code]}", fontsize=7.8, pad=4)
        ax.set_xlim(0, cfg.WINDOW_SIZE - 1)
        ax.set_ylim(-0.65, 3.65)
        ax.set_yticks([])
        ax.grid(axis="x", color="#d9d9d9", lw=0.5, alpha=0.75)
        for spine in ax.spines.values():
            spine.set_linewidth(0.7)

    for ax in axes[-1]:
        ax.set_xlabel("Sample points", fontsize=7)
        ax.tick_params(axis="x", labelsize=6)
    for ax in axes[0]:
        ax.tick_params(axis="x", labelsize=6)
    fig.text(0.012, 0.5, "Normalized acceleration (offset)", va="center", rotation="vertical", fontsize=7)
    fig.tight_layout(rect=(0.03, 0.03, 1, 0.99), w_pad=1.05, h_pad=1.45)
    fig.savefig(output / f"representative_multichannel_signals_{args.condition}.png", dpi=600, bbox_inches="tight")
    fig.savefig(output / f"representative_multichannel_signals_{args.condition}.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
