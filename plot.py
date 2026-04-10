#!/usr/bin/env python3
# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "matplotlib>=3.10.8",
#     "numpy>=2.4.4",
# ]
# ///
"""Plot the .dat files produced by pca_ica_demo."""

import sys
import numpy as np
import matplotlib.pyplot as plt

files = {
    "true_sources.dat":      ("True source signals",     ["s1 (sine)", "s2 (square)", "s3 (sawtooth)"]),
    "mixed_signals.dat":     ("Mixed observations",      ["x1", "x2", "x3"]),
    "recovered_sources.dat": ("ICA recovered sources",   ["r1", "r2", "r3"]),
}

fig, axes = plt.subplots(3, 1, figsize=(12, 8))

for ax, (filename, (title, labels)) in zip(axes, files.items()):
    try:
        data = np.loadtxt(filename, comments="#")
    except OSError:
        print(f"Could not read {filename} — run ./pca_ica_demo first.", file=sys.stderr)
        sys.exit(1)

    t = data[:, 0]
    for col, label in enumerate(labels, start=1):
        ax.plot(t, data[:, col], label=label, linewidth=0.8)

    ax.set_title(title)
    ax.set_xlabel("Sample")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("signals.png", dpi=150)
print("Saved signals.png")
plt.show()
