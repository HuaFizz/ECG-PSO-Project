"""Portable publication-style PNGs for the course report; no invented data."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .core import bandpass

COLORS = {"noisy": "#A4ABB5", "fixed": "#C47F16", "pso": "#087F8C", "grid": "#7756A3", "random": "#CA5364"}
LABELS = {"noisy": "Noisy input", "fixed": "Fixed parameters", "pso": "PSO", "grid": "Grid", "random": "Random"}


def style():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 12, "figure.dpi": 120, "savefig.dpi": 180,
                         "axes.grid": True, "grid.alpha": 0.2})


def save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_reference_windows(cases, path):
    style()
    unique = {}
    for c in cases:
        unique.setdefault((c.record_id, c.metadata["start_seconds"]), c)
    n = len(unique)
    fig, axes = plt.subplots(n, 1, figsize=(11, max(3, n * 1.45)), squeeze=False)
    for ax, (key, c) in zip(axes[:, 0], unique.items()):
        time = np.arange(len(c.reference)) / c.fs + c.metadata["start_seconds"]
        ax.plot(time, c.reference, color="#203C58", lw=0.7)
        ax.axvspan(c.metadata["score_start_seconds"], c.metadata["score_end_seconds"], color="#1FAD98", alpha=.12)
        ax.set(ylabel=f"{key[0]}\nmV", title=f"Reference {key[0]} | context {key[1]:g} s | shaded interval scored")
    axes[-1, 0].set_xlabel("Record time (s)")
    save(fig, path)


def plot_calibration(artifact, directory):
    style()
    directory = Path(directory)
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for name in ["pso", "grid", "random"]:
        r = artifact["methods"][name]
        ax.plot(r["evaluation_history"], r["best_history"], label=LABELS[name], color=COLORS[name])
    ax.axhline(artifact["methods"]["fixed"]["score"], color=COLORS["fixed"], ls="--", label=LABELS["fixed"])
    ax.set(xlabel="Objective evaluations (including initialization)", ylabel="Best calibration NMSE", title="Calibration search with equal evaluation budgets")
    ax.legend()
    save(fig, directory / "convergence.png")
    r = artifact["methods"]["pso"]
    initial, final = np.array(r["initial_particles"]), np.array(r["particles"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(initial[:, 0], initial[:, 1], facecolors="none", edgecolors="#87909C", label="Initial particles", s=42)
    ax.scatter(final[:, 0], final[:, 1], color=COLORS["pso"], s=24, label="Final particles")
    ax.scatter(*r["position"], color="#D14B40", marker="X", s=100, label="Best found")
    ax.set(xlabel="Low cutoff (Hz)", ylabel="High cutoff (Hz)", title="PSO search coordinates represent filter parameters")
    ax.legend()
    save(fig, directory / "particles.png")


def plot_case(case, artifact, cfg, path, title):
    central = case.score_slice
    t = np.arange(central.stop - central.start) / case.fs
    ref = case.reference[central]
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True, sharey=True)
    for ax, method in zip(axes, ["noisy", "fixed", "pso"]):
        output = case.noisy if method == "noisy" else bandpass(case.noisy, case.fs, artifact["methods"][method]["position"], cfg["filter_order"])
        ax.plot(t, ref, color="#203C58", lw=1.2, label="Reference ECG")
        ax.plot(t, output[central], color=COLORS[method], lw=0.85, alpha=.85, label=LABELS[method])
        ax.set_ylabel("mV")
        ax.legend(loc="upper right", fontsize=9)
    axes[0].set_title(title + "\n" + case.case_id)
    axes[-1].set_xlabel("Time within scoring interval (s)")
    save(fig, path)


def plot_evaluation(df, cases, artifact, cfg, directory):
    style()
    directory = Path(directory)
    # First aggregate within record; bars are descriptive record means.
    r = df.groupby(["record_id", "method", "noise_type"])["snr_gain_db"].mean().reset_index()
    table = r.groupby(["method", "noise_type"])["snr_gain_db"].mean()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(len(cfg["noise_types"]))
    for i, name in enumerate(["fixed", "pso", "grid", "random"]):
        ax.bar(x + (i - 1.5) * .19, [table.loc[(name, n)] for n in cfg["noise_types"]], width=.18,
               color=COLORS[name], label=LABELS[name])
    ax.set_xticks(x, cfg["noise_types"])
    ax.axhline(0, color="black", lw=.8)
    ax.set(ylabel="Mean SNR gain (dB)", xlabel="Noise type", title=f"Held-out performance | {len(cfg['test_records'])} test record(s)")
    ax.legend(ncol=2, fontsize=9)
    save(fig, directory / "snr_gain_by_noise.png")
    g = df.groupby(["record_id", "method"])["snr_gain_db"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for name in ["fixed", "pso", "grid", "random"]:
        sub = g[g.method == name]
        ax.plot(sub.record_id, sub.snr_gain_db, marker="o", color=COLORS[name], label=LABELS[name])
    ax.set(xlabel="Held-out ECG record", ylabel="Mean SNR gain (dB)", title="Per-record results across all prespecified conditions")
    ax.legend(ncol=2, fontsize=9)
    save(fig, directory / "record_performance.png")
    p = df.pivot(index="case_id", columns="method", values="output_snr_db")
    difference = (p.pso - p.fixed).sort_values()
    typical_id = difference.index[len(difference) // 2]
    worst_id = difference.index[0]
    lookup = {c.case_id: c for c in cases}
    plot_case(lookup[typical_id], artifact, cfg, directory / "waveform_typical.png", "Median PSO-versus-fixed difference case (descriptive selection)")
    plot_case(lookup[worst_id], artifact, cfg, directory / "waveform_failure.png", "Lowest PSO-versus-fixed difference case (descriptive selection)")
    # Export the underlying plotted samples, so figures remain auditable.
    import pandas as pd
    for label, cid in [("typical", typical_id), ("failure", worst_id)]:
        c = lookup[cid]
        s = c.score_slice
        pd.DataFrame({"time_s": np.arange(s.stop - s.start) / c.fs,
                      "reference_mv": c.reference[s], "noisy_mv": c.noisy[s],
                      "fixed_mv": bandpass(c.noisy, c.fs, artifact["methods"]["fixed"]["position"], cfg["filter_order"])[s],
                      "pso_mv": bandpass(c.noisy, c.fs, artifact["methods"]["pso"]["position"], cfg["filter_order"])[s]
                      }).to_csv(directory / f"waveform_{label}.csv", index=False)
