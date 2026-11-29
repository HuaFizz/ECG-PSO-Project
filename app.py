"""Local demonstration of calibration and held-out ECG denoising.

Run from the project root: python -m streamlit run app.py
The app never optimizes on a held-out reference signal.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from ecg_pso.core import bandpass, metrics
from ecg_pso.data import build_cases, cases_fingerprint, inspect_data, load_config, resolve_output
from ecg_pso.pipeline import calibrate, evaluate, validate_artifact


ROOT = Path(__file__).resolve().parent
COLORS = {
    "reference": "#172554", "noisy": "#9ca3af", "fixed": "#d97706",
    "pso": "#087f8c", "grid": "#7c3aed", "random": "#be123c",
}


def style_axes(ax):
    ax.grid(alpha=0.18, linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def load_saved_artifact(cfg):
    path = resolve_output(cfg) / "calibration.json"
    if not path.exists():
        return None, None
    try:
        artifact = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"Could not read {path.name}: {exc}"
    try:
        validate_artifact(cfg, artifact, verify_data=True)
    except (ValueError, OSError) as exc:
        return None, str(exc)
    return artifact, None


def saved_summary_state(cfg, artifact, test_cases):
    """A result table is current only for the calibration that produced it."""
    out = resolve_output(cfg)
    if not (out / "summary.csv").is_file():
        return False, "Run Evaluate all held-out cases to create the saved summary."
    try:
        info = json.loads((out / "evaluation_info.json").read_text(encoding="utf-8"))
        for key in ("config_fingerprint", "code_fingerprint"):
            if info.get(key) != artifact.get(key):
                return False, "Saved evaluation uses a different configuration or code. Run Evaluate all held-out cases again."
        if info.get("test_data_fingerprint") != cases_fingerprint(test_cases):
            return False, "Saved summary uses different held-out signal data. Run Evaluate all held-out cases again."
        evaluated = datetime.fromisoformat(info["evaluated_utc"].replace("Z", "+00:00"))
        calibrated = datetime.fromisoformat(artifact["created_utc"].replace("Z", "+00:00"))
        if evaluated.tzinfo is None or calibrated.tzinfo is None:
            raise ValueError("Evaluation timestamps must include a timezone.")
        if evaluated < calibrated:
            return False, "Saved summary is older than this calibration. Run Evaluate all held-out cases again."
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return False, f"Saved evaluation metadata cannot be verified ({exc}). Run Evaluate all held-out cases again."
    return True, None


def method_table(artifact):
    rows = []
    for method, result in artifact["methods"].items():
        lo, hi = result["position"]
        rows.append({
            "Method": method.upper(), "Low cutoff (Hz)": float(lo),
            "High cutoff (Hz)": float(hi), "Calibration mean NMSE": float(result["score"]),
            "Fitness calls": int(result.get("evaluations", 1)),
            "Search time (s)": float(result.get("runtime_s", 0.0)),
        })
    return pd.DataFrame(rows)


st.set_page_config(page_title="ECG PSO Lab", page_icon="💓", layout="wide")
st.title("ECG PSO Lab")
st.caption("Tutorial 5 extension · Offline ECG denoising with a frozen, automatically calibrated filter")

with st.sidebar:
    st.header("Experiment")
    preset = st.selectbox("Configuration", ["demo", "formal"],
                          format_func=lambda x: "Demo · 2 ECG records" if x == "demo" else "Formal · 8 ECG records")
    config_path = ROOT / "configs" / f"{preset}.json"
    try:
        cfg = load_config(config_path)
    except Exception as exc:
        st.error(f"Cannot load configuration: {exc}")
        st.stop()
    st.markdown("**Calibration records**")
    st.write(", ".join(cfg["calibration_records"]))
    st.markdown("**Held-out records**")
    st.write(", ".join(cfg["test_records"]))
    st.caption("Every test case uses the same frozen parameter pair. Noise labels describe controlled experiments; the app does not infer the noise type.")
    if st.button("Check local data", width="stretch"):
        try:
            st.dataframe(pd.DataFrame(inspect_data(cfg)), hide_index=True, width="stretch")
        except Exception as exc:
            st.error(str(exc))

artifact, artifact_error = load_saved_artifact(cfg)
if artifact_error:
    st.warning(artifact_error)

cal_tab, test_tab, method_tab = st.tabs(["1 · Calibration", "2 · Held-out test", "3 · Method"])

with cal_tab:
    st.subheader("Search on calibration records")
    st.write("PSO selects one global pair of cutoff frequencies using all calibration noise types and SNR levels. Grid and random search use the same fitness-call budget.")
    p = cfg["pso"]
    budget = int(p["num_particles"]) * (int(p["iterations"]) + 1)
    a, b, c = st.columns(3)
    a.metric("Particles", int(p["num_particles"]))
    b.metric("Update iterations", int(p["iterations"]))
    c.metric("Fitness calls per search", budget)
    if st.button("Calibrate all methods", type="primary", width="content"):
        progress = st.progress(0.0, text="Loading calibration data")
        status = st.empty()

        def update_progress(iteration, snapshot):
            frac = min(1.0, (int(iteration) + 1) / (int(p["iterations"]) + 1))
            progress.progress(frac, text=f"PSO iteration {int(iteration)} / {int(p['iterations'])}")
            score = snapshot.get("score", snapshot.get("gbest_score"))
            if score is not None:
                status.caption(f"Best calibration NMSE: {float(score):.6f}. Matched-budget baselines run after PSO.")

        try:
            with st.spinner("Calibrating PSO, grid and random search on development records…"):
                artifact = calibrate(cfg, callback=update_progress)
            progress.progress(1.0, text="Calibration complete")
            status.success("Parameters are saved. Held-out references were not used for this search.")
        except Exception as exc:
            st.error(f"Calibration failed: {exc}")
            artifact = None

    if artifact is not None:
        st.dataframe(method_table(artifact).round(5), hide_index=True, width="stretch")
        result = artifact["methods"]["pso"]
        positions = np.asarray(result["position_history"], dtype=float)
        best_history = np.asarray(result["best_history"], dtype=float)
        eval_history = np.asarray(result["evaluation_history"], dtype=int)
        st.markdown("#### Calibration replay")
        st.caption("This slider replays saved optimization states. It does not retrain the filter or use a test reference.")
        step = st.slider("Saved iteration", 0, len(positions) - 1, len(positions) - 1,
                         key=f"replay_{cfg['_fingerprint']}")
        bounds = np.asarray(cfg["bounds_hz"], dtype=float)
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9), constrained_layout=True)
        axes[0].plot(eval_history, best_history, color=COLORS["pso"], lw=2.2, label="PSO best so far")
        axes[0].scatter(eval_history[step], best_history[step], color=COLORS["pso"], s=45, zorder=3)
        axes[0].set(xlabel="Fitness evaluations", ylabel="Calibration mean NMSE", title="Calibration convergence")
        axes[0].legend(fontsize=9)
        axes[1].scatter(positions[0, :, 0], positions[0, :, 1], facecolors="none", edgecolors="#9ca3af", label="Initial positions", s=35)
        axes[1].scatter(positions[step, :, 0], positions[step, :, 1], color=COLORS["pso"], label=f"Iteration {step}", s=35)
        if step == len(positions) - 1:
            axes[1].scatter(*result["position"], marker="X", color="#be123c", s=100, label="Final best", zorder=4)
        axes[1].set(xlim=bounds[0], ylim=bounds[1], xlabel="High-pass cutoff (Hz)", ylabel="Low-pass cutoff (Hz)", title="Particle positions")
        axes[1].legend(fontsize=8)
        for ax in axes:
            style_axes(ax)
        st.pyplot(fig, width="stretch")
        plt.close(fig)
    else:
        st.info("Prepare the local data and run calibration. You can also use: python run_project.py calibrate --config configs/demo.json")

with test_tab:
    st.subheader("Apply frozen parameters to an unseen record")
    st.write("The recorded reference below is used only for scoring and display; it can retain native recording artifacts. Filtering receives only the noisy waveform and the saved cutoff frequencies.")
    if artifact is None:
        st.info("Complete calibration first. No test results are fabricated or substituted with synthetic ECG.")
    else:
        try:
            cases = build_cases(cfg, split="test")
            records = sorted({str(case.record_id) for case in cases})
            col1, col2, col3 = st.columns(3)
            rec = col1.selectbox("Held-out record", records)
            kind = col2.selectbox("Added noise", cfg["noise_types"], format_func=lambda x: {"bw": "bw · Baseline wander", "ma": "ma · Muscle artifact", "em": "em · Electrode motion"}.get(x, x))
            snr = col3.selectbox("Target input SNR (dB)", cfg["snr_levels_db"])
            matching = [case for case in cases if str(case.record_id) == rec and case.noise_type == kind and float(case.snr_db) == float(snr)]
            selected = st.selectbox("Window", range(len(matching)), format_func=lambda i: matching[i].case_id)
            case = matching[selected]
            sl = case.score_slice
            ref = np.asarray(case.reference)[sl]
            noisy = np.asarray(case.noisy)[sl]
            traces = {"noisy": noisy}
            for method in ("fixed", "pso", "grid", "random"):
                traces[method] = bandpass(case.noisy, case.fs, artifact["methods"][method]["position"], order=cfg["filter_order"])[sl]
            measured_input = metrics(ref, noisy)["snr_db"]
            rows = []
            for method, signal in traces.items():
                scores = metrics(ref, signal)
                rows.append({"Method": method.upper(), "NMSE": scores["nmse"], "SNR (dB)": scores["snr_db"], "Gain vs input (dB)": scores["snr_db"] - measured_input,
                             "PRD (%)": scores["prd"], "RMSE (mV)": scores["rmse"], "Correlation": scores["corr"]})
            table = pd.DataFrame(rows)
            m1, m2, m3 = st.columns(3)
            m1.metric("Measured input SNR", f"{measured_input:.2f} dB")
            pso_snr = metrics(ref, traces["pso"])["snr_db"]
            fixed_snr = metrics(ref, traces["fixed"])["snr_db"]
            m2.metric("PSO output SNR", f"{pso_snr:.2f} dB", f"{pso_snr-measured_input:+.2f} dB vs input")
            m3.metric("PSO vs fixed filter", f"{pso_snr-fixed_snr:+.2f} dB")
            time = np.arange(ref.size) / case.fs
            fig, axes = plt.subplots(3, 1, figsize=(12, 7.0), sharex=True, constrained_layout=True)
            for ax, method, title in zip(axes, ("noisy", "fixed", "pso"), ("Noisy input", "Fixed filter", "PSO calibrated filter")):
                ax.plot(time, ref, color=COLORS["reference"], lw=1.2, alpha=0.85, label="Reference")
                ax.plot(time, traces[method], color=COLORS[method], lw=0.9, alpha=0.9, label=title)
                ax.set(ylabel="Amplitude (mV)", title=title)
                ax.legend(loc="upper right", fontsize=9, ncol=2)
                style_axes(ax)
            axes[-1].set_xlabel("Time within scoring window (s)")
            st.pyplot(fig, width="stretch")
            plt.close(fig)
            st.dataframe(table.round(4), hide_index=True, width="stretch")
            st.caption("Primary aggregate endpoint: record-averaged mean NMSE (lower is better). Mean SNR is not −10 log10(mean NMSE), because averaging and the logarithm do not commute. For an individual case, SNR and PRD are transformations of the same error and are not independent evidence.")
            st.download_button("Download this case metrics", table.to_csv(index=False).encode("utf-8"), file_name=f"{case.case_id}_metrics.csv", mime="text/csv")
            if st.button("Evaluate all held-out cases", type="primary"):
                with st.spinner("Applying frozen filters to all held-out cases…"):
                    all_metrics = evaluate(cfg, artifact=artifact)
                st.success(f"Evaluated {all_metrics['case_id'].nunique()} held-out conditions. Results saved to {resolve_output(cfg).name}.")
            summary_path = resolve_output(cfg) / "summary.csv"
            summary_current, summary_message = saved_summary_state(cfg, artifact, cases)
            if summary_current:
                st.markdown("#### Saved held-out summary")
                overall_path = resolve_output(cfg) / "overall_summary.csv"
                if overall_path.is_file():
                    overall = pd.read_csv(overall_path)
                    wanted = ["method", "nmse", "output_snr_db", "snr_gain_db", "n_test_records"]
                    st.dataframe(overall[[column for column in wanted if column in overall.columns]].round(6), hide_index=True, width="stretch")
                st.dataframe(pd.read_csv(summary_path).round(4), hide_index=True, width="stretch")
                metrics_path = resolve_output(cfg) / "test_metrics.csv"
                if metrics_path.exists():
                    st.download_button("Download all held-out metrics", metrics_path.read_bytes(), file_name=f"{preset}_test_metrics.csv", mime="text/csv")
            else:
                st.info(summary_message)
        except Exception as exc:
            st.error(f"Cannot display held-out test: {exc}")

with method_tab:
    st.subheader("What changed from Tutorial 5?")
    st.markdown("""
    | Tutorial | ECG project |
    |---|---|
    | Particle coordinates `(x, y)` | Cutoffs `(f_low, f_high)` in Hz |
    | Rastrigin objective | Mean normalized reconstruction error on calibration cases |
    | Shared coordinate bounds | Separate bounds for each cutoff |
    | Search history | Fitness-call history plus replayable particle positions |
    | Benchmark optimum | Held-out results against fixed, grid and random-search filters |

    The velocity rule, personal best, asynchronous global-best update, and copied historical arrays follow the supplied Tutorial 5 implementation.

    **Scope.** This is a controlled, reference-assisted calibration experiment. One parameter pair is frozen before the held-out evaluation. The app does not identify noise automatically and does not optimize against a test reference.

    **Filtering.** A Butterworth bandpass is implemented as second-order sections and applied forward and backward. It is an offline method; it is not a causal real-time wearable filter.

    **Data.** Recorded reference ECG comes from MIT-BIH Arrhythmia Database and can retain native artifacts. Visual inspection found drift or interference in preset windows beginning at 360/480 s in record 118 and 240 s in record 112. All preset windows were retained. Real noise records `bw`, `ma`, `em` come from MIT-BIH Noise Stress Test Database. Reference quality and the additive noise model limit the interpretation.

    **Evaluation.** The primary aggregate endpoint is record-averaged mean NMSE. Mean SNR and −10 log10(mean NMSE) are different aggregates and can rank methods differently. A smoother trace alone does not establish waveform preservation.
    """)
    st.markdown("[MIT-BIH ECG](https://physionet.org/content/mitdb/1.0.0/) · [NSTDB noise](https://physionet.org/content/nstdb/1.0.0/) · [SciPy filter documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.sosfiltfilt.html)")
