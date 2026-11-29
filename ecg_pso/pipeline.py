"""Calibration is completed and persisted before held-out ECG is evaluated."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .core import bandpass, make_objective, metrics
from .data import (build_cases, case_manifest, cases_fingerprint, config_fingerprint,
                   inspect_data, resolve_output, validate_config)
from .pso import grid_search, random_search, run_pso


def json_safe(value):
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(json_safe(value), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def code_fingerprint() -> str:
    h = hashlib.sha256()
    root = Path(__file__).resolve().parent
    for name in ["core.py", "pso.py", "data.py", "pipeline.py"]:
        h.update(name.encode())
        h.update((root / name).read_bytes())
    return h.hexdigest()


def environment_info() -> dict:
    info = {"python": platform.python_version(), "platform": platform.platform()}
    for package in ["numpy", "scipy", "pandas", "matplotlib", "wfdb", "streamlit"]:
        try:
            info[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            info[package] = "not installed"
    return info


def check(cfg: dict) -> pd.DataFrame:
    """Inspect inputs and export reference waveforms BEFORE inspecting outcomes."""
    out = resolve_output(cfg)
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(inspect_data(cfg))
    table.to_csv(out / "data_check.csv", index=False, encoding="utf-8-sig")
    for split in ["calibration", "test"]:
        cases = build_cases(cfg, split)
        for case in cases:
            observed = metrics(case.reference[case.score_slice], case.noisy[case.score_slice])["snr_db"]
            if not np.isclose(observed, case.snr_db, atol=1e-8):
                raise AssertionError(f"SNR mismatch for {case.case_id}: {observed}")
        pd.DataFrame(case_manifest(cases)).to_csv(out / f"{split}_manifest.csv", index=False, encoding="utf-8-sig")
        from .plots import plot_reference_windows
        plot_reference_windows(cases, out / "figures" / f"reference_{split}.png")
    save_json(out / "environment.json", environment_info())
    return table


def calibrate(cfg: dict, callback=None) -> dict:
    """Optimize ONE global cutoff vector from calibration data only.

    Test waveforms and references are never constructed or passed to objective.
    Each method sees the exact same precomputed mixtures and full budget.
    """
    out = resolve_output(cfg)
    out.mkdir(parents=True, exist_ok=True)
    cases = build_cases(cfg, "calibration")
    objective = make_objective(cases, order=cfg["filter_order"])
    budget = cfg["pso"]["num_particles"] * (cfg["pso"]["iterations"] + 1)
    started = perf_counter()
    fixed = dict(method="fixed", position=cfg["fixed_cutoffs_hz"],
                 score=objective(np.asarray(cfg["fixed_cutoffs_hz"])), evaluations=1,
                 runtime_s=perf_counter() - started)
    pso = run_pso(objective, dimensions=2, bounds=cfg["bounds_hz"], callback=callback, **cfg["pso"])
    grid = grid_search(objective, bounds=cfg["bounds_hz"], points_per_dim=cfg["grid_points"])
    random = random_search(objective, bounds=cfg["bounds_hz"], budget=budget, seed=cfg["random_seed"])
    artifact = dict(
        artifact_version=1,
        created_utc=datetime.now(timezone.utc).isoformat(),
        config_fingerprint=cfg["_fingerprint"],
        code_fingerprint=code_fingerprint(),
        calibration_data_fingerprint=cases_fingerprint(cases),
        config={k: v for k, v in cfg.items() if not k.startswith("_")},
        calibration_records=cfg["calibration_records"],
        calibration_cases=len(cases),
        objective="Equally weighted mean per-case central-window NMSE",
        selection="Each method minimizes calibration objective; no test-guided selection",
        scope="One global parameter vector per method; offline controlled additive-noise experiment",
        methods={"fixed": fixed, "pso": pso, "grid": grid, "random": random},
        environment=environment_info(),
    )
    artifact = json_safe(artifact)
    save_json(out / "calibration.json", artifact)
    pd.DataFrame(case_manifest(cases)).to_csv(out / "calibration_manifest.csv", index=False, encoding="utf-8-sig")
    rows = [dict(method=name, low_hz=r["position"][0], high_hz=r["position"][1],
                 calibration_nmse=r["score"], objective_evaluations=r["evaluations"],
                 search_runtime_s=r["runtime_s"]) for name, r in artifact["methods"].items()]
    pd.DataFrame(rows).to_csv(out / "calibration_comparison.csv", index=False, encoding="utf-8-sig")
    from .plots import plot_calibration
    plot_calibration(artifact, out / "figures")
    return artifact


def validate_artifact(cfg: dict, artifact: dict, verify_data: bool = True) -> None:
    validate_config(cfg)
    if artifact.get("config_fingerprint") != config_fingerprint(cfg):
        raise ValueError("Configuration changed after calibration. Recalibrate before test evaluation.")
    if artifact.get("code_fingerprint") != code_fingerprint():
        raise ValueError("Scientific code changed after calibration. Recalibrate before evaluation.")
    if verify_data:
        actual = cases_fingerprint(build_cases(cfg, "calibration"))
        if actual != artifact.get("calibration_data_fingerprint"):
            raise ValueError("Calibration source data changed. Recalibrate before evaluation.")


def evaluate(cfg: dict, artifact: dict | None = None) -> pd.DataFrame:
    out = resolve_output(cfg)
    if artifact is None:
        artifact = json.loads((out / "calibration.json").read_text(encoding="utf-8"))
    validate_artifact(cfg, artifact)
    cases = build_cases(cfg, "test")
    rows = []
    for case in cases:
        central = case.score_slice
        input_snr = metrics(case.reference[central], case.noisy[central])["snr_db"]
        for name, method in {"noisy": None, **artifact["methods"]}.items():
            t0 = perf_counter()
            estimate = case.noisy if method is None else bandpass(case.noisy, case.fs, method["position"], order=cfg["filter_order"])
            runtime_ms = (perf_counter() - t0) * 1000
            m = metrics(case.reference[central], estimate[central])
            rows.append(dict(case_id=case.case_id, record_id=case.record_id, noise_type=case.noise_type,
                             target_snr_db=case.snr_db, start_seconds=case.metadata["start_seconds"],
                             noise_start_seconds=case.metadata["noise_start_seconds"], method=name,
                             input_snr_db=input_snr, output_snr_db=m["snr_db"], snr_gain_db=m["snr_db"] - input_snr,
                             rmse=m["rmse"], prd=m["prd"], nmse=m["nmse"], corr=m["corr"],
                             filter_runtime_ms=runtime_ms))
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "test_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(case_manifest(cases)).to_csv(out / "test_manifest.csv", index=False, encoding="utf-8-sig")
    measured = ["input_snr_db", "output_snr_db", "snr_gain_db", "rmse", "prd", "nmse", "corr"]
    # Record is the aggregation unit; windows/SNR variants are repeated measures.
    record = df.groupby(["record_id", "method", "noise_type", "target_snr_db"], as_index=False)[measured].mean()
    record.to_csv(out / "record_summary.csv", index=False, encoding="utf-8-sig")
    summary = record.groupby(["method", "noise_type", "target_snr_db"], as_index=False)[measured].mean()
    summary["n_test_records"] = len(cfg["test_records"])
    summary.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    overall_records = record.groupby(["record_id", "method"], as_index=False)[measured].mean()
    overall_records.to_csv(out / "record_overall.csv", index=False, encoding="utf-8-sig")
    overall = overall_records.groupby("method", as_index=False)[measured].mean()
    span = overall_records.groupby("method")["snr_gain_db"].agg(["min", "max"])
    overall["record_gain_min_db"] = overall["method"].map(span["min"])
    overall["record_gain_max_db"] = overall["method"].map(span["max"])
    overall["n_test_records"] = len(cfg["test_records"])
    overall.to_csv(out / "overall_summary.csv", index=False, encoding="utf-8-sig")
    paired = df.pivot(index="case_id", columns="method", values="output_snr_db")
    paired["pso_minus_fixed_db"] = paired["pso"] - paired["fixed"]
    paired.to_csv(out / "paired_differences.csv", encoding="utf-8-sig")
    save_json(out / "evaluation_info.json", dict(
        evaluated_utc=datetime.now(timezone.utc).isoformat(), test_records=cfg["test_records"],
        test_cases=len(cases), test_data_fingerprint=cases_fingerprint(cases),
        code_fingerprint=code_fingerprint(), config_fingerprint=cfg["_fingerprint"],
        input_snr_max_abs_error_db=float(np.max(np.abs(df.input_snr_db - df.target_snr_db))),
        pso_cases_better_than_fixed=int((paired.pso_minus_fixed_db > 0).sum()),
        pso_cases_not_better_than_fixed=int((paired.pso_minus_fixed_db <= 0).sum()),
        note="Descriptive results; repeated windows and noise conditions are not independent patients.",
    ))
    from .plots import plot_evaluation
    plot_evaluation(df, cases, artifact, cfg, out / "figures")
    return df


def robustness(cfg: dict, sensitivity: bool = False) -> pd.DataFrame:
    """Extra calibration-only runs; never replace the main seed-42 artifact."""
    cases = build_cases(cfg, "calibration")
    objective = make_objective(cases, cfg["filter_order"])
    rows = []
    variants = [(cfg["pso"]["seed"], w) for w in [0.2, 0.5, 0.9]] if sensitivity else [(seed, cfg["pso"]["w"]) for seed in cfg["robustness_seeds"]]
    for seed, w in variants:
        settings = {**cfg["pso"], "seed": seed, "w": w}
        r = run_pso(objective, dimensions=2, bounds=cfg["bounds_hz"], **settings)
        rows.append(dict(seed=seed, inertia=w, low_hz=r["position"][0], high_hz=r["position"][1],
                         calibration_nmse=r["score"], evaluations=r["evaluations"], runtime_s=r["runtime_s"]))
    frame = pd.DataFrame(rows)
    out = resolve_output(cfg)
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / ("inertia_sensitivity.csv" if sensitivity else "seed_stability.csv"), index=False, encoding="utf-8-sig")
    return frame
