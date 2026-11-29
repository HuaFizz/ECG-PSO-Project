"""WFDB input, fixed splits, and reproducible ECG/noise pairing.

Reference ECG is read in physical units. NSTDB noise is deliberately read as
digital samples because its headers do not provide a meaningful physical gain.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import wfdb

from .core import Case, add_noise_at_snr

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def config_fingerprint(cfg: dict) -> str:
    canonical = json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")},
                           sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def load_config(path: str | Path = "configs/demo.json") -> dict:
    p = Path(path).expanduser()
    if not p.is_absolute():
        candidate = Path.cwd() / p
        p = candidate if candidate.exists() else PROJECT_ROOT / p
    p = p.resolve()
    cfg = json.loads(p.read_text(encoding="utf-8"))
    cfg["_fingerprint"] = config_fingerprint(cfg)
    cfg["_config_path"] = str(p)
    cfg["_root"] = str(PROJECT_ROOT)
    validate_config(cfg)
    return cfg


def resolve_data(cfg: dict) -> Path:
    p = Path(cfg["data_root"]).expanduser()
    return p if p.is_absolute() else Path(cfg["_root"]) / p


def resolve_output(cfg: dict) -> Path:
    p = Path(cfg["output_dir"]).expanduser()
    return p if p.is_absolute() else Path(cfg["_root"]) / p


def validate_config(cfg: dict) -> None:
    if "_fingerprint" in cfg and config_fingerprint(cfg) != cfg["_fingerprint"]:
        raise ValueError("Configuration changed in memory. Edit the JSON file and reload it before running.")
    cal, test = cfg["calibration_records"], cfg["test_records"]
    if not cal or not test or len(set(cal)) != len(cal) or len(set(test)) != len(test):
        raise ValueError("Each split must contain a nonempty list of unique records.")
    if set(cal) & set(test):
        raise ValueError("Calibration and test ECG records overlap.")
    if ({"201", "202"} & set(cal)) and ({"201", "202"} & set(test)):
        raise ValueError("MIT-BIH 201 and 202 are the same subject; keep them together.")
    duration, guard = cfg["segment_seconds"], cfg["guard_seconds"]
    if guard < 0 or duration <= 2 * guard:
        raise ValueError("segment_seconds must exceed twice guard_seconds.")
    starts = sorted(cfg["segment_start_seconds"])
    if not starts or starts[0] < 0 or any(b - a < duration for a, b in zip(starts, starts[1:])):
        raise ValueError("ECG contexts must be nonnegative and nonoverlapping.")
    pools = cfg["noise_pools_seconds"]
    a, b = pools["calibration"], pools["test"]
    if max(a[0], b[0]) < min(a[1], b[1]):
        raise ValueError("Calibration and test noise pools overlap.")
    if any(p[0] < 0 or p[1] - p[0] < duration for p in [a, b]):
        raise ValueError("Invalid or too short noise pool.")
    if not cfg["noise_types"] or not set(cfg["noise_types"]).issubset({"bw", "ma", "em"}):
        raise ValueError("Supported NSTDB noise types are bw, ma, em.")
    if len(cfg["noise_types"]) != len(set(cfg["noise_types"])):
        raise ValueError("Noise types must be unique.")
    snrs = np.asarray(cfg["snr_levels_db"], dtype=float)
    if snrs.ndim != 1 or not len(snrs) or not np.isfinite(snrs).all() or len(set(snrs)) != len(snrs):
        raise ValueError("snr_levels_db must be nonempty, finite, and unique.")
    bnd = np.asarray(cfg["bounds_hz"], dtype=float)
    if bnd.shape != (2, 2) or np.any(~np.isfinite(bnd)) or np.any(bnd[:, 0] >= bnd[:, 1]):
        raise ValueError("bounds_hz must contain two finite increasing intervals.")
    if bnd[0, 0] <= 0 or bnd[0, 1] >= bnd[1, 0]:
        raise ValueError("Require all low cutoffs below all high cutoffs.")
    if cfg["grid_points"] ** 2 != cfg["pso"]["num_particles"] * (cfg["pso"]["iterations"] + 1):
        raise ValueError("Grid and PSO must use the same objective-evaluation budget.")


def find_record(data_root: Path, database: str, record_id: str) -> Path:
    root = data_root / database
    direct = root / (record_id + ".hea")
    if direct.exists():
        return direct.with_suffix("")
    matches = [p for p in root.rglob(record_id + ".hea")
               if not ({"old", "x_mitdb"} & set(p.parts))] if root.exists() else []
    if not matches:
        raise FileNotFoundError(
            f"Missing {database}/{record_id}.hea under {data_root}. "
            "Run prepare_data.py with your extracted folders, or edit data_root in the config."
        )
    if len(matches) > 1:
        raise ValueError(f"Ambiguous duplicate headers for {record_id}: {matches}")
    return matches[0].with_suffix("")


def read_signal(cfg: dict, database: str, record_id: str) -> tuple[np.ndarray, float, str, Path]:
    path = find_record(resolve_data(cfg), database, record_id)
    header = wfdb.rdheader(str(path))
    if database == "mitdb":
        lead = cfg["ecg_lead"]
        if lead not in header.sig_name:
            raise ValueError(f"{record_id}: requested lead {lead} absent; found {header.sig_name}")
        channel = header.sig_name.index(lead)
        if header.adc_gain[channel] is None or header.adc_gain[channel] <= 0:
            raise ValueError(f"{record_id}: invalid physical ECG gain.")
        record = wfdb.rdrecord(str(path), channels=[channel], physical=True)
        values = record.p_signal[:, 0].astype(np.float64)
    else:
        channel = int(cfg["noise_channel"])
        if not 0 <= channel < header.n_sig:
            raise ValueError(f"Noise channel {channel} unavailable in {record_id}.")
        record = wfdb.rdrecord(str(path), channels=[channel], physical=False)
        values = record.d_signal[:, 0].astype(np.float64)
        invalid = {"80": -128, "16": -32768, "24": -8388608,
                   "32": -2147483648, "212": -2048}.get(record.fmt[0])
        if invalid is not None and np.any(values == invalid):
            raise ValueError(f"{record_id}: WFDB digital missing-value sentinel found.")
    if not np.isfinite(values).all():
        raise ValueError(f"{record_id}: NaN/Inf found; inspect the source, do not interpolate silently.")
    return values, float(record.fs), record.sig_name[0], path


def inspect_data(cfg: dict) -> list[dict[str, Any]]:
    rows = []
    for database, records in [("mitdb", cfg["calibration_records"] + cfg["test_records"]),
                              ("nstdb", cfg["noise_types"])]:
        for rid in records:
            values, fs, lead, path = read_signal(cfg, database, rid)
            if cfg["bounds_hz"][1][1] >= fs / 2:
                raise ValueError(f"{rid}: upper search cutoff exceeds Nyquist.")
            rows.append(dict(database=database, record_id=rid, sampling_hz=fs,
                             channel=lead, samples=len(values), duration_s=len(values) / fs,
                             units="mV (from header)" if database == "mitdb" else "digital (SNR normalized)",
                             minimum=float(values.min()), maximum=float(values.max()),
                             nonfinite=0, path=str(path)))
    return rows


def build_cases(cfg: dict, split: str = "calibration") -> list[Case]:
    if split not in {"calibration", "test"}:
        raise ValueError("split must be calibration or test")
    validate_config(cfg)
    noise = {name: read_signal(cfg, "nstdb", name) for name in cfg["noise_types"]}
    rng = np.random.default_rng(np.random.SeedSequence([cfg["noise_seed"], 0 if split == "calibration" else 1]))
    cases = []
    for record_id in cfg[split + "_records"]:
        raw, fs, lead, path = read_signal(cfg, "mitdb", record_id)
        n_samples = int(round(cfg["segment_seconds"] * fs))
        guard = int(round(cfg["guard_seconds"] * fs))
        score_slice = slice(guard, n_samples - guard)
        for start_s in cfg["segment_start_seconds"]:
            start = int(round(start_s * fs))
            reference_raw = raw[start:start + n_samples]
            if len(reference_raw) != n_samples:
                raise ValueError(f"{record_id}: ECG context at {start_s}s exceeds record.")
            for noise_name, (noise_raw, noise_fs, _, noise_path) in noise.items():
                if noise_fs != fs:
                    raise ValueError(f"Sampling mismatch {fs} vs {noise_fs}; resample explicitly before use.")
                lower, upper = [int(round(v * fs)) for v in cfg["noise_pools_seconds"][split]]
                if upper > len(noise_raw):
                    raise ValueError(f"{noise_name}: configured pool exceeds noise record.")
                noise_start = int(rng.integers(lower, upper - n_samples + 1))
                raw_noise = noise_raw[noise_start:noise_start + n_samples]
                # Reuse this exact ECG/noise pair across SNR levels and all methods.
                for snr in cfg["snr_levels_db"]:
                    reference, noisy, scale = add_noise_at_snr(reference_raw, raw_noise, snr, score_slice)
                    cid = f"{split}_{record_id}_s{start_s:g}_{noise_name}_{snr:g}dB"
                    cases.append(Case(case_id=cid, record_id=record_id, noise_type=noise_name,
                                      snr_db=float(snr), fs=fs, reference=reference, noisy=noisy,
                                      score_slice=score_slice, metadata={
                                          "split": split, "lead": lead, "start_seconds": start_s,
                                          "score_start_seconds": start_s + cfg["guard_seconds"],
                                          "score_end_seconds": start_s + cfg["segment_seconds"] - cfg["guard_seconds"],
                                          "noise_start_seconds": noise_start / fs, "noise_scale": float(scale),
                                          "context_samples": n_samples, "ecg_file": str(path),
                                          "noise_file": str(noise_path),
                                      }))
    return cases


def case_manifest(cases: list[Case]) -> list[dict]:
    return [dict(case_id=c.case_id, record_id=c.record_id, noise_type=c.noise_type,
                 target_snr_db=c.snr_db, sampling_hz=c.fs, **c.metadata) for c in cases]


def cases_fingerprint(cases: list[Case]) -> str:
    h = hashlib.sha256()
    for c in cases:
        h.update(c.case_id.encode())
        h.update(np.asarray(c.reference, dtype="<f8").tobytes())
        h.update(np.asarray(c.noisy, dtype="<f8").tobytes())
    return h.hexdigest()
