"""ECG mixing, offline filtering, and reference-based error measurements.

The reference is a low-noise recorded ECG, not a claim of perfectly noiseless
physiology.  Only its predeclared central scoring interval determines scaling
and metrics.  Context samples on both sides are retained for filtering.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import numpy as np
from scipy.signal import butter, sosfiltfilt


def _waveform(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1 or array.size < 2:
        raise ValueError(f"{name} must be a one-dimensional waveform with >= 2 samples.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinite samples.")
    return array


def _score_slice(value: slice, length: int) -> slice:
    if not isinstance(value, slice) or value.step not in (None, 1):
        raise ValueError("score_slice must be a contiguous slice (step 1).")
    start = 0 if value.start is None else value.start
    stop = length if value.stop is None else value.stop
    if not isinstance(start, (int, np.integer)) or not isinstance(stop, (int, np.integer)):
        raise ValueError("score_slice endpoints must be integers.")
    if not 0 <= start < stop <= length or stop - start < 2:
        raise ValueError("score_slice must contain >= 2 samples inside the waveform.")
    return slice(int(start), int(stop))


def _energy(signal: np.ndarray, name: str) -> float:
    energy = float(np.dot(signal, signal))
    if not np.isfinite(energy) or energy <= 0:
        raise ValueError(f"{name} has zero or invalid energy in the scoring interval.")
    return energy


def _order(value: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError("order must be a positive integer.")
    return int(value)


@dataclass
class Case:
    """One immutable-by-convention reference/noisy pair and its provenance.

    ``score_slice`` refers to samples of both full-length arrays.  ``metadata``
    should include ``split`` (``calibration`` or ``test``) and source offsets.
    Arrays are copied on construction so unrelated callers cannot overwrite
    a case merely by modifying their original input buffers.
    """

    case_id: str
    record_id: str
    noise_type: str
    snr_db: float
    fs: float
    reference: np.ndarray
    noisy: np.ndarray
    score_slice: slice
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.reference = _waveform(self.reference, "reference").copy()
        self.noisy = _waveform(self.noisy, "noisy").copy()
        if self.reference.shape != self.noisy.shape:
            raise ValueError("reference and noisy waveforms must have the same shape.")
        self.score_slice = _score_slice(self.score_slice, len(self.reference))
        self.fs = float(self.fs)
        self.snr_db = float(self.snr_db)
        if not np.isfinite(self.fs) or self.fs <= 0:
            raise ValueError("fs must be a finite, positive sampling frequency.")
        if not np.isfinite(self.snr_db):
            raise ValueError("snr_db must be finite.")
        _energy(self.reference[self.score_slice], "reference")
        self.metadata = dict(self.metadata)


def add_noise_at_snr(
    reference: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
    score_slice: slice,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Create an exactly calibrated synthetic mixture on the scoring interval.

    Subtract the mean of each signal's scoring interval from its entire context
    window.  Then use alpha = sqrt(E_reference / (E_noise * 10**(SNR/10))).
    Returns (centered_reference, noisy_mixture, alpha).  The noise is an arbitrary
    relative-amplitude waveform; alpha therefore does not imply physical noise
    calibration.  Neither the estimate nor its error is recentered afterward.
    """
    reference = _waveform(reference, "reference")
    noise = _waveform(noise, "noise")
    if reference.shape != noise.shape:
        raise ValueError("reference and noise must have the same number of samples.")
    central = _score_slice(score_slice, len(reference))
    target = float(snr_db)
    if not np.isfinite(target):
        raise ValueError("snr_db must be finite.")
    x = reference - np.mean(reference[central])
    n = noise - np.mean(noise[central])
    ex = _energy(x[central], "centered reference")
    en = _energy(n[central], "centered noise")
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        alpha = float(np.sqrt(ex / en) * np.power(10.0, -target / 20.0))
        mixed = x + alpha * n
    if not np.isfinite(alpha) or alpha <= 0 or not np.all(np.isfinite(mixed)):
        raise ValueError("Requested SNR cannot be represented with these input scales.")
    return x, mixed, alpha


def bandpass(
    noisy: np.ndarray,
    fs: float,
    cutoffs: np.ndarray | tuple[float, float],
    order: int = 2,
) -> np.ndarray:
    """Apply a Butterworth bandpass in second-order sections, forward/backward.

    ``order`` is scipy.signal.butter's prototype N.  For N=2 a bandpass is
    fourth order in one pass; forward/backward operation squares its magnitude
    response.  This is an offline, zero-phase operation, not a causal stream.
    A 2D input is treated as a batch of equal-length windows (samples last).
    """
    values = np.asarray(noisy, dtype=np.float64)
    if values.ndim not in (1, 2) or values.shape[-1] < 2:
        raise ValueError("noisy must be a waveform or a batch of waveforms, samples last.")
    if not np.all(np.isfinite(values)):
        raise ValueError("noisy contains NaN or infinite samples.")
    frequency = float(fs)
    limits = np.asarray(cutoffs, dtype=np.float64)
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("fs must be a finite, positive sampling frequency.")
    if limits.shape != (2,) or not np.all(np.isfinite(limits)):
        raise ValueError("cutoffs must contain two finite frequencies [low, high].")
    if not 0 < limits[0] < limits[1] < frequency / 2:
        raise ValueError("cutoffs must satisfy 0 < low < high < fs/2.")
    sos = butter(_order(order), limits, btype="bandpass", fs=frequency, output="sos")
    filtered = sosfiltfilt(sos, values, axis=-1)
    if not np.all(np.isfinite(filtered)):
        raise FloatingPointError("Filtering produced non-finite samples.")
    return filtered


def metrics(reference: np.ndarray, estimate: np.ndarray) -> dict[str, float]:
    """Measure already aligned, central reference and estimate samples.

    NMSE = sum((estimate-reference)**2) / sum(reference**2).
    PRD = 100*sqrt(NMSE), SNR = -10*log10(NMSE).  The latter two are derived
    displays of the same error measure, not independent evidence.  Pearson
    correlation is NaN when either waveform has no variance.  No output
    normalization, alignment optimization, or offset removal is performed.
    """
    reference = _waveform(reference, "reference")
    estimate = _waveform(estimate, "estimate")
    if reference.shape != estimate.shape:
        raise ValueError("reference and estimate must have the same shape.")
    ex = _energy(reference, "reference")
    error = estimate - reference
    error_energy = float(np.dot(error, error))
    nmse = error_energy / ex
    x = reference - np.mean(reference)
    y = estimate - np.mean(estimate)
    denom = float(np.sqrt(np.dot(x, x) * np.dot(y, y)))
    corr = float(np.clip(np.dot(x, y) / denom, -1.0, 1.0)) if denom > 0 else float("nan")
    return {
        "snr_db": float(-10.0 * np.log10(nmse)) if nmse > 0 else float("inf"),
        "rmse": float(np.sqrt(error_energy / len(reference))),
        "prd": float(100.0 * np.sqrt(nmse)),
        "nmse": float(nmse),
        "corr": corr,
    }


def evaluate_case(case: Case, cutoffs: np.ndarray | tuple[float, float], order: int = 2) -> dict[str, float]:
    """Filter the full context window, then score its predetermined centre."""
    estimate = bandpass(case.noisy, case.fs, cutoffs, order=order)
    return metrics(case.reference[case.score_slice], estimate[case.score_slice])


def make_objective(cases: Iterable[Case], order: int = 2) -> Callable[[np.ndarray], float]:
    """Freeze calibration cases and return their equally weighted mean NMSE.

    Group equal shapes/sampling rates to filter NumPy batches efficiently.
    Cases explicitly tagged as test/holdout are rejected to catch accidental
    leakage.  Caller is still responsible for patient and noise-pool splitting.
    """
    cases = list(cases)
    if not cases:
        raise ValueError("At least one calibration case is required.")
    order = _order(order)
    grouped: dict[tuple[float, int, int, int], list[Case]] = {}
    for case in cases:
        split = str(case.metadata.get("split", "")).lower()
        if split in {"test", "holdout", "heldout", "held-out"}:
            raise ValueError("Test cases must not be used to construct a calibration objective.")
        central = _score_slice(case.score_slice, len(case.reference))
        key = (case.fs, len(case.reference), central.start, central.stop)
        grouped.setdefault(key, []).append(case)
    prepared = []
    for (fs, _length, start, stop), group in grouped.items():
        central = slice(start, stop)
        references = np.stack([case.reference[central] for case in group])
        noisy = np.stack([case.noisy for case in group])
        denominators = np.sum(references * references, axis=1)
        if np.any(~np.isfinite(denominators)) or np.any(denominators <= 0):
            raise ValueError("Each reference must have positive finite scoring energy.")
        prepared.append((fs, central, references, noisy, denominators))
    total_cases = len(cases)

    def objective(cutoffs: np.ndarray) -> float:
        total = 0.0
        for fs, central, references, noisy, denominators in prepared:
            filtered = bandpass(noisy, fs, cutoffs, order=order)
            error = filtered[:, central] - references
            total += float(np.sum(np.sum(error * error, axis=1) / denominators))
        value = total / total_cases
        if not np.isfinite(value):
            raise FloatingPointError("Mean calibration NMSE is non-finite.")
        return value

    return objective
