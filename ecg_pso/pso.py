"""Tutorial 5 PSO adapted for ECG cutoff calibration, plus search controls.

Source: user-supplied Tutorial5_SwarmIntelligence.ipynb, Task 2, code cell 16.
Preserved: zero initial velocity, seeded NumPy generator, random vectors per
coordinate, clipping, independent pbest copies, and immediate gbest updates
inside the particle loop.  Changes concern validation, per-coordinate bounds,
history/progress output, and timing; no external PSO package is used.
"""

from __future__ import annotations

from itertools import product
from time import perf_counter
from typing import Callable, Any

import numpy as np

ECG_BOUNDS = ((0.3, 1.5), (20.0, 100.0))


def _positive_int(value: int, name: str, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _bounds(bounds: Any, dimensions: int) -> np.ndarray:
    limits = np.asarray(bounds, dtype=np.float64)
    if limits.shape == (2,):
        limits = np.tile(limits, (dimensions, 1))
    if limits.shape != (dimensions, 2):
        raise ValueError("bounds must be [lower, upper] or an array of shape (dimensions, 2).")
    if not np.all(np.isfinite(limits)) or np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("Every bound must be finite and satisfy lower < upper.")
    return limits


def _score(objective: Callable[[np.ndarray], float], position: np.ndarray) -> float:
    # Give the objective its own buffer so it cannot modify particle state.
    raw = np.asarray(objective(position.copy()))
    if raw.ndim != 0:
        raise ValueError("The objective must return one scalar value.")
    value = float(raw)
    if not np.isfinite(value):
        raise ValueError("The objective returned NaN or infinity; inspect the input data and metric.")
    return value


def run_pso(
    objective: Callable[[np.ndarray], float],
    num_particles: int = 20,
    dimensions: int = 2,
    iterations: int = 19,
    bounds: Any = ECG_BOUNDS,
    w: float = 0.5,
    c1: float = 1.5,
    c2: float = 1.5,
    seed: int = 42,
    callback: Callable[[int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Minimize an objective with the original Tutorial 5 asynchronous PSO.

    There are P*(T+1) fitness calls: initialization counts.  Histories include
    iteration 0; position_history has shape (T+1, P, D), and evaluation_history
    contains P, 2P, ..., (T+1)P.  Callback receives independent snapshots after
    initialization and every completed iteration.  Mutating a snapshot cannot
    change the search.  Runtime includes callback time when one is supplied.
    """
    start_time = perf_counter()
    num_particles = _positive_int(num_particles, "num_particles")
    dimensions = _positive_int(dimensions, "dimensions")
    iterations = _positive_int(iterations, "iterations", minimum=0)
    limits = _bounds(bounds, dimensions)
    coefficients = np.asarray([w, c1, c2], dtype=float)
    if not np.all(np.isfinite(coefficients)) or np.any(coefficients < 0):
        raise ValueError("w, c1 and c2 must be finite and nonnegative.")
    lower, upper = limits[:, 0], limits[:, 1]
    rng = np.random.default_rng(seed)
    particles = rng.uniform(lower, upper, (num_particles, dimensions))
    velocities = np.zeros_like(particles)
    initial_particles = particles.copy()
    pbest = particles.copy()
    pbest_scores = np.array([_score(objective, p) for p in particles])
    best_index = int(np.argmin(pbest_scores))
    gbest = pbest[best_index].copy()
    gbest_score = float(pbest_scores[best_index])
    current_history, best_history = [gbest_score], [gbest_score]
    position_history = [particles.copy()]
    evaluation_history = [num_particles]

    def snapshot() -> dict[str, Any]:
        return dict(
            method="pso",
            position=gbest.copy(),
            score=gbest_score,
            initial_particles=initial_particles.copy(),
            particles=particles.copy(),
            current_history=np.array(current_history),
            best_history=np.array(best_history),
            position_history=np.array(position_history),
            evaluation_history=np.array(evaluation_history, dtype=int),
            evaluations=int(evaluation_history[-1]),
            runtime_s=float(perf_counter() - start_time),
        )

    if callback is not None:
        callback(0, snapshot())
    for t in range(iterations):
        current_scores = []
        for i in range(num_particles):
            r1 = rng.random(dimensions)
            r2 = rng.random(dimensions)
            velocities[i] = (
                w * velocities[i]
                + c1 * r1 * (pbest[i] - particles[i])
                + c2 * r2 * (gbest - particles[i])
            )
            particles[i] += velocities[i]
            particles[i] = np.clip(particles[i], lower, upper)
            score = _score(objective, particles[i])
            current_scores.append(score)
            if score < pbest_scores[i]:
                pbest[i] = particles[i].copy()
                pbest_scores[i] = score
                if score < gbest_score:
                    gbest = particles[i].copy()
                    gbest_score = float(score)
        current_history.append(min(current_scores))
        best_history.append(gbest_score)
        position_history.append(particles.copy())
        evaluation_history.append(num_particles * (t + 2))
        if callback is not None:
            callback(t + 1, snapshot())
    return snapshot()


def _evaluate_candidates(
    objective: Callable[[np.ndarray], float], candidates: np.ndarray, method: str, start_time: float
) -> dict[str, Any]:
    values = np.array([_score(objective, candidate) for candidate in candidates])
    best = int(np.argmin(values))
    return dict(
        method=method,
        position=candidates[best].copy(),
        score=float(values[best]),
        initial_particles=candidates[:1].copy(),
        particles=candidates.copy(),
        current_history=values.copy(),
        best_history=np.minimum.accumulate(values),
        position_history=candidates[:, None, :].copy(),
        evaluation_history=np.arange(1, len(candidates) + 1, dtype=int),
        evaluations=int(len(candidates)),
        runtime_s=float(perf_counter() - start_time),
    )


def random_search(
    objective: Callable[[np.ndarray], float],
    bounds: Any = ECG_BOUNDS,
    budget: int = 400,
    seed: int = 42,
) -> dict[str, Any]:
    """Independent uniform search using exactly ``budget`` fitness calls."""
    start_time = perf_counter()
    budget = _positive_int(budget, "budget")
    raw = np.asarray(bounds)
    dimensions = 2 if raw.shape == (2,) else len(raw)
    limits = _bounds(bounds, dimensions)
    rng = np.random.default_rng(seed)
    candidates = rng.uniform(limits[:, 0], limits[:, 1], size=(budget, dimensions))
    return _evaluate_candidates(objective, candidates, "random", start_time)


def grid_search(
    objective: Callable[[np.ndarray], float],
    bounds: Any = ECG_BOUNDS,
    points_per_dim: int = 20,
) -> dict[str, Any]:
    """Evaluate a Cartesian grid, including bounds, with K**D fitness calls.

    Demo: K=20 and D=2 gives 400 calls, matching PSO P=20,T=19.
    Formal: K=30 and D=2 gives 900 calls, matching PSO P=30,T=29.
    """
    start_time = perf_counter()
    points_per_dim = _positive_int(points_per_dim, "points_per_dim", minimum=2)
    raw = np.asarray(bounds)
    dimensions = 2 if raw.shape == (2,) else len(raw)
    limits = _bounds(bounds, dimensions)
    axes = [np.linspace(low, high, points_per_dim) for low, high in limits]
    candidates = np.array(list(product(*axes)), dtype=float)
    return _evaluate_candidates(objective, candidates, "grid", start_time)
