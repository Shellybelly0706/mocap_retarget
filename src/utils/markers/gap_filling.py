"""Confidence-aware short-gap proposals for labelled marker trajectories.

This module adapts the main ideas from Gomes et al. (2021): marker-specific
semi-rigid auxiliary sets, constant-acceleration state prediction and a
frame-wise nonlinear distance objective.  It deliberately limits proposals to
short, internally bounded gaps and never mutates the measured trajectories.
The result is evidence for a downstream model, not a replacement observation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class GapFillSettings:
    """Controls for conservative short-gap proposals."""

    maximum_gap_frames: int = 18
    maximum_auxiliaries: int = 6
    minimum_auxiliaries: int = 2
    minimum_pair_samples: int = 60
    maximum_distance_std_m: float = 0.025
    distance_floor_m: float = 0.003
    prediction_scale_m: float = 0.015
    dynamics_scale_m: float = 0.010
    disagreement_scale_m: float = 0.020
    process_noise: float = 2.0
    measurement_noise_m: float = 0.002

    def validate(self) -> None:
        if self.maximum_gap_frames < 1:
            raise ValueError("maximum_gap_frames must be positive")
        if not 1 <= self.minimum_auxiliaries <= self.maximum_auxiliaries:
            raise ValueError("auxiliary count bounds are inconsistent")
        if self.minimum_pair_samples < 3:
            raise ValueError("minimum_pair_samples must be at least three")
        positive = (
            self.maximum_distance_std_m,
            self.distance_floor_m,
            self.prediction_scale_m,
            self.dynamics_scale_m,
            self.disagreement_scale_m,
            self.process_noise,
            self.measurement_noise_m,
        )
        if not all(np.isfinite(value) and value > 0.0 for value in positive):
            raise ValueError("gap-filling scales and noise values must be positive")


@dataclass(frozen=True)
class GapFillResult:
    positions: np.ndarray
    confidence: np.ndarray
    auxiliary_indices: tuple[tuple[int, ...], ...]
    distance_mean_m: np.ndarray
    distance_std_m: np.ndarray
    report: dict


def _validate_inputs(
    positions: np.ndarray, valid: np.ndarray, times: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positions = np.asarray(positions, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    times = np.asarray(times, dtype=np.float64).reshape(-1)
    if positions.ndim != 3 or positions.shape[2] != 3:
        raise ValueError("positions must have shape (frames, markers, 3)")
    if valid.shape != positions.shape[:2] or len(times) != len(positions):
        raise ValueError("valid/times do not match marker positions")
    if len(times) > 1 and np.any(np.diff(times) <= 0.0):
        raise ValueError("times must be strictly increasing")
    finite = np.isfinite(positions).all(axis=2)
    if np.any(valid & ~finite):
        raise ValueError("valid marker samples must be finite")
    return positions, valid, times


def _pair_statistics(
    positions: np.ndarray, valid: np.ndarray, settings: GapFillSettings
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[tuple[int, ...], ...]]:
    marker_count = positions.shape[1]
    means = np.full((marker_count, marker_count), np.nan, dtype=np.float64)
    stds = np.full_like(means, np.nan)
    counts = np.zeros_like(means, dtype=np.int64)
    for first in range(marker_count):
        for second in range(first + 1, marker_count):
            observed = valid[:, first] & valid[:, second]
            counts[first, second] = counts[second, first] = int(observed.sum())
            if counts[first, second] < settings.minimum_pair_samples:
                continue
            distances = np.linalg.norm(
                positions[observed, first] - positions[observed, second], axis=1
            )
            means[first, second] = means[second, first] = float(distances.mean())
            stds[first, second] = stds[second, first] = float(distances.std())

    auxiliary = []
    for marker in range(marker_count):
        candidates = np.flatnonzero(
            np.isfinite(stds[marker])
            & (stds[marker] <= settings.maximum_distance_std_m)
        )
        ordered = candidates[np.argsort(stds[marker, candidates])]
        auxiliary.append(tuple(int(index) for index in ordered[: settings.maximum_auxiliaries]))
    return means, stds, counts, tuple(auxiliary)


def _state_predictions(
    values: np.ndarray,
    observed: np.ndarray,
    times: np.ndarray,
    settings: GapFillSettings,
) -> tuple[np.ndarray, np.ndarray]:
    """Constant-acceleration Kalman predictions in one time direction."""
    frame_count = len(values)
    predictions = np.full((frame_count, 3), np.nan, dtype=np.float64)
    uncertainty = np.full(frame_count, np.inf, dtype=np.float64)
    first = np.flatnonzero(observed)
    if not len(first):
        return predictions, uncertainty

    state = np.zeros(9, dtype=np.float64)
    state[:3] = values[first[0]]
    covariance = np.eye(9, dtype=np.float64) * 0.1
    measurement = np.zeros((3, 9), dtype=np.float64)
    measurement[:, :3] = np.eye(3)
    measurement_covariance = np.eye(3) * settings.measurement_noise_m**2

    previous_time = times[first[0]]
    for frame in range(first[0], frame_count):
        dt = 0.0 if frame == first[0] else float(times[frame] - previous_time)
        if dt < 0.0:
            raise ValueError("Kalman prediction direction has decreasing time")
        transition = np.eye(9, dtype=np.float64)
        transition[0:3, 3:6] = np.eye(3) * dt
        transition[0:3, 6:9] = np.eye(3) * (0.5 * dt * dt)
        transition[3:6, 6:9] = np.eye(3) * dt
        process = np.eye(9, dtype=np.float64) * settings.process_noise * max(dt, 1e-6) ** 2
        state = transition @ state
        covariance = transition @ covariance @ transition.T + process
        predictions[frame] = state[:3]
        uncertainty[frame] = float(np.sqrt(np.trace(covariance[:3, :3]) / 3.0))
        if observed[frame]:
            innovation = values[frame] - measurement @ state
            innovation_covariance = (
                measurement @ covariance @ measurement.T + measurement_covariance
            )
            gain = covariance @ measurement.T @ np.linalg.inv(innovation_covariance)
            state = state + gain @ innovation
            covariance = (np.eye(9) - gain @ measurement) @ covariance
            predictions[frame] = state[:3]
            uncertainty[frame] = float(
                np.sqrt(np.trace(covariance[:3, :3]) / 3.0)
            )
        previous_time = times[frame]
    return predictions, uncertainty


def _bidirectional_predictions(
    values: np.ndarray,
    observed: np.ndarray,
    times: np.ndarray,
    settings: GapFillSettings,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    forward, forward_uncertainty = _state_predictions(
        values, observed, times, settings
    )
    reverse_times = -times[::-1]
    backward_reversed, backward_uncertainty_reversed = _state_predictions(
        values[::-1], observed[::-1], reverse_times, settings
    )
    backward = backward_reversed[::-1]
    backward_uncertainty = backward_uncertainty_reversed[::-1]
    inverse_forward = 1.0 / np.maximum(forward_uncertainty, 1e-9) ** 2
    inverse_backward = 1.0 / np.maximum(backward_uncertainty, 1e-9) ** 2
    denominator = inverse_forward + inverse_backward
    fused = (
        inverse_forward[:, None] * forward
        + inverse_backward[:, None] * backward
    ) / denominator[:, None]
    return fused, forward, backward


def _missing_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs = []
    start = None
    for index, missing in enumerate(mask):
        if missing and start is None:
            start = index
        if not missing and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def propose_short_gap_positions(
    positions: np.ndarray,
    valid: np.ndarray,
    times: np.ndarray,
    settings: GapFillSettings | None = None,
) -> GapFillResult:
    """Generate conservative candidates without filling measured arrays.

    Only gaps bounded by real observations on both sides are considered.  A
    proposal requires enough currently observed auxiliary markers; generated
    candidates are never reused as auxiliary observations.
    """
    settings = settings or GapFillSettings()
    settings.validate()
    positions, valid, times = _validate_inputs(positions, valid, times)
    means, stds, pair_counts, auxiliary = _pair_statistics(
        positions, valid, settings
    )
    candidate = np.full_like(positions, np.nan)
    confidence = np.zeros(valid.shape, dtype=np.float64)
    attempted_runs = accepted_runs = 0

    for marker in range(positions.shape[1]):
        fused, forward, backward = _bidirectional_predictions(
            positions[:, marker], valid[:, marker], times, settings
        )
        for start, end in _missing_runs(~valid[:, marker]):
            length = end - start
            if (
                start == 0
                or end == len(valid)
                or length > settings.maximum_gap_frames
            ):
                continue
            attempted_runs += 1
            run_accepted = False
            previous = positions[start - 1, marker]
            for frame in range(start, end):
                donors = [
                    index for index in auxiliary[marker] if valid[frame, index]
                ]
                if len(donors) < settings.minimum_auxiliaries:
                    continue
                prediction = fused[frame]
                if not np.isfinite(prediction).all():
                    continue

                def residual(point: np.ndarray) -> np.ndarray:
                    terms = [(point - prediction) / settings.prediction_scale_m]
                    for donor in donors:
                        distance = np.linalg.norm(point - positions[frame, donor])
                        scale = max(stds[marker, donor], settings.distance_floor_m)
                        terms.append(
                            np.asarray([(distance - means[marker, donor]) / scale])
                        )
                        if frame > 0 and valid[frame - 1, donor]:
                            donor_step = (
                                positions[frame, donor] - positions[frame - 1, donor]
                            )
                            terms.append(
                                (point - previous - donor_step)
                                / settings.dynamics_scale_m
                            )
                    return np.concatenate(terms)

                optimized = least_squares(
                    residual,
                    prediction,
                    loss="soft_l1",
                    f_scale=1.0,
                    max_nfev=80,
                )
                if not optimized.success or not np.isfinite(optimized.x).all():
                    continue
                candidate[frame, marker] = optimized.x
                previous = optimized.x
                disagreement = np.linalg.norm(forward[frame] - backward[frame])
                rigidity = float(np.mean(stds[marker, donors]))
                length_score = np.exp(-length / settings.maximum_gap_frames)
                auxiliary_score = min(
                    1.0, len(donors) / settings.maximum_auxiliaries
                )
                rigidity_score = np.exp(
                    -rigidity / settings.maximum_distance_std_m
                )
                agreement_score = np.exp(
                    -disagreement / settings.disagreement_scale_m
                )
                confidence[frame, marker] = float(
                    np.clip(
                        length_score
                        * auxiliary_score
                        * rigidity_score
                        * agreement_score,
                        0.0,
                        1.0,
                    )
                )
                run_accepted = True
            accepted_runs += int(run_accepted)

    proposed = np.isfinite(candidate).all(axis=2)
    report = {
        "method": (
            "Gomes-et-al.-inspired semi-rigid distance/dynamics optimization "
            "with bidirectional constant-acceleration Kalman initialization"
        ),
        "policy": (
            "short internally bounded gaps only; measured arrays unchanged; "
            "generated candidates never reused as observations"
        ),
        "settings": asdict(settings),
        "attempted_gap_runs": attempted_runs,
        "accepted_gap_runs": accepted_runs,
        "proposed_sample_count": int(proposed.sum()),
        "mean_candidate_confidence": (
            float(confidence[proposed].mean()) if proposed.any() else None
        ),
        "confidence_policy": (
            "heuristic product of gap length, observed auxiliary count, pair "
            "rigidity and forward/backward prediction agreement; not calibrated "
            "probability"
        ),
        "pair_sample_counts": pair_counts.tolist(),
    }
    return GapFillResult(candidate, confidence, auxiliary, means, stds, report)
