"""Explore paired RB2/RC2 probe anchors using the Unity source trajectories."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Assets" / "Resources" / "whisking_data"
NAMES = [
    line.strip()
    for line in (ROOT / "Assets" / "Resources" / "param_name.csv").read_text().splitlines()
    if line.startswith("R")
]
FRAMES = 51
WHISKERS = 30
POINTS = 100
CONTACT_RADIUS = 0.5 + 0.12
REQUIRED_CLEARANCE = 0.5 + 0.12 + 0.015 + 0.05 + 0.10


@dataclass
class Candidate:
    whisker: str
    frame: int
    point: int
    clearance: float
    onset: int
    end: int
    count: int
    max_s: float
    total_s: float


def load_positions() -> np.ndarray:
    values = np.empty((FRAMES, WHISKERS, POINTS, 3), dtype=np.float64)
    for frame in range(FRAMES):
        rows = np.loadtxt(
            DATA / f"right_whiskers_frame_{frame}.csv",
            delimiter=",",
            skiprows=1,
        )
        rows = rows[np.lexsort((rows[:, 2], rows[:, 1]))]
        xyz = rows[:, 3:6].reshape(WHISKERS, POINTS, 3)
        values[frame] = xyz[:, :, [0, 2, 1]]
    return values


def distances_to_segments(point: np.ndarray, curves: np.ndarray) -> np.ndarray:
    a = curves[..., :-1, :]
    b = curves[..., 1:, :]
    ab = b - a
    denominator = np.sum(ab * ab, axis=-1)
    numerator = np.sum((point - a) * ab, axis=-1)
    t = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 1e-12,
    )
    t = np.clip(t, 0.0, 1.0)
    closest = a + t[..., None] * ab
    return np.linalg.norm(point - closest, axis=-1)


def first_contact_s(point: np.ndarray, curve: np.ndarray) -> float | None:
    a = curve[:-1]
    b = curve[1:]
    d = b - a
    offset = a - point
    aa = np.sum(d * d, axis=1)
    bb = 2.0 * np.sum(offset * d, axis=1)
    cc = np.sum(offset * offset, axis=1) - CONTACT_RADIUS**2
    discriminant = bb * bb - 4.0 * aa * cc
    valid = (aa > 1e-12) & (discriminant >= 0.0)
    roots = np.full((len(a), 2), np.inf)
    sqrt_disc = np.sqrt(np.maximum(discriminant, 0.0))
    roots[:, 0] = np.where(valid, (-bb - sqrt_disc) / (2.0 * aa), np.inf)
    roots[:, 1] = np.where(valid, (-bb + sqrt_disc) / (2.0 * aa), np.inf)
    roots[(roots < 0.0) | (roots > 1.0)] = np.inf

    inside_a = np.linalg.norm(a - point, axis=1) <= CONTACT_RADIUS
    roots[:, 0] = np.where(inside_a, 0.0, roots[:, 0])
    segment = int(np.argmin(roots[:, 0]))
    t = roots[segment, 0]
    if not np.isfinite(t):
        return None

    lengths = np.linalg.norm(d, axis=1)
    total = float(lengths.sum())
    if total <= 1e-12:
        return None
    arc = float(lengths[:segment].sum() + t * lengths[segment])
    return 1.0 - arc / total


def evaluate_candidate(
    positions: np.ndarray,
    whisker_index: int,
    frame: int,
    point_index: int,
) -> Candidate:
    probe = positions[frame, whisker_index, point_index]
    others = np.delete(positions, whisker_index, axis=1)
    clearance = float(distances_to_segments(probe, others).min())

    samples: list[tuple[int, float]] = []
    for trial_frame in range(FRAMES):
        s = first_contact_s(probe, positions[trial_frame, whisker_index])
        if s is not None:
            samples.append((trial_frame, s))

    if not samples:
        onset = end = -1
        count = 0
        max_s = total_s = 0.0
    else:
        onset = samples[0][0]
        end = samples[-1][0]
        count = len(samples)
        max_s = max(s for _, s in samples)
        total_s = sum(s for _, s in samples)

    return Candidate(
        NAMES[whisker_index],
        frame,
        point_index,
        clearance,
        onset,
        end,
        count,
        max_s,
        total_s,
    )


def main() -> None:
    positions = load_positions()
    by_name: dict[str, list[Candidate]] = {}
    for name in ("RB2", "RC2"):
        index = NAMES.index(name)
        candidates = []
        for frame in range(FRAMES):
            for point in range(83, 89):
                candidate = evaluate_candidate(positions, index, frame, point)
                if candidate.clearance > REQUIRED_CLEARANCE and candidate.count > 0:
                    candidates.append(candidate)
        by_name[name] = candidates

    pairs: list[tuple[tuple[float, ...], Candidate, Candidate]] = []
    for b2 in by_name["RB2"]:
        for c2 in by_name["RC2"]:
            if b2.frame != c2.frame:
                continue
            if b2.onset <= 1 or c2.onset <= 1 or b2.end >= 49 or c2.end >= 49:
                continue
            timing = abs(b2.onset - c2.onset) + abs(b2.end - c2.end)
            duration = abs(b2.count - c2.count)
            magnitude = abs(b2.max_s - c2.max_s) + abs(b2.total_s - c2.total_s)
            shared_center = abs((b2.onset + b2.end) - (c2.onset + c2.end))
            clearance = min(b2.clearance, c2.clearance)
            score = (timing, duration, shared_center, magnitude, -clearance)
            pairs.append((score, b2, c2))

    pairs.sort(key=lambda item: item[0])
    print(f"required clearance > {REQUIRED_CLEARANCE:.3f}")
    for rank, (score, b2, c2) in enumerate(pairs[:30], start=1):
        print(
            f"{rank:2d} score={score} | "
            f"B2 frame={b2.frame:2d} point={b2.point} window={b2.onset:2d}-{b2.end:2d} "
            f"n={b2.count} max={b2.max_s:.4f} total={b2.total_s:.4f} clear={b2.clearance:.3f} | "
            f"C2 frame={c2.frame:2d} point={c2.point} window={c2.onset:2d}-{c2.end:2d} "
            f"n={c2.count} max={c2.max_s:.4f} total={c2.total_s:.4f} clear={c2.clearance:.3f}"
        )


if __name__ == "__main__":
    main()
