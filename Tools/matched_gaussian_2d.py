"""Plan, calibrate and audit the 2D matched Gaussian capture."""
import argparse
import csv
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from audit_matched_gaussian import audit, contact_report, rows

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "Data/PretrainingMatchedGaussian_20261105_100k"
DOWNSTREAM = ROOT / "Data/GuyotonMatchedGaussian"
RUN = ROOT / "Data/MatchedGaussian2D_20261111_calibration"
PILOT = RUN / "capture"
OUTPUT = ROOT / "Data/PretrainingMatchedGaussian2D_20261111_100k"
WIDTHS = (0, 2, 4, 6, 8, 10)
SEEDS = {"pilot": 2026111100, "train": 2026111101, "holdout": 2026111102}
FIELDS = ("trial_id", "split", "split_index", "condition", "nominal_x", "nominal_y",
          "nominal_z", "head_x", "head_y", "head_z", "diameter")
CRITERIA = {
    "minimum_contact": .90, "minimum_visibility": .98,
    "maximum_outside_centre": .07, "minimum_cell_contact": .75,
    "minimum_cell_visibility": .90, "minimum_central_x_span_gain_pixels": 1,
    "minimum_relative_central_x_span_gain": .10,
    "rule": "Select the widest passing width; evaluate all draws and a 4 by 5 grid of nominal x/y cells.",
}


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)


def fingerprints():
    paths = [ROOT / "MATCHED_GAUSSIAN.md"]
    for dataset in (BASELINE, DOWNSTREAM):
        paths.extend(path for path in dataset.rglob("*") if path.is_file())
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(paths)}


def parameters():
    baseline = json.loads((BASELINE / "distribution.json").read_text())
    return {
        "nominal_x_centre": baseline["B2"][0],
        "nominal_y_bounds": baseline["nominal_height_range"],
        "nominal_z": baseline["B2"][2],
        "sigma": baseline["sigma"],
        "diameter": baseline["diameter"],
        "environment_seed": baseline["environment_seed"],
        "B2": baseline["B2"], "C2": baseline["C2"],
        "rng": "NumPy PCG64", "numpy_version": np.__version__,
        "seeds": SEEDS, "sole_planned_model_batch_size": 16,
        "design_precision": "float64 round-tripped through decimal CSV; actual positions cast to float32 after jitter",
        "jitter": "Independent zero-mean Gaussian offsets on all three axes, with untruncated tails",
        "retention": "Retain every draw, including no-contact and insufficient-visibility controls",
        "capture": "Fixed gray sphere, existing scene and camera, paired 64x64 image at pose 35 and raw 51x30x2 tactile CSV",
        "selection_criteria": CRITERIA,
    }


def bounds(p, width):
    centre = p["nominal_x_centre"]
    return [centre - width / 2, centre + width / 2]


def sample(p, width, seed, n):
    rng = np.random.Generator(np.random.PCG64(seed))
    x = rng.uniform(*bounds(p, width), n)
    y = rng.uniform(*p["nominal_y_bounds"], n)
    nominal = np.column_stack((x, y, np.full(n, p["nominal_z"])))
    actual = (nominal + rng.normal(0, p["sigma"], nominal.shape)).astype(np.float32)
    return nominal, actual


def write_plan(path, p, groups):
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for split, width, seed, n, first_id in groups:
            nominal, actual = sample(p, width, seed, n)
            for i, (centre, position) in enumerate(zip(nominal, actual)):
                writer.writerow([first_id + i, split, i + 1, "uniform", *centre,
                                 *map(float, position), p["diameter"]])


def pilot_plan():
    RUN.mkdir(exist_ok=False)
    p = parameters()
    write_json(RUN / "pilot_design.json", dict(p, widths=WIDTHS, trials_per_width=1000,
               pilot_sampling="Common random numbers across widths, independent of production"))
    write_plan(RUN / "pilot.csv", p, [
        (f"width_{width}", width, SEEDS["pilot"], 1000, 4000001 + i * 1000)
        for i, width in enumerate(WIDTHS)
    ])


def measure(rr):
    x, y, depth = np.array([[float(r[k]) for k in ("pixel_x", "pixel_y", "camera_depth")] for r in rr]).T
    inside = (depth > 0) & (x >= 0) & (x < 64) & (y >= 0) & (y < 64)
    contact = np.array([int(r["contact_rows"]) > 0 for r in rr])
    visible = np.array([int(r["changed_gray_pixels"]) >= 3 for r in rr])
    def interval(values):
        return [float(values.min()), float(values.max())] if values.size else None
    span = float(np.diff(np.percentile(x[inside], [5, 95]))[0]) if inside.any() else 0.0
    return dict(n=len(rr), contact_rate=float(contact.mean()), no_contact_rate=float((~contact).mean()),
                visibility_rate=float(visible.mean()), outside_centre_rate=float((~inside).mean()),
                inside_x_range=interval(x[inside]), inside_y_range=interval(y[inside]),
                inside_x_p05_p95_span=span)


def grid(rr, x_bounds, y_bounds):
    cells = {}
    for r in rr:
        x = float(r["nominal_x"])
        y = float(r["nominal_y"])
        i = min(3, int(4 * (x - x_bounds[0]) / (x_bounds[1] - x_bounds[0])))
        j = min(4, int(5 * (y - y_bounds[0]) / (y_bounds[1] - y_bounds[0])))
        cells.setdefault((i, j), []).append(r)
    return [{"x_bin": i, "y_bin": j, **measure(records)}
            for (i, j), records in sorted(cells.items())]


def config_key(row, space):
    return np.array([float(row[f"{space}_{axis}"]) for axis in "xyz"] +
                    [float(row["diameter"])], dtype=np.float32).tobytes()


def check_plan(plan):
    assert Counter(r["split"] for r in plan) == {"train": 100000, "holdout": 5000}
    heights = {split: {float(r["nominal_y"]) for r in plan if r["split"] == split}
               for split in ("train", "holdout")}
    assert len(heights["train"]) == 100000 and len(heights["holdout"]) == 5000
    assert heights["train"].isdisjoint(heights["holdout"])
    configs = {config_key(r, "head") for r in plan}
    assert len(configs) == len(plan)
    for reference in (BASELINE, DOWNSTREAM, PILOT):
        assert configs.isdisjoint(config_key(r, "head") for r in rows(reference / "trials.csv")), reference


def freeze():
    assert (PILOT / "dataset_complete.txt").exists()
    p = parameters()
    captured = rows(PILOT / "trials.csv")
    planned = rows(RUN / "pilot.csv")
    assert len(captured) == len(planned) == len(WIDTHS) * 1000
    assert all(all(r[key] == value for key, value in e.items()) for r, e in zip(captured, planned))
    report = {}
    for width in WIDTHS:
        rr = [r for r in captured if r["split"] == f"width_{width}"]
        result = measure(rr)
        result["nominal_x_bounds"] = bounds(p, width)
        if width:
            cells = grid(rr, bounds(p, width), p["nominal_y_bounds"])
            assert len(cells) == 20
            result["cells"] = cells
            result["minimum_cell_contact"] = min(c["contact_rate"] for c in cells)
            result["minimum_cell_visibility"] = min(c["visibility_rate"] for c in cells)
            baseline_span = report[0]["inside_x_p05_p95_span"]
            gain = result["inside_x_p05_p95_span"] - baseline_span
            result["checks"] = {
                "contact": result["contact_rate"] >= CRITERIA["minimum_contact"],
                "visibility": result["visibility_rate"] >= CRITERIA["minimum_visibility"],
                "outside_centre": result["outside_centre_rate"] <= CRITERIA["maximum_outside_centre"],
                "cell_contact": result["minimum_cell_contact"] >= CRITERIA["minimum_cell_contact"],
                "cell_visibility": result["minimum_cell_visibility"] >= CRITERIA["minimum_cell_visibility"],
                "horizontal_gain": gain >= max(CRITERIA["minimum_central_x_span_gain_pixels"],
                                              baseline_span * CRITERIA["minimum_relative_central_x_span_gain"]),
            }
            result["passed"] = all(result["checks"].values())
        report[width] = result
    passing = [width for width in WIDTHS[1:] if report[width]["passed"]]
    write_json(RUN / "pilot_audit.json", dict(criteria=CRITERIA, widths=report, passing_widths=passing))
    if not passing:
        raise RuntimeError("No width passed the frozen pilot criteria. Inspect pilot_audit.json.")
    selected = max(passing)
    manifest = RUN / "production.csv"
    write_plan(manifest, p, [("train", selected, SEEDS["train"], 100000, 5000001),
                             ("holdout", selected, SEEDS["holdout"], 5000, 6000001)])
    check_plan(rows(manifest))
    write_json(RUN / "distribution.json", dict(p, nominal_x_bounds=bounds(p, selected),
               selected_width=selected, plan_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest()))
    write_json(RUN / "reference_sha256.json", fingerprints())
    print(f"Selected width {selected}, x bounds {bounds(p, selected)}")


def verify():
    p = json.loads((RUN / "distribution.json").read_text())
    assert hashlib.sha256((OUTPUT / "capture_plan.csv").read_bytes()).hexdigest() == p["plan_sha256"]
    check_plan(rows(OUTPUT / "capture_plan.csv"))
    captured = rows(OUTPUT / "trials.csv")
    assert all(p["nominal_y_bounds"][0] <= float(r["nominal_y"]) <= p["nominal_y_bounds"][1]
               for r in captured)
    legacy = {config_key(r, "world") for r in rows(BASELINE / "trials.csv")}
    assert legacy.isdisjoint(config_key(r, "world") for r in captured)
    reference = {config_key(r, "world") for r in rows(PILOT / "trials.csv")}
    assert reference.isdisjoint(config_key(r, "world") for r in captured)
    production = {}
    for split in ("train", "holdout"):
        rr = [r for r in captured if r["split"] == split]
        production[split] = dict(measure(rr), cells=grid(rr, p["nominal_x_bounds"], p["nominal_y_bounds"]))
    with zipfile.ZipFile(BASELINE / "train/batch_0.zip") as archive:
        fmt = json.loads(archive.read("dataset_format.json"))
    del fmt["trialsPerBatch"]
    assert (BASELINE / "blank.png").read_bytes() == (OUTPUT / "blank.png").read_bytes()
    audit([OUTPUT, DOWNSTREAM], report_dir=OUTPUT, x_bounds=p["nominal_x_bounds"],
          expected_format=fmt)
    assert fingerprints() == json.loads((RUN / "reference_sha256.json").read_text())
    write_json(OUTPUT / "production_projection_audit.json", production)
    write_json(OUTPUT / "distribution.json", p)
    deliver_report(p, production)


def measure_row(name, r):
    def span(values):
        return f"{values[0]:.2f} to {values[1]:.2f}" if values else "—"
    return (f"| {name} | {r['n']:,} | {r['contact_rate']:.2%} | {r['no_contact_rate']:.2%} "
            f"| {r['visibility_rate']:.2%} | {r['outside_centre_rate']:.2%} "
            f"| {span(r['inside_x_range'])} | {span(r['inside_y_range'])} "
            f"| {r['inside_x_p05_p95_span']:.2f} |")


def deliver_report(p, production):
    pilot = json.loads((RUN / "pilot_audit.json").read_text())
    audit_result = json.loads((OUTPUT / "validation_report.json").read_text())
    baseline = json.loads((BASELINE / "distribution.json").read_text())
    downstream = json.loads((DOWNSTREAM / "distribution.json").read_text())
    width = p["selected_width"]
    choice = pilot["widths"][str(width)]
    reference = pilot["widths"]["0"]
    x, z = p["nominal_x_centre"], p["nominal_z"]
    xl, xh = p["nominal_x_bounds"]
    yl, yh = p["nominal_y_bounds"]
    lines = [
        "# Matched 2D pretraining for vision → touch transfer",
        "",
        "Unity generated 100,000 training configurations and a fixed 5,000-trial holdout. "
        "The full archive audit passed. Model training did not run.",
        "",
        "| Setting | 1D pretraining baseline | 2D pretraining | Existing B2/C2 downstream |",
        "|---|---|---|---|",
        f"| Nominal head-local x | {x} | Uniform [{xl}, {xh}] | {x} |",
        f"| Nominal head-local y | Uniform [{yl}, {yh}] | Uniform [{yl}, {yh}], independent of x "
        f"| B2 {downstream['B2'][1]}, C2 {downstream['C2'][1]} |",
        f"| Nominal head-local z | {z} | {z} | {z} |",
        f"| Actual offsets | Independent N(0, {p['sigma']}²) per axis | Same | Same |",
        f"| Sphere and scene | Gray sphere, diameter {p['diameter']}, seed {p['environment_seed']} | Same | Same |",
        "| Capture | 64×64 at pose 35, raw 51 poses × 30 right whiskers × 2 columns | Same | Same |",
        "| Trials | 100,000 train and 5,000 holdout | 100,000 train and 5,000 holdout | "
        "Existing 50 B2 and 50 C2, with the same evaluation splits planned for both comparisons |",
        f"| Train and holdout RNG seeds | {baseline['seeds']['train']} and {baseline['seeds']['holdout']} "
        f"| {SEEDS['train']} and {SEEDS['holdout']} | B2 {downstream['seeds']['B2']}, C2 {downstream['seeds']['C2']} |",
        "",
        "The sole planned model training batch size is **B=16** for the transfer comparison.",
        "Axes are Unity head-local x (horizontal), y (vertical), and z (depth), measured in scene units. "
        "Projected centres use the original camera's viewport coordinates scaled by 64, with y increasing upward.",
        "",
        "## Calibration",
        "",
        f"Each width used 1,000 draws with common random numbers (seed {SEEDS['pilot']}). "
        "Both production streams are independent of calibration. Contact means at least one positive stored tactile s. "
        "Visibility means at least three grayscale pixels change by at least two units against the blank at pose 35. "
        "Outside-centre rates include nonpositive camera depth and any centre outside [0, 64) on either image axis. "
        "The observed projected ranges use only centres inside the image. Visibility rates use all draws.",
        "",
        "| Width | Trials | Contact | No contact | Visible | Outside centre | Inside x (px) | Inside y (px) | Inside x P05–P95 span (px) |",
        "|---|---:|---:|---:|---:|---:|---|---|---:|",
    ]
    lines.extend(measure_row(w, pilot["widths"][str(w)]) for w in WIDTHS)
    lines += [
        "",
        "The pilot rule required at least 90% contact and 98% visibility overall, at most 7% outside centres, "
        "and at least 75% contact and 90% visibility in each of 20 nominal x/y cells. The inside-centre central "
        "horizontal span had to grow by at least 1 pixel and 10% against width 0.",
        f"Width **{width}** was the widest passing candidate. The central horizontal span grew from "
        f"{reference['inside_x_p05_p95_span']:.2f} to {choice['inside_x_p05_p95_span']:.2f} pixels. "
        f"The lowest cell contact and visibility rates were {choice['minimum_cell_contact']:.1%} and "
        f"{choice['minimum_cell_visibility']:.1%}. The manifest and full-precision bounds were frozen before capture.",
        "",
        "## Production audit",
        "",
        "| Split | Trials | Contact | No contact | Visible | Outside centre | Inside x (px) | Inside y (px) | Inside x P05–P95 span (px) |",
        "|---|---:|---:|---:|---:|---:|---|---|---:|",
    ]
    lines.extend(measure_row(split, production[split]) for split in ("train", "holdout"))
    lines += [
        "",
        "Every sampled trial was retained. The metadata record nominal and actual positions and explicitly label "
        "no-contact and low-visibility controls. Gaussian tails were retained. The holdout has 5,000 unique nominal "
        "heights at the stored float64 design precision, all unseen in training. The audit separately records "
        f"{audit_result['nominal_float32_rounded_train_holdout_overlap']} shared height values after float32 rounding. "
        "Actual Unity float32 configurations are unique across train, holdout, and B2/C2, and have zero overlap "
        "with the 1D baseline or pilot.",
        "",
        "All saved archives passed CRC, pairing, tactile order and shape, plan identity, and control label checks. "
        "The camera and tactile manifest fields and the blank image match the baseline. The baseline and "
        "downstream file hashes matched their pre-production fingerprints.",
        "",
        "| Observation grouping | Groups | Trials in groups | Cross-split or dataset groups |",
        "|---|---:|---:|---:|",
    ]
    for name, stats in audit_result["observation_duplicates"].items():
        lines.append(f"| {name} | {stats['groups']:,} | {stats['trials_in_groups']:,} "
                     f"| {stats['cross_split_or_dataset_groups']:,} |")
    lines += [
        "",
        "Observation groups cover new train, holdout, and downstream. Exact hashes use grayscale images and "
        "preprocessed tactile tensors. Near-observation groups use identical full arrays after flooring grayscale "
        "to multiples of 4 and rounding tactile values to 0.01. This definition uses quantization bins rather than "
        "an exhaustive pairwise distance search. All duplicate and near-duplicate observations were retained.",
        "",
        "The calibration folder contains the pilot manifest, captures, threshold checks by width and nominal cell, "
        "the frozen production manifest, and reference hashes. The production folder contains the distribution, "
        "archive validation, projection audit by cell, and per-trial observation hashes.",
    ]
    (OUTPUT / "MATCHED_GAUSSIAN_2D.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pilot", "freeze", "verify"])
    {"pilot": pilot_plan, "freeze": freeze, "verify": verify}[parser.parse_args().stage]()
