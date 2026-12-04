"""Generate and audit the apparent-size-trimmed expanded box."""
import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter
from itertools import product

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import brentq

from audit_matched_gaussian import audit, rows
from matched_gaussian_2d import ROOT, DOWNSTREAM, FIELDS, config_key, write_json

SOURCE = ROOT / "Data/BimodalBoxPilot_20261117"
BASELINE = ROOT / "Data/PretrainingMatchedGaussian3D_100k"
RUN = ROOT / "Data/TrimmedExpandedBox_20261117_calibration"
MAIN_RUN = RUN
PILOT = RUN / "capture"
OUT = ROOT / "Data/PretrainingTrimmedExpandedBox3D_20261117_100k"
SEEDS = {"pilot": 2026111710, "train": 2026111711, "holdout": 2026111712}
GRID = list(product(range(3), repeat=3))
PER_CELL = 80
Y_RAISE = 0.0
DIAMETER = 2.5
CUTOFF = 2.65


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calculate():
    prior = load(SOURCE / "design.json")
    selected = load(SOURCE / "selection.json")
    expanded = load(SOURCE / "audit.json")["results"][selected["selected"]]
    lo, hi = np.array(prior["boxes"][selected["selected"]])
    assert np.array_equal([lo, hi], [selected["lower"], selected["upper"]])
    original_lo = lo.copy()
    lo[1] += Y_RAISE
    assert expanded["joint_count"] == 1070 and expanded["min_cell_count"] == 34
    camera = load(BASELINE / "distribution.json")["camera_format"]
    az, el = np.radians([camera["rightEyeAzimuthDegrees"], camera["rightEyeElevationDegrees"]])
    forward = np.array([np.sin(az)*np.cos(el), np.sin(el), np.cos(az)*np.cos(el)])
    eye = np.array([camera["rightEyeLocalPosition"][a] for a in "xyz"])
    focal = camera["imageHeight"] / (2 * np.tan(np.radians(camera["imageFieldOfViewDegrees"] / 2)))
    max_depth = focal * DIAMETER / CUTOFF
    # For a given side length, anchor at the near face to minimize maximum depth.
    # Maximizing the sum of log side lengths gives equal depth contributions
    # until an axis reaches its original width.
    budget = max_depth - (lo - eye) @ forward
    cap = forward * (hi - lo)
    level = brentq(lambda depth: np.minimum(cap, depth).sum() - budget, 0, cap.max())
    upper = lo + np.minimum(cap, level) / forward
    # Use a 10^-5 scene-unit depth margin for Unity float32 arithmetic.
    safe_level = brentq(lambda depth: np.minimum(cap, depth).sum() - (budget - 1e-5), 0, cap.max())
    safe_upper = lo + np.minimum(cap, safe_level) / forward
    original_volume = float(np.prod(hi-original_lo))
    return dict(original_lower=original_lo.tolist(), original_upper=hi.tolist(),
                candidate_optimum_upper=upper.tolist(), candidate_optimum_volume=float(np.prod(upper-lo)),
                lower_y_raise=Y_RAISE,
                lower=lo.tolist(), upper=safe_upper.tolist(), volume=float(np.prod(safe_upper-lo)),
                original_volume=original_volume, fraction_retained=float(np.prod(safe_upper-lo)/original_volume),
                depth_margin=1e-5, diameter=DIAMETER, cutoff_pixels=CUTOFF, focal_length_pixels=float(focal),
                max_camera_depth=float(max_depth), camera_format=camera, camera_axis=forward.tolist(),
                camera_eye=eye.tolist(), jitter=0, seeds=SEEDS, numpy_version=np.__version__,
                rng="NumPy PCG64", training_batch_size=16, environment_seed=prior["environment_seed"],
                overall_joint_min=.95, per_cell_joint_min=.85, pilot_trials_per_cell=PER_CELL,
                design_precision="Identical nominal and actual float64 decimal strings in manifest. Unity parses once to float32.",
                reference_sha256={str(p.relative_to(ROOT)): digest(p) for p in DOWNSTREAM.rglob("*") if p.is_file()})


def write_plan(path, groups):
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for split, points, conditions, first_id in groups:
            for i, (point, cell) in enumerate(zip(points, conditions)):
                writer.writerow([first_id+i, split, i+1, cell, *point, *point, DIAMETER])


def pilot():
    RUN.mkdir(exist_ok=False)
    design = calculate()
    write_json(RUN / "design.json", design)
    lo, hi = np.array([design["lower"], design["upper"]])
    rng = np.random.default_rng(SEEDS["pilot"])
    cells = np.repeat(GRID, PER_CELL, axis=0)
    points = lo + (cells + rng.random(cells.shape)) * ((hi-lo)/3)
    corners = list(product(*zip(lo, hi)))
    write_plan(RUN / "pilot.csv", [
        ("pilot", points, ["cell_"+"".join(map(str,c)) for c in cells], 10100001),
        ("corners", corners, [f"corner_{i}" for i in range(8)], 10110001)])


def validate_depth(records, d):
    points = np.array([[float(r[f"head_{a}"]) for a in "xyz"] for r in records], dtype=np.float32)
    projected = (points - d["camera_eye"]) @ d["camera_axis"]
    unity = np.array([float(r["camera_depth"]) for r in records])
    assert (unity>0).all() and (projected>0).all()
    error = float(np.max(np.abs(projected-unity)))
    assert error < 1e-5, error
    right = np.cross([0,1,0],d["camera_axis"])
    right /= np.linalg.norm(right)
    up = np.cross(d["camera_axis"],right)
    image_plane = (points - d["camera_eye"]) @ np.array([right,up]).T
    pixel_estimate = 32 + d["focal_length_pixels"] * image_plane / projected[:,None]
    unity_pixels = np.array([[float(r["pixel_x"]),float(r["pixel_y"])] for r in records])
    pixel_errors = np.abs(pixel_estimate-unity_pixels)
    pixel_error = float(pixel_errors.max())
    # Perspective division amplifies scene-unit rounding at shallow depth.
    # Propagate the 1e-5 depth tolerance in addition to the base pixel tolerance.
    pixel_tolerance = 1e-4 + np.abs(unity_pixels-32)*1e-5/projected[:,None]
    assert np.all(pixel_errors < pixel_tolerance), pixel_error
    apparent = d["focal_length_pixels"] * DIAMETER / unity
    assert np.min(apparent) >= d.get("cutoff_pixels", CUTOFF)
    return dict(max_depth_error=error, max_xy_projection_error_pixels=pixel_error,
                actual_max_camera_depth=float(unity.max()),
                estimated_diameter_min_max=np.array([apparent.min(),apparent.max()]).tolist(),
                estimated_diameter_p05_p95=np.percentile(apparent,[5,95]).tolist())


def rates(records):
    contact = np.array([int(r["contact_rows"])>0 for r in records])
    visible = np.array([int(r["changed_gray_pixels"])>=3 for r in records])
    return dict(n=len(records), contact=int(contact.sum()), visible=int(visible.sum()),
                joint=int((contact & visible).sum()), no_contact=int((~contact).sum()),
                low_visibility=int((~visible).sum()))


def images_and_coverage(records, d):
    hits = np.zeros((30,10), dtype=np.int64)
    matched_hits = np.zeros_like(hits)
    examples = sorted(records, key=lambda r: float(r["camera_depth"]), reverse=True)[:6]
    canvas = Image.new("RGB", (768, 560), "#101621")
    draw = ImageDraw.Draw(canvas)
    with zipfile.ZipFile(PILOT/"pilot/batch_0.zip") as first:
        assert load_format(first)==d["camera_format"]
    for path in sorted((PILOT/"pilot").glob("batch_*.zip")):
        with zipfile.ZipFile(path) as archive:
            assert archive.testzip() is None and load_format(archive)==d["camera_format"]
            batch = int(path.stem.split("_")[1])
            for row in records[batch*1000:(batch+1)*1000]:
                prefix=f"trial_{row['trial_id']}/"
                if int(row["contact_rows"])>0 and int(row["changed_gray_pixels"])>=3:
                    samples=np.loadtxt(io.BytesIO(archive.read(prefix+"whiskers.csv")),delimiter=",").reshape(51,30,2)[:,:,0]
                    pose,whisker=np.where(samples>0)
                    bins=np.minimum(9,(samples[pose,whisker]*10).astype(int))
                    trial=np.zeros_like(hits,dtype=bool)
                    trial[whisker,bins]=True
                    hits+=trial
                    if (int(row["split_index"])-1)%PER_CELL < 40:
                        matched_hits+=trial
                if row in examples:
                    i=examples.index(row)
                    x,y=i%3*256,i//3*280
                    with Image.open(io.BytesIO(archive.read(prefix+"frame_right_0000.png"))) as frame:
                        canvas.paste(frame.resize((256,256),Image.Resampling.NEAREST),(x,y))
                    px=x+4*float(row["pixel_x"])
                    py=y+4*(64-float(row["pixel_y"]))
                    draw.ellipse([px-13,py-13,px+13,py+13],outline="#ffca46",width=2)
                    diameter=d["focal_length_pixels"]*DIAMETER/float(row["camera_depth"])
                    draw.text((x+6,y+260),f"{row['trial_id']}  est. {diameter:.3f} px",fill="white")
    canvas.save(RUN/"near_cutoff_examples.png")
    return dict(coverage_counts(hits,d), equal_size_40_per_cell=coverage_counts(matched_hits,d))


def coverage_counts(hits,d):
    return dict(whiskers_reached=int((hits.sum(1)>0).sum()),
                whisker_names=d["camera_format"]["whiskerNames"], bins_hit=int((hits>0).sum()),
                bins_hit_in_at_least_five_trials=int((hits>=5).sum()),
                trial_counts_per_whisker_contact_decile=hits.tolist())


def references():
    captures=(PILOT,) if RUN==MAIN_RUN else (PILOT,MAIN_RUN/"capture")
    return (DOWNSTREAM,BASELINE,SOURCE/"capture",*captures)


def load_format(archive):
    fmt=json.loads(archive.read("dataset_format.json"))
    del fmt["trialsPerBatch"]
    return fmt


def freeze():
    d=load(RUN/"design.json")
    assert (PILOT/"dataset_complete.txt").exists()
    assert (PILOT/"blank.png").read_bytes()==(BASELINE/"blank.png").read_bytes()
    captured, plan=rows(PILOT/"trials.csv"),rows(RUN/"pilot.csv")
    assert len(captured)==len(plan)
    assert all(all(r[k]==v for k,v in expected.items()) for r,expected in zip(captured,plan))
    rr=[r for r in captured if r["split"]=="pilot"]
    corners=[r for r in captured if r["split"]=="corners"]
    assert len(corners)==8 and len(rr)==27*PER_CELL
    cells={cell:rates([r for r in rr if r["condition"]==cell]) for cell in sorted({r["condition"] for r in rr})}
    assert len(cells)==27 and all(c["n"]==PER_CELL for c in cells.values())
    result=dict(overall=rates(rr), cells=cells, projection=validate_depth(rr,d),
                corner_projection=validate_depth(corners,d), corners=corners, coverage=images_and_coverage(rr,d))
    passed=result["overall"]["joint"]/len(rr)>=.95 and all(c["joint"]/c["n"]>=.85 for c in cells.values())
    write_json(RUN/"pilot_audit.json",dict(result,passed=passed))
    print(result["overall"],"weakest cell:",min(c["joint"] for c in cells.values()),"/",PER_CELL)
    if not passed:
        raise RuntimeError("Maximum-volume candidate failed the fixed pilot thresholds.")
    groups=[]
    for split,n,start in [("train",100000,10200001),("holdout",5000,10300001)]:
        points=np.random.default_rng(SEEDS[split]).uniform(d["lower"],d["upper"],(n,3))
        groups.append((split,points,["uniform"]*n,start))
    manifest=RUN/"production.csv"
    write_plan(manifest,groups)
    check_plan(rows(manifest),d)
    write_json(MAIN_RUN/"distribution.json",dict(d,plan_sha256=digest(manifest),
               pilot_audit_sha256=digest(RUN/"pilot_audit.json"), calibration=str(RUN.relative_to(ROOT))))


def check_plan(records,d):
    assert Counter(r["split"] for r in records)=={"train":100000,"holdout":5000}
    heights={split:{float(r["nominal_y"]) for r in records if r["split"]==split} for split in ("train","holdout")}
    assert len(heights["holdout"])==5000 and heights["train"].isdisjoint(heights["holdout"])
    for r in records:
        for axis,lo,hi in zip("xyz",d["lower"],d["upper"]):
            assert r[f"head_{axis}"]==r[f"nominal_{axis}"] and lo<=float(r[f"head_{axis}"])<=hi
    configs={config_key(r,"head") for r in records}
    assert len(configs)==len(records)
    for reference in references():
        assert configs.isdisjoint(config_key(r,"head") for r in rows(reference/"trials.csv"))


def verify():
    d=load(MAIN_RUN/"distribution.json")
    assert digest(OUT/"capture_plan.csv")==d["plan_sha256"]
    check_plan(rows(OUT/"capture_plan.csv"),d)
    rr=rows(OUT/"trials.csv")
    assert (OUT/"blank.png").read_bytes()==(BASELINE/"blank.png").read_bytes()
    configs={config_key(r,"world") for r in rr}
    assert len(configs)==105000
    for reference in references():
        assert configs.isdisjoint(config_key(r,"world") for r in rows(reference/"trials.csv"))
    audit([OUT,DOWNSTREAM],report_dir=OUT,x_bounds=list(zip(d["lower"],d["upper"]))[0],
          z_bounds=list(zip(d["lower"],d["upper"]))[2],expected_format=d["camera_format"],tally_contacts=True)
    assert {str(p.relative_to(ROOT)):digest(p) for p in DOWNSTREAM.rglob("*") if p.is_file()}==d["reference_sha256"]
    production={}
    for split in ("train","holdout"):
        subset=[r for r in rr if r["split"]==split]
        lo,hi=np.array([d["lower"],d["upper"]])
        cells={}
        for row in subset:
            point=np.array([float(row[f"nominal_{axis}"]) for axis in "xyz"])
            index=np.minimum(2,((point-lo)*3/(hi-lo)).astype(int))
            name="cell_"+"".join(map(str,index))
            cells.setdefault(name,[]).append(row)
        production[split]=dict(rates(subset),projection=validate_depth(subset,d),
                               cells={name:rates(members) for name,members in sorted(cells.items())})
    write_json(OUT/"production_audit.json",production)
    write_json(OUT/"distribution.json",d)
    report(d,production)


def report(d, production):
    old=load(SOURCE/"audit.json")["results"]["expanded_b"]
    initial=load(MAIN_RUN/"pilot_audit.json")
    pilot_result=load(RUN/"pilot_audit.json")
    validation=load(OUT/"validation_report.json")
    coverage=validation["joint_passing_tactile_coverage"]
    first_design=load(MAIN_RUN/"design.json")
    optimum_upper=first_design.get("candidate_optimum_upper",first_design.get("mathematical_optimum_upper"))
    optimum_volume=first_design.get("candidate_optimum_volume",first_design.get("mathematical_optimum_volume"))
    lines=[
        "# 3D pretraining with the expanded box trimmed by apparent size",
        "",
        "The camera-axis depth is the dot product of the saved forward unit vector with the difference "
        "between the sphere centre and camera position. The focal length is 32/tan(135°/2) = "
        f"{d['focal_length_pixels']:.9f} px. The estimate 2.5 × focal_length / depth limits depth to "
        f"{d['max_camera_depth']:.9f} scene units for a minimum size of 2.65 px.",
        "",
        "All three forward-vector components are positive. For given side lengths, anchoring each side "
        "at its nearest original face minimizes far-corner depth. Maximizing the sum of log side lengths "
        "equalizes each axis's depth contribution, unless that axis reaches its original width.",
        "",
        f"The mathematical optimum has lower bounds {d['original_lower']} and upper bounds "
        f"{optimum_upper}. Its volume is {optimum_volume:.6f} cubic scene units.",
        "The first Unity pilot of that box, with a 0.00001 depth margin, passed "
        f"{initial['overall']['joint']}/{initial['overall']['n']} overall and "
        f"{min(c['joint'] for c in initial['cells'].values())}/{PER_CELL} in its weakest cell. "
        f"The final candidate raises the lower y face by {d['lower_y_raise']} scene units and reoptimizes "
        "the upper faces subject to the same depth margin. Both rounds used the same 95% overall "
        "and 85% per-cell joint pass thresholds.",
        "",
        f"Frozen lower bounds are {d['lower']}, and upper bounds are {d['upper']}. The box volume is "
        f"{d['volume']:.6f} cubic scene units ({d['fraction_retained']:.2%} of the "
        f"original {d['original_volume']:.4f}). The largest depth discrepancy across the eight measured corners "
        f"was {pilot_result['corner_projection']['max_depth_error']:.3g} scene units. "
        f"The smallest estimated corner diameter was {pilot_result['corner_projection']['estimated_diameter_min_max'][0]:.8f} px.",
        "",
        "Contact requires positive stored right-whisker s in any pose. Visibility requires at least three "
        "grayscale pixels changing by at least two levels relative to the blank at pose 35. "
        "Coverage uses joint-passing trials only. Each trial counts once per whisker and s decile, "
        "with s=1 at the base. Counts for every whisker and decile are in the audit JSON. The pilot sample sizes differ.",
        "",
        "| Dataset | Trials | Contact | Visible | Joint | Weakest pilot cell | Whiskers reached | Occupied deciles | Deciles in ≥5 trials |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        audit_row("Original expanded pilot",old["trial_count"],old["contact_count"],old["visible_count"],
                  old["joint_count"],"34/40",old),
    ]
    for name,p in [("Maximum-volume pilot",initial),("Selected pilot",pilot_result)]:
        r=p["overall"]
        lines.append(audit_row(name,r["n"],r["contact"],r["visible"],r["joint"],
                               f"{min(c['joint'] for c in p['cells'].values())}/{PER_CELL}",p["coverage"]))
    for split,r in production.items():
        lines.append(audit_row(split,r["n"],r["contact"],r["visible"],r["joint"],"—",coverage[f"{OUT.name}/{split}"]))
    lines += [
        "",
        "| Production split | Minimum estimated diameter (px) | Maximum camera-axis depth | Largest x/y projection residual (px) |",
        "|---|---:|---:|---:|",
    ]
    for split,r in production.items():
        projection=r["projection"]
        lines.append(f"| {split} | {projection['estimated_diameter_min_max'][0]:.6f} | "
                     f"{projection['actual_max_camera_depth']:.6f} | "
                     f"{projection['max_xy_projection_error_pixels']:.3g} |")
    matched=pilot_result["coverage"]["equal_size_40_per_cell"]
    reached=lambda c: {name for name,counts in zip(c["whisker_names"],c["trial_counts_per_whisker_contact_decile"]) if sum(counts)}
    lost=", ".join(sorted(reached(old)-reached(matched))) or "none"
    gained=", ".join(sorted(reached(matched)-reached(old))) or "none"
    lines += [
        "",
        f"At equal sample size (the first 40 draws per cell of the selected pilot), the trim reached "
        f"{matched['whiskers_reached']} whiskers and {matched['bins_hit']} whisker-decile combinations, "
        f"compared with {old['whiskers_reached']} and {old['bins_hit']} in the original expanded pilot. "
        f"Whiskers reached only in the original pilot: {lost}. Whiskers reached only in the trimmed subsample: {gained}.",
        "",
        "The 3D trimmed-box design samples final centres uniformly and independently inside the frozen box, "
        "without added jitter. The original 3D pretraining design adds Gaussian jitter to nominal centres. "
        "The trimmed manifest stores identical nominal and actual centres before Unity parses them to float32. "
        f"Production seeds are {SEEDS['train']} for training and {SEEDS['holdout']} for holdout.",
        "",
        "All 100,000 train and 5,000 holdout trials passed the archive format and control-label audit. All sampled "
        "outcomes were retained. Float64 holdout nominal heights are unseen in training. "
        f"After float32 rounding, {validation['nominal_float32_rounded_train_holdout_overlap']} height values coincide. "
        "The exact float32 sphere configurations are unique across train and holdout, with zero overlaps "
        "against B2/C2, the original 3D dataset, the expanded-box pilot, and both trimmed-box pilots. "
        "B2/C2 file hashes match.",
        "",
        "| Observations | Duplicate groups | Trials in groups | Across splits or datasets |",
        "|---|---:|---:|---:|",
    ]
    for key,value in validation["observation_duplicates"].items():
        lines.append(f"| {key} | {value['groups']} | {value['trials_in_groups']} | "
                     f"{value['cross_split_or_dataset_groups']} |")
    lines += [
        "",
        "Duplicates and quantized near-duplicates were retained. The near-duplicate counts use equal arrays "
        "after gray values are binned in steps of 4 and tactile values rounded to 0.01.",
        "",
        "The Unity overview overlays the original box in amber and the trimmed box in cyan. "
        "The calibration montage circles the projected sphere centres in the closest-to-cutoff saved pilot frames.",
        "The Mouse_CNN compatibility spot check used the actual parser functions with a NumPy stand-in "
        "for tensor wrapping. Windows Application Control blocked the native dependency checks.",
        "",
        "**B=16** is the sole planned training batch size. Model training did not run.",
    ]
    (OUT/"TRIMMED_EXPANDED_BOX.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def audit_row(name,n,contact,visible,joint,weakest,c):
    return (f"| {name} | {n:,} | {contact/n:.2%} | {visible/n:.2%} | {joint/n:.2%} | {weakest} | "
            f"{c['whiskers_reached']} | {c['bins_hit']} | {c['bins_hit_in_at_least_five_trials']} |")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("pilot","freeze","verify","report"))
    parser.add_argument("--raised-y",type=float,default=0)
    args=parser.parse_args()
    if args.raised_y:
        Y_RAISE=args.raised_y
        RUN=MAIN_RUN/f"raised_y_{Y_RAISE:g}"
        PILOT=RUN/"capture"
        SEEDS={**SEEDS,"pilot":2026111800+round(100*Y_RAISE)}
    if args.stage=="report":
        report(load(OUT/"distribution.json"),load(OUT/"production_audit.json"))
    else:
        {"pilot":pilot,"freeze":freeze,"verify":verify}[args.stage]()
