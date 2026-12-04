"""Capture the expanded box with Gaussian z offsets conditioned on camera depth."""
import argparse
import csv
from collections import Counter
from itertools import product

import numpy as np
from scipy.special import log_ndtr, ndtr, ndtri_exp

import trim_expanded_box as trim
from audit_matched_gaussian import audit, rows
from matched_gaussian_2d import ROOT, DOWNSTREAM, FIELDS, config_key, write_json

RUN = ROOT / "Data/ConditionedExpandedBox_20261118_calibration"
PILOT = RUN / "capture"
OUT = ROOT / "Data/PretrainingConditionedExpandedBox3D_20261118_100k"
PREVIOUS = ROOT / "Data/PretrainingTrimmedBox3D__100k"
CUTOFF_PIXELS = 2.65
PRIOR_PILOT = None
REFERENCE_DESIGN = None
SEEDS = {"pilot": 2026111801, "train": 2026111802, "holdout": 2026111803}
PER_CELL = 100
CELLS = list(product(range(3), repeat=3))


def design():
    if REFERENCE_DESIGN is not None:
        baseline = trim.load(trim.BASELINE/"distribution.json")
        assert baseline["sigma"] == REFERENCE_DESIGN["sigma"] == .9420675500456702
        assert baseline["camera_format"] == REFERENCE_DESIGN["camera_format"]
        d = {key:value for key,value in REFERENCE_DESIGN.items()
             if key not in ("plan_sha256","pilot_audit_sha256","pilot_passed","pilot_gate_override")}
        focal = d["camera_format"]["imageHeight"]/2 / np.tan(
            np.radians(d["camera_format"]["imageFieldOfViewDegrees"]/2))
        return dict(d, cutoff_pixels=CUTOFF_PIXELS, focal_length_pixels=focal,
                    max_camera_depth=focal*d["diameter"]/CUTOFF_PIXELS,
                    seeds=SEEDS, numpy_version=np.__version__,
                    downstream_sha256={str(p.relative_to(ROOT)):trim.digest(p)
                                       for p in DOWNSTREAM.rglob("*") if p.is_file()})
    original = trim.load(trim.SOURCE / "design.json")
    selection = trim.load(trim.SOURCE / "selection.json")
    prior = trim.load(trim.SOURCE / "audit.json")["results"][selection["selected"]]
    lo, hi = original["boxes"][selection["selected"]]
    assert [lo, hi] == [selection["lower"], selection["upper"]] == [[7,-4.75,-5],[14.5,9,2.5]]
    assert prior["joint_count"] == 1070 and prior["min_cell_count"] == 34
    baseline = trim.load(trim.BASELINE / "distribution.json")
    camera = baseline["camera_format"]
    az, el = np.radians([camera["rightEyeAzimuthDegrees"],camera["rightEyeElevationDegrees"]])
    axis = [np.sin(az)*np.cos(el), np.sin(el), np.cos(az)*np.cos(el)]
    eye = [camera["rightEyeLocalPosition"][a] for a in "xyz"]
    focal = 32 / np.tan(np.radians(camera["imageFieldOfViewDegrees"]/2))
    return dict(lower=lo, upper=hi, sigma=baseline["sigma"], diameter=2.5, cutoff_pixels=CUTOFF_PIXELS,
                camera_format=camera, camera_axis=axis, camera_eye=eye, focal_length_pixels=focal,
                max_camera_depth=focal*2.5/CUTOFF_PIXELS, depth_margin=1e-5,
                environment_seed=baseline["environment_seed"], seeds=SEEDS, rng="NumPy PCG64",
                numpy_version=np.__version__, training_batch_size=16, pilot_draws_per_cell=PER_CELL,
                thresholds=dict(overall_joint=.95, cell_joint=.85),
                rule=("Draw all three nominal axes independently and uniformly (within each equal-volume "
                      "cell for calibration). Draw independent N(0,sigma²) x/y offsets once. With these actual "
                      "x/y values and the nominal z fixed, draw z offset using inverse CDF of N(0,sigma²) "
                      "conditional on z_actual <= z_cap. z_cap solves dot(camera_forward, actual-eye) "
                      "<= max_camera_depth - 1e-5. Actual z may fall below -5, including when z_cap < -5. "
                      "No clipping or redraw of nominal coordinates or x/y offsets. The size is an estimate "
                      "and the rendered visibility check is separate."),
                downstream_sha256={str(p.relative_to(ROOT)):trim.digest(p) for p in DOWNSTREAM.rglob("*") if p.is_file()})


def z_cap(xy, d):
    axis, eye = np.array(d["camera_axis"]), np.array(d["camera_eye"])
    return eye[2]+(d["max_camera_depth"]-d["depth_margin"]-(xy-eye[:2]) @ axis[:2])/axis[2]


def sample(split, count, d):
    rng = np.random.default_rng(d["seeds"][split])
    unit = rng.random((count,3))
    cells = np.repeat(CELLS,PER_CELL,axis=0) if split=="pilot" else None
    if cells is not None:
        unit = (cells+unit)/3
    lo, hi = np.array([d["lower"],d["upper"]])
    nominal = lo+unit*(hi-lo)
    xy = (nominal[:,:2]+rng.normal(0,d["sigma"],(count,2))).astype(np.float32)
    cap = z_cap(xy,d)
    standardized_cap = (cap-nominal[:,2])/d["sigma"]
    probability = rng.random(count)
    assert (probability>0).all()
    offset = d["sigma"]*ndtri_exp(np.log(probability)+log_ndtr(standardized_cap))
    actual = np.column_stack((xy, (nominal[:,2]+offset).astype(np.float32)))
    conditions = ["cell_"+"".join(map(str,c)) for c in cells] if cells is not None else ["uniform"]*count
    return nominal,actual,conditions


def manifest(path, splits, d):
    with path.open("x",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for split,count,base in splits:
            nominal,actual,conditions = sample(split,count,d)
            for i,(n,a,c) in enumerate(zip(nominal,actual,conditions)):
                writer.writerow([base+i,split,i+1,c,*n,*map(float,a),d["diameter"]])


def pilot_plan():
    RUN.mkdir(exist_ok=False)
    d=design()
    write_json(RUN/"design.json",d)
    manifest(RUN/"pilot.csv",[("pilot",27*PER_CELL,11000001)],d)


def points(records, prefix):
    return np.array([[float(r[f"{prefix}_{axis}"]) for axis in "xyz"] for r in records])


def summary(records,d):
    nominal,actual = points(records,"nominal"),points(records,"head")
    offsets = actual-nominal
    cap = z_cap(actual[:,:2],d)
    proposal_rejected = -np.expm1(log_ndtr((cap-nominal[:,2])/d["sigma"]))
    return dict(trim.rates(records),
                realized_offset_mean=offsets.mean(0).tolist(),
                realized_offset_std=offsets.std(0).tolist(),
                realized_offset_p05_p50_p95=np.percentile(offsets,[5,50,95],axis=0).tolist(),
                actual_min=actual.min(0).tolist(),actual_max=actual.max(0).tolist(),
                nominal_min=nominal.min(0).tolist(),nominal_max=nominal.max(0).tolist(),
                cap_below_nominal_z_min=int((cap<d["lower"][2]).sum()),
                actual_z_below_nominal_min=int((actual[:,2]<d["lower"][2]).sum()),
                expected_gaussian_proposal_rejection_rate=float(proposal_rejected.mean()),
                expected_unconditioned_z_below_nominal_min_rate=float(
                    ndtr((d["lower"][2]-nominal[:,2])/d["sigma"]).mean()),
                projection=trim.validate_depth(records,d))


def summarize_cells(records,d):
    lo,hi=np.array([d["lower"],d["upper"]])
    indices=np.minimum(2,((points(records,"nominal")-lo)*3/(hi-lo)).astype(int))
    grouped={}
    for record,index in zip(records,indices):
        cell="cell_"+"".join(map(str,index))
        grouped.setdefault(cell,[]).append(record)
    assert len(grouped)==27
    return {cell:summary(group,d) for cell,group in sorted(grouped.items())}


def check_capture(root,plan,d):
    assert (root/"dataset_complete.txt").exists()
    assert (root/"blank.png").read_bytes()==(trim.BASELINE/"blank.png").read_bytes()
    captured = rows(root/"trials.csv")
    expected = rows(plan)
    assert len(captured)==len(expected)
    assert all(all(record[k]==v for k,v in entry.items()) for record,entry in zip(captured,expected))
    return captured


def evaluate_pilot():
    d=trim.load(RUN/"design.json")
    captured=check_capture(PILOT,RUN/"pilot.csv",d)
    cells={c:summary([r for r in captured if r["condition"]==c],d)
           for c in sorted({r["condition"] for r in captured})}
    assert len(cells)==27 and all(r["n"]==PER_CELL for r in cells.values())
    overall=summary(captured,d)
    result=dict(overall=overall,cells=cells,
                passed=overall["joint"]/overall["n"]>=.95 and
                all(r["joint"]/r["n"]>=.85 for r in cells.values()))
    trim.PILOT,trim.RUN,trim.PER_CELL=PILOT,RUN,PER_CELL
    result["coverage"]=trim.images_and_coverage(captured,d)
    if PRIOR_PILOT is not None:
        prior=trim.load(PRIOR_PILOT)
        result["comparison_2p65_px"]={
            "overall":prior["overall"],
            "cells":{name:{key:old[key] for key in ("n","contact","visible","joint")}
                     for name,old in prior["cells"].items()},
        }
    write_json(RUN/"pilot_audit.json",result)
    report(RUN,d,result)
    print(result["passed"],overall,flush=True)
    for cell,r in cells.items():
        if r["joint"]<.85*r["n"] or r["cap_below_nominal_z_min"]:
            print(cell,{k:r[k] for k in ("joint","contact","visible","actual_z_below_nominal_min","cap_below_nominal_z_min")})


def check_plan(records):
    assert Counter(r["split"] for r in records)=={"train":100000,"holdout":5000}
    heights = {split:{float(r["nominal_y"]) for r in records if r["split"]==split}
               for split in ("train","holdout")}
    assert len(heights["holdout"])==5000 and heights["train"].isdisjoint(heights["holdout"])
    configs = {config_key(r,"head") for r in records}
    assert len(configs)==len(records)
    for reference in (DOWNSTREAM, trim.BASELINE, PILOT):
        assert configs.isdisjoint(config_key(r,"head") for r in rows(reference/"trials.csv"))


def freeze(allow_failed_pilot=False):
    result=trim.load(RUN/"pilot_audit.json")
    if not result["passed"] and not allow_failed_pilot:
        raise RuntimeError("Fixed Unity pilot criteria failed. Production remains gated.")
    d=trim.load(RUN/"design.json")
    path=RUN/"production.csv"
    manifest(path,[("train",100000,11100001),("holdout",5000,11200001)],d)
    check_plan(rows(path))
    write_json(RUN/"distribution.json",dict(d,plan_sha256=trim.digest(path),
               pilot_audit_sha256=trim.digest(RUN/"pilot_audit.json"),
               pilot_passed=result["passed"],
               pilot_gate_override="User authorized production after reviewing the failed cell." if not result["passed"] else None))


def write_placement_metrics(records,d):
    nominal,actual=points(records,"nominal"),points(records,"head")
    cap=z_cap(actual[:,:2],d)
    with (OUT/"placement_metrics.csv").open("x",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["trial_id","split","offset_x","offset_y","offset_z","z_cap",
                         "camera_axis_depth","estimated_diameter_px","actual_z_below_nominal_min"])
        for record,offset,limit,position in zip(records,actual-nominal,cap,actual):
            depth=float(record["camera_depth"])
            writer.writerow([record["trial_id"],record["split"],*offset,limit,depth,
                             d["focal_length_pixels"]*d["diameter"]/depth,int(position[2]<d["lower"][2])])


def verify():
    d=trim.load(RUN/"distribution.json")
    assert trim.digest(OUT/"capture_plan.csv")==d["plan_sha256"]
    rr=check_capture(OUT,RUN/"production.csv",d)
    check_plan(rr)
    configs={config_key(r,"world") for r in rr}
    assert len(configs)==105000
    for reference in (DOWNSTREAM,trim.BASELINE,PILOT):
        assert configs.isdisjoint(config_key(r,"world") for r in rows(reference/"trials.csv"))
    assert d["downstream_sha256"]=={str(p.relative_to(ROOT)):trim.digest(p)
                                      for p in DOWNSTREAM.rglob("*") if p.is_file()}
    production={}
    for split in ("train","holdout"):
        subset=[r for r in rr if r["split"]==split]
        production[split]=dict(summary(subset,d),cells=summarize_cells(subset,d))
    audit([OUT,DOWNSTREAM],report_dir=OUT,x_bounds=[d["lower"][0],d["upper"][0]],
          z_bounds=[d["lower"][2],d["upper"][2]],expected_format=d["camera_format"],tally_contacts=True)
    write_placement_metrics(rr,d)
    write_json(OUT/"distribution.json",d)
    write_json(OUT/"production_audit.json",production)
    report(OUT,d,trim.load(RUN/"pilot_audit.json"),production)


def report(folder,d,pilot,production=None):
    lines=[
        "# Expanded 3D box with depth-conditioned Gaussian z offsets",
        "",
        f"Nominal bounds in head-local scene units are {d['lower']} to {d['upper']}. "
        f"The gray sphere diameter is {d['diameter']} scene units. Gaussian proposal σ is {d['sigma']}.",
        "",
        d["rule"],
        "",
        f"The camera optical axis is {d['camera_axis']}. Its saved eye position is {d['camera_eye']}. "
        f"The 64×64 camera's focal length is 32/tan(135°/2) = {d['focal_length_pixels']:.9f} px. "
        f"The depth limit from 2.5 × focal length / {d['cutoff_pixels']} is {d['max_camera_depth']:.9f} scene units. "
        "The numerical depth margin accounts for Unity float32 projection. "
        "For the z sampler, let σ be the Gaussian standard deviation, m the nominal z, c the row's actual-z "
        "cap and U an independent uniform draw on (0,1). The offset is σ Φ⁻¹(U Φ((c−m)/σ)). "
        "This conditions the Gaussian separately for each fixed draw. It does not sample a single joint "
        "Gaussian by rejecting complete placements.",
        "",
        "Contacts use positive stored tactile s over all 51 poses. Rendered visibility requires at least "
        "three grayscale pixels changed by at least two levels against the blank at pose 35.",
        "",
        "| Sample | Trials | Contact | Visible | Joint | Actual z < −5 | Cap < −5 | Mean z offset | SD z offset | Minimum estimated diameter |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name,r in {"Conditioned pilot":pilot["overall"],**(production or {})}.items():
        n=r["n"]
        lines.append(f"| {name} | {n:,} | {r['contact']/n:.2%} | {r['visible']/n:.2%} | "
                     f"{r['joint']/n:.2%} | {r['actual_z_below_nominal_min']/n:.2%} | "
                     f"{r['cap_below_nominal_z_min']/n:.2%} | {r['realized_offset_mean'][2]:.5f} | "
                     f"{r['realized_offset_std'][2]:.5f} | {r['projection']['estimated_diameter_min_max'][0]:.8f} px |")
    weakest=min(pilot["cells"],key=lambda name:pilot["cells"][name]["joint"])
    r=pilot["cells"][weakest]
    coverage=pilot["coverage"]["equal_size_40_per_cell"]
    lines.extend([
        "",
        f"The weakest pilot cell was {weakest}, with {r['joint']}/{r['n']} joint passes, {r['contact']} contacts "
        f"and {r['visible']} visible placements. Cell digits are zero-based x/y/z terciles from low to high. "
        "All 27 cells and all below-bound counts are in the pilot audit. The Gaussian proposal has mean zero "
        f"and SD {d['sigma']:.8f}; the realized z offsets mix different conditional distributions. "
        "The audit includes the expected fraction of unconstrained z proposals excluded and the realized offset quantiles.",
        "",
        "| Comparison | Placement distribution | Overall joint | Weakest pilot cell |",
        "|---|---|---:|---:|",
        "| Original expanded pilot | Uniform final centres in full rectangular box, no jitter | 1,070/1,080 | 34/40 |",
        "| Previous trimmed pilot | Uniform final centres in smaller box, no jitter. Bounds [7, −4.1, −5] to [12.23535, 4.65427, −0.20268] | 2,157/2,160 | 77/80 |",
        f"| Conditioned pilot | Full nominal box, Gaussian x/y offsets, depth-conditioned z offset | "
        f"{pilot['overall']['joint']}/{pilot['overall']['n']} | {r['joint']}/{r['n']} |",
        "",
        f"At 40 draws per cell, joint-passing placements reached {coverage['whiskers_reached']} whiskers and "
        f"{coverage['bins_hit']} whisker/contact-s decile combinations. The original expanded pilot reached "
        "24 and 159, respectively. The prior trimmed pilot reached 19 and 93. Prior trimmed figures are "
        "from the preceding validated run report.",
        "",
        f"Pilot seed {d['seeds']['pilot']}. **B=16** is the sole planned model training batch size.",
        "",
    ])
    if production:
        validation=trim.load(OUT/"validation_report.json")
        paired=validation["observation_duplicates"]
        failing_cells=[name for name,cell in pilot["cells"].items()
                       if cell["joint"]/cell["n"] < d["thresholds"]["cell_joint"]]
        lines.extend([
            f"Production proceeded with user authorization after {', '.join(failing_cells)} "
            "fell below the original pilot criterion. "
            "The sampling rule and estimated size cutoff were preserved." if d.get("pilot_gate_override")
            else "Production followed the passing pilot.",
            "",
            f"Production used separate seeds {d['seeds']['train']} and {d['seeds']['holdout']}. "
            "All 105,000 trials were kept, including explicitly labelled controls. The size check passed for "
            "every saved trial. Holdout nominal heights are unseen at stored float64 precision. "
            f"Rounding those nominal heights to float32 gives {validation['nominal_float32_rounded_train_holdout_overlap']} "
            "shared values. The exact actual float32 configurations are unique and have zero overlap with B2/C2. "
            "The original B2/C2 file hashes matched. The nested 1k/10k/100k lists and archive format passed validation.",
            "",
            f"The audit retained {paired['exact_paired']['groups']} exact paired observation duplicate groups "
            f"and {paired['quantized_paired']['groups']} groups under the quantized near-duplicate definition "
            "(grayscale floor bins of width 4 and tactile rounding to 0.01). The validation JSON reports "
            "modality-specific groups and cross-split counts.",
        ])
        if d["cutoff_pixels"] == 2.5:
            prior_production=trim.load(ROOT/"Data/PretrainingConditionedBox3D_100k/production_audit.json")
            lines.extend([
                "", "## Production comparison",
                "",
                "The two cutoffs share the nominal bounds, camera, Gaussian proposal, "
                "physical sphere diameter, numerical depth margin, and production seeds.",
                "",
                "| Cutoff | Split | Joint | Actual z < −5 | Mean z offset | SD z offset |",
                "|---|---|---:|---:|---:|---:|",
            ])
            for label,groups in (("2.65 px",prior_production),("2.5 px",production)):
                for split,stats in groups.items():
                    n=stats["n"]
                    lines.append(f"| {label} | {split} | {stats['joint']/n:.2%} | "
                                 f"{stats['actual_z_below_nominal_min']/n:.2%} | "
                                 f"{stats['realized_offset_mean'][2]:.5f} | "
                                 f"{stats['realized_offset_std'][2]:.5f} |")
    elif not pilot["passed"]:
        records=[row for row in rows(PILOT/"trials.csv") if row["condition"]==weakest]
        contact=points([row for row in records if int(row["contact_rows"])>0],"head")
        missed=points([row for row in records if int(row["contact_rows"])==0],"head")
        lo,hi=np.array([d["lower"],d["upper"]])
        cell=np.array(list(map(int,weakest.removeprefix("cell_"))))
        widths=(hi-lo)/3
        lines.extend([
            "The fixed pilot gate failed. Production and training require separate approval to proceed.",
            "",
            f"{weakest} spans nominal x/y/z from {(lo+cell*widths).tolist()} to {(lo+(cell+1)*widths).tolist()}. "
            f"Its no-contact placements had median actual x/y/z {np.median(missed,axis=0).round(3).tolist()}, "
            f"compared with {np.median(contact,axis=0).round(3).tolist()} for contacting placements. "
            f"The cell had {r['visible']}/{r['n']} visible placements and "
            f"{r['actual_z_below_nominal_min']} actual z values below −5.",
        ])
    if "comparison_2p65_px" in pilot:
        prior=pilot["comparison_2p65_px"]
        lines.extend([
            "", "## Pilot comparison",
            "", "| Cell | 2.65 px contact | 2.65 px visible | 2.65 px joint | 2.5 px contact | 2.5 px visible | 2.5 px joint |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for cell,new in {"Overall":pilot["overall"],**pilot["cells"]}.items():
            old=prior["overall"] if cell=="Overall" else prior["cells"][cell]
            values=[f"{r[k]}/{r['n']}" for r in (old,new) for k in ("contact","visible","joint")]
            lines.append("| "+" | ".join([cell,*values])+" |")
    (folder/"CONDITIONED_EXPANDED_BOX.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("pilot","evaluate","freeze","verify","report"))
    parser.add_argument("--allow-failed-pilot",action="store_true")
    parser.add_argument("--2p5px",action="store_true",dest="cutoff_2p5")
    args=parser.parse_args()
    if args.cutoff_2p5:
        prior_design=trim.load(ROOT/"Data/PretrainingConditionedBox3D_100k/distribution.json")
        REFERENCE_DESIGN=prior_design
        PRIOR_PILOT=RUN/"pilot_audit.json"
        RUN=ROOT/"Data/ConditionedExpandedBox_2p5px_calibration"
        PILOT=RUN/"capture"
        OUT=ROOT/"Data/PretrainingConditionedExpandedBox3D_2p5px_100k"
        CUTOFF_PIXELS=2.5
        SEEDS={**prior_design["seeds"],"pilot":2026111901}
        current=design()
        for key in ("lower","upper","sigma","diameter","camera_format","depth_margin","environment_seed","thresholds","pilot_draws_per_cell"):
            assert current[key]==prior_design[key], key
    stage=args.stage
    if stage=="report":
        report(RUN,trim.load(RUN/"design.json"),trim.load(RUN/"pilot_audit.json"))
    elif stage=="freeze":
        freeze(args.allow_failed_pilot)
    else:
        {"pilot":pilot_plan,"evaluate":evaluate_pilot,"verify":verify}[stage]()
