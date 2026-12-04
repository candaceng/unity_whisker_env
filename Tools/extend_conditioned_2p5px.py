"""Append an independent 100k stream to the immutable 2.5 px source dataset."""
import argparse
import csv
import hashlib
import json
import platform
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import scipy

import condition_expanded_box as sampler
from audit_matched_gaussian import audit, rows
from matched_gaussian_2d import ROOT, DOWNSTREAM, FIELDS, config_key, write_json

SOURCE = ROOT / "Data/PretrainingConditionedExpandedBox3D_2p5px_100k"
OUT = ROOT / "Data/PretrainingConditionedExpandedBox3D_2p5px_200k"
RUN = ROOT / "Data/ConditionedExpandedBox_2p5px_200k_extension"
CAPTURE = RUN / "additional_capture"
ADDITIONAL_SEED = 2026112101
FIRST_ID = 13000001
COUNT = 100000
RAW_FILES = ("distribution.json", "CONDITIONED_EXPANDED_BOX.md", "capture_plan.csv", "trials.csv",
             "contacts_by_whisker.csv", "dataset_complete.txt", "blank.png", "train_ids.txt",
             "holdout_ids.txt", "train_1000.txt", "train_10000.txt", "train_100000.txt",
             "placement_metrics.csv", "production_audit.json", "validation_report.json")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def raw_fingerprints():
    paths = [SOURCE / name for name in RAW_FILES]
    paths += list(SOURCE.glob("*/batch_*.zip"))
    paths += [path for path in DOWNSTREAM.rglob("*") if path.is_file()]
    return {str(path.relative_to(ROOT)): digest(path) for path in sorted(paths) if path.is_file()}


def configured_design():
    d = load(SOURCE / "distribution.json")
    assert d["lower"] == [7, -4.75, -5] and d["upper"] == [14.5, 9, 2.5]
    assert d["sigma"] == .9420675500456702 and d["diameter"] == 2.5 and d["cutoff_pixels"] == 2.5
    assert d["depth_margin"] == 1e-5
    assert ADDITIONAL_SEED not in d["seeds"].values()
    assert np.__version__ == d["numpy_version"], "Sampler version changed; review before capture."
    return d


def check_manifest(additional, source, downstream, d):
    assert len(additional) == COUNT
    assert len({r["trial_id"] for r in additional}) == COUNT
    assert all(r["split"] == "train" for r in additional)
    assert [int(r["split_index"]) for r in additional] == list(range(100001, 200001))
    reference_ids = {r["trial_id"] for r in source + downstream}
    assert not reference_ids.intersection(r["trial_id"] for r in additional)
    keys = {config_key(r, "head") for r in additional}
    assert len(keys) == COUNT
    assert keys.isdisjoint(config_key(r, "head") for r in source + downstream)
    held_heights = {float(r["nominal_y"]) for r in source if r["split"] == "holdout"}
    assert len(held_heights) == 5000
    assert held_heights.isdisjoint(float(r["nominal_y"]) for r in additional)
    for r in additional:
        assert float(r["diameter"]) == d["diameter"]
        assert all(lo <= float(r[f"nominal_{axis}"]) <= hi
                   for axis, lo, hi in zip("xyz", d["lower"], d["upper"]))
    actual = sampler.points(additional, "head").astype(np.float32)
    depth = (actual - d["camera_eye"]) @ d["camera_axis"]
    assert (depth > 0).all() and (depth <= d["max_camera_depth"] - d["depth_margin"] + 2e-6).all()
    assert (d["focal_length_pixels"] * d["diameter"] / depth >= 2.5).all()
    return dict(status="passed",additional_count=COUNT,unique_ids=COUNT,
                unique_float32_configurations=COUNT,source_and_b2c2_overlap=0,holdout_nominal_y_overlap=0,
                minimum_planned_estimated_diameter_px=float((d["focal_length_pixels"]*d["diameter"]/depth).min()),
                collisions=0,collision_rule="Stop without capture on any ID/configuration/holdout-height collision; no clipping, resampling, or contact rejection.")


def prepare():
    RUN.mkdir(exist_ok=False)
    if OUT.exists():
        raise FileExistsError(OUT)
    d = configured_design()
    source = rows(SOURCE / "capture_plan.csv")
    downstream = rows(DOWNSTREAM / "capture_plan.csv")
    assert Counter(r["split"] for r in source) == {"train":100000,"holdout":5000}
    assert digest(SOURCE / "capture_plan.csv") == d["plan_sha256"]
    # Verify the existing 100k were produced by the count-dependent sequence
    # without replacing any existing record.
    nominal, actual, _ = sampler.sample("train", COUNT, d)
    for i, r in enumerate(r for r in source if r["split"] == "train"):
        assert all(float(r[f"nominal_{axis}"]) == nominal[i,j] and
                   np.float32(r[f"head_{axis}"]) == actual[i,j]
                   for j,axis in enumerate("xyz")), r["trial_id"]
    design = dict(d, training_batch_size=64, source_dataset=str(SOURCE), source_training_count=100000,
                  training_count=200000, holdout_count=5000,
                  seeds={**d["seeds"],"additional_train":ADDITIONAL_SEED},
                  extension=dict(seed=ADDITIONAL_SEED,additional_count=COUNT,first_trial_id=FIRST_ID,
                    sampling="Call existing sample('train',100000,design-with-new-train-seed). "
                    "Original generator draws nominal random((n,3)), then normal((n,2)), then random(n) for z inverse CDF. "
                    "Changing original n to 200000 would shift the offsets. All original records and archives are copied verbatim.",
                    production_authorization="Inherited source pilot result and user-authorized production. This extension changes sample count only."),
                  versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
                  collision_rule="Stop and report any exact ID, float32 configuration or float64 holdout-height collision. No automatic replacement draws.",
                  initial_source_fingerprints=raw_fingerprints())
    write_json(RUN / "frozen_design.json", design)
    stream_design = dict(d,seeds={**d["seeds"],"train":ADDITIONAL_SEED})
    nominal, actual, conditions = sampler.sample("train", COUNT, stream_design)
    manifest = RUN / "additional_plan.csv"
    with manifest.open("x",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(FIELDS)
        for i,(n,a,c) in enumerate(zip(nominal,actual,conditions)):
            writer.writerow([FIRST_ID+i,"train",100001+i,c,*n,*map(float,a),d["diameter"]])
    preflight = check_manifest(rows(manifest),source,downstream,d)
    write_json(RUN / "manifest_preflight.json",dict(preflight,plan_sha256=digest(manifest)))
    code = ["Tools/condition_expanded_box.py","Tools/extend_conditioned_2p5px.py",
            "Assets/Scripts/ControlledSpatialDataset.cs","Assets/Scripts/MatchedGaussianBatch.cs",
            "Assets/Scripts/VideoWhiskerRecorder.cs","Assets/Scripts/Whisker.cs",
            "Assets/Scripts/WhiskerManager.cs","Assets/Scripts/WhiskerCollisionSegment.cs",
            "Assets/Editor/ControlledSpatialLauncher.cs","Assets/Scenes/ShapeNetScene.unity"]
    write_json(RUN / "capture_source_sha256.json",{p:digest(ROOT/p) for p in code})
    print(json.dumps(preflight,indent=2),flush=True)


def concatenate_rows(output, source, additional, reorder_holdout=True):
    """Keep every source record's bytes intact while inserting new training rows."""
    old = source.read_bytes().splitlines(keepends=True)
    new = additional.read_bytes().splitlines(keepends=True)
    assert old[0].strip() == new[0].strip()
    if reorder_holdout:
        header = old[0].decode("utf-8-sig").strip().split(",")
        split_column = header.index("split")
        train = [line for line in old[1:] if line.decode().split(",")[split_column]=="train"]
        holdout = [line for line in old[1:] if line.decode().split(",")[split_column]=="holdout"]
        assert len(train) == 100000 and len(holdout) == 5000
        payload = old[:1] + train + new[1:] + holdout
    else:
        payload = old + new[1:]
    with output.open("xb") as stream:
        stream.writelines(payload)


def copy_archive(source, target):
    assert not target.exists()
    shutil.copy2(source,target)
    assert digest(source) == digest(target)


def assemble():
    assert (CAPTURE / "dataset_complete.txt").exists()
    d = load(RUN / "frozen_design.json")
    assert digest(CAPTURE / "capture_plan.csv") == load(RUN / "manifest_preflight.json")["plan_sha256"]
    assert raw_fingerprints() == d["initial_source_fingerprints"]
    assert (CAPTURE / "blank.png").read_bytes() == (SOURCE / "blank.png").read_bytes()
    fresh = rows(CAPTURE / "trials.csv")
    planned = rows(RUN / "additional_plan.csv")
    assert len(fresh) == len(planned) == COUNT
    assert all(all(r[k] == v for k,v in p.items()) for r,p in zip(fresh,planned))
    OUT.mkdir(exist_ok=False)
    for split in ("train","holdout"):
        (OUT/split).mkdir()
        archives=list((SOURCE/split).glob("batch_*.zip"))
        assert len(archives) == (100 if split=="train" else 5)
        for path in archives:
            copy_archive(path,OUT/split/path.name)
    new_archives=list((CAPTURE/"train").glob("batch_*.zip"))
    assert len(new_archives)==100
    for path in new_archives:
        index=int(path.stem.split("_")[1])
        copy_archive(path,OUT/"train"/f"batch_{index+100}.zip")
    concatenate_rows(OUT/"capture_plan.csv",SOURCE/"capture_plan.csv",CAPTURE/"capture_plan.csv")
    concatenate_rows(OUT/"trials.csv",SOURCE/"trials.csv",CAPTURE/"trials.csv")
    concatenate_rows(OUT/"contacts_by_whisker.csv",SOURCE/"contacts_by_whisker.csv",
                     CAPTURE/"contacts_by_whisker.csv",reorder_holdout=False)
    for name in ("blank.png","holdout_ids.txt","train_1000.txt","train_10000.txt","train_100000.txt"):
        shutil.copy2(SOURCE/name,OUT/name)
    train_ids=(SOURCE/"train_ids.txt").read_text().splitlines()+[r["trial_id"] for r in fresh]
    assert len(train_ids)==len(set(train_ids))==200000
    for name in ("train_ids.txt","train_200000.txt"):
        with (OUT/name).open("x") as stream:
            stream.write("\n".join(train_ids)+"\n")
    shutil.copy2(SOURCE/"CONDITIONED_EXPANDED_BOX.md",OUT/"SOURCE_100K_REPORT.md")
    if (RUN/"preprocessing_compatibility.json").exists():
        shutil.copy2(RUN/"preprocessing_compatibility.json",OUT/"preprocessing_compatibility.json")
    calibration=ROOT/"Data/ConditionedExpandedBox_2p5px_calibration"
    (OUT/"source_pilot").mkdir()
    assert digest(calibration/"pilot_audit.json")==d["pilot_audit_sha256"]
    for name in ("design.json","pilot_audit.json"):
        shutil.copy2(calibration/name,OUT/"source_pilot"/name)
    d=dict(d,source_plan_sha256=d["plan_sha256"],plan_sha256=digest(OUT/"capture_plan.csv"))
    write_json(OUT/"distribution.json",d)
    write_json(OUT/"source_sha256.json",load(RUN/"capture_source_sha256.json"))
    (OUT/"dataset_complete.txt").write_text("train=200000\nholdout=5000\noriginal_records_copied=105000\nnew_captures=100000\n")
    print("Combined raw dataset assembled; final validation pending.",flush=True)


def preservation():
    d=load(OUT/"distribution.json")
    assert raw_fingerprints()==d["initial_source_fingerprints"]
    hashes={}
    for split in ("train","holdout"):
        for path in (SOURCE/split).glob("batch_*.zip"):
            target=OUT/split/path.name
            h=digest(path)
            assert h==digest(target)
            hashes[str(path.relative_to(SOURCE))]=h
    original=rows(SOURCE/"trials.csv")
    copied=rows(OUT/"trials.csv")
    assert copied[:100000]==[r for r in original if r["split"]=="train"]
    assert copied[200000:]==[r for r in original if r["split"]=="holdout"]
    record_files=["trials.csv","capture_plan.csv","contacts_by_whisker.csv"]
    if (OUT/"placement_metrics.csv").exists() and (SOURCE/"placement_metrics.csv").exists():
        record_files.append("placement_metrics.csv")
    for file in record_files:
        old=(SOURCE/file).read_bytes().splitlines(keepends=True)
        new=(OUT/file).read_bytes().splitlines(keepends=True)
        assert new[:100001]==old[:100001]
        hold=old[100001:]
        assert (new[200001:]==hold) if file!="contacts_by_whisker.csv" else (new[100001:105001]==hold)
    for name in ("holdout_ids.txt","train_1000.txt","train_10000.txt","train_100000.txt","blank.png"):
        assert (OUT/name).read_bytes()==(SOURCE/name).read_bytes()
    return dict(status="passed",copied_archives=len(hashes),original_training_trials_byte_identical=100000,
                holdout_trials_byte_identical=5000,hashes=hashes,
                statement="SHA256-identical ZIP archives guarantee byte-identical members. Metadata source records and nested source manifests also checked byte for byte.",
                original_and_downstream_files_unchanged=True)


def verify():
    d=load(OUT/"distribution.json")
    for name,sha in load(RUN/"capture_source_sha256.json").items():
        if name.startswith("Assets/"):
            assert digest(ROOT/name)==sha, name
    keep=preservation()
    metadata=rows(OUT/"trials.csv")
    old=metadata[:100000]
    new=metadata[100000:200000]
    hold=metadata[200000:]
    assert len(metadata)==205000 and Counter(r["split"] for r in metadata)=={"train":200000,"holdout":5000}
    assert digest(OUT/"capture_plan.csv")==d["plan_sha256"]
    check_manifest(rows(RUN/"additional_plan.csv"),rows(SOURCE/"capture_plan.csv"),
                   rows(DOWNSTREAM/"capture_plan.csv"),d)
    for record in metadata:
        assert all(lo<=float(record[f"nominal_{axis}"])<=hi
                   for axis,lo,hi in zip("xyz",d["lower"],d["upper"]))
    labels={r["trial_id"]:("original_100k" if i<100000 else "additional_100k")
            for i,r in enumerate(metadata[:200000])}
    audit([OUT,DOWNSTREAM],report_dir=OUT,x_bounds=[d["lower"][0],d["upper"][0]],
          z_bounds=[d["lower"][2],d["upper"][2]],expected_format=d["camera_format"],tally_contacts=True,
          training_counts={OUT.name:200000},trial_groups=labels)
    production={}
    for label,records in (("original_100k",old),("additional_100k",new),("combined_200k",old+new),("fixed_holdout",hold)):
        production[label]=dict(sampler.summary(records,d),cells=sampler.summarize_cells(records,d))
    sampler.OUT=CAPTURE
    sampler.write_placement_metrics(new,d)
    concatenate_rows(OUT/"placement_metrics.csv",SOURCE/"placement_metrics.csv",
                     CAPTURE/"placement_metrics.csv")
    keep=preservation()
    write_json(OUT/"preservation_audit.json",keep)
    write_json(OUT/"production_audit.json",production)
    write_json(OUT/"archive_sha256.json",{str(p.relative_to(OUT)):digest(p) for p in sorted(OUT.glob("*/batch_*.zip"))})
    write_json(OUT/"provenance.json",dict(extension_plan_sha256=digest(RUN/"additional_plan.csv"),
               source_distribution_sha256=digest(SOURCE/"distribution.json"),extension_seed=ADDITIONAL_SEED,
               capture_source_sha256=load(RUN/"capture_source_sha256.json"),
               final_tools_sha256={name:digest(ROOT/name) for name in
                 ("Tools/extend_conditioned_2p5px.py","Tools/audit_matched_gaussian.py",
                  "Tools/condition_expanded_box.py","Tools/preprocess_conditioned_2p5px.py")}))
    report(d,production)
    write_json(OUT/"extension_complete.json",dict(status="validated",train=200000,holdout=5000,
               generated_additional=100000,planned_training_batch_size=64,model_training_started=False))
    print("Extension validated. Original 105k preserved. No model training started.",flush=True)


def report(d,production):
    validation=load(OUT/"validation_report.json")
    coverage=validation["joint_passing_tactile_coverage"]
    lines=[
        "# Depth-conditioned 2.5 px expanded-box dataset, 200k training trials",
        "",
        "The first 100,000 training trials and the fixed 5,000 holdout trials were copied byte for byte "
        "from the validated 100k source. Exactly 100,000 new trials were captured. The nominal distribution, "
        "camera, environment, physical sphere and depth-conditioned Gaussian rule follow the frozen source design.",
        "",
        f"Nominal x/y/z bounds are {d['lower']} to {d['upper']}. Sphere diameter is {d['diameter']} scene units. "
        f"The Gaussian proposal has σ={d['sigma']}. The projected-size cutoff is {d['cutoff_pixels']} px, "
        f"the maximum camera-axis depth is {d['max_camera_depth']} and the depth margin is {d['depth_margin']}.",
        "",
        d["rule"],
        "",
        f"Additional seed **{ADDITIONAL_SEED}** is independent of source training, holdout and calibration seeds. "
        "The sampler draws the entire nominal array first, then the x/y normal array and z inverse-CDF uniforms. "
        "Extending the old call's n would shift its offsets. The additional stream calls the existing sampler "
        "with n=100000 and a new training seed, and the original records are copied. Original 100k reconstruction "
        "was checked against the source manifest before generation.",
        "",
        "The additional manifest was frozen and checked before capture. Any exact ID, actual float32 configuration "
        "or float64 holdout-height collision would have stopped generation. No collisions occurred, and no "
        "replacement or contact/visibility rejection was applied. Every recorded outcome was retained with control labels.",
        "",
        "The source pilot had two cells below its original 85% threshold and production was authorized by the user. "
        "That pilot result and authorization are retained in distribution.json, source_pilot and SOURCE_100K_REPORT.md.",
        "",
        "| Group | n | Contact | Visible | Joint pass | Actual z < −5 | z offset mean | z offset SD | Minimum estimated diameter |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group,r in production.items():
        n=r["n"]
        lines.append(f"| {group} | {n:,} | {r['contact']/n:.3%} | {r['visible']/n:.3%} | "
                     f"{r['joint']/n:.3%} | {r['actual_z_below_nominal_min']/n:.3%} | "
                     f"{r['realized_offset_mean'][2]:.6f} | {r['realized_offset_std'][2]:.6f} | "
                     f"{r['projection']['estimated_diameter_min_max'][0]:.8f} px |")
    lines+=["","Contact is any positive stored s in the 51×30 recording. Visibility is at least three pixels "
            "changed by at least two grayscale levels against the blank at pose 35. All rate denominators include "
            "no-contact and low-visibility controls. The realized z offsets differ from the original zero-mean "
            "Gaussian proposal because of the camera-depth conditioning.",
            "",
            "| Group | Nominal x/y/z min | Nominal x/y/z max | Actual x/y/z min | Actual x/y/z max | Whiskers reached | Whisker/s-decile bins | Bins in ≥5 trials |",
            "|---|---|---|---|---|---:|---:|---:|"]
    for group,r in production.items():
        name={"combined_200k":"train","fixed_holdout":"holdout"}.get(group,group)
        c=coverage[f"{OUT.name}/{name}"]
        fmt=lambda v:", ".join(f"{x:.4f}" for x in v)
        lines.append(f"| {group} | {fmt(r['nominal_min'])} | {fmt(r['nominal_max'])} | {fmt(r['actual_min'])} | "
                     f"{fmt(r['actual_max'])} | {c['whiskers_reached']} | {c['bins_hit']} | "
                     f"{c['bins_hit_in_at_least_five_trials']} |")
    lines+=["","Spatial coverage also includes all 27 nominal cells, actual position bounds, realized offset "
            "quantiles and the expected z-proposal rejection rate in production_audit.json. Contact bins count "
            "each joint-passing trial once per whisker and s decile.",
            "",
            "| Observation definition | Duplicate groups | Trials in groups | Excess copies | Cross-split/dataset groups |",
            "|---|---:|---:|---:|---:|"]
    for key,r in validation["observation_duplicates"].items():
        lines.append(f"| {key} | {r['groups']} | {r['trials_in_groups']} | {r['excess']} | "
                     f"{r['cross_split_or_dataset_groups']} |")
    lines+=["","Exact hashes cover grayscale images, preprocessed tactile arrays and their pairs across the new "
            "200k train, fixed holdout and B2/C2. Near-duplicate groups use equal arrays after grayscale floor "
            "bins of width 4 and tactile rounding to 0.01. This bin definition is recorded in validation_report.json. "
            "All observation groups remain in the dataset.",
            "",
            f"All 205,000 source/new trial configurations are unique at float32 precision and disjoint from B2/C2. "
            f"The fixed holdout's nominal y values are unseen across the combined training set at float64 precision. "
            f"There are {validation['nominal_float32_rounded_train_holdout_overlap']} shared y values after float32 rounding.",
            "",
            "The 105 copied source archives have matching SHA256 values and therefore identical image and tactile "
            "payload bytes. Original metadata rows, 1k/10k/100k lists, holdout IDs and the blank image were also "
            "compared byte for byte. The source and downstream fingerprints matched after generation. "
            "The 205 completed archives passed CRC, manifest, pairing, finite tactile, angle order, name order "
            "and control-label checks. The estimated size cutoff was verified on every Unity-recorded depth.",
            "",
            "Archive layout is train/batch_0.zip through batch_199.zip and holdout/batch_0.zip through batch_4.zip. "
            "The original archives occupy train batches 0–99. The ID manifests retain the existing trial IDs "
            "and define exact nested 1k/10k/100k/200k prefixes. Additional trial IDs start at 13000001.",
            "",
            "**B=64** is the planned batch size for the subsequent training comparison. No model training was launched.",
            "",
            "## Preprocessing",
            "",
            "From the Unity workspace, use the established Mouse_CNN environment and converter. The wrapper "
            "now reads split counts from the frozen ID lists and checks all saved IDs. It writes to a new "
            "preprocessed_2p5px_200k directory. This command only preprocesses tensors.",
            "",
            "~~~powershell",
            "& 'C:/Users/User/anaconda3/envs/mousenet-cuda38/python.exe' Tools/preprocess_conditioned_2p5px.py " +
            f"--dataset '{OUT.as_posix()}' --mouse-cnn 'C:/Users/User/Documents/Mouse_CNN' " +
            f"--output '{(OUT/'preprocessed_2p5px_200k').as_posix()}'",
            "~~~",
            "",
            "If model/anatomy imports are unavailable, --isolated-converter loads the same original archive "
            "conversion functions with actual PyTorch tensors and omits the unrelated model imports.",
            "",
            "The existing preprocessed 100k source remains separate. Point preprocessing at the combined "
            "200k raw folder or copy immutable original per-trial tensors into a new directory and run the "
            "converter's resume validation. Keep holdout preprocessing separate and keep the fixed holdout IDs.",
            ""]
    (OUT/"EXTENSION_200K.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","assemble","verify"))
    {"prepare":prepare,"assemble":assemble,"verify":verify}[parser.parse_args().stage]()
