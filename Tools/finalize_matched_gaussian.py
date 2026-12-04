"""Build the human-readable delivery report after the complete archive audit."""
import hashlib
import json
import shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PLAN=ROOT/'Data/MatchedGaussian_20261105_plan'

def main():
    v=json.loads((PLAN/'validation_report.json').read_text());d=json.loads((PLAN/'distribution.json').read_text())
    assert v['status']=='validated'
    report=(ROOT/'MATCHED_GAUSSIAN.md').read_text().replace('Status: calibration in progress; see `Data/MatchedGaussian_20261105_plan` for frozen geometry and pilot manifests. A plan is not a generated or validated dataset.','Status: generation and full archive validation complete. Existing datasets and the original Guyoton benchmark were preserved. No model training was run.')
    report+='\n## Completed production data\n\n'
    report+='- `Data/PretrainingMatchedGaussian_20261105_100k`: 100,000 train and 5,000 fixed holdout trials, with nested 1k / 10k / 100k training manifests.\n'
    report+='- `Data/GuyotonMatchedGaussian_20261105_50perclass`: 50 B2 and 50 C2 trials.\n\n'
    report+='Chosen diameter: **2.5 Unity units**, without size jitter. It is the smallest tested diameter with at least 90% intended contact in both 200-trial class pilots and at least 99% three-pixel visibility in both classes and the 500-trial full-range pilot. Diameter 2 gave only 88.5% C2 contact; diameter 2.5 gave 92%. No pilot or production outcome was rejected.\n\n'
    report+='The frame-batched optimization was checked against ordinary capture on 102 deliberately repeated calibration fixtures, spanning both nominal classes and the full height range: all 204 image/tactile payloads were byte-identical. These calibration repeats are not production examples.\n\n'
    report+='## Saved-trial contact and visibility audit\n\nRates are fractions of trials with at least one positive stored contact `s` on the named whisker over the 51 poses. Other-whisker contact means any whisker other than RB2/RC2. Visibility means at least three pixels with grayscale change >=2 against the object-removed image at pose 35; it is a contrast criterion, not proof of complete unoccluded silhouette.\n\n'
    report+='| Group | n | B2 contact | C2 contact | Other whisker | No contact | Visible |\n|---|---:|---:|---:|---:|---:|---:|\n'
    for dataset,groups in v['contacts'].items():
        for group,r in groups.items():
            label=('Pretraining ' if dataset.startswith('Pretraining') else 'Downstream ')+group
            vals=[r[k] for k in ['B2_contact_rate','C2_contact_rate','other_whisker_contact_rate','no_contact_rate','visible_3pixel_rate']]
            report+='| '+label+' | '+str(r['n'])+' | '+' | '.join(f'{x:.2%}' for x in vals)+' |\n'
    report+='\nFull-range height-bin rates and A–E row-contact rates are in `Data/MatchedGaussian_20261105_plan/validation_report.json`; all five diameter pilots and their bins are in `pilot_contacts.json`. The B2/C2 classes label nominal centres, not guaranteed exclusive whisker contacts.\n\n'
    report+='## Leakage, duplicates and precision\n\n'
    report+='All 105,100 production sphere configurations are distinct at actual Unity float32 precision, including cross-split and cross-dataset checks. All stored trials, archive CRCs, file counts, finite tactile values, image dimensions, name order, angle order and nested subset membership passed. The adjacent Mouse_CNN parser helpers accepted all 100 downstream trials and the first 1,000 pretraining trials; full contract checks cover every production trial.\n\n'
    report+='The available legacy configuration CSVs were also checked: 105,500 metadata records across ControlledSpatial and four Guyoton datasets, with zero matching sphere configurations (none had diameter 2.5). See `legacy_configuration_audit.json` for coverage. No claim is made about unavailable legacy configuration metadata based only on sensory observations.\n\n'
    report+=f"Train and holdout have zero exact shared float64 nominal heights. Nominal positions are defined in offline float64; Gaussian offsets are added before actual positions are cast to float32. There are **{v['nominal_float32_rounded_train_holdout_overlap']} shared rounded float32 height values**, which are near-duplicates of the nominal design values rather than identical actual configurations. They were retained and explicitly audited. There is no minimum-distance split exclusion.\n\n"
    report+='| Observation definition | Duplicate groups | Trials in groups | Excess copies | Cross-split/dataset groups |\n|---|---:|---:|---:|---:|\n'
    for name,r in v['observation_duplicates'].items():
        report+='| '+name+' | '+' | '.join(str(r[k]) for k in ['groups','trials_in_groups','excess','cross_split_or_dataset_groups'])+' |\n'
    report+='\nExact observation duplicates can cross splits despite unique configurations, especially for no-contact signals and quantized images. All are retained; retrieval evaluation should report observation-equivalence-aware results alongside strict instance retrieval. Near-observation groups use full arrays with grayscale floor bins of width 4 and tactile rounding bins of width 0.01; this is an explicit bin audit, not an exhaustive pairwise similarity search. `observation_hashes.csv` supports per-trial inspection.\n\n'
    report+=f"Across all actual positions, {v['nearest_within_point1sigma']} trials have a nearest neighbor within 0.1 sigma. Nearest-neighbor distance percentiles: `{v['nearest_configuration_distance_percentiles']}`.\n\n"
    report+='## Empirical position jitter\n\nAxes below are head-local x/y/z; the common population standard deviation is 0.9420675500. Finite-sample differences are retained.\n\n| Split | n | Mean offsets x/y/z | Standard deviations x/y/z |\n|---|---:|---|---|\n'
    for name,r in v['empirical_distributions'].items():
        report+='| '+name+' | '+str(r['n'])+' | '+', '.join(f'{x:.5f}' for x in r['jitter_mean'])+' | '+', '.join(f'{x:.5f}' for x in r['jitter_std'])+' |\n'
    report+='\n`geometry.json`, `distribution.json`, `source_sha256.json`, the frozen capture plans, pilot reports, equivalence report, parser compatibility report and final validation report contain reproducibility details. Pilot and equivalence directories are calibration artifacts; do not combine them with production datasets.\n'
    report+='\n`runtime_versions.json` records Python/NumPy/SciPy/Pillow/Unity versions and `plan_sha256.json` hashes the frozen manifests. `source_sha256.json` records capture-start sources; `final_source_sha256.json` records the final audit/report tools. Distribution comparison: `Data/MatchedGaussian_20261105_plan/distribution_comparison.png`.\n'
    (ROOT/'MATCHED_GAUSSIAN.md').write_text(report)
    for name in ['PretrainingMatchedGaussian_20261105_100k','GuyotonMatchedGaussian_20261105_50perclass']:
        out=ROOT/'Data'/name
        for file in ['distribution.json','source_sha256.json','validation_report.json']:
            shutil.copyfile(PLAN/file,out/file)
    sources=['Tools/prepare_matched_gaussian.py','Tools/audit_matched_gaussian.py','Tools/check_matched_preprocessing.py','Tools/finalize_matched_gaussian.py','Assets/Scripts/ControlledSpatialDataset.cs','Assets/Scripts/MatchedGaussianBatch.cs','Assets/Editor/ControlledSpatialLauncher.cs','Assets/Scripts/VideoWhiskerRecorder.cs','Assets/Scripts/GuyotonRowAllowedExperiment.cs','Assets/Scripts/Whisker.cs','Assets/Scripts/WhiskerManager.cs','Assets/Scripts/WhiskerCollisionSegment.cs','Assets/Scripts/TrialManager.cs','Assets/Scenes/ShapeNetScene.unity']
    (PLAN/'final_source_sha256.json').write_text(json.dumps({p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources},indent=2))
    print('Final report and dataset metadata written.')

if __name__=='__main__':main()
