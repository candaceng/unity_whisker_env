"""Read-only contract, contact, visibility, leakage and retained-observation audit."""
import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1]

def rows(path):
    with path.open(newline='') as f: return list(csv.DictReader(f))

def contact_report(root):
    metadata=rows(root/'trials.csv'); profiles={r['trial_id']:r for r in rows(root/'contacts_by_whisker.csv')}
    groups=defaultdict(list)
    for r in metadata: groups[(r['split'],r['condition'])].append(r)
    report={}
    for (split,condition), rr in groups.items():
        n=len(rr); masks=[]
        for r in rr:
            p=profiles[r['trial_id']]
            b=int(p['RB2_frames'])>0;c=int(p['RC2_frames'])>0
            other=any(int(v)>0 for k,v in p.items() if k not in ['trial_id','RB2_frames','RC2_frames'])
            masks.append([b,c,other,int(r['contact_rows'])==0,int(r['changed_gray_pixels'])>=3])
        a=np.array(masks)
        report[split+'/'+condition]=dict(n=n,B2_contact_rate=float(a[:,0].mean()),C2_contact_rate=float(a[:,1].mean()),
            other_whisker_contact_rate=float(a[:,2].mean()),no_contact_rate=float(a[:,3].mean()),visible_3pixel_rate=float(a[:,4].mean()),
            any_visible_pixel_rate=float(np.mean([int(r['changed_gray_pixels'])>0 for r in rr])),
            intended_contact_rate=float(a[:,0 if condition=='B2' else 1].mean()) if condition in ['B2','C2'] else None,
            alternate_contact_rate=float(a[:,1 if condition=='B2' else 0].mean()) if condition in ['B2','C2'] else None)
        report[split+'/'+condition]['row_contact_rates']={row:float(np.mean([any(int(value)>0 for key,value in profiles[r['trial_id']].items() if key.startswith('R'+row)) for r in rr])) for row in 'ABCDE'}
        report[split+'/'+condition]['centre_in_view_rate']=float(np.mean([0<=float(r['pixel_x'])<64 and 0<=float(r['pixel_y'])<64 and float(r['camera_depth'])>0 for r in rr]))
        report[split+'/'+condition]['changed_gray_pixels_min_median_max']=list(map(float,np.percentile([int(r['changed_gray_pixels']) for r in rr],[0,50,100])))
        report[split+'/'+condition]['camera_axis_depth_min_max']=[min(float(r['camera_depth']) for r in rr),max(float(r['camera_depth']) for r in rr)]
        if condition=='uniform':
            yy=np.array([float(r['nominal_y']) for r in rr]); edges=np.linspace(yy.min(),yy.max()+1e-8,11)
            report[split+'/'+condition]['height_bins']=[dict(low=float(lo),high=float(hi),n=int(((yy>=lo)&(yy<hi)).sum()),
                no_contact_rate=float(a[(yy>=lo)&(yy<hi),3].mean()),visible_rate=float(a[(yy>=lo)&(yy<hi),4].mean())) for lo,hi in zip(edges[:-1],edges[1:])]
    return report

def audit(roots, report_dir=None, x_bounds=None, expected_format=None, z_bounds=None, tally_contacts=False,
          training_counts=None, trial_groups=None):
    config={}; nominal=defaultdict(set); points=[]; labels=[]; contact={}; observations=[];distribution={}
    coverage=defaultdict(lambda: np.zeros((30,10), dtype=np.int64))
    for root in roots:
        assert (root/'dataset_complete.txt').exists()
        metadata=rows(root/'trials.csv'); contact[root.name]=contact_report(root)
        planned=rows(root/'capture_plan.csv')
        assert len(metadata)==len(planned)
        assert len({r['trial_id'] for r in metadata})==len(metadata)
        for captured,expected in zip(metadata,planned):
            assert all(captured[k]==value for k,value in expected.items())
        if root.name.startswith('Pretraining'):
            train_count=(training_counts or {}).get(root.name,100000)
            assert Counter(r['split'] for r in metadata)=={'train':train_count,'holdout':5000}
        else:
            assert Counter(r['condition'] for r in metadata)=={'B2':50,'C2':50}
        assert {float(r['diameter']) for r in metadata}=={2.5}
        assert {r['environment_seed'] for r in metadata}=={'20261024'}
        for r in metadata:
            if x_bounds is not None and r['split'] in ('train', 'holdout'):
                assert x_bounds[0] <= float(r['nominal_x']) <= x_bounds[1]
            else:
                assert abs(float(r['nominal_x'])-10.334594213409758)<1e-12
            if z_bounds is not None and r['split'] in ('train', 'holdout'):
                assert z_bounds[0] <= float(r['nominal_z']) <= z_bounds[1]
            else:
                assert abs(float(r['nominal_z'])+.6930484850364698)<1e-12
        if any(r['split']=='train' for r in metadata):
            train=[r['trial_id'] for r in metadata if r['split']=='train']
            for n in [1000,10000,100000,200000]:
                if len(train)<n:
                    continue
                assert (root/f'train_{n}.txt').read_text().splitlines()==train[:n]
        by_id={r['trial_id']:r for r in metadata};found=set()
        for split in sorted({r['split'] for r in metadata}):
            rr=[r for r in metadata if r['split']==split]
            offsets=np.array([[float(r['head_'+k])-float(r['nominal_'+k]) for k in 'xyz'] for r in rr])
            distribution[root.name+'/'+split]=dict(n=len(rr),jitter_mean=offsets.mean(0).tolist(),jitter_std=offsets.std(0).tolist(),
                jitter_min=offsets.min(0).tolist(),jitter_max=offsets.max(0).tolist(),jitter_correlation=np.corrcoef(offsets.T).tolist(),
                nominal_y_range=[min(float(r['nominal_y']) for r in rr),max(float(r['nominal_y']) for r in rr)])
        for r in metadata:
            key=tuple(np.float32(r[k]).tobytes() for k in ['world_x','world_y','world_z'])+(np.float32(r['diameter']).tobytes(),)
            assert key not in config, ('Exact configuration leakage',r,config.get(key))
            config[key]=root.name+'/'+r['trial_id'];points.append([float(r[k]) for k in ['head_x','head_y','head_z']]);labels.append(root.name+'/'+r['split'])
            nominal[r['split']].add(float(r['nominal_y']))
        for archive in sorted(root.glob('*/batch_*.zip')):
            print('Validating '+root.name+'/'+str(archive.relative_to(root)),flush=True)
            with zipfile.ZipFile(archive) as z:
                assert z.testzip() is None
                fmt=json.loads(z.read('dataset_format.json'))
                if expected_format is not None:
                    assert {k:v for k,v in fmt.items() if k!='trialsPerBatch'}==expected_format
                    assert len(z.infolist())==2*fmt['trialsPerBatch']+1
                    assert len(set(z.namelist()))==len(z.infolist())
                assert fmt['formatVersion']==2 and fmt['whiskerCount']==30 and fmt['sourceFrameCount']==51
                assert fmt['imageCaptureSourceFrame']==35 and fmt['imageWidth']==fmt['imageHeight']==64
                names=fmt['whiskerNames'];assert len(names)==len(set(names))==30
                assert names==[n.strip() for n in (ROOT/'Assets/Resources/param_name.csv').read_text().splitlines() if n.startswith('R')]
                ids=[n.split('/')[0][6:] for n in z.namelist() if n.endswith('/whiskers.csv')]
                assert len(ids)==fmt['trialsPerBatch']
                for tid in ids:
                    assert tid in by_id and tid not in found;found.add(tid)
                    raw=z.read('trial_'+tid+'/whiskers.csv');t=np.loadtxt(io.BytesIO(raw),delimiter=',',dtype=np.float32)
                    assert t.shape==(1530,2) and np.isfinite(t).all()
                    t=t.reshape(51,30,2);assert np.allclose(t[:,:,1],t[:,:1,1],atol=1e-5)
                    if tally_contacts and int(by_id[tid]['changed_gray_pixels'])>=3:
                        samples=t[:,:,0]
                        pose, whisker=np.where(samples>0)
                        bins=np.minimum(9,(samples[pose,whisker]*10).astype(int))
                        hits=np.zeros((30,10),dtype=bool)
                        hits[whisker,bins]=True
                        coverage[(root.name,by_id[tid]['split'])]+=hits
                        group=(trial_groups or {}).get(tid)
                        if group is not None:
                            coverage[(root.name,group)]+=hits
                    if expected_format is not None:
                        record = by_id[tid]
                        positive_contacts = int(np.count_nonzero(t[:, :, 0] > 0))
                        assert positive_contacts == int(record['contact_rows'])
                        assert int(record['no_contact_control']) == (positive_contacts == 0)
                        assert int(record['insufficient_visibility_control']) == (int(record['changed_gray_pixels']) < 3)
                    image=np.asarray(Image.open(io.BytesIO(z.read('trial_'+tid+'/frame_right_0000.png'))).convert('L'))
                    assert image.shape==(64,64)
                    # Mirrors preprocessing: grayscale image; frame-major -> whisker-major, no s masking.
                    tactile=np.ascontiguousarray(t.transpose(1,0,2));tactile[:,:,1]=(tactile[:,:,1]-15)/25
                    h=lambda b:hashlib.sha256(b).hexdigest()
                    observations.append([root.name,tid,by_id[tid]['split'],h(image.tobytes()),h(tactile.tobytes()),
                        h((image//4).tobytes()),h(np.rint(tactile/.01).astype(np.int32).tobytes())])
        assert found==set(by_id)
    assert not nominal['train']&nominal['holdout']
    tree=cKDTree(points);distance,index=tree.query(points,k=2);nearest=distance[:,1]
    dup={}
    for o in observations:
        o.extend([hashlib.sha256((o[3]+o[4]).encode()).hexdigest(),hashlib.sha256((o[5]+o[6]).encode()).hexdigest()])
    for title,col in [('exact_grayscale',3),('exact_tactile',4),('quantized_grayscale_step4',5),('quantized_tactile_step001',6),('exact_paired',7),('quantized_paired',8)]:
        groups=defaultdict(list)
        for o in observations:groups[o[col]].append(o[0]+'/'+o[1]+'/'+o[2])
        repeated=[v for v in groups.values() if len(v)>1]
        dup[title]=dict(groups=len(repeated),trials_in_groups=sum(map(len,repeated)),excess=sum(len(v)-1 for v in repeated),
                        cross_split_or_dataset_groups=sum(len(set('/'.join(s.split('/')[::2]) for s in v))>1 for v in repeated))
    rounded_nominal_overlap=len({np.float32(v).tobytes() for v in nominal['train']}&{np.float32(v).tobytes() for v in nominal['holdout']})
    report=dict(status='validated',counts=dict(Counter(labels)),exact_configuration_duplicates=0,train_holdout_nominal_overlap=0,
                nominal_precision='Nominal centres are float64 offline design values; Gaussian offsets are added before casting actual positions to float32 for Unity. Rounded nominal near-duplicates are retained and separately audited.',
                nominal_float32_rounded_train_holdout_overlap=rounded_nominal_overlap,
                nominal_distinct_counts={split:dict(float64=len(values),float32_rounded=len({np.float32(v).tobytes() for v in values})) for split,values in nominal.items()},
                contacts=contact,empirical_distributions=distribution,observation_duplicates=dup,near_configuration_definition='Euclidean head-local nearest neighbor <=0.1 sigma, across all production trials',
                nearest_configuration_distance_percentiles=dict(zip(['min','p1','p50','p99','max'],map(float,np.percentile(nearest,[0,1,50,99,100])))),
                nearest_within_point1sigma=int((nearest<=.094206755).sum()),
                near_observation_definition='Identical full arrays after grayscale floor-to-multiple-of-4 and tactile rounding to 0.01; operational bin audit, not exhaustive pairwise metric search.',
                retained_controls=True,all_observation_duplicates_retained=True,preprocessing='64x64 grayscale uint8; raw frame-major (51,30,2) -> (30,51,2); theta normalization (theta-15)/25; no contact channel masking.')
    if tally_contacts:
        report['joint_passing_tactile_coverage']={
            '/'.join(key): dict(whiskers_reached=int((hits.sum(1)>0).sum()),
                               whisker_names=names, bins_hit=int((hits>0).sum()),
                               bins_hit_in_at_least_five_trials=int((hits>=5).sum()),
                               trial_counts_per_whisker_contact_decile=hits.tolist())
            for key,hits in coverage.items()}
    plan=report_dir if report_dir is not None else ROOT/'Data/MatchedGaussian_20261105_plan'
    with (plan/'observation_hashes.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['dataset','trial_id','split','grayscale_sha256','tactile_sha256','gray_quantized_sha256','tactile_quantized_sha256','paired_sha256','paired_quantized_sha256']);w.writerows(observations)
    (plan/'validation_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('roots',nargs='+',type=Path);p.add_argument('--contacts-only',action='store_true');a=p.parse_args()
    if a.contacts_only: print(json.dumps({r.name:contact_report(r) for r in a.roots},indent=2))
    else:audit(a.roots)
