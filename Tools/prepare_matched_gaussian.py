"""Trajectory-derived matched design. No training, truncation or contact rejection."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from analyze_shared_contact_candidates import load_positions, NAMES

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'Data/MatchedGaussian_20261105_plan'
FIELDS = ['trial_id','split','split_index','condition','nominal_x','nominal_y','nominal_z','head_x','head_y','head_z','diameter']

def at(curve, fraction):
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve,axis=0),axis=1))]
    arc /= arc[-1]
    return np.array([np.interp(fraction,arc,curve[:,i]) for i in range(3)])

def geometry():
    curves = load_positions()
    candidates = []
    for frame in range(51):
        b,c = [curves[frame,NAMES.index(n)] for n in ['RB2','RC2']]
        for initial in [[.5,.4],[.7,.5]]:
            fit = least_squares(lambda t:(at(b,t[0])-at(c,t[1]))[[0,2]],initial,
                                bounds=([.1,.1],[.9,.9]),diff_step=1e-4,gtol=1e-12,ftol=1e-12,xtol=1e-12,max_nfev=300)
            if np.linalg.norm(fit.fun)<1e-7:
                candidates.append((max(abs(fit.x-.5)),frame,fit.x,at(b,fit.x[0]),at(c,fit.x[1])))
    _,frame,fractions,b,c = min(candidates,key=lambda x:x[0])
    x,z = ((b+c)/2)[[0,2]]
    sep = abs(b[1]-c[1]); sigma=sep/4
    row_points={}
    for row in 'ABCDE':
        indices=[i for i,n in enumerate(NAMES) if n[1]==row]
        pts=curves[frame,indices].reshape(-1,3)
        closest=pts[np.argmin(np.linalg.norm(pts[:,[0,2]]-[x,z],axis=1))]
        row_points[row]=closest.tolist()
    heights=[v[1] for v in row_points.values()]
    bounds=[min(heights)-sep/2,max(heights)+sep/2]
    return dict(reference_frame=frame,arc_fractions=fractions.tolist(),B2=[x,float(b[1]),z],C2=[x,float(c[1]),z],
                separation=sep,sigma=sigma,nominal_height_range=bounds,row_nearest_points=row_points,
                coordinate_definition='Unity head-local (source CSV x,z,y); +y vertical; x and z nominally fixed. Arc fractions measured from root by cumulative segment length.',
                reference_selection='Exact intersections of B2/C2 x-z projected source polylines at a common source pose; minimize maximum departure from 50% arc length among solved intersections.',
                sigma_assumption='One quarter of B2-C2 vertical centre separation; independent N(0,sigma^2) on all three head-local axes; no truncation or outcome rejection.',
                range_rule='Nearest source point to common vertical line in each of A-E rows at reference pose, then extend each end by half B2-C2 separation; not restricted to B2/C2 contact.',
                source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT/'Assets/Resources/whisking_data').glob('right_whiskers_frame_*.csv'))})

def write(path,groups,g,diameter):
    seen=set()
    with path.open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(FIELDS)
        for split,condition,count,seed,base in groups:
            rng=np.random.default_rng(seed)
            nominal=np.tile(g['B2'],(count,1)).astype(float)
            if condition=='uniform': nominal[:,1]=rng.uniform(*g['nominal_height_range'],count)
            else: nominal[:]=g[condition]
            actual=(nominal+rng.normal(0,g['sigma'],(count,3))).astype(np.float32)
            for i,(n,a) in enumerate(zip(nominal,actual)):
                key=tuple(a.tobytes())+(float(diameter),)
                assert key not in seen, 'Float32 configuration collision; no automatic resampling'
                seen.add(key)
                writer.writerow([base+i,split,i+1,condition,*n,*map(float,a),diameter])

def main():
    p=argparse.ArgumentParser();p.add_argument('--diameter',type=float);args=p.parse_args()
    if args.diameter is None:
        PLAN.mkdir(exist_ok=False);g=geometry()
        (PLAN/'geometry.json').write_text(json.dumps(g,indent=2))
        # Common random numbers across diameter candidates, independent of production.
        for diameter in [1.,1.5,2.,2.5,3.]:
            write(PLAN/f'pilot_d{diameter:g}.csv',[
                ('pilot','B2',200,1101,10000001),('pilot','C2',200,1102,10001001),
                ('pilot','uniform',500,1103,10002001)],g,diameter)
        print(json.dumps(g,indent=2))
    else:
        g=json.loads((PLAN/'geometry.json').read_text());d=args.diameter
        write(PLAN/'pretraining.csv', [('train','uniform',100000,2026110501,1),('holdout','uniform',5000,2026110502,1000001)],g,d)
        write(PLAN/'downstream.csv',[('downstream','B2',50,2026110503,2000001),('downstream','C2',50,2026110504,2000101)],g,d)
        (PLAN/'distribution.json').write_text(json.dumps(dict(**g,diameter=d,environment_seed=20261024,seeds=dict(train=2026110501,holdout=2026110502,B2=2026110503,C2=2026110504),acceptance_rule='Retain every draw in its original split, including no-contact and invisible controls; no Gaussian clipping or outcome rejection.',holdout='Independent continuous uniform nominal heights; exact nominal height disjointness checked before capture.',appearance='Single gray URP Lit primitive sphere; fixed environment seed; original camera and image pose 35; raw 51x30x2 tactile CSV.',evaluation='Preserve original Guyoton benchmark. Future evaluation must distinguish independent visual inference from tactile-conditioned inference.'),indent=2))

if __name__=='__main__': main()
