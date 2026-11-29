"""Whole-trajectory development/validation/locked physical tests.

No future truth is passed to forecasts. Each case is persisted separately,
with dependencies; changing frozen algorithms invalidates rather than mixes
results. Physical trajectory, not row or noise seed, is the inferential unit.
"""
from pathlib import Path
import argparse,csv,hashlib,itertools,json,time,copy
import numpy as np
from scipy.linalg import solve
from legacy_mechanics import modes,observation
from joint_filter import CFG
from study_filter import StudyFilter,TwoStage
from physical_reference import cache,observe,action
ROOT=Path(__file__).resolve().parents[1]
METHODS=['fixed','state','two_stage_K','two_stage_KP','joint_KP']
DESIGNS=['E3_M3','E3_M4','N4_M3','N4_M4','O4_M4','D5_M4']
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write_csv(path,rows):
    if not rows: return
    with path.open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def read_cases(): return json.loads((ROOT/'config/physical_splits.json').read_text(encoding='utf-8'))['cases']

def make_layouts():
    target=ROOT/'config/designs.json'
    if target.exists(): return json.loads(target.read_text(encoding='utf-8'))
    L=210.; grid=np.linspace(0,L,201); options=[]
    for r in itertools.combinations(np.arange(20.,171.,10.),4):
        if r[0]>30 or min(np.diff(r))<20: continue
        scores=[]
        for n in (3,4):
            H=observation(r,L,n,5.); R=.02**2*(.75*np.eye(4)+.25*np.ones((4,4)))
            F=H.T@solve(R,H,assume_a='pos')
            if np.linalg.cond(F)>1e12: scores.append(np.inf); continue
            Q=np.linalg.inv(F); W=modes(grid,L,n); tip=modes(L,L,n)
            scores.append(float(np.trace((W.T@W/len(W)+.5*np.outer(tip,tip))@Q)))
        options.append((max(scores),list(r),scores))
    best=min(options,key=lambda x:x[0])
    layouts={'existing3':{'r_tip_mm':[72.5,112.5,152.5],'type':'existing_candidate_unconfirmed'},
             'nested4':{'r_tip_mm':[20.,72.5,112.5,152.5],'type':'additional_station_on_existing_material_positions'},
             'optimized4':{'fractions_tip':(np.array(best[1])/L).tolist(),'r_at_L210_mm':best[1],'type':'new_needle_family_geometric_design'},
             'distributed5':{'fractions_tip':(np.array([20.,55.,90.,125.,165.])/L).tolist(),'type':'new_needle_family'},
             'literature_2021_3':{'r_tip_mm':[11.,26.,70.],'type':'published_layout_compare_only'},
             'literature_2013_4':{'r_tip_mm':[18.,48.,78.,108.],'type':'published_layout_compare_only'},
             'literature_2022_4':{'r_tip_mm':[10.,30.,65.,100.],'type':'published_layout_compare_only'}}
    result={'criterion':'minimax over n=3,4 of whole-shape variance plus half tip variance; only known L, H, assumed R; no reference results',
            'nominal_length_mm':L,'optimum_scores_n3_n4_mm2':best[2],'layouts':layouts,'designs':DESIGNS,
            'manufacturing_constraints_assumed':{'tip_grating_edge_min_mm':10.,'clamp_grating_edge_min_mm':30.,'center_spacing_min_mm':20.}}
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result
def station_positions(layout,L):
    return np.array(layout['r_tip_mm']) if 'r_tip_mm' in layout else L*np.array(layout['fractions_tip'])
def design_info(design,c):
    key={'E3':'existing3','N4':'nested4','O4':'optimized4','D5':'distributed5'}.get(design.split('_')[0],design.rsplit('_M',1)[0])
    n=int(design.rsplit('_M',1)[1]); r=station_positions(make_layouts()['layouts'][key],c['physics']['L'])
    return n,r
def filter_config(c,n,memory=2.5,step=.5):
    conf=copy.deepcopy(CFG); ph=conf['physics']; ph.update(c['physics'])
    Kprior=c.get('prior_K_band_N_per_mm2',.0006)
    ph['EI']*=c['observer_EI_factor']; ph['K']=Kprior; ph['P']=c['initial_P_N']
    est=conf['estimator']; est.update(modes=n,K0=Kprior*c['initial_K_factor'],P0=c['initial_P_N'],memory_step_mm=memory,integration_step_mm=step,
                                     K_bounds=[.00003,.5],P_bounds=[.0005,.05])
    # Extend the same displacement/velocity spectral prior, independent of
    # test outcomes; lower amplitude prior for higher bending frequencies.
    est['q_process_sd_mm']=[.025,.01,.005,.003,.002,.001][:n]
    est['v_process_sd_mm_s']=[.08,.03,.015,.009,.006,.003][:n]
    conf['observation']['sigma_per_m']=c['noise_sigma_per_m']
    return conf
def common_noise(c,r,count,seed):
    rho=.25; sig=c['noise_sigma_per_m']
    shared=np.random.default_rng(seed+700000).normal(size=count)
    cols=[]
    for pos in r:
        # Same physical station has the same random realization under every
        # method, order, and nested layout. Different needle length is a new case.
        prng=np.random.default_rng(seed+int(round(pos*1000))*10000)
        cols.append(sig*(np.sqrt(rho)*shared+np.sqrt(1-rho)*prng.normal(size=count)))
    return np.column_stack(cols)

def run_one(c,truth,design,method,seed,memory=2.5,step=.5,save_posterior=False):
    n,r=design_info(design,c); conf=filter_config(c,n,memory,step)
    f=TwoStage(r,conf,parameters='KP' if method=='two_stage_KP' else 'K') if method.startswith('two_stage') else StudyFilter(method,r,conf)
    schedule=lambda d: action(c,d)
    f.action_schedule=schedule
    ds=truth['depth']; idx=np.flatnonzero(np.isclose(ds,np.round(ds),atol=1e-8))
    sampled={k:(v[idx] if len(np.shape(v)) and len(v)==len(ds) else v) for k,v in truth.items()}
    clean=observe(c,sampled,r); y=clean+common_noise(c,r,len(idx),seed)
    y+=c['sensor_bias_per_m']*np.linspace(-.5,1,len(r))
    if c['outlier']: y[::23,0]+=.3
    grid=truth['grid']; W=modes(grid,f.p.L,n); W1=modes(grid,f.p.L,n,1)
    origins=np.arange(30.,c['maximum_depth_mm']-20+1e-8,20.)
    # Repeated origin/seed records are clustered by complete case in analysis.
    rows=[]; estimates=[]; posterior=[]
    for i,d in enumerate(sampled['depth']):
        q=f.update(float(d),y[i],c['speed_mm_s'],action(c,max(0,d-1)))
        err=W@q-sampled['y'][i]
        row={'case':c['id'],'split':c['split'],'tissue':c['tissue'],'reference':c['reference'],'design':design,'method':method,'seed':seed,
             **f.stats[-1],'current_shape_rmse_mm':float(np.sqrt(np.mean(err**2))),
             'current_tip_xy_error_mm':float(np.hypot(err[-1],grid[-1]-sampled['x'][i,-1])),
             'curvature_rmse_per_m':float(np.sqrt(np.mean((f.Hq@q-clean[i])**2)))}
        estimates.append(row)
        if not np.any(np.isclose(d,origins)): continue
        if save_posterior: posterior.append((d,f.x.copy(),f.P.copy(),y[i].copy()))
        for h in (5.,10.,20.):
            j=int(round((d+h-ds[0])/(ds[1]-ds[0])))
            t0=time.perf_counter(); qf,Q=f.forecast(h,c['speed_mm_s'],action(c,d),schedule)
            ms=(time.perf_counter()-t0)*1000; yp=W@qf
            dy=yp-truth['y'][j]; dx=grid-truth['x'][j]
            sd=float(np.sqrt(max(f.beam.tip@Q@f.beam.tip,0)))
            rows.append({'case':c['id'],'split':c['split'],'tissue':c['tissue'],'reference':c['reference'],'design':design,'method':method,'seed':seed,
              'origin_mm':float(d),'horizon_mm':h,'signed_tip_y_error_mm':float(dy[-1]),'tip_xy_error_mm':float(np.hypot(dx[-1],dy[-1])),
              'shape_xy_rmse_mm':float(np.sqrt(np.mean(dx*dx+dy*dy))),
              'direction_error_deg':float(abs(np.arctan(W1[-1]@qf)-truth['direction'][j])*180/np.pi),
              'predicted_tip_sd_mm':sd,'forecast_ms':ms,'future_tissue_and_force_unknown':True})
    return rows,estimates,posterior

def dependencies(c,designs,methods,seeds):
    return {'case':c,'designs':designs,'methods':methods,'seeds':seeds,
      'source':{f:sha(ROOT/'code'/f) for f in ['run_experiment.py','study_filter.py','joint_filter.py','legacy_mechanics.py','physical_reference.py']},
      'config':{f:sha(ROOT/'config'/f) for f in ['study.json','designs.json','physical_splits.json']}}
def freeze_check(split):
    if split in ['test','stress']:
        p=ROOT/'config/frozen_protocol.json'
        if not p.exists(): raise RuntimeError('Locked test requires config/frozen_protocol.json after validation')
        freeze=json.loads(p.read_text(encoding='utf-8'))
        for rel,digest in freeze['hashes'].items():
            if sha(ROOT/rel)!=digest: raise RuntimeError('Frozen input changed: '+rel)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--split',choices=['development','validation','test','stress'],default='development')
    ap.add_argument('--cases',nargs='*'); ap.add_argument('--designs',nargs='*',default=DESIGNS); ap.add_argument('--methods',nargs='*',default=METHODS)
    ap.add_argument('--smoke',action='store_true'); args=ap.parse_args(); make_layouts(); freeze_check(args.split)
    folder=ROOT/'data'/args.split; folder.mkdir(exist_ok=True)
    cases=[c for c in read_cases() if c['split']==args.split and (not args.cases or c['id'] in args.cases)]
    if args.smoke: cases=cases[:1]
    for c in cases:
        seeds=c['noise_seeds'][:1] if args.smoke else c['noise_seeds']
        key=c['id']+('_smoke' if args.smoke else '')
        meta=folder/(key+'.json'); fp=dependencies(c,args.designs,args.methods,seeds)
        if meta.exists():
            prev=json.loads(meta.read_text(encoding='utf-8'))
            if prev['dependencies']!=fp: raise RuntimeError('Existing case results stale: '+key)
            for kind in ['forecasts','estimates']:
                if sha(folder/(key+'_'+kind+'.csv'))!=prev['sha256'][kind]: raise RuntimeError('Result changed '+key)
            print(key+' completed cache verified',flush=True); continue
        truth=cache(c); rows=[]; states=[]; t0=time.perf_counter()
        for design in args.designs:
            for seed in seeds:
                for method in args.methods:
                    rr,ss,_=run_one(c,truth,design,method,seed)
                    rows+=rr; states+=ss
            print(f'{key} {design} done ({time.perf_counter()-t0:.1f}s)',flush=True)
        write_csv(folder/(key+'_forecasts.csv'),rows); write_csv(folder/(key+'_estimates.csv'),states)
        meta.write_text(json.dumps({'dependencies':fp,'elapsed_s':time.perf_counter()-t0,'forecast_rows':len(rows),'estimate_rows':len(states),
          'sha256':{kind:sha(folder/(key+'_'+kind+'.csv')) for kind in ['forecasts','estimates']}},ensure_ascii=False,indent=2),encoding='utf-8')
        print(f'{key}: {len(rows)} forecasts, {len(states)} updates saved',flush=True)
if __name__=='__main__': main()
