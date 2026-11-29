"""SIM-B: E0 contact-gated FE and three-mode Joint K/P EKF, N-mm-s.

The copied legacy modules are immutable. No original project is imported.
Log states are log(K/(1 N/mm²)) and log(P/(1 N)). C is EXACT_KNOWN_C.
"""
from pathlib import Path
import sys, copy, time
import numpy as np
from scipy.linalg import solve

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'legacy/code'))
from physical_reference import PhysicalFE, action
from legacy_mechanics import History, modes
from study_filter import StudyFilter
from joint_filter import JointFilter
from run_experiment import filter_config, common_noise


def effective_depth(d, dc=0.):
    return max(0.,float(d)-float(dc))


def activation(e, kind='LINEAR', ell=5.):
    if ell<=0 or kind not in ('LINEAR','SMOOTHSTEP'): raise ValueError('contact definition')
    u=np.clip(np.asarray(e,dtype=float)/ell,0.,1.)
    return u if kind=='LINEAR' else 3*u*u-2*u*u*u


def gate(d, contact):
    return float(activation(effective_depth(d,contact['dc_mm']),contact['kind'],contact['ell_mm']))


def tissue_force(c,d,contact):
    return action(c,d)*c['physics']['P']*gate(d,contact)


def estimator_config(c, protocol, prior='BLIND_PRIOR', contact_kind='LINEAR'):
    conf=filter_config(c,3,memory=protocol['numerics']['memory_step_mm'],step=protocol['numerics']['filter_step_mm'])
    if prior=='BLIND_PRIOR': K0=protocol['priors']['blind_K0_N_per_mm2']
    elif prior=='ORACLE_BAND': K0=c['prior_K_band_N_per_mm2']*c['initial_K_factor']
    else: raise ValueError(prior)
    conf['estimator']['K0']=K0
    conf['physics']['K']=K0
    conf['contact']=dict(kind=contact_kind,dc_mm=protocol['contact']['dc_mm'],ell_mm=protocol['contact']['ell_mm'],load_time=protocol['numerics']['load_time'])
    return conf


class ContactFilter(StudyFilter):
    """Same EKF/Q/R as legacy; contact, free initial mean and history changed."""
    def __init__(self,stations=None,config=None):
        super().__init__('joint_KP',stations,config)
        self.contact=self.cfg['contact']
        # Unformed cut knots are zero placeholders, not uncertain measurements.
        self.P[self.ic:,:]=0.; self.P[:,self.ic:]=0.
        self.initial_q_logP_cov=self.P[self.qs,self.ip].copy()

    def tissue(self,d,previous_depth):
        return super().tissue(effective_depth(d,self.contact['dc_mm']),effective_depth(previous_depth,self.contact['dc_mm']))

    def new_knots(self,d,travel):
        e=effective_depth(d,self.contact['dc_mm'])
        previous=d-travel; ep=effective_depth(previous,self.contact['dc_mm'])
        if e<=0: return np.empty(0,dtype=int),np.empty(0)
        ids=np.flatnonzero((self.lags>ep+1e-10)&(self.lags<=e+1e-10))
        if ep==0: ids=np.r_[0,ids]  # birth of entry knot only AFTER contact
        fraction=np.clip((self.contact['dc_mm']+self.lags[ids]-previous)/travel,0,1)
        return ids,fraction

    def transition(self,x,d,travel,dt,sign=1.,jacobian=True):
        at=d if self.contact['load_time']=='right' else d-travel
        return JointFilter.transition(self,x,d,travel,dt,sign*gate(at,self.contact),jacobian)

    def commit(self,x,P,d):
        e=effective_depth(d,self.contact['dc_mm'])
        if e<=0: return x,P
        return JointFilter.commit(self,x,P,e)

    def update(self,d,y,speed=10.,sign=1.):
        start=time.perf_counter()
        if self.depth is None:
            if d>self.contact['dc_mm']: raise ValueError('First observation must be at/before contact')
            # Independent ideal free-beam initial state: no static P preload,
            # no derivative dq0/dlogP, no unformed cut-path commit.
            self.x[self.qs]=0.; self.x[self.vs]=0.; self.x[self.ic:]=0.
        else:
            travel=d-self.depth
            if travel<=0: raise ValueError('Observations consumed exactly once, strictly increasing d')
            self.x,self.P=self.prediction(self.x,self.P,d,travel,travel/speed,sign)
        innovation=np.asarray(y)-self.H@self.x
        V=self.H@self.P@self.H.T+self.R
        gain=solve(V,self.H@self.P,assume_a='pos').T
        self.x+=gain@innovation
        I=np.eye(self.nx)-gain@self.H
        self.P=I@self.P@I.T+gain@self.R@gain.T
        hits=self.constrain(); self.last_hit_indices=hits
        self.x,self.P=self.commit(self.x,self.P,d)
        self.P=(self.P+self.P.T)/2; self.depth=d
        K,P=np.exp(self.x[self.ik:self.ip+1])
        den=np.sqrt(max(self.P[self.ik,self.ik]*self.P[self.ip,self.ip],0.))
        scale=max(1.,float(np.linalg.norm(self.P,ord=np.inf)))
        self.stats.append(dict(depth_mm=float(d),K=float(K),P=float(P),NIS=float(innovation@solve(V,innovation,assume_a='pos')),
            logK_sd=float(np.sqrt(max(self.P[self.ik,self.ik],0.))),logP_sd=float(np.sqrt(max(self.P[self.ip,self.ip],0.))),
            corr_logK_logP=float(self.P[self.ik,self.ip]/den) if den else 0.,
            tip_sd_mm=float(np.sqrt(max(self.beam.tip@self.P[self.qs,self.qs]@self.beam.tip,0.))),
            bound_hits=len(hits),bound_indices=';'.join(map(str,hits)),
            covariance_min_scaled_eigenvalue=float(np.linalg.eigvalsh(self.P).min()/scale),
            covariance_symmetry_scaled=float(np.max(abs(self.P-self.P.T))/scale),
            update_ms=(time.perf_counter()-start)*1000))
        return self.x[self.qs].copy()


class ContactFE(PhysicalFE):
    """Independent Hermite spatial FE; contact domain e, right BE tip force."""
    def __init__(self,c,contact,elements=80):
        super().__init__(c,elements); self.contact_definition=contact

    def step(self,d,history,u=None,v=None,travel=.25):
        c=self.case; dt=travel/c['speed_mm_s']
        if c['quasistatic'] or c['convective']: raise ValueError('SIM-B scope is material-local dynamic FE')
        if u is None:
            if effective_depth(d,self.contact_definition['dc_mm'])>0: raise ValueError('Start before contact')
            self.last=dict(force_residual_N=0.,moment_residual_Nmm=0.,iterations=0,converged=True)
            return np.zeros(self.nd),np.zeros(self.nd)
        prev=u.copy(); v=np.zeros_like(u) if v is None else v
        at=d if self.contact_definition['load_time']=='right' else d-travel
        load=tissue_force(c,at,self.contact_definition)*self.tip
        quad=self.quadrature(effective_depth(d,self.contact_definition['dc_mm']),history)
        trial=prev.copy()
        for it in range(60):
            f,J,O,_=self.assemble(trial,quad)
            r=self.Kb@trial+f-load+self.M@(trial-prev-dt*v)/dt**2+c['physics']['C']*O@(trial-prev)/dt
            A=self.Kb+J+self.M/dt**2+c['physics']['C']*O/dt
            fr=float(np.max(abs(r[2::2]))); mr=float(np.max(abs(r[3::2])))
            if fr<=1e-8 and mr<=1e-8: break
            delta=np.zeros(self.nd)
            delta[self.free]=solve(A[np.ix_(self.free,self.free)],-r[self.free],assume_a='sym')
            # In the preregistered uniform, gap-free, non-hardening cases the
            # residual is affine. One Newton update is the full linear solve.
            trial+=delta
        else:
            self.last=dict(force_residual_N=fr,moment_residual_Nmm=mr,iterations=60,converged=False)
            raise RuntimeError(f'FE convergence {c["id"]} d={d}: {self.last}')
        self.last=dict(force_residual_N=fr,moment_residual_Nmm=mr,iterations=it,converged=True)
        return trial,(trial-prev)/dt


def generate_reference(c,contact,step=.25,elements=80,maximum=None):
    ref=ContactFE(c,contact,elements); history=History()
    end=c['maximum_depth_mm'] if maximum is None else maximum
    depths=np.arange(0,end+step/2,step); grid=np.linspace(0,ref.p.L,201)
    arrays={k:[] for k in ['state','x','y','direction','history_count','effective_depth','force']}
    convergence=[]; u=v=None; start=time.perf_counter()
    for d in depths:
        old_tip=0. if u is None else u[-2]
        u,v=ref.step(float(d),history,u,v,step)
        e=effective_depth(d,contact['dc_mm'])
        if e>0:
            if not history.z: history.append(0.,old_tip)
            history.append(e,u[-2])
        arrays['state'].append(u.copy()); arrays['x'].append(grid.copy()); arrays['y'].append(ref.evaluate(u,grid))
        arrays['direction'].append(float(np.arctan(ref.evaluate(u,np.array([ref.p.L]),1)[0])))
        arrays['history_count'].append(len(history.z)); arrays['effective_depth'].append(e)
        arrays['force'].append(tissue_force(c,float(d),contact))
        convergence.append(dict(depth_mm=float(d),**ref.last))
    result={k:np.asarray(v) for k,v in arrays.items()}
    result.update(depth=depths,grid=grid,history_z=np.asarray(history.z),history_y=np.asarray(history.y))
    return result,convergence,time.perf_counter()-start


def forecast_prefix(depth,observations,origin,conf,speed,horizon):
    """Deliberately has no reference/true-parameter/future-observation input."""
    f=ContactFilter(config=copy.deepcopy(conf))
    for d,y in zip(depth,observations):
        if d>origin+1e-10: break
        f.update(float(d),y,speed)
    if f.depth!=origin: raise ValueError('Origin observation missing')
    return f.forecast(horizon,speed)[0]
