"""Active-state restriction of the frozen SIM-B contact EKF.

q/v and the pre-existing Gaussian spatial history remain active in every mode.
Fixed log parameters are conditioned constants, absent from covariance.
No Kalman-gain row suppression and no fixed-parameter cross-covariance.
"""
import copy,time
import numpy as np
from scipy.linalg import solve
from sim_b_model import ContactFilter,estimator_config

METHODS={'STATE_ONLY':(), 'K_ONLY':('K',), 'P_ONLY':('P',), 'KP_JOINT':('K','P')}


def independent_config(known,prior,contact,step=.25,memory=2.5):
    """No true K/P, truth band, reference, or future data is accepted here."""
    required=['L','EI','C','density_kg_m3','diameter_mm']
    physics={k:known['physics'][k] for k in required}
    physics.update(K=prior['K0'],P=prior['P0'])
    neutral=dict(physics=physics,prior_K_band_N_per_mm2=prior['K0'],initial_K_factor=1.,
        initial_P_N=prior['P0'],observer_EI_factor=1.,noise_sigma_per_m=known['noise_sigma_per_m'])
    parent=dict(numerics=dict(memory_step_mm=memory,filter_step_mm=step,load_time=contact['load_time']),
        priors=dict(blind_K0_N_per_mm2=prior['K0']),contact=dict(dc_mm=contact['dc_mm'],ell_mm=contact['ell_mm']))
    return estimator_config(neutral,parent,'BLIND_PRIOR',contact['kind'])


class ActiveContactFilter:
    def __init__(self,method,config):
        if method not in METHODS:raise ValueError(method)
        self.method=method;self.cfg=copy.deepcopy(config);self.base=ContactFilter(config=self.cfg)
        b=self.base;self.active=METHODS[method]
        self.full_indices={'K':b.ik,'P':b.ip}
        self.select=np.r_[np.arange(6),[self.full_indices[k] for k in self.active],np.arange(b.ic,b.nx)].astype(int)
        self.param_ids={k:6+j for j,k in enumerate(self.active)}
        self.history_start=6+len(self.active);self.nx=len(self.select);self.n=3;self.qs=slice(0,3);self.vs=slice(3,6)
        self.fixed_full=b.x.copy()
        self.x=b.x[self.select].copy();self.P=b.P[np.ix_(self.select,self.select)].copy()
        b.estimated=[self.full_indices[k] for k in self.active]
        self.H=b.H[:,self.select];self.Hq=b.Hq;self.R=b.R;self.p=b.p;self.beam=b.beam
        self.depth=None;self.stats=[];self.last_innovation=None;self.last_gain=None
    def lift(self,x):
        out=self.fixed_full.copy();out[self.select]=x;return out
    def parameters(self,x=None):
        a=self.lift(self.x if x is None else x)
        return {k:float(np.exp(a[i])) for k,i in self.full_indices.items()}
    def transition(self,x,d,travel,dt,sign=1.,jacobian=True):
        out=self.base.transition(self.lift(x),d,travel,dt,sign,jacobian)
        if not jacobian:return out[self.select]
        xn,J=out;return xn[self.select],J[np.ix_(self.select,self.select)]
    def commit(self,x,P,d):
        e=max(0.,d-self.cfg['contact']['dc_mm'])
        if e<=0:return x,P
        # Exact restriction of the archival linear knot commit operator.
        J=np.eye(self.nx)
        for i in np.flatnonzero(abs(self.base.lags-e)<1e-9):
            J[self.history_start+i,:]=0;J[self.history_start+i,:3]=self.beam.tip
        return J@x,J@P@J.T
    def process_covariance(self,travel,d):
        Q=self.base.process_covariance(travel,d)
        return Q[np.ix_(self.select,self.select)]
    def prediction(self,x,P,d,travel,dt,sign=1.):
        count=max(1,int(np.ceil(travel/self.base.integration_step-1e-10)))
        for j in range(count):
            end=d-travel+travel*(j+1)/count
            x,J=self.transition(x,end,travel/count,dt/count,sign)
            P=J@P@J.T+self.process_covariance(travel/count,end)
            x,P=self.commit(x,P,end)
        return x,P
    def constrain(self):
        hits=[]
        for key,i in self.param_ids.items():
            low,high=np.log(self.cfg['estimator'][key+'_bounds'])
            value=np.clip(self.x[i],low,high)
            if value!=self.x[i]:
                self.x[i]=value;self.P[i,:]=0;self.P[:,i]=0;self.P[i,i]=1e-8;hits.append(key)
        return hits
    def update(self,d,y,speed):
        start=time.perf_counter()
        if self.depth is None:
            if d>self.cfg['contact']['dc_mm']:raise ValueError('Initial observation after contact')
            self.x[:6]=0.;self.x[self.history_start:]=0.
        else:
            travel=d-self.depth
            if travel<=0:raise ValueError('Duplicate/nonmonotone observation')
            self.x,self.P=self.prediction(self.x,self.P,d,travel,travel/speed)
        innovation=np.asarray(y)-self.H@self.x
        V=self.H@self.P@self.H.T+self.R
        G=solve(V,self.H@self.P,assume_a='pos').T
        self.x+=G@innovation
        I=np.eye(self.nx)-G@self.H
        self.P=I@self.P@I.T+G@self.R@G.T
        hits=self.constrain();self.x,self.P=self.commit(self.x,self.P,d)
        self.P=(self.P+self.P.T)/2;self.depth=float(d)
        self.last_innovation=innovation.copy();self.last_gain=G.copy()
        pars=self.parameters()
        # Compact indices, not legacy full indices, determine active variance.
        variance={k:float(self.P[self.param_ids[k],self.param_ids[k]]) if k in self.param_ids else 0. for k in ('K','P')}
        covariance=float(self.P[self.param_ids['K'],self.param_ids['P']]) if len(self.active)==2 else 0.
        den=np.sqrt(max(variance['K']*variance['P'],0.))
        scale=max(1.,float(np.linalg.norm(self.P,ord=np.inf)))
        self.stats.append(dict(depth_mm=float(d),**pars,logK_variance=variance['K'],logP_variance=variance['P'],
            corr_logK_logP=covariance/den if den else None,parameter_covariance=covariance,
            NIS=float(innovation@solve(V,innovation,assume_a='pos')),bound_hits=len(hits),bound_parameters=';'.join(hits),
            covariance_min_scaled_eigenvalue=float(np.linalg.eigvalsh(self.P).min()/scale),
            covariance_symmetry_scaled=float(np.max(abs(self.P-self.P.T))/scale),state_dimension=self.nx,
            update_ms=(time.perf_counter()-start)*1000))
        return self.x[:3].copy()
    def forecast(self,horizon,speed):
        x=self.x.copy();P=self.P.copy();origin=float(self.depth)
        count=max(1,int(np.ceil(horizon/self.base.integration_step-1e-10)));travel=horizon/count
        for j in range(count):
            d=origin+(j+1)*travel
            x,P=self.prediction(x,P,d,travel,travel/speed)
            x,P=self.commit(x,P,d)
        return x[:3],P[:3,:3]
