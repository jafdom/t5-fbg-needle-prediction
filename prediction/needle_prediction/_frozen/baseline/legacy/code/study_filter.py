"""GOAL3.2 interfaces: segmented quadrature, variable modes and causal substeps.

Own GOAL3.1 EKF is reused without modifying its source. Full laboratory path
covariance is retained. Configurable integration steps have physical units mm.
"""
import time
import numpy as np
from scipy.linalg import solve
from numpy.polynomial.legendre import leggauss
from joint_filter import JointFilter, linear_sample_matrix
from legacy_mechanics import modes

class StudyFilter(JointFilter):
    def __init__(self,method='joint_KP',stations=None,config=None):
        super().__init__(method,stations,config)
        self.integration_step=self.cfg['estimator'].get('integration_step_mm',.5)
        self.action_schedule=None
        self._small_quad=leggauss(6)

    def tissue(self,d,previous_depth):
        key=(float(d),float(previous_depth))
        if key in self._cache: return self._cache[key]
        if d<=0:
            result=(np.zeros((self.n,self.n)),np.zeros((self.n,self.m)),np.zeros(self.n))
        else:
            if d>self.p.L+1e-8: raise ValueError('insertion depth exceeds available material beam')
            k=min(int(np.floor(previous_depth/self.cfg['estimator']['memory_step_mm']+1e-10)),self.m-1)
            last=self.lags[k]
            edges=np.unique(np.r_[0.,self.lags[1:k+1],previous_depth,d])
            edges=edges[(edges>=0)&(edges<=d)]
            g,w=self._small_quad; a=edges[:-1]; h=np.diff(edges)
            z=(a[:,None]+(g+1)[None,:]*h[:,None]/2).ravel()
            wt=(w[None,:]*h[:,None]/2).ravel()
            W=modes(self.p.L-d+z,self.p.L,self.n)
            T=np.zeros((len(z),self.m)); b=np.zeros(len(z))
            if k>0: T[:,:k+1]=linear_sample_matrix(self.lags[:k+1],np.minimum(z,last))
            else: T[:,0]=1.
            mask=z>last+1e-10
            frac=np.clip((z[mask]-last)/max(previous_depth-last,1e-12),0,1)
            T[mask,:]=0; T[mask,k]=1-frac; b[mask]=frac
            result=(W.T@(wt[:,None]*W),W.T@(wt[:,None]*T),W.T@(wt*b))
        self._cache[key]=result
        return result

    def prediction(self,x,P,d,travel,dt,sign=1.):
        count=max(1,int(np.ceil(travel/self.integration_step-1e-10)))
        for j in range(count):
            end=d-travel+travel*(j+1)/count
            sig=sign if self.action_schedule is None else self.action_schedule(end-travel/count)
            x,P=super().prediction(x,P,end,travel/count,dt/count,sig)
            x,P=self.commit(x,P,end)
        return x,P

    def forecast(self,horizon,speed=10.,sign=1.,future_sign=None):
        x=self.x.copy(); P=self.P.copy(); d=float(self.depth)
        schedule=self.action_schedule
        try:
            # Predictor may receive prescribed actions, but no future tissue,
            # load magnitude, observation, reference path or reference shape.
            self.action_schedule=future_sign
            count=max(1,int(np.ceil(horizon/self.integration_step-1e-10)))
            travel=horizon/count
            for j in range(count):
                end=d+(j+1)*travel
                sig=sign if future_sign is None else future_sign(end-travel)
                x,P=self.prediction(x,P,end,travel,travel/speed,sig)
                x,P=self.commit(x,P,end)
        finally: self.action_schedule=schedule
        return x[self.qs],P[self.qs,self.qs]

class TwoStage(StudyFilter):
    """K-only sequential baseline; same information/physics, repeated datum.

    This baseline adapts the already audited two-stage method to n=3/4,
    variable geometry and common R. P remains fixed by definition. It is
    neither an augmented joint update nor a literal prior publication code.
    """
    def __init__(self,stations=None,config=None,parameters='K'):
        super().__init__('joint_KP' if parameters=='KP' else 'joint_K',stations,config)
        self.param_ids=[self.ik,self.ip] if parameters=='KP' else [self.ik]
        sd=[self.cfg['estimator']['logK_initial_sd'],self.cfg['estimator']['logP_initial_sd']][:len(self.param_ids)]
        self.T=np.diag(np.array(sd)**2)

    def propagate_mean_sensitivity(self,d,travel,dt,sign):
        x=self.x.copy(); J=np.eye(self.nx)
        count=max(1,int(np.ceil(travel/self.integration_step-1e-10)))
        for j in range(count):
            end=d-travel+travel*(j+1)/count
            sig=sign if self.action_schedule is None else self.action_schedule(end-travel/count)
            x,F=self.transition(x,end,travel/count,dt/count,sig)
            J=F@J
        return x,J

    def update(self,d,y,speed=10.,sign=1.):
        start=time.perf_counter()
        if self.depth is None:
            q=super().update(d,y,speed,sign); self.P*=0; return q
        travel=d-self.depth
        prior,J=self.propagate_mean_sensitivity(d,travel,travel/speed,sign)
        sensitivity=self.H@J[:,self.param_ids]
        V=self.R+np.eye(len(y))*.008**2
        psd=np.array([self.cfg['estimator']['logK_process_sd'],self.cfg['estimator']['logP_process_sd']][:len(self.param_ids)])
        T=self.T+np.diag(psd**2)*travel
        gain=solve(V+sensitivity@T@sensitivity.T,sensitivity@T,assume_a='pos').T
        self.x[self.param_ids]+=np.clip(gain@(y-self.H@prior),-.2,.2)
        hits=self.constrain()
        A=np.eye(len(self.param_ids))-gain@sensitivity; self.T=A@T@A.T+gain@V@gain.T
        prior,_=self.propagate_mean_sensitivity(d,travel,travel/speed,sign)
        Q=np.diag(np.array([.25,.10,.05,.03,.02,.01][:self.n])**2)
        g=solve(self.Hq@Q@self.Hq.T+self.R,self.Hq@Q,assume_a='pos').T
        prior[self.qs]+=g@(y-self.Hq@prior[self.qs])
        self.x=prior; self.P*=0; self.P[self.qs,self.qs]=Q; self.P[np.ix_(self.param_ids,self.param_ids)]=self.T
        self.x,self.P=self.commit(self.x,self.P,d); self.depth=d
        self.stats.append({'depth_mm':d,'K':float(np.exp(self.x[self.ik])),'P':float(np.exp(self.x[self.ip])),
          'NIS':np.nan,'logK_sd':float(np.sqrt(self.T[0,0])),'logP_sd':float(np.sqrt(self.T[1,1])) if len(self.param_ids)>1 else 0.,'corr_logK_logP':0.,'max_abs_corr_q_logK':0.,
          'tip_sd_mm':float(np.sqrt(self.beam.tip@Q@self.beam.tip)),
          'bound_hits':len(hits),'update_ms':(time.perf_counter()-start)*1000})
        return self.x[self.qs].copy()
