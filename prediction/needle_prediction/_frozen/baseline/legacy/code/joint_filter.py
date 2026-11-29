"""Joint state/parameter/cut-memory EKF, N-mm-s; each observation used once.

The spatial memory is part of the Gaussian state at fixed laboratory knots.
Only newly crossed knots are committed; old knots are never advected or blurred.
This is a finite-memory approximation to a delay system, not an EKF with a
known independent path. Covariance cross blocks are retained throughout.
"""
from pathlib import Path
import json
import time
import numpy as np
from scipy.linalg import solve
from numpy.polynomial.legendre import leggauss
from legacy_mechanics import Parameters, ModalBeam, modes, observation

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT/'config/study.json').read_text(encoding='utf-8'))


def linear_sample_matrix(grid, samples):
    """Piecewise-linear samples with endpoint extension; all lengths mm."""
    grid=np.asarray(grid); samples=np.clip(samples,grid[0],grid[-1])
    j=np.minimum(np.searchsorted(grid,samples,side='right')-1,len(grid)-2)
    f=(samples-grid[j])/(grid[j+1]-grid[j])
    A=np.zeros((len(samples),len(grid)))
    A[np.arange(len(samples)),j]=1-f
    A[np.arange(len(samples)),j+1]=f
    return A


class JointFilter:
    def __init__(self, method='joint_K', stations=None, config=None):
        self.cfg=CFG if config is None else config
        c=self.cfg['estimator']; ph=self.cfg['physics']; ob=self.cfg['observation']
        self.p=Parameters(**ph); self.n=c['modes']; self.method=method
        self.beam=ModalBeam(self.p,self.n)
        # No inherited arbitrary 2% structural damping is used here.
        self.qs=slice(0,self.n); self.vs=slice(self.n,2*self.n)
        self.ik=2*self.n; self.ip=self.ik+1; self.ic=self.ip+1
        self.lags=np.arange(0,self.p.L+c['memory_step_mm']/2,c['memory_step_mm'])
        # Historical name retained in numerical tests; these are LABORATORY
        # positions z, not moving lags. Unformed future knots are never sampled.
        self.m=len(self.lags); self.nx=self.ic+self.m
        self.x=np.zeros(self.nx); self.x[self.ik:self.ip+1]=np.log([c['K0'],c['P0']])
        self.P=np.zeros((self.nx,self.nx))
        self.P[self.qs,self.qs]=np.diag(np.array([.25,.1,.05,.03,.02,.01][:self.n])**2)
        self.P[self.vs,self.vs]=np.eye(self.n)*.1**2
        self.estimated=[]
        if method in ('joint_K','joint_KP'): self.estimated.append(self.ik)
        if method=='joint_KP': self.estimated.append(self.ip)
        for i,sd in [(self.ik,c['logK_initial_sd']),(self.ip,c['logP_initial_sd'])]:
            if i in self.estimated: self.P[i,i]=sd**2
        self.P[self.ic:,self.ic:]=np.eye(self.m)*.1**2
        r=ob['r_tip_mm'] if stations is None else stations
        self.Hq=observation(r,self.p.L,self.n,ob['width_mm'])
        self.H=np.zeros((len(r),self.nx)); self.H[:,:self.n]=self.Hq
        rho=ob['correlation']; sig=ob['sigma_per_m']
        self.R=sig**2*((1-rho)*np.eye(len(r))+rho*np.ones((len(r),len(r))))
        self.depth=None; self.stats=[]
        self._quad=leggauss(48)
        self._cache={}

    def tissue(self,d,previous_depth):
        # Integrate only formed knots and the previous posterior tip endpoint.
        key=(float(d),float(previous_depth))
        if key not in self._cache:
            if d<=0:
                O=np.zeros((self.n,self.n)); B=np.zeros((self.n,self.m)); bq=np.zeros(self.n)
            else:
                g,w=self._quad; st=self.p.L-d+(g+1)*d/2; wt=w*d/2
                W=modes(st,self.p.L,self.n)
                z=d-self.p.L+st
                k=min(int(np.floor(previous_depth/self.cfg['estimator']['memory_step_mm']+1e-10)),self.m-1)
                T=np.zeros((len(z),self.m)); a=np.zeros(len(z)); last=self.lags[k]
                if k>0:
                    T[:,:k+1]=linear_sample_matrix(self.lags[:k+1],np.minimum(z,last))
                else: T[:,0]=1.
                mask=z>last+1e-10
                fraction=np.clip((z[mask]-last)/max(previous_depth-last,1e-12),0,1)
                T[mask,:]=0; T[mask,k]=1-fraction; a[mask]=fraction
                O=W.T@(wt[:,None]*W); B=W.T@(wt[:,None]*T); bq=W.T@(wt*a)
            self._cache[key]=(O,B,bq)
        return self._cache[key]

    def new_knots(self,d,travel):
        previous=d-travel
        ids=np.flatnonzero((self.lags>previous+1e-10)&(self.lags<=d+1e-10))
        fractions=(self.lags[ids]-previous)/travel if travel>0 else np.empty(0)
        return ids,fractions

    def transition(self,x,d,travel,dt,sign=1.,jacobian=True):
        n=self.n; O,B,bq=self.tissue(d,d-travel)
        mem=x[self.ic:]; K,P=np.exp(x[self.ik:self.ip+1])
        A=self.beam.Kb+K*O; D=self.p.C*O
        T=self.beam.M+dt*D+dt*dt*A
        Ti=solve(T,np.eye(n),assume_a='pos')
        q=x[self.qs]; v=x[self.vs]
        Bq=np.outer(bq,self.beam.tip)
        vn=Ti@(self.beam.M@v+dt*(sign*P*self.beam.tip+K*B@mem-(A-K*Bq)@q))
        xn=x.copy(); xn[self.qs]=q+dt*vn; xn[self.vs]=vn
        knots,fractions=self.new_knots(d,travel)
        for i,fraction in zip(knots,fractions):
            xn[self.ic+i]=(1-fraction)*(self.beam.tip@q)+fraction*(self.beam.tip@xn[self.qs])
        if not jacobian: return xn
        J=np.eye(self.nx)
        J[self.qs,self.qs]=np.eye(n)-dt*dt*Ti@(A-K*Bq)
        J[self.qs,self.vs]=dt*Ti@self.beam.M
        J[self.vs,self.qs]=-dt*Ti@(A-K*Bq)
        J[self.vs,self.vs]=Ti@self.beam.M
        J[self.qs,self.ic:]=dt*dt*K*Ti@B
        J[self.vs,self.ic:]=dt*K*Ti@B
        vk=Ti@(dt*K*(B@mem+(Bq-O)@q)-dt*dt*K*O@vn)
        vp=Ti@(dt*sign*P*self.beam.tip)
        J[self.qs,self.ik]=dt*vk; J[self.vs,self.ik]=vk
        J[self.qs,self.ip]=dt*vp; J[self.vs,self.ip]=vp
        for i,fraction in zip(knots,fractions):
            J[self.ic+i,:]=fraction*(self.beam.tip@J[self.qs,:])
            J[self.ic+i,self.qs]+=(1-fraction)*self.beam.tip
        return xn,J

    def process_covariance(self,travel,d=None):
        c=self.cfg['estimator']; Q=np.zeros((self.nx,self.nx)); scale=max(travel,1e-9)
        if self.method!='fixed':
            Q[self.qs,self.qs]=np.diag(np.array(c['q_process_sd_mm'])**2)*scale
            Q[self.vs,self.vs]=np.diag(np.array(c['v_process_sd_mm_s'])**2)*scale
            # Path discretization discrepancy is distinct from posterior tip uncertainty.
            if c['memory_process_sd_mm']!=0:
                raise ValueError('Fixed historical knots have no random walk; uncertainty is propagated from posterior tips')
        for i,sd in [(self.ik,c['logK_process_sd']),(self.ip,c['logP_process_sd'])]:
            if i in self.estimated: Q[i,i]=sd**2*scale
        if d is not None:
            knots,fractions=self.new_knots(d,travel)
            E=np.eye(self.nx)
            for i,fraction in zip(knots,fractions):
                E[self.ic+i,:]=0; E[self.ic+i,self.qs]=fraction*self.beam.tip
            Q=E@Q@E.T
        return Q

    def prediction(self,x,P,d,travel,dt,sign=1.):
        xn,J=self.transition(x,d,travel,dt,sign)
        return xn,J@P@J.T+self.process_covariance(travel,d)

    def commit(self,x,P,d):
        # A knot at the current depth is the currently estimated tip.
        # and q-parameter-memory correlations instead of declaring it exact.
        J=np.eye(self.nx)
        idx=np.flatnonzero(abs(self.lags-d)<1e-9)
        for i in idx:
            J[self.ic+i,:]=0; J[self.ic+i,self.qs]=self.beam.tip
        return J@x, J@P@J.T

    def constrain(self):
        c=self.cfg['estimator']; hit=[]
        for i,bounds in [(self.ik,c['K_bounds']),(self.ip,c['P_bounds'])]:
            val=np.clip(self.x[i],*np.log(bounds))
            if val!=self.x[i]:
                self.x[i]=val; self.P[i,:]=0; self.P[:,i]=0
                self.P[i,i]=1e-8 if i in self.estimated else 0
                hit.append(i)
        return hit

    def update(self,d,y,speed=10.,sign=1.):
        t0=time.perf_counter(); travel=0 if self.depth is None else d-self.depth
        if self.depth is None:
            # Insertion starts from a known static free beam preload.
            K,P=np.exp(self.x[self.ik:self.ip+1])
            self.x[self.qs]=solve(self.beam.Kb,sign*P*self.beam.tip,assume_a='pos')
            self.x[self.ic:]=0; self.x[self.ic]=self.beam.tip@self.x[self.qs]
            # Initial prehistory depends on the same q and uncertain P.
            J0=np.eye(self.nx)
            J0[self.qs,self.ip]=self.x[self.qs]
            J0[self.ic:,:]=0
            J0[self.ic,self.qs]=self.beam.tip
            J0[self.ic,self.ip]=self.beam.tip@self.x[self.qs]
            self.P=J0@self.P@J0.T
            self.x,self.P=self.commit(self.x,self.P,d)
        else:
            self.x,self.P=self.prediction(self.x,self.P,d,travel,travel/speed,sign)
        innov=y-self.H@self.x; V=self.H@self.P@self.H.T+self.R
        nis=float(innov@solve(V,innov,assume_a='pos'))
        if self.method!='fixed':
            gain=solve(V,self.H@self.P,assume_a='pos').T
            self.x+=gain@innov
            I=np.eye(self.nx)-gain@self.H
            self.P=I@self.P@I.T+gain@self.R@gain.T
        hits=self.constrain(); self.x,self.P=self.commit(self.x,self.P,d)
        self.P=(self.P+self.P.T)/2; self.depth=d
        k,p=np.exp(self.x[self.ik:self.ip+1])
        cov=self.P[:self.ic,:self.ic]
        i=self.ik; corr_qK=[]
        for j in range(self.n):
            den=np.sqrt(max(cov[j,j]*cov[i,i],0)); corr_qK.append(cov[j,i]/den if den>0 else 0)
        den=np.sqrt(max(self.P[self.ik,self.ik]*self.P[self.ip,self.ip],0))
        stat={'depth_mm':d,'K':k,'P':p,'NIS':nis,'logK_sd':np.sqrt(self.P[self.ik,self.ik]),
              'logP_sd':np.sqrt(self.P[self.ip,self.ip]),'corr_logK_logP':self.P[self.ik,self.ip]/den if den>0 else 0.,
              'max_abs_corr_q_logK':max(abs(v) for v in corr_qK),
              'tip_sd_mm':np.sqrt(max(self.beam.tip@self.P[self.qs,self.qs]@self.beam.tip,0)),
              'bound_hits':len(hits),'update_ms':(time.perf_counter()-t0)*1000}
        self.stats.append(stat)
        return self.x[self.qs].copy()

    def forecast(self,horizon,speed=10.,sign=1.,future_sign=None):
        # Only current posterior, known model, measured speed, and explicitly
        # prescribed action schedule may enter this function. No truth object.
        x=self.x.copy(); P=self.P.copy(); d=self.depth
        for j in range(1,int(round(horizon))+1):
            sig=sign if future_sign is None else future_sign(d+j)
            # Parameters are held in the mean; their uncertainty and model
            # process variance are still propagated over future steps.
            x,P=self.prediction(x,P,d+j,1.,1./speed,sig)
            x,P=self.commit(x,P,d+j)
        q=x[self.qs]; Q=P[self.qs,self.qs]
        return q,Q


class JointUKF(JointFilter):
    """Full augmented UKF with the same process, observation, and path state.

    Batched conditional transitions avoid 103 separate Python solver calls.
    The linear measurement update is exact for the propagated Gaussian.
    """
    def __init__(self,method='joint_K',stations=None,config=None):
        super().__init__(method,stations,config)
        self.alpha=.5; self.beta=2.; self.kappa=0.; self.jitter_uses=0

    def transition_batch(self,points,d,travel,dt,sign):
        O,B,bq=self.tissue(d,d-travel)
        mem=points[:,self.ic:]; K,P=np.exp(points[:,self.ik:self.ip+1]).T
        A=self.beam.Kb[None,:,:]+K[:,None,None]*O
        T=self.beam.M[None,:,:]+dt*self.p.C*O+dt*dt*A
        q=points[:,self.qs]; v=points[:,self.vs]
        Bq=np.outer(bq,self.beam.tip)
        rhs=v@self.beam.M.T+dt*(sign*P[:,None]*self.beam.tip+K[:,None]*(mem@B.T+q@Bq.T)-np.einsum('bij,bj->bi',A,q))
        vn=np.linalg.solve(T,rhs[:,:,None])[:,:,0]
        out=points.copy(); out[:,self.qs]=q+dt*vn; out[:,self.vs]=vn
        knots,fractions=self.new_knots(d,travel)
        for i,fraction in zip(knots,fractions):
            out[:,self.ic+i]=(1-fraction)*(q@self.beam.tip)+fraction*(out[:,self.qs]@self.beam.tip)
        return out

    def prediction(self,x,P,d,travel,dt,sign=1.):
        count=self.nx; scale=self.alpha**2*(count+self.kappa)
        wm=np.full(2*count+1,1/(2*scale)); wc=wm.copy()
        wm[0]=1-count/scale; wc[0]=wm[0]+1-self.alpha**2+self.beta
        # Posterior path commit makes P positive semidefinite, not definite.
        # This 1e-12 diagonal regularization is only for sigma point factoring.
        jitter=1e-12
        for attempt in range(4):
            try:
                factor=np.linalg.cholesky(scale*(P+jitter*np.eye(count))); break
            except np.linalg.LinAlgError:
                jitter*=100; self.jitter_uses+=1
        else: raise RuntimeError('UKF covariance is not PSD within regularization tolerance')
        points=np.vstack([x,x+factor.T,x-factor.T])
        output=self.transition_batch(points,d,travel,dt,sign)
        xn=wm@output; delta=output-xn
        Pn=delta.T@(wc[:,None]*delta)+self.process_covariance(travel,d)
        return xn,(Pn+Pn.T)/2
