"""Independent spatial FE and planar rod references for arbitrary cases.

FE does not use the estimator modal coordinates. Quadrature is split at
element edges, formed history knots, entry and sharp tissue interfaces.
All forcing/geometry is synthetic. N, mm, s; curvature output 1/m.
"""
from pathlib import Path
import json, hashlib, time
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import solve
from scipy.special import expit
from scipy.optimize import minimize
from legacy_mechanics import Parameters,HermiteReference,AngleRodReference,History,hermite
ROOT=Path(__file__).resolve().parents[1]

def action(c,d): return -1. if c['flip_depth_mm'] is not None and d>=c['flip_depth_mm'] else 1.
def force(c,d):
    factor=1.
    if c['force_mode']=='drift': factor+=c['force_gain']*d/c['maximum_depth_mm']
    if c['force_mode']=='jump' and d>=c['force_jump_depth_mm']: factor+=c['force_gain']
    return c['physics']['P']*factor*action(c,d)
def stiffness(c,z,derivative=False):
    K=c['physics']['K']; z=np.asarray(z); kind=c['tissue']; gain=c['layer_ratio']-1
    if kind=='smooth':
        f=expit((z-c['layer_z_mm'])/c['layer_width_mm'])
        return K*gain*f*(1-f)/c['layer_width_mm'] if derivative else K*(1+gain*f)
    if kind=='step':
        if derivative: raise ValueError('sharp layer shape derivative undefined; use FE')
        return K*np.where(z>=c['layer_z_mm'],c['layer_ratio'],1.)
    return np.zeros_like(z) if derivative else np.full_like(z,K)
def contact(u,gap,hard):
    a=np.maximum(np.abs(u)-gap,0.)
    return a*a/2+hard*a**4/4, np.sign(u)*(a+hard*a**3), (a>0)*(1+3*hard*a*a) if gap>0 else 1+3*hard*u*u

class PhysicalFE(HermiteReference):
    def __init__(self,c,elements=80):
        super().__init__(Parameters(**c['physics']),elements); self.case=c; self.quad=leggauss(5); self.last={}
    def quadrature(self,d,history):
        a=max(0.,self.p.L-d)
        extra=self.p.L-d+np.asarray(history.z)
        edges=np.r_[np.linspace(0,self.p.L,self.N+1),a,extra,self.p.L-d+self.case['layer_z_mm']]
        edges=np.unique(np.clip(edges,a,self.p.L)); h=np.diff(edges); keep=h>1e-12
        left=edges[:-1][keep]; h=h[keep]
        g,w=self.quad
        s=(left[:,None]+(g+1)*h[:,None]/2).ravel(); wt=(h[:,None]*w/2).ravel()
        e=np.minimum((s/self.h).astype(int),self.N-1); ids=2*e[:,None]+np.arange(4)
        H=hermite((s-e*self.h)/self.h,self.h)
        H1=hermite((s-e*self.h)/self.h,self.h,1)
        z=d-self.p.L+s
        return ids,H,H1,wt,stiffness(self.case,z),history.sample(z)
    def assemble(self,u,quad):
        ids,H,H1,wt,K,path=quad
        disp=np.sum(H*u[ids],axis=1)-path
        _,grad,tangent=contact(disp,self.case['gap_mm'],self.case['hardening_per_mm2'])
        f=np.zeros(self.nd); J=np.zeros((self.nd,self.nd)); O=J.copy(); Z=J.copy()
        np.add.at(f,ids,H*(wt*K*grad)[:,None])
        indices=(ids[:,:,None],ids[:,None,:])
        HH=H[:,:,None]*H[:,None,:]
        np.add.at(J,indices,HH*(wt*K*tangent)[:,None,None])
        np.add.at(O,indices,HH*wt[:,None,None])
        np.add.at(Z,indices,H[:,:,None]*H1[:,None,:]*wt[:,None,None])
        return f,J,O,Z
    def step(self,d,history,u=None,v=None,travel=.5):
        c=self.case; dynamic=not c['quasistatic']; dt=travel/c['speed_mm_s']
        if u is None:
            out=np.zeros(self.nd); out[self.free]=solve(self.Kb[np.ix_(self.free,self.free)],force(c,0)*self.tip[self.free],assume_a='pos')
            residual=self.Kb@out-force(c,0)*self.tip
            self.last={'force_residual_N':float(np.max(abs(residual[2::2]))),'moment_residual_Nmm':float(np.max(abs(residual[3::2]))),'iterations':0,'converged':True}
            return out,np.zeros(self.nd)
        prev=u.copy(); v=np.zeros_like(u) if v is None else v; trial=prev.copy()
        load=force(c,d-travel if dynamic else d)*self.tip
        quad=self.quadrature(d,history)
        def residual(x,need_jac=False):
            f,J,O,Z=self.assemble(x,quad); r=self.Kb@x+f-load; A=self.Kb+J
            if dynamic:
                r+=self.M@(x-prev-dt*v)/dt**2+c['physics']['C']*O@(x-prev)/dt
                A+=self.M/dt**2+c['physics']['C']*O/dt
                if c['convective']:
                    r-=c['physics']['C']*c['speed_mm_s']*Z@x
                    A-=c['physics']['C']*c['speed_mm_s']*Z
            return r,A
        for it in range(60):
            r,A=residual(trial)
            fr=float(np.max(np.abs(r[2::2]))); mr=float(np.max(np.abs(r[3::2])))
            if fr<=1e-8 and mr<=1e-8: break
            delta=np.zeros(self.nd)
            delta[self.free]=solve(A[np.ix_(self.free,self.free)],-r[self.free],assume_a='gen' if c['convective'] else 'sym')
            lam=1.
            for _ in range(18):
                candidate=trial+lam*delta
                rn,_=residual(candidate)
                if np.linalg.norm(rn[self.free])<np.linalg.norm(r[self.free]): break
                lam*=.5
            trial=candidate
        else: raise RuntimeError(f'FE not converged: {c["id"]}, d={d}, force={fr}, moment={mr}')
        self.last={'force_residual_N':fr,'moment_residual_Nmm':mr,'iterations':it,'converged':True}
        return trial,(trial-prev)/dt if dynamic else np.zeros_like(v)

class PhysicalRod(AngleRodReference):
    def __init__(self,c,segments=160):
        super().__init__(Parameters(**c['physics']),segments); self.case=c
    def objective(self,a_free,d,history):
        a=np.r_[0.,a_free]; x,y=self.coordinates(a); z=d-self.p.L+x
        K=stiffness(self.case,z); Kp=stiffness(self.case,z,True)
        path=history.sample(z); cp=np.zeros_like(z)
        if len(history.z)>1:
            zz=np.asarray(history.z); yy=np.asarray(history.y)
            idx=np.clip(np.searchsorted(zz,z)-1,0,len(zz)-2)
            cp=(yy[idx+1]-yy[idx])/(zz[idx+1]-zz[idx]); cp[(z<zz[0])|(z>zz[-1])]=0
        wt=np.full(self.N+1,self.h); wt[[0,-1]]=self.h/2
        cut=np.clip(z/self.h+.5,0,1); dc=((z>-self.h/2)&(z<self.h/2))/self.h
        if d<=0: cut*=0; dc*=0
        phi,g,_=contact(y-path,self.case['gap_mm'],self.case['hardening_per_mm2'])
        P=force(self.case,d)
        energy=self.p.EI/(2*self.h)*np.sum(np.diff(a)**2)+np.sum(wt*cut*K*phi)-P*y[-1]
        fy=wt*cut*K*g; fy[-1]-=P
        fx=wt*((dc*K+cut*Kp)*phi-cut*K*g*cp)
        gy=np.cumsum(fy[:0:-1])[::-1]; gx=np.cumsum(fx[:0:-1])[::-1]
        mid=(a[:-1]+a[1:])/2; gs=self.h*(np.cos(mid)*gy-np.sin(mid)*gx)
        grad=np.zeros(self.N+1); grad[:-1]+=gs/2; grad[1:]+=gs/2
        diff=np.diff(a); grad[:-1]-=self.p.EI/self.h*diff; grad[1:]+=self.p.EI/self.h*diff
        return energy,grad[1:]
    def step(self,d,history,a=None):
        a=np.zeros(self.N+1) if a is None else a
        r=minimize(self.objective,a[1:],args=(d,history),jac=True,method='L-BFGS-B',options={'maxiter':2600,'ftol':1e-14,'gtol':2e-7,'maxls':50,'maxcor':25})
        err=float(np.max(abs(r.jac)))
        if err>1e-4: raise RuntimeError(f'Rod did not converge {self.case["id"]}, depth {d}, gradient {err}, {r.message}')
        return np.r_[0,r.x],{'force_residual_N':np.nan,'moment_residual_Nmm':np.nan,'gradient_Nmm':err,'iterations':r.nit,'converged':True}

def generate(c,step=.5,elements=80,segments=160):
    rod=c['reference']=='rod'; ref=PhysicalRod(c,segments) if rod else PhysicalFE(c,elements)
    hist=History(); grid=np.linspace(0,ref.p.L,201)
    depths=np.arange(0,c['maximum_depth_mm']+step/2,step)
    xs=[]; ys=[]; states=[]; angles=[]; conv=[]; u=v=a=None
    t0=time.perf_counter()
    for d in depths:
        if rod:
            a,last=ref.step(d,hist,a); x,y=ref.coordinates(a); ss=np.linspace(0,ref.p.L,ref.N+1)
            x=np.interp(grid,ss,x); y=np.interp(grid,ss,y); angle=a[-1]; state=a.copy()
            hist.append(d-ref.p.L+x[-1],y[-1])
        else:
            u,v=ref.step(d,hist,u,v,step); x=grid.copy(); y=ref.evaluate(u,grid)
            angle=float(np.arctan(ref.evaluate(u,np.array([ref.p.L]),1)[0])); state=u.copy(); last=ref.last
            hist.append(d,u[-2])
        conv.append({'depth_mm':float(d),**last}); xs.append(x); ys.append(y); states.append(state); angles.append(angle)
    return {'depth':depths,'grid':grid,'x':np.asarray(xs),'y':np.asarray(ys),'state':np.asarray(states),'direction':np.asarray(angles)},conv,time.perf_counter()-t0

def fingerprint(c,step,elements,segments):
    files=['physical_reference.py','legacy_mechanics.py']
    return {'case':c,'step_mm':step,'elements':elements,'segments':segments,'source':{x:hashlib.sha256((ROOT/'code'/x).read_bytes()).hexdigest() for x in files}}
def cache(c,step=.5,elements=80,segments=160,tag=''):
    folder=ROOT/'data/references'; folder.mkdir(exist_ok=True)
    name=c['id']+tag; path=folder/(name+'.npz'); meta=folder/(name+'.json')
    fp=fingerprint(c,step,elements,segments)
    if path.exists():
        old=json.loads(meta.read_text(encoding='utf-8'))
        if old['fingerprint']!=fp or old['sha256']!=hashlib.sha256(path.read_bytes()).hexdigest(): raise RuntimeError('Reference cache changed: '+name)
        with np.load(path) as z: return {k:z[k] for k in z.files}
    truth,convergence,elapsed=generate(c,step,elements,segments)
    np.savez_compressed(path,**truth)
    meta.write_text(json.dumps({'classification':'SYNTHETIC_INDEPENDENT_REFERENCE_NOT_EXPERIMENTAL_TRUTH','fingerprint':fp,'elapsed_s':elapsed,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'convergence':convergence},ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'{name} reference saved {elapsed:.1f}s',flush=True)
    return truth
def observe(c,truth,r,width=5.):
    if c['reference']=='rod': ref=PhysicalRod(c,truth['state'].shape[1]-1)
    else: ref=PhysicalFE(c,truth['state'].shape[1]//2-1)
    return np.array([ref.observe(u,r,width) for u in truth['state']])
