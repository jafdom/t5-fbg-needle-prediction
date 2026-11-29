"""SI-compatible N, mm, s mechanics. All physical numbers are hypothetical.

Modal beam, independently assembled cubic Hermite FE, and inextensible angle
rod reference. These are project implementations, not original authors' code.
"""
from dataclasses import dataclass
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import solve
from scipy.optimize import minimize

BETA = np.array([1.875104068711961, 4.694091132974174,
                 7.854757438237613, 10.99554073487547,
                 14.13716839104647, 17.27875953208824])


def modes(s, L=210., n=3, derivative=0):
    s = np.asarray(s)
    b = BETA[:n]
    z = s[..., None] * b / L
    gamma = (np.sin(b)+np.sinh(b))/(np.cos(b)+np.cosh(b))
    c = -gamma*(np.cos(b)-np.cosh(b))+np.sin(b)-np.sinh(b)
    if derivative == 0:
        a = -gamma*(np.cos(z)-np.cosh(z))+np.sin(z)-np.sinh(z)
    elif derivative == 1:
        a = gamma*(np.sin(z)+np.sinh(z))+np.cos(z)-np.cosh(z)
    elif derivative == 2:
        a = gamma*(np.cos(z)+np.cosh(z))-np.sin(z)-np.sinh(z)
    elif derivative == 3:
        a = gamma*(-np.sin(z)+np.sinh(z))-np.cos(z)-np.cosh(z)
    elif derivative == 4:
        a = -gamma*(np.cos(z)-np.cosh(z))+np.sin(z)-np.sinh(z)
    else:
        raise ValueError(derivative)
    return a / c * (b/L)**derivative


def observation(r_tip, L=210., n=3, width=5.):
    s = L-np.asarray(r_tip)
    if np.any(s-width/2<0) or np.any(s+width/2>L):
        raise ValueError("grating outside material beam")
    return 1000*(modes(s+width/2,L,n,1)-modes(s-width/2,L,n,1))/width


class History:
    """Only committed cut path, in laboratory insertion coordinates (mm)."""
    def __init__(self):
        self.z = []
        self.y = []

    def append(self, z, y):
        if self.z and z <= self.z[-1]-1e-9:
            raise ValueError("nonmonotone insertion/cut history")
        if self.z and abs(z-self.z[-1])<1e-9:
            self.y[-1]=float(y)
        else:
            self.z.append(float(z)); self.y.append(float(y))

    def sample(self,z):
        if not self.z:
            return np.zeros_like(np.asarray(z),dtype=float)
        # Newly cut substep uses last committed tip; decreases with depth step.
        return np.interp(z,self.z,self.y,left=self.y[0],right=self.y[-1])

    def copy(self):
        h=History(); h.z=list(self.z); h.y=list(self.y); return h


@dataclass
class Parameters:
    EI: float = 10000.         # N mm^2, hypothetical
    K: float = .001            # N/mm^2, distributed support, not tissue E
    P: float = .006            # N, positive laboratory lateral tip load
    C: float = .00015          # N s/mm^2, material-local Kelvin-Voigt convention
    L: float = 210.
    density_kg_m3: float = 6500.
    diameter_mm: float = 1.

    @property
    def mass_line(self):
        # kg/mm -> N s^2/mm^2; N=kg m/s^2
        return self.density_kg_m3*np.pi*(self.diameter_mm/1000)**2/4/1000/1000


class ModalBeam:
    def __init__(self, p=None, n=3, quadrature=48):
        self.p=p or Parameters(); self.n=n; self.quadrature=quadrature
        g,w=leggauss(quadrature); self.gauss=g; self.gw=w
        s=(g+1)*self.p.L/2; wt=w*self.p.L/2
        W=modes(s,self.p.L,n); W2=modes(s,self.p.L,n,2)
        self.Kb=self.p.EI*(W2.T@(wt[:,None]*W2))
        self.M=self.p.mass_line*(W.T@(wt[:,None]*W))
        self.tip=modes(self.p.L,self.p.L,n)

    def tissue(self,d,history):
        if d<=0:
            return np.zeros((self.n,self.n)),np.zeros(self.n)
        d=min(d,self.p.L)
        s=self.p.L-d+(self.gauss+1)*d/2; wt=self.gw*d/2
        W=modes(s,self.p.L,self.n)
        path=history.sample(d-self.p.L+s)
        return W.T@(wt[:,None]*W),W.T@(wt*path)

    def equilibrium(self,d,history,K=None,P=None):
        K=self.p.K if K is None else K; P=self.p.P if P is None else P
        O,b=self.tissue(d,history)
        return solve(self.Kb+K*O,P*self.tip+K*b,assume_a="pos")

    def dynamic_step(self,d,history,q,v,dt,K=None,P=None,C=None):
        """Implicit Euler physical modal M,C,K; measured carrier insertion."""
        K=self.p.K if K is None else K; P=self.p.P if P is None else P
        C=self.p.C if C is None else C
        O,b=self.tissue(d,history)
        A=self.Kb+K*O
        D=C*O
        # Tiny known structural damping prevents undamped free-span artifacts.
        D=D+2*.02*self.M@np.diag(np.sqrt(np.diag(self.Kb)/np.diag(self.M)))
        vn=solve(self.M+dt*D+dt**2*A,
                 self.M@v+dt*(P*self.tip+K*b-A@q),assume_a="sym")
        return q+dt*vn,vn

    def shape(self,q,s):
        y=modes(s,self.p.L,self.n)@q
        slope=modes(s,self.p.L,self.n,1)@q
        curvature=modes(s,self.p.L,self.n,2)@q
        # Linear geometry: x=s, y=y. This is not inextensible reconstruction.
        return y,slope,curvature

    def axial_terms(self,d,F_axial,F_friction,F_lateral):
        """Eq(19) R,G, with original nonconservative axial terms retained."""
        s=(self.gauss+1)*self.p.L/2; wt=self.gw*self.p.L/2
        W=modes(s,self.p.L,self.n); W2=modes(s,self.p.L,self.n,2)
        R=F_axial*(W.T@(wt[:,None]*W2))
        if d>0:
            st=self.p.L-d+(self.gauss+1)*d/2; w=self.gw*d/2
            R+=F_friction*(modes(st,self.p.L,self.n).T@
                           ((w*(self.p.L-st))[:,None]*modes(st,self.p.L,self.n,2)))
        G=F_lateral*(np.outer(self.tip,modes(self.p.L,self.p.L,self.n,1))+
                     W.T@(wt[:,None]*W2))
        return R,G


def hermite(t,h,derivative=0):
    t=np.asarray(t)
    if derivative==0:
        return np.array([1-3*t*t+2*t**3,h*(t-2*t*t+t**3),
                         3*t*t-2*t**3,h*(-t*t+t**3)]).T
    if derivative==1:
        return np.array([(-6*t+6*t*t)/h,1-4*t+3*t*t,
                         (6*t-6*t*t)/h,-2*t+3*t*t]).T
    if derivative==2:
        return np.array([(-6+12*t)/h**2,(-4+6*t)/h,
                         (6-12*t)/h**2,(-2+6*t)/h]).T
    raise ValueError(derivative)


class HermiteReference:
    """Independent spatial FE, exact clamp y(0)=theta(0)=0."""
    def __init__(self,p=None,elements=80):
        self.p=p or Parameters(); self.N=elements; self.h=self.p.L/elements
        self.nd=2*(elements+1); self.free=np.arange(2,self.nd)
        self.Kb=np.zeros((self.nd,self.nd)); self.M=self.Kb.copy()
        g,w=leggauss(4)
        for e in range(elements):
            ids=np.arange(2*e,2*e+4)
            W=hermite((g+1)/2,self.h); W2=hermite((g+1)/2,self.h,2)
            wt=w*self.h/2
            self.Kb[np.ix_(ids,ids)]+=self.p.EI*(W2.T@(wt[:,None]*W2))
            self.M[np.ix_(ids,ids)]+=self.p.mass_line*(W.T@(wt[:,None]*W))
        self.tip=np.zeros(self.nd); self.tip[-2]=1

    def tissue(self,d,history,K=None,nonlinear_strength=0.,u=None):
        K=self.p.K if K is None else K
        O=np.zeros((self.nd,self.nd)); b=np.zeros(self.nd)
        g,w=leggauss(4)
        for e in range(self.N):
            a=max(e*self.h,self.p.L-d); end=(e+1)*self.h
            if end<=a:
                continue
            s=a+(g+1)*(end-a)/2; wt=w*(end-a)/2
            W=hermite((s-e*self.h)/self.h,self.h)
            ids=np.arange(2*e,2*e+4)
            z=d-self.p.L+s; path=history.sample(z)
            kval=K(z) if callable(K) else np.full_like(s,K)
            O[np.ix_(ids,ids)]+=W.T@((wt*kval)[:,None]*W)
            b[ids]+=W.T@(wt*kval*path)
        return O,b

    def equilibrium(self,d,history,K=None,P=None):
        O,b=self.tissue(d,history,K)
        force=(self.p.P if P is None else P)*self.tip+b
        u=np.zeros(self.nd)
        u[self.free]=solve((self.Kb+O)[np.ix_(self.free,self.free)],
                           force[self.free],assume_a="pos")
        return u

    def dynamic_step(self,d,history,u,v,dt,K=None,P=None,C=None):
        O,b=self.tissue(d,history,K)
        Oc,_=self.tissue(d,history,self.p.C if C is None else C)
        A=self.Kb+O; D=Oc + .0001*self.M
        force=(self.p.P if P is None else P)*self.tip+b
        vn=np.zeros_like(v)
        vn[self.free]=solve((self.M+dt*D+dt*dt*A)[np.ix_(self.free,self.free)],
                           (self.M@v+dt*(force-A@u))[self.free],assume_a="sym")
        return u+dt*vn,vn

    def evaluate(self,u,s,derivative=0):
        s=np.asarray(s); e=np.minimum((s/self.h).astype(int),self.N-1)
        t=(s-e*self.h)/self.h
        ids=2*e[...,None]+np.arange(4)
        return np.sum(hermite(t,self.h,derivative)*u[ids],axis=-1)

    def observe(self,u,r_tip,width=5.):
        s=self.p.L-np.asarray(r_tip)
        return 1000*(self.evaluate(u,s+width/2,1)-self.evaluate(u,s-width/2,1))/width


class AngleRodReference:
    """Independent planar inextensible rod: minimize angle bending energy.

Piecewise linear node tangent angles, midpoint-integrated positions. Clamp
angle is fixed at the material endpoint; convergence must be reported.
Springs evaluated against cut path in *actual lab x*, not nominal material x.
"""
    def __init__(self,p=None,segments=120):
        self.p=p or Parameters(); self.N=segments; self.h=self.p.L/segments

    def coordinates(self,a):
        am=(a[:-1]+a[1:])/2
        return np.r_[0,np.cumsum(self.h*np.cos(am))],np.r_[0,np.cumsum(self.h*np.sin(am))]

    def objective(self,a_free,d,history,K=None,P=None,hardening=0.):
        a=np.r_[0,a_free]; x,y=self.coordinates(a)
        z=d-self.p.L+x
        kval=self.p.K if K is None else K
        kval=kval(z) if callable(kval) else np.full_like(z,kval)
        if history.z:
            # Linear cut-path interpolation; derivative included in gradient.
            zz=np.array(history.z); yy=np.array(history.y)
            if len(zz)>1:
                i=np.clip(np.searchsorted(zz,z)-1,0,len(zz)-2)
                derivative=(yy[i+1]-yy[i])/(zz[i+1]-zz[i])
                derivative[(z<zz[0])|(z>zz[-1])]=0.
            else:
                derivative=np.zeros_like(z)
        else:
            derivative=np.zeros_like(z)
        path=history.sample(z); disp=y-path
        # Continuous half-cell approximation of the tissue entry integral.
        # A hard node inclusion switch makes energy discontinuous when a bent
        # node crosses z=0. Include the cutoff derivative in the x gradient.
        nodal_weight=np.full(self.N+1,self.h); nodal_weight[[0,-1]]=self.h/2
        cutoff=np.clip(z/self.h+.5,0.,1.)
        if d<=0:
            cutoff=np.zeros_like(z)
        weight=nodal_weight*cutoff
        dw_dx=nodal_weight/self.h*((z>-self.h/2)&(z<self.h/2))
        if d<=0:
            dw_dx=np.zeros_like(z)
        # Optional cubic tissue restoring force (hardening [1/mm^2]).
        energy=.5*self.p.EI/self.h*np.sum(np.diff(a)**2)
        energy+=np.sum(weight*kval*(disp**2/2+hardening*disp**4/4))
        P=self.p.P if P is None else P
        energy-=P*y[-1]
        f=weight*kval*(disp+hardening*disp**3); f[-1]-=P
        fx=-weight*kval*(disp+hardening*disp**3)*derivative
        fx+=dw_dx*kval*(disp**2/2+hardening*disp**4/4)
        gy=np.cumsum(f[:0:-1])[::-1]
        gx=np.cumsum(fx[:0:-1])[::-1]
        am=(a[:-1]+a[1:])/2
        gseg=self.h*(np.cos(am)*gy-np.sin(am)*gx)
        grad=np.zeros(self.N+1)
        grad[:-1]+=gseg/2; grad[1:]+=gseg/2
        da=np.diff(a)
        grad[:-1]-=self.p.EI/self.h*da; grad[1:]+=self.p.EI/self.h*da
        return energy,grad[1:]

    def equilibrium(self,d,history,a=None,K=None,P=None,hardening=0.):
        a=np.zeros(self.N+1) if a is None else a
        result=minimize(self.objective,a[1:],args=(d,history,K,P,hardening),
                        jac=True,method="L-BFGS-B",
                        options={"maxiter":1800,"ftol":1e-13,"gtol":2e-7,"maxls":40,"maxcor":25})
        result.angle=np.r_[0,result.x]
        result.gradient_inf=float(np.max(np.abs(result.jac)))
        result.xy=np.column_stack(self.coordinates(result.angle))
        return result

    def observe(self,a,r_tip,width=5.):
        s=self.p.L-np.asarray(r_tip)
        nodes=np.linspace(0,self.p.L,self.N+1)
        # Integral geometric material curvature = change in unwrapped tangent.
        return 1000*(np.interp(s+width/2,nodes,a)-np.interp(s-width/2,nodes,a))/width
