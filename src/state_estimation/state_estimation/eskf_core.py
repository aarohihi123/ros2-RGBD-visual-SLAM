"""Accelerometer-aided ESKF, right-local attitude error, SI units."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.linalg import expm

I3 = np.eye(3)

def skew(v):
    x,y,z = v
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])

def right_jacobian(v):
    a=np.linalg.norm(v); K=skew(v)
    if a<1e-5:
        return I3-K/2+K@K/6
    return I3-(1-np.cos(a))/a**2*K+(a-np.sin(a))/a**3*(K@K)

@dataclass
class State:
    p: np.ndarray
    v: np.ndarray
    R: Rotation
    b: np.ndarray

def inject(x,d):
    return State(x.p+d[:3],x.v+d[3:6],x.R*Rotation.from_rotvec(d[6:9]),x.b+d[9:12])

def difference(ref,x):
    return np.r_[x.p-ref.p,x.v-ref.v,(ref.R.inv()*x.R).as_rotvec(),x.b-ref.b]

def propagate(x,acc,phi,dt,R_sc,g):
    if dt<=0: raise ValueError('dt must be positive')
    R=x.R.as_matrix(); A=R@R_sc.T; f=R_sc.T@(acc-x.b)
    a=R@f+g
    y=State(x.p+x.v*dt+.5*a*dt**2,x.v+a*dt,x.R*Rotation.from_rotvec(phi),x.b.copy())
    F=np.eye(12); F[:3,3:6]=I3*dt
    F[3:6,6:9]=-R@skew(f)*dt; F[:3,6:9]=.5*dt*F[3:6,6:9]
    F[3:6,9:12]=-A*dt; F[:3,9:12]=.5*dt*F[3:6,9:12]
    F[6:9,6:9]=Rotation.from_rotvec(-phi).as_matrix()
    return y,F

def process_covariance(x,acc,phi,dt,R_sc,S_acc,S_angle,S_bias):
    """Frozen continuous linearization, Van Loan discretization. PSD inputs are densities squared."""
    R=x.R.as_matrix(); A=R@R_sc.T; f=R_sc.T@(acc-x.b)
    L=np.zeros((12,12)); L[:3,3:6]=I3; L[3:6,6:9]=-R@skew(f); L[3:6,9:12]=-A; L[6:9,6:9]=-skew(phi/dt)
    W=np.zeros((12,12)); W[3:6,3:6]=A@S_acc@A.T; W[6:9,6:9]=S_angle; W[9:12,9:12]=S_bias
    M=np.block([[L,W],[np.zeros_like(L),-L.T]])*dt
    E=expm(M); Q=E[:12,12:]@E[:12,:12].T
    return (Q+Q.T)/2

def innovation(x,p,R):
    return np.r_[p-x.p,(x.R.inv()*R).as_rotvec()]

def measurement_jacobian():
    H=np.zeros((6,12)); H[:3,:3]=I3; H[3:,6:9]=I3
    return H

def reset_jacobian(d):
    G=np.eye(12); G[6:9,6:9]=right_jacobian(d[6:9]); return G

def update(x,P,p,R,V):
    e=innovation(x,p,R); H=measurement_jacobian(); S=H@P@H.T+V
    K=np.linalg.solve(S,(P@H.T).T).T; d=K@e
    J=np.eye(12)-K@H; P=J@P@J.T+K@V@K.T
    G=reset_jacobian(d); P=G@P@G.T
    return inject(x,d),(P+P.T)/2,e,float(e@np.linalg.solve(S,e))
