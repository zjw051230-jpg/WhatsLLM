"""R11B mathematical witnesses only. Python + NumPy. No dataset, model fit or network."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
import json
from itertools import product

TOL=1e-8
H=1e-5

def close(x,y):
    e=float(np.abs(np.asarray(x)-np.asarray(y)).max())
    if not np.isfinite(e) or e>TOL:
        raise AssertionError(e)
    return e

def require(condition):
    if not condition:
        raise AssertionError("witness failed")

def softmax(x):
    z=np.exp(x-np.max(x,axis=-1,keepdims=True))
    return z/z.sum(axis=-1,keepdims=True)

def score(p,v):
    ell=np.log(p)
    s=ell-p@ell
    r=v-p@v
    var=p@(s*s)
    cov=(p*s)@v
    e=r-np.outer(s,cov/var) if var>=1e-4 else np.zeros_like(r)
    return s,r,e

def fisher():
    p=np.array([.07,.18,.24,.51])
    v=np.array([[.25,-.8],[.8,.4],[-.1,.5],[.9,-.3]])
    s,r,e=score(p,v)
    g=np.array([1.,-.7,.9])
    tilt=np.array([[.2,-.1,.4],[.9,.1,.6]])
    u=v@tilt@g
    q=lambda x:softmax(np.log(p)+x*u)
    derivative=(np.log(q(H))-np.log(q(-H)))/(2*H)
    score_err=close(derivative,r@tilt@g)
    temp=lambda x:softmax(np.log(p)*(1+x))
    slope=(temp(H)@e-temp(-H)@e)/(2*H)
    diff=(temp(H)@r-temp(-H)@r)/(2*H)
    info=(p[:,None]*e).T@e
    cross=(p*s)@v
    proj=(p[:,None]*r).T@r-np.outer(cross,cross)/(p@(s*s))
    require(np.linalg.eigvalsh(info).min()>0 and np.linalg.norm(diff)>.01)
    blocks=np.array_split(np.arange(4),2)
    m=sum(p[j]@v[j] for j in blocks)
    a=sum((p[j]*s[j])@v[j] for j in blocks)
    return dict(score_derivative_error=score_err,zero_mean_error=close(p@e,0),
                orthogonality_error=close((p*s)@e,0),projected_slope_error=close(slope,0),
                raw_slope_norm=float(np.linalg.norm(diff)),info_error=close(info,proj),
                min_eigenvalue=float(np.linalg.eigvalsh(info).min()),
                chunk_error=max(close(m,p@v),close(a,cross)),
                shift_L2={str(t):float(np.linalg.norm(temp(t)@e)) for t in (.01,.1,.7)})

def blind():
    p=np.array([.2,.2,.6])
    v=np.array([[1.],[-1.],[0.]])
    s,r,e=score(p,v)
    eq=close([s[0],p[0]],[s[1],p[1]])
    diff=float(e[0,0]-e[1,0])
    require(diff==2)
    binary=score(np.array([.3,.7]),np.array([[1.,2.],[-2.,3.]]))[2]
    g=np.array([1.,-1.])
    u=e[:2,0]
    a,b=g@u/2,g@u[::-1]/2
    require(a>0 and b<0)
    return dict(equal_scalar_error=eq,vector_gap=diff,binary_collapse=close(binary,0),
                equal_means=close(u.mean(),u[::-1].mean()),interaction=[float(a),float(b)])

def taylor():
    p=np.array([.09,.21,.3,.4])
    w=np.array([1.,-.4,1.5,-1.])
    v=w-p@w
    var=p@(v*v)
    errors=[]
    for eps in [.2,.1,.05]:
        logz=np.log(p@np.exp(eps*v))
        errors.append([eps,float(logz),float(abs(logz-.5*eps**2*var))])
    require(errors[-1][1]<errors[0][1]/12 and errors[-1][2]<errors[0][2]/32)
    return dict(columns=['scale','linear_abs_error','quadratic_abs_error'],values=errors)

def votes():
    a=np.array([4.,1.,1.])
    b=np.array([3.,0.,2.])
    m=np.column_stack((a,b))
    z=np.column_stack((a,np.roll(b,-1)))
    center=m-m.mean(1,keepdims=True)
    prior=softmax(m.mean(0))
    vote=lambda x:softmax(x).mean(0)
    require(vote(m)[0]>.5>vote(z)[0])
    return dict(center_identity=close(prior,softmax(center.mean(0))),
                common_shift=close(vote(m),vote(m+np.array([[30.],[-50.],[10.]]))),
                same_linear=close(prior,softmax(z.mean(0))),aligned=float(vote(m)[0]),
                rewired=float(vote(z)[0]),linear=float(prior[0]))

def design():
    # Two versions A,B and two routes X,Y. Contrast columns [1,B,Y,BY].
    rows=np.array([[1.,0,0,0],[1.,1.,1.,1.],[1.,0.,1.,0.],[1.,1.,0.,0.]])
    ranks=[[int(np.linalg.matrix_rank(rows[:n,:d])) for d in [3,4]] for n in (2,3,4)]
    require(ranks==[[2,2],[3,3],[3,4]])
    # A on X and B on Y. Two opposite label stories give identical means.
    err=close(rows[:2]@np.array([0.,1.,0.,0.]),rows[:2]@np.array([0.,0.,1.,0.]))
    return dict(ranks_additive_and_interaction=ranks,indistinguishable=err)

def resistance():
    k=18
    X=np.eye(k)-np.ones((k,k))/k
    u=np.eye(k)[0]-np.eye(k)[1]
    old=400*X
    pinv=np.linalg.pinv(old,hermitian=True)
    r=u@pinv@u
    w=500/2
    direct=u@np.linalg.pinv(old+w*np.outer(u,u),hermitian=True)@u
    via=r-w*r*r/(1+w*r)
    block=np.array([[.5,-.5],[-.5,.5]])
    return dict(old=float(r),new=float(direct),error=max(close(r,2/400),close(direct,via),
                close(direct,2/900),close(np.array([1.,-1.])@np.linalg.pinv(block)@np.array([1.,-1.]),2)),
                other_pair_after= float((np.eye(k)[2]-np.eye(k)[3])@np.linalg.pinv(old+w*np.outer(u,u),hermitian=True)@(np.eye(k)[2]-np.eye(k)[3])))

def weighting():
    vt=1/400
    vs=1/1000
    out=[]
    for bias,cov in ((0.,0.),(.1,0.),(.1,.00075)):
        w=(vt-cov)/(vt+vs+bias*bias-2*cov)
        risk=lambda u:(1-u)**2*vt+u**2*(vs+bias*bias)+2*u*(1-u)*cov
        require(0<w<1 and risk(w)<=min(vt,risk(1)))
        close((risk(w+H)-risk(w-H))/(2*H),0)
        out.append(dict(bias=bias,cov=cov,external_weight=w,minimum_mse=risk(w),pooled_mse=risk(1000/1400)))
    w=np.r_[np.ones(99),101.]
    return dict(scenarios=out,kish_100_rows=float(w.sum()**2/(w@w)),noise_half=close(np.array([[.5,.5],[.5,.5]])@np.array([1.,-1.]),0))

def decisions():
    # Every truth is the first category in this synthetic three-row table.
    base=np.array([[.51,.49],[.51,.49],[.05,.95]])
    alt=np.array([[.49,.51],[.49,.51],[.47,.53]])
    hits=lambda a:int((a[:,0]>a[:,1]).sum())
    ll=lambda a:float(-np.log(a[:,0]).mean())
    require(hits(base)>hits(alt) and ll(base)>ll(alt))
    law=np.array([.6,.18,.22])
    # True posterior at a known input cell. Pairwise win over option 1, loss vs current option 0.
    p02=411+11-23
    f02=411+38-46
    require(p02==399 and f02==403)
    pair=np.array([.44,.15,.41])**.9*np.array([.05,.51,.44])**.1
    require(pair.argmax()==2)
    return dict(LL=[ll(base),ll(alt)],hits=[hits(base),hits(alt)],third_class_gain=float(law[2]-law[0]),
                pair_win=float(law[2]/law[1:].sum()),pool_argmax=int(pair.argmax()),
                historical_top3_bound=900-207,missed_in_489=207/489,within_489=281/489,
                no_positive_prob={str(n):((50-n)/50)**50 for n in (1,3,4,12)})

def information():
    p=np.array([.55,.25,.15,.05])
    q=p[::-1]
    tv=.5*np.abs(p-q).sum()
    acc=.5*np.maximum(p,q).sum()
    M=np.array([[.5,.5],[.5,.5]])
    k=18
    bayes_same=float(np.max(np.tile(p,(k,1)),axis=0).sum()/k)
    pe=489/900
    H=-pe*np.log(pe)-(1-pe)*np.log(1-pe)
    return dict(tv=float(tv),binary_accuracy=float(acc),identity=close(acc,(1+tv)/2),
                identical_accuracy=bayes_same,identical_error=close(bayes_same,1/k),
                swap_channel_error=close(M[0],M[1]),
                fano_at_hypothetical_population_error=float(np.log(k)-H-pe*np.log(k-1)))

def interaction():
    # Balanced additive prompt effect and sign-dependent class response.
    h=np.array([-1.,1.])
    z=np.column_stack((h,0*h,*([17*h/16]*16)))
    u=z-z.mean(axis=1,keepdims=True)
    aug=np.array([u[t]+z[j].mean() for t,j in product(range(2),repeat=2)])
    raw=(z**2).mean(0)
    mixed=(raw+(aug**2).mean(0))/2
    return dict(raw_gap=float(raw[0]-raw[1]),mixed_gap=close(mixed[0],mixed[1]))

if __name__=="__main__":
    suite=[fisher,blind,taylor,votes,design,resistance,weighting,decisions,information,interaction]
    results={f.__name__:f() for f in suite}
    print(json.dumps(dict(scope='RESEARCH_ONLY',clearance='NOT_SUBMISSION_CLEARED',numerical_groups=len(suite),
                tolerance=TOL,real_scores=None,models_trained=0,numpy=np.__version__,
                results=results),indent=2,allow_nan=False,sort_keys=True))
