"""R11A supplementary checks on explicit finite laws. No fits, files or I/O except stdout."""
import os
for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[env] = "1"
import sys
from itertools import product, permutations
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/whatsllm/experiments/r11a"))
sys.path.insert(0, str(ROOT / "tests"))
from depth import pairing_laws, pair_contrast, risk_estimate, gaussian_case, choice_ceiling
from moments import blocks, augmented, lift, masses
from test_r11a_deep_oracle import enumerate_laws

ATOL = 1e-10


def check(x,y):
    value = float(np.max(np.abs(np.asarray(x)-np.asarray(y))))
    if not np.isfinite(value) or value > ATOL:
        raise ArithmeticError(value)
    return value


def require(ok):
    if not ok:
        raise AssertionError("Structural check failed")


def svec(a):
    i,j = np.triu_indices(len(a))
    return a[i,j] * np.sqrt(1.+(i!=j))


def exact_laws():
    x = np.array([[[0,1],[3,2],[-2,4]], [[1,2],[1,5],[0,1]], [[3,1],[2,3],[2,3]]],float)
    err = []
    for rho in (0.,.5,1.):
        obs = enumerate_laws(x,rho)
        calc = pairing_laws(x,rho)
        for law,n in [('true',1),('independent',216),('distinct',6)]:
            require(obs[law].shape==(n,3,2,2))
            err.append(check(obs[law].mean(0),calc[law]))
        for c,d in ((0,1),(0,2),(1,2)):
            pair = pair_contrast(x,c,d,rho)
            for law in ('true','independent'):
                err.append(check(pair[law],calc[law][c]-calc[law][d]))
            dif = obs['independent'][:,c]-obs['independent'][:,d]
            msd = ((dif-dif.mean(0))**2).sum(axis=(1,2)).mean()
            err.append(check(msd,pair['independent_pair_msd']))
    return dict(max_abs=max(err),comparisons=len(err),independent_permutations=216,
                distinct_shifts=6,nonzero_means=True)


def common_reorder():
    # Each fixed pair of distinct offsets sees every ordered pair of distinct prompts.
    x = np.random.default_rng(19).normal(size=(5,3,2))
    idx = np.arange(3)
    group = []
    for order in permutations(range(5)):
        y = x[list(order)]
        fake = y[(np.arange(5)[:,None]+idx)%5,idx]
        group.append(pairing_laws(fake)['true'])
    pred = pairing_laws(x)['distinct']
    return dict(orders=len(group),max_abs=check(np.mean(group,axis=0),pred))


def distance_test():
    errors = []
    for k in (2,5,18):
        x = np.random.default_rng(100+k).normal(size=(9,k,4))+1.4
        z = x-x.mean(0)
        v = np.einsum('tki,tkj->kij',z,z)/len(z)
        delta = z[:,:,None]-z[:,None,:]
        dist = np.einsum('tkji,tkjl->kil',delta,delta)/(k*len(z))
        raw = np.einsum('tki,tkj->kij',x,x)/len(x)
        for rho in (0,.5,1.):
            got = pair_contrast(x,0,1,rho)
            pred = raw[0]-raw[1]+rho*(dist[0]-dist[1]-v[0]+v[1])
            errors.append(check(got['true'],pred))
            if k==2:
                errors.append(check(got['peers'],0))
    return {'max_abs':max(errors)}


def d2_matrix():
    rng = np.random.default_rng(31)
    k=18
    a,b,c = [rng.normal(size=shape)+offset for shape,offset in
              [((9,k,7),.3),((6,k,7),-.5),((9,7),.7)]]
    y = np.array([0,0,0,0,1,1,1,2,5])
    result,scale = blocks(a,b,c,y,q=4)
    wa,wb,_ = masses(len(a),len(b),y,k)
    delta = result['Qswap'][1]-result['Q0'][1]
    errors = [check(delta[:8],0)]
    terms = []
    for j in range(1,k):
        pred = np.zeros(10)
        for x,w in ((a,wa),(b,wb)):
            # The moved mass is the same per endpoint, NOT the same fraction.
            mass = len(x)*.5*w.min()
            term = pair_contrast(x[:,:,:4]/scale,0,j,1.)
            pred += mass*svec(term['self_term']+term['peers'])
        errors.append(check(pred,delta[8:,0]-delta[8:,j]))
        terms.append(float(np.linalg.norm(pred)))
    require(max(terms)>1e-5 and np.ptp(wb)>0)
    return dict(max_abs=max(errors),pairs=len(terms),max_displacement=max(terms))


def fourth_only():
    # Three equal class families with slopes -1,0,+1.
    v = np.repeat([-1.,0.,1.],6)
    h = np.array([-2.,-1.,1.,2.])
    x = h[:,None]+(1+h[:,None]**2-2.5)*v
    f = lift(x.reshape(-1,1),1.,1)
    y = np.tile(np.eye(18)-1/18,(len(h),1))
    g0,d0 = f.T@f/len(f),f.T@y/len(f)
    g,d = augmented(x[...,None],1.,1,"Qswap")
    gm,dm = (g+g0)/2,(d+d0)/2
    target = np.zeros_like(g0)
    target[2,2] = -9.
    require(abs(d0[2,0]-d0[2,6])>.01)
    return dict(half_D_error=check(dm,d0),gram_change_error=check(gm-g0,target),
                raw_fourth=float(g0[2,2]),half_fourth=float(gm[2,2]),
                nonzero_D_gap=float(d0[2,0]-d0[2,6]))


def topic_order():
    out = []
    k=18
    for t in (40,137):
        x = np.broadcast_to(np.cos(2*np.pi*np.arange(t)/t)[:,None,None],(t,k,1))
        sd = pair_contrast(x,0,8)['independent_pair_msd']**.5
        for j in (1,3,7):
            ix = j*np.arange(t)%t
            require(len(np.unique(ix))==t)
            y = x[ix]
            g,d = augmented(y,1.,1,'Qfake')
            real = augmented(y,1.,1,'Qswap')[1]
            shift = .5*k*d[-1]
            w = 2*np.pi*j/t
            amp = np.sin(k*w/2)/(k*np.sin(w/2))
            expected = -.5*amp*np.cos(w*(np.arange(k)-(k-1)/2))
            err = check(shift,expected-expected.mean())
            out.append(dict(T=t,step=j,independent_pair_sd=sd,
                true_abs=check(k*real[-1],0),half_fake_range=float(np.ptp(shift)),
                half_fake_pair_0_8=float(shift[0]-shift[8]),formula_error=err))
    return out


def weighted_risk(law, weights, t):
    idx = np.array(list(product(range(len(law)), repeat=t)))
    p = np.prod(weights[idx],axis=1)
    check(p.sum(),1.)
    a,b,r = np.moveaxis(law[idx],-1,0)
    truth = weights@(law[:,0]*law[:,1])
    values = risk_estimate(a,b,r)
    # Independent direct computation for each finite sample.
    direct = (a*b).mean(1)-.5*((a*r).mean(1)-a.mean(1)*r.mean(1))
    err = check(values['moved'],direct)
    raw = float(p@((values['raw']-truth)**2))
    mixed = float(p@((direct-truth)**2))
    estimate = float(p@values['risk_delta'])
    err = max(err,check(estimate,mixed-raw))
    return dict(samples=len(idx),raw_mse=raw,mixed_mse=mixed,
                expected_delta_estimate=estimate,max_abs=err)


def gaussian_moment_match():
    out = []
    idx = np.array(list(product(range(3),repeat=3)))
    z0,z1,z2 = (np.array([-1.,0.,1.])[idx]*np.sqrt(3.)).T
    p = np.prod((np.array([1.,4.,1.])/6)[idx],axis=1)
    q = 4+4/18
    for eta in (0.,.3,1.):
        r = np.sqrt(q)*z0
        b = r+np.sqrt(6-q)*z1
        a = 2*eta/np.sqrt(q)*z0+np.sqrt(2+eta**2-4*eta**2/q)*z2
        result = weighted_risk(np.column_stack((a,b,r)),p,3)
        ref = gaussian_case(3,eta)
        result['eta'] = eta
        result['max_abs'] = max(result['max_abs'],check(result['raw_mse'],ref['raw_mse']),
                                check(result['mixed_mse'],ref['mixed_mse']))
        out.append(result)
    return out


def skew_case():
    law = np.array([[-1.,1.,2.],[3.,1.,1.],[2.,-2.,.5],[0.,4.,-1.]])
    return weighted_risk(law,np.array([.1,.5,.15,.25]),4)


def gaussian_table():
    table = [gaussian_case(t,e) for t in (30,40,137) for e in (0.,.3,1.)]
    require(table[4]['mse_ratio']<1<table[7]['mse_ratio'])
    return table


def gates():
    p = choice_ceiling(411,11,23)
    f = choice_ceiling(411,38,46)
    require(p['secondary']==399 and p['ceiling']==422 and not p['can_reach_423'])
    require(f['secondary']==403 and f['ceiling']==449 and f['can_reach_423'])
    return dict(P02=p,F02=f,union_ceiling_interval=[411+max(11,38),411+11+38])


def grouped():
    rng = np.random.Generator(np.random.PCG64(20261207))
    idx = rng.integers(0,50,size=(2000,50))
    out = []
    for n in (1,3,4,12):
        delta = np.zeros(50,dtype=np.int64)
        delta[:n] = 12//n
        require(delta.sum()==12)
        draw = delta[idx].sum(1)
        p0 = (1.-n/50)**50
        interval = np.quantile(draw,[.025,.975],method='linear')
        out.append(dict(positive_prompts=n,exact_zero_prob=p0,
                        exact_positive_lower=bool(p0<.025),
                        bootstrap_ties=int((draw==0).sum()),
                        bootstrap_hit_interval=interval.tolist(),
                        bootstrap_BA_interval_pp=(interval/9).tolist()))
    return out


if __name__=="__main__":
    checks = (exact_laws,common_reorder,distance_test,d2_matrix,fourth_only,topic_order,
              gaussian_moment_match,skew_case,gaussian_table,gates,grouped)
    results = {fn.__name__:fn() for fn in checks}
    print(json.dumps(dict(status='DESIGN_AND_SYNTHETIC_ONLY',scope='LOCAL_RESEARCH_ONLY',
                    clearance='NOT_SUBMISSION_CLEARED',groups_completed=len(checks),
                    real_fivefold=None,primary_hits=None,net_rescues=None,training_jobs=0,
                    atol=ATOL,results=results),allow_nan=False,indent=2,sort_keys=True))
