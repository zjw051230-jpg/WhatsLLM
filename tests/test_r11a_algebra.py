"""Reproducible synthetic identities. No dataset, regression, training or inference job."""
import json
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/whatsllm/experiments/r11a"))
sys.path.insert(0, str(ROOT / "tests"))
from moments import augmented, blocks, lift, masses
from certificate import sensitivity
from test_r11a_oracle import enumeration

REPORT = {"scope_tag":"LOCAL_RESEARCH_ONLY", "submission_clearance":"NOT_SUBMISSION_CLEARED",
          "status":"DESIGN_AND_SYNTHETIC_ONLY", "seed":20261207, "fitted_models":0,
          "observed_coefficient_error":None, "observed_fitted_score_error":None,
          "real_fivefold":None, "primary_hits":None, "net_rescues":None}
ARMS = ["LS", "Qpost", "Qswap", "Qfake"]


def rng():
    return np.random.Generator(np.random.PCG64(20261207))


def delta(x):
    return float(np.abs(x).max())


def direct(x, weights, scale, q, p2_y=None):
    k = weights.shape[-1] if p2_y is None else 5
    z = x.reshape(-1, x.shape[-1])
    # Independent feature construction via dense outer products.
    i, j = np.triu_indices(q)
    Q = np.einsum("ni,nj->nij", z[:,:q], z[:,:q]) / (scale*scale)
    f = np.column_stack((np.ones(len(z)), z/np.sqrt(z.shape[1]),
                         Q[:,i,j]*np.sqrt(1.+(i!=j))))
    idx = np.tile(np.arange(k),len(x)) if p2_y is None else p2_y
    y = np.eye(k)[idx] - 1./k
    return (f.T * weights.ravel()) @ f, (f.T * weights.ravel()) @ y


class Algebra(unittest.TestCase):
    def check(self, first, second, z, scale, q):
        report = sensitivity(first, second, lift(z,scale,q))
        self.assertLess(max(report["max_abs_G"],report["max_abs_D"]),1.e-10)
        self.assertLess(report["probe_score_diff_upper"],1.e-8)
        return report

    def test_contraction(self):
        gen = rng()
        x = gen.normal(size=(6,5,7)) + np.linspace(-1.6,2.1,7)
        z = gen.normal(size=(13,7))
        report = {}
        for name in ARMS:
            q = 0 if name=="LS" else 4
            report[name] = self.check(augmented(x,3.7,q,name),
                                      enumeration(x,3.7,q,name),z,3.7,q)
        REPORT["product_vs_enumeration"] = report
        self.assertRaises(ValueError,enumeration,np.zeros((40,18,3)),1.,2,"Qswap")
        self.assertRaises(ValueError,augmented,x,1.,0,"Qswap")
        self.assertRaises(ValueError,lift,z,0.,4)
        self.assertRaises(ValueError,lift,z*np.nan,1.,4)

    def test_mixed_weighted_equations(self):
        gen = rng()
        a,b,p = gen.normal(size=(6,5,7))+.8,gen.normal(size=(7,5,7))-.6,gen.normal(size=(9,7))+1
        y = np.array([0,0,0,0,1,1,2,3,3])
        result,s = blocks(a,b,p,y,4)
        z = gen.normal(size=(21,7))
        rms = np.sqrt(np.mean(np.sum(np.vstack((a,b))[:,:,:4]**2,axis=2)))
        self.assertAlmostEqual(rms,s)
        wa,wb,wc = masses(6,7,y,5)
        # Reconstruct D2 independently by counting the class cells.
        ext = np.array([1./(15*(7+(y==c).sum())) for c in range(5)])
        self.assertLess(delta(wa-2./90),1.e-14)
        self.assertLess(delta(wb-ext),1.e-14)
        self.assertLess(delta(wc-ext[y]),1.e-14)
        errors = {}
        for name in ["L0","LS","Q0","Qpost","Qfake","Qswap"]:
            q = 0 if name.startswith("L") else 4
            g,d = direct(p,wc,s,q,y)
            for x,w in ((a,wa),(b,wb)):
                move = .5*w.min() if name in ARMS else 0.
                go,do = direct(x,w-move,s,q)
                g += go
                d += do
                if move:
                    gg,dd = enumeration(x,s,q,name)
                    g += move*w.size*gg
                    d += move*w.size*dd
            errors[name] = self.check(result[name],(g,d),z,s,q)
        errors["LS=L0"] = self.check(result["LS"],result["L0"],z,s,0)
        errors["Qpost=Q0"] = self.check(result["Qpost"],result["Q0"],z,s,4)
        REPORT["mixed_sources_vs_enumeration"] = errors
        self.assertTrue(np.array_equal(result["Qkeep"][0],result["Qswap"][0]))
        self.assertTrue(np.array_equal(result["Qkeep"][1],result["Q0"][1]))
        for arm in ["Qswap","Qfake"]:
            g0,d0 = result["Q0"]
            dg,dd = result[arm][0]-g0,result[arm][1]-d0
            self.assertLess(max(delta(dg[:8,:8]),delta(dg[0]),delta(dd[:8])),1.e-10)
            self.assertGreater(min(delta(dg[1:8,8:]),delta(dg[8:,8:]),delta(dd[8:])),1.e-7)
            REPORT[arm+"_changes"] = {"max_abs_intercept_G":delta(dg[0]),
                "max_abs_linear_gram":delta(dg[:8,:8]),"max_abs_linear_D":delta(dd[:8]),
                "max_abs_cubic":delta(dg[1:8,8:]),"max_abs_quartic":delta(dg[8:,8:]),
                "max_abs_quadratic_D":delta(dd[8:])}
        # Nonuniform transport preserves endpoint mass, yet fails block balance.
        moved = .5*wb
        h = b.mean(1)
        r = b-h[:,None]
        raw = np.einsum("tc,tci,tcj->ij",moved,b,b)
        new = sum(np.einsum("tc,tci,tcj->ij",moved,r+u,r+u) for u in h)/len(h)
        REPORT["naive_half_P1"] = {"endpoint_error":delta(wb-moved-moved),
            "moved_class_mass_range":float(np.ptp(moved.sum(0))),
            "linear_second_moment_change":delta(new-raw)}
        self.assertGreater(delta(new-raw),1.e-5)

    def test_mass(self):
        gen = rng()
        # Synthetic frequencies only. Mimic at most one occurrence per incomplete prompt.
        y = np.repeat(np.arange(18),[34+i+(i<2) for i in range(18)])
        self.assertEqual(len(y),767)
        gen.shuffle(y)
        report = {}
        for t in (40,30):
            a,b,p = masses(t,137,y,18)
            endpoint, moved, donor = [],[],[]
            for w in (a,b):
                d = .5*w.min()
                kept = w-d
                assigned = kept + np.full_like(w,d/len(w))*len(w)
                endpoint.append(delta(assigned-w))
                moved.append(float(d*w.size))
                donor.append(abs(float(d*w.size/len(w)-18*d)))
            official = a.sum(0)
            external = b.sum(0)+np.bincount(y,weights=p,minlength=18)
            error = max(*endpoint,*donor,delta(official-2./54),delta(external-1./54),
                        delta(official+external-1./18),abs(float(a.sum()+b.sum()+p.sum()-1)))
            self.assertLess(error,1.e-14)
            report[str(t)] = dict(max_mass_error=error,moved_mass=moved,
                implicit_combinations=18*(t*t+137**2),real_rows_in_proposed_design=a.size+b.size+p.size)
        REPORT["synthetic_mass"] = report

    def test_597_and_single_row(self):
        gen = rng()
        x = gen.normal(size=(2,2,296))+.3
        z = gen.normal(size=(7,296))
        scale = np.sqrt(np.mean(np.sum(x[:,:,:24]**2,axis=2)))
        F = lift(z,scale)
        self.assertEqual(F.shape,(7,597))
        REPORT["full_width_product"] = self.check(augmented(x,scale,24,"Qswap"),
            enumeration(x,scale,24,"Qswap"),z,scale,24)
        probe = gen.normal(size=(597,18))/np.sqrt(597)
        ix = np.array([3,1,0,3,6,2,4,5])
        perturbed = z.copy()
        perturbed[1:] *= 1.e4
        errs = {"single":delta(lift(z[:1],scale)@probe-(F@probe)[:1]),
                "permute_repeat":delta(lift(z[ix],scale)@probe-(F@probe)[ix]),
                "unrelated":delta((lift(perturbed,scale)@probe)[0]-(F@probe)[0]),
                "svec_isometry":delta(F[:,297:]@F[:,297:].T-(z[:,:24]@z[:,:24].T/scale**2)**2)}
        self.assertLess(max(errs.values()),1.e-12)
        REPORT["fixed_probe_only"] = errs
