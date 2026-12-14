"""Exact finite laws and constructed counterexamples, with no fitted estimators."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/whatsllm/experiments/r11a"))
from moments import augmented

RESULTS = {}


class Counterexamples(unittest.TestCase):
    def test_binary(self):
        h = np.array([-1.,1.])
        z = np.stack((2*h,0*h),axis=1)
        aug = z[:,:,None]-h[:,None,None]+h[None,None,:]
        self.assertTrue(np.array_equal(np.sort(aug[:,0].ravel()),np.sort(aug[:,1].ravel())))
        raw = (z**2).mean(0)
        new = (aug**2).mean((0,2))
        self.assertEqual(float(raw[0]-raw[1]),4.)
        self.assertEqual(float(new[0]-new[1]),0.)
        w = np.array([.75,.25])
        self.assertEqual(float(raw@w),3.)
        self.assertEqual(float(new@w),2.)
        RESULTS["binary"] = {"raw_gap":4.,"transport_gap":0.,"mass_first":.75,
                            "unequal_raw_second":float(raw@w),"unequal_transport_second":float(new@w)}

    def test_18_exact_collapse(self):
        k = 18
        h = np.array([-1.,1.])
        slopes = np.array([1.,0.]+[17./16]*16)
        x = (h[:,None]*slopes)[...,None]
        np.testing.assert_allclose(x.mean(1)[:,0],h)
        scale = np.sqrt(np.mean(x*x))
        f = np.stack((np.ones_like(x[:,:,0]),x[:,:,0],x[:,:,0]**2/scale**2),axis=2)
        raw = f.mean(0)
        rawD = (raw-raw.mean(0)).T/k
        _,swapD = augmented(x,scale,1,"Qswap")
        def gap(d):
            return float((d[2,0]-d[2,1])*k*scale**2)
        mix = .5*(rawD+swapD)
        self.assertAlmostEqual(gap(rawD),1.)
        self.assertAlmostEqual(gap(swapD),-1.)
        self.assertLess(np.max(np.abs(mix[:,0]-mix[:,1])),1.e-14)
        RESULTS["18_class_half_transport"] = {"raw_second_gap":gap(rawD),
              "transport_second_gap":gap(swapD),"mixture_second_gap":gap(mix),
              "max_abs_D_column_gap":float(np.abs(mix[:,0]-mix[:,1]).max())}

    def test_fake_null(self):
        k = 18
        for t in (40,137):
            omega = 2*np.pi/t
            a = np.cos(omega*np.arange(t))
            x = np.broadcast_to(a[:,None,None],(t,k,1))
            _,dreal = augmented(x,1.,1,"Qswap")
            _,dfake = augmented(x,1.,1,"Qfake")
            amp = np.sin(k*omega/2)/(k*np.sin(omega/2))
            theor = .5+amp**2-amp*np.cos(omega*(np.arange(k)-(k-1)/2))
            self.assertLess(np.abs(dreal).max(),1.e-14)
            err = float(np.max(np.abs(k*dfake[2]-(theor-theor.mean()))))
            self.assertLess(err,1.e-12)
            self.assertGreater(np.ptp(dfake[2]),1.e-6)
            RESULTS["pure_topic_T"+str(t)] = {"true_max_abs_D":float(np.abs(dreal).max()),
                "fake_second_range":float(k*np.ptp(dfake[2])),
                "fake_half_mixture_second_range":float(.5*k*np.ptp(dfake[2])),
                "formula_error":err}

    def test_heteroscedastic(self):
        k=18
        H=np.ones((k,k))/k
        P=np.eye(k)-H
        variances=np.arange(1.,k+1)
        S=np.diag(variances)
        moved=np.diag(P@S@P.T+H@S@H.T)
        differential=moved[:,None]-moved[None,:]
        target=variances[:,None]-variances[None,:]
        err=float(np.abs(differential-(1-2/k)*target).max())
        self.assertLess(err,1.e-12)
        RESULTS["heteroscedastic"]={"max_covariance_contrast_error":err,
           "augmented_ratio":float(differential[0,-1]/target[0,-1]),
           "half_ratio":float(.5+.5*differential[0,-1]/target[0,-1])}

    def test_nongaussian(self):
        k=18
        coeff=np.r_[1-1/k,np.full(k-1,-1/k),np.full(k,1/k)]
        shrink=[float(np.sum(coeff**p)) for p in (2,3,4)]
        np.testing.assert_allclose(shrink,[1.,1-3/k+3/k**2,1-4/k+6/k**2-2/k**3],atol=1.e-14,rtol=0)
        # Exact Bernoulli noise law P(-1)=2/3, P(2)=1/3, independently drawn.
        law={0:1.}
        for c in np.rint(k*coeff).astype(int):
            nxt={}
            for s,prob in law.items():
                for val,p in ((-1,2/3),(2,1/3)):
                    nxt[s+c*val]=nxt.get(s+c*val,0.)+p*prob
            law=nxt
        moments=[sum(p*(s/k)**n for s,p in law.items()) for n in (2,3,4)]
        ratios=[moments[0]/2,moments[1]/2,(moments[2]-3*moments[0]**2)/(-6.)]
        err=float(np.max(np.abs(np.array(ratios)-shrink)))
        self.assertLess(err,1.e-12)
        RESULTS["iid_asymmetric_noise"]={"order_2_3_4_cumulant_factors":shrink,
            "exact_law_numeric_error":err}

    def test_keep_distinct(self):
        h=np.array([-2.,-1.,1.,2.])
        x=np.stack((2*h,0*h),axis=1)
        q=x*x/5.
        g,d=augmented(x[:,:,None],np.sqrt(5.),1,"Qswap")
        var0=float(q.var())
        varmix=float(.5*(q*q).mean()+.5*g[2,2]-1.)
        d0=float((q[:,0].mean()-q[:,1].mean())/4)
        dmix=float(.5*d0+.5*d[2,0])
        np.testing.assert_allclose([var0,varmix,d0,dmix],[1.72,1.45,.5,.25],atol=1.e-14,rtol=0)
        RESULTS["keep_distinct"]={"q0_variance":var0,"mixed_variance":varmix,
            "q0_D":d0,"mixed_D":dmix,"keep_amplification":(var0+.001)/(varmix+.001)}
