import unittest
import numpy as np
from src.feedback_lab import *
from src.eval_metrics import parse_answer,gold_answer,estimate_pass_at_k


class Mathematics(unittest.TestCase):
    def test_enumerated_means_and_covariances(self):
        for p in [[.1,.5,.4],[.8,.1,.1]]:
            for G in [2,4,8]:
                for w in [0,.5,1]:
                    a=exact_moments(p,[1,0,0],w,G);b=enumerate_groups(p,[1,0,0],w,G)
                    np.testing.assert_allclose(a['mean'],a['reward_gradient'],atol=1e-14)
                    np.testing.assert_allclose(b['mean'],a['mean'],atol=2e-13)
                    np.testing.assert_allclose(b['covariance'],a['covariance'],atol=2e-13)

    def test_score_gradient_finite_difference(self):
        z=np.log([.1,.5,.4]);r=np.array([1,0,0])
        g=finite_difference(lambda v:softmax(v)@r,z)
        np.testing.assert_allclose(g,exact_moments(softmax(z),r,1)['mean'],atol=1e-10)

    def test_bernoulli_coordinate_factor(self):
        for p in [.01,.1,.5,.9,.99]:
            for w in [0,.5,1,p]:
                b=bernoulli_moments(p,w,4);c=exact_moments([p,1-p],[1,0],w,4)
                np.testing.assert_allclose(c['mean'],[b['mean'],-b['mean']],atol=1e-14)
                self.assertAlmostEqual(c['trace'],2*b['variance'],places=14)

    def test_optimal_baseline_geometry(self):
        p=[.1,.5,.4];r=[1,0,0];w=optimal_mixture(p,r)
        best=exact_moments(p,r,w)['trace']
        for candidate in np.linspace(0,1,101): self.assertLessEqual(best,exact_moments(p,r,candidate)['trace']+1e-14)
        self.assertNotAlmostEqual(w,.1,places=3)

    def test_centering_erases_arms_and_shrinks_mean(self):
        p=[.1,.5,.4];g=exact_moments(p,[1,0,0],0)['mean']
        for w in [0,.5,1]:
            b=enumerate_groups(p,[1,0,0],w,4,'centered')
            np.testing.assert_allclose(b['mean'],.75*g,atol=1e-14)

    def test_same_group_accuracy_inflates_mean(self):
        p=[.1,.5,.4];g=exact_moments(p,[1,0,0],0)['mean']
        np.testing.assert_allclose(enumerate_groups(p,[1,0,0],0,4,'current_accuracy')['mean'],1.25*g,atol=1e-14)

    def test_selected_denominators(self):
        p=[.1,.5,.4];g=exact_moments(p,[1,0,0],0)['mean'];G=4
        np.testing.assert_allclose(enumerate_groups(p,[1,0,0],1,G,'selected')['mean'],(1-.9**G)/.1*g,atol=1e-14)
        np.testing.assert_allclose(enumerate_groups(p,[1,0,0],0,G,'selected')['mean'],(1-.1**G)/.9*g,atol=1e-14)

    def test_length_and_decoder_change_mean(self):
        for opts in [dict(lengths=[1,2,4]),dict(decoder=[.3,.3,.4])]:
            a=exact_moments([.1,.5,.4],[1,0,0],1,**opts)
            b=exact_moments([.1,.5,.4],[1,0,0],0,**opts)
            np.testing.assert_allclose(a['mean']-b['mean'],a['score_mean'],atol=1e-14)
            self.assertGreater(np.linalg.norm(a['mean']-b['mean']),.01)

    def test_expected_trajectories_identical(self):
        curves=[trajectory([.1,.5,.4],[1,0,0],w) for w in [0,.5,1]]
        for c in curves[1:]:np.testing.assert_allclose(c,curves[0],atol=1e-13)

    def test_pass_rank_reversal(self):
        a=pass_curve([.9,.05]);b=pass_curve([.45,.45])
        self.assertGreater(a[1],b[1]);self.assertLess(a[16],b[16])

    def test_hand_coefficients(self):
        for rewards in [[1,0,1,0],[1]*4,[0]*4]:
            for w in [0,.5,1]:np.testing.assert_equal(coefficients(rewards,w),np.array(rewards)-(1-w))

    def test_verifier_and_pass_estimator(self):
        self.assertEqual(parse_answer(r'answer \boxed{1,200.00}'),'1200')
        self.assertIsNone(parse_answer(r'\boxed{2} then \boxed{'))
        self.assertIsNone(parse_answer(r'\boxed{1/2}'))
        self.assertEqual(gold_answer('work #### -0.50'),'-0.5')
        self.assertEqual(estimate_pass_at_k(4,2,1),.5)
        self.assertEqual(estimate_pass_at_k(4,2,4),1.)


if __name__=='__main__': unittest.main()
