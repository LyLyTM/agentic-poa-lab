import math
import random
import unittest

from agentic_poa_lab.core import *  # noqa: F401,F403


class TestPKappa(unittest.TestCase):
    def test_endpoints(self):
        self.assertEqual(p_kappa(0.0), 0.0)
        self.assertAlmostEqual(p_kappa(1.0), 1 - 1 / math.e, places=12)

    def test_defining_equation(self):
        for k in [0.001, 0.01, 0.1, 0.3, 0.7, 0.99]:
            p = p_kappa(k)
            self.assertAlmostEqual(-math.log(1 - p) - (1 - k) * p, k, places=10)

    def test_monotone_and_above_fixed_bid(self):
        ks = [i / 20 for i in range(21)]
        ps = [p_kappa(k) for k in ks]
        self.assertTrue(all(a < b for a, b in zip(ps, ps[1:])))
        for k in ks[1:-1]:
            self.assertGreater(p_kappa(k), fixed_bid_bound(k))

    def test_sqrt_asymptotic(self):
        for k in [1e-6, 1e-4, 1e-3]:
            self.assertAlmostEqual(p_kappa(k) / math.sqrt(2 * k), 1.0, delta=0.04)

    def test_c_kappa(self):
        self.assertAlmostEqual(c_kappa(1.0), 1.0, places=12)
        self.assertGreater(c_kappa(0.01), 13.0)
        self.assertEqual(approx_bound(0.0, 3, 0.01), 0.0)
        self.assertAlmostEqual(approx_bound(1.0, 3, 0.01),
                               1 - 1 / math.e - 0.03, places=10)


class TestTightMarket(unittest.TestCase):
    def test_distribution_valid(self):
        for k in [0.05, 0.25, 0.5, 1.0]:
            m = TightMarket(k, 64)
            self.assertAlmostEqual(sum(m.dist.values()), 1.0, places=12)
            self.assertAlmostEqual(m.dist[0.0], m.a, places=12)

    def test_welfare_between_p_and_p_plus_1_over_n(self):
        for k in [0.01, 0.05, 0.25, 0.5, 0.9, 1.0]:
            for n in [4, 16, 64, 256]:
                m = TightMarket(k, n)
                self.assertGreaterEqual(m.welfare(), m.p - 1e-12)
                self.assertLessEqual(m.welfare(), m.p + 1.0 / n + 1e-12)

    def test_continuous_welfare_equals_p(self):
        for k in [0.05, 0.25, 0.5, 1.0]:
            self.assertAlmostEqual(continuous_welfare(k), p_kappa(k), delta=1e-6)

    def test_no_robust_deviation_gain(self):
        for k in [0.05, 0.25, 0.5, 1.0]:
            m = TightMarket(k, 128)
            self.assertLess(m.max_deviation_gain(), 1e-9)
            self.assertAlmostEqual(m.robust_profit_bid(0.0), m.a, places=12)

    def test_qstar_caps_every_bid_at_a(self):
        for k in [0.1, 0.5]:
            m = TightMarket(k, 128)
            for i in range(501):
                self.assertLessEqual(m.profit_bid_qstar(i / 500), m.a + 1e-9)

    def test_coverage_exactly_kappa(self):
        for k in [0.05, 0.25, 0.5, 1.0]:
            self.assertAlmostEqual(TightMarket(k, 64).coverage_qstar(), k, places=9)

    def test_kappa_zero(self):
        for n in [4, 16, 64]:
            m = TightMarket(0.0, n)
            self.assertAlmostEqual(m.welfare(), m.h - m.h ** 2 / 4, places=12)

    def test_lemma2_inequality_nearly_tight(self):
        m = TightMarket(0.25, 1024)
        for b in [0.05, 0.1, 0.2, 0.3, 0.44]:
            pr = sum(q for t, q in m.dist.items() if t < b - 1e-15)
            rhs = g_v(1.0, b, 0.25) * pr
            self.assertLessEqual(rhs, m.a + 1e-12)
            self.assertLess(m.a - rhs, 0.001)

    def test_truth_best_bid_beats_a_when_kappa_small(self):
        m = TightMarket(0.05, 256)
        best = max(m.profit_bid_truth(i / 2000) for i in range(2001))
        self.assertGreater(best, 5 * m.a)


class TestLPAndRobustBR(unittest.TestCase):
    def test_lp_max_simple(self):
        val, x = lp_max([3.0, 2.0], [[1.0, 1.0], [2.0, 1.0]], [4.0, 5.0])
        self.assertAlmostEqual(val, 9.0, places=9)

    def test_lp_min_with_equality(self):
        val, x = lp_min([1.0, 2.0], [], [], [[1.0, 1.0]], [1.0])
        self.assertAlmostEqual(val, 1.0, places=9)

    def test_shift_robust_mixture_one_fifth(self):
        pay = [[shift_profits(w)[0], shift_profits(w)[1]] for w in (0.5, 0.9)]
        val, mix = robust_best_response(pay)
        self.assertAlmostEqual(val, 0.26, places=9)
        self.assertAlmostEqual(mix[0], 0.2, places=9)
        self.assertAlmostEqual(mix[1], 0.8, places=9)

    def test_mixing_beats_pure(self):
        pay = [[1.0, 0.0], [0.0, 1.0]]
        val, mix = robust_best_response(pay)
        self.assertAlmostEqual(val, 0.5, places=9)

    def test_shift_coverage_and_welfare(self):
        self.assertAlmostEqual(shift_coverage(0.5), 0.25, places=12)
        self.assertAlmostEqual(shift_welfare(0.7, 0.0), 1.0, places=12)
        # robust welfare beats fixed-prior at every w in interval
        for i in range(9):
            w = 0.5 + 0.05 * i
            self.assertGreater(shift_welfare(w, 0.2), shift_welfare(w, 1.0))


class TestAllocationBound(unittest.TestCase):
    def _bound(self, k, n, eps):
        m = TightMarket(k, n)
        profiles = [(q, (1.0, t, t)) for t, q in sorted(m.dist.items())]
        qm = [{1.0: {}}, {}, {}]; qp = [{1.0: {}}, {}, {}]
        for t, q in m.dist.items():
            qs = k * q + ((1 - k) * m.a if t == 0 else 0) + \
                 ((1 - k) * (1 - m.a) if t == 1.0 else 0)
            qm[0][1.0][(t, t)] = min(q, qs); qp[0][1.0][(t, t)] = max(q, qs)
        for t in m.dist:
            qm[1][t] = {(1.0, t): 1.0}; qp[1][t] = {(1.0, t): 1.0}
            qm[2][t] = {(t, 1.0): 1.0}; qp[2][t] = {(t, 1.0): 1.0}
        return m, profiles, allocation_bound(profiles, qm, qp, eps)

    def test_bound_equals_welfare_minus_eps(self):
        for k, n in [(0.25, 8), (0.5, 8), (1.0, 8)]:
            m, profiles, (bound, mopt, ratio) = self._bound(k, n, 0.0)
            self.assertAlmostEqual(ratio, m.welfare(), places=9)
            self.assertGreater(ratio, lowest_value_share(profiles) + 0.2)
            _, _, (_, _, ratio_eps) = self._bound(k, n, 0.01)
            self.assertAlmostEqual(ratio_eps, ratio - 0.01, places=9)


class TestMarkets(unittest.TestCase):
    def test_truthful_and_uniform_shading_efficient(self):
        rng = random.Random(3)
        prof = random_profiles(rng, 3, [0.0, 0.25, 0.5, 0.75, 1.0], 2000)
        self.assertAlmostEqual(
            evaluate_market(prof, lambda i, v: v)["ratio"], 1.0, places=12)
        self.assertAlmostEqual(
            evaluate_market(prof, lambda i, v: 2 * v / 3)["ratio"], 1.0, places=12)

    def test_welfare_identity_revenue_plus_profits(self):
        rng = random.Random(5)
        prof = random_profiles(rng, 3, [0.0, 0.5, 1.0], 500, correlation=0.5)
        r = evaluate_market(prof, lambda i, v: v * [1.0, 0.5, 0.25][i])
        self.assertAlmostEqual(r["welfare"], r["revenue"] + sum(r["profits"]),
                               places=10)

    def test_independent_twins_welfare_near_one(self):
        m = TightMarket(0.5, 128)
        maxdist = {}
        for t1, q1 in m.dist.items():
            for t2, q2 in m.dist.items():
                maxdist[max(t1, t2)] = maxdist.get(max(t1, t2), 0.0) + q1 * q2
        bids = sorted(m.dist.keys())
        pay = bid_payoffs(1.0, maxdist, bids, tie_win=1.0)
        bb = bids[max(range(len(bids)), key=lambda i: pay[i])]
        w = sum(q * (1.0 if mx <= bb else mx) for mx, q in maxdist.items())
        self.assertGreater(w, 0.99)
        self.assertLess(m.welfare(), 0.55)


if __name__ == "__main__":
    unittest.main()
