"""Benchmark 16 bang cho agentic-poa-lab. Chay: python3 benchmarks/bench_agentic_poa.py"""
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agentic_poa_lab.core import *  # noqa: F401,F403


def table(title):
    print(f"\n== {title} ==")


def main():
    t0 = time.time()

    table("1. Duong cong sac p_kappa vs can bid co dinh 1-exp(-kappa) vs sqrt(2kappa)")
    for k in [0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]:
        print(f"kappa={k:<6} p={p_kappa(k):.6f} fixed={fixed_bid_bound(k):.6f} "
              f"sqrt2k={math.sqrt(2*k):.4f} p/sqrt2k={p_kappa(k)/math.sqrt(2*k) if k else 0:.4f} "
              f"C_k={c_kappa(k) if k else float('inf'):.4f}")

    table("2. Chung nhan chat: phuc loi theo luoi N (gap ~ c/N)")
    for k in [0.05, 0.25, 0.5, 1.0]:
        row = []
        for n in [4, 16, 64, 256, 1024]:
            m = TightMarket(k, n)
            row.append(f"N={n}: W={m.welfare():.6f} gap*N={(m.welfare()-m.p)*n:.3f}")
        print(f"kappa={k} p={p_kappa(k):.6f} | " + " | ".join(row))

    table("3. Deviation cua nguoi 1: loi duoi luat that vs Q* vs robust (N=256)")
    for k in [0.05, 0.25, 0.5, 1.0]:
        m = TightMarket(k, 256)
        bids = [i / 2000 for i in range(2001)]
        bt = max(bids, key=m.profit_bid_truth)
        print(f"kappa={k}: a={m.a:.6f} bid0 truth={m.profit_bid_truth(0):.6f} "
              f"best truth bid={bt:.3f} loi={m.profit_bid_truth(bt):.6f} "
              f"loi Q* tai bid do={m.profit_bid_qstar(bt):.6f} "
              f"max robust={max(m.robust_profit_bid(b) for b in bids):.6f} "
              f"gain={m.max_deviation_gain():.2e} coverage Q*={m.coverage_qstar():.6f}")

    table("4. Lemma 2: U1=a so voi g(b) Pr(R<b) (kappa=0.25, N=1024)")
    m = TightMarket(0.25, 1024)
    for b in [0.05, 0.1, 0.2, 0.3, 0.44, 0.6, 0.9]:
        pr = sum(q for t, q in m.dist.items() if t < b - 1e-15)
        rhs = g_v(1.0, b, 0.25) * pr
        print(f"b={b}: g={g_v(1.0,b,0.25):.6f} Pr(R<b)={pr:.6f} RHS={rhs:.6f} "
              f"U1={m.a:.6f} slack={m.a-rhs:.6f}")

    table("5. kappa=0: phuc loi -> 0 theo N")
    for n in [2, 4, 16, 64, 256]:
        m = TightMarket(0.0, n)
        print(f"N={n}: W={m.welfare():.6f} h-h^2/4={m.h-m.h**2/4:.6f} p_0=0")

    table("6. Tuong quan sinh doi la chiu luc: twin doc lap cung bien vs tuong quan hoan hao")
    for k in [0.25, 0.5, 1.0]:
        m = TightMarket(k, 256)
        # max cua hai ban doc lap cua T
        maxdist = {}
        for t1, q1 in m.dist.items():
            for t2, q2 in m.dist.items():
                mx = max(t1, t2)
                maxdist[mx] = maxdist.get(mx, 0.0) + q1 * q2
        bids = sorted(set([0.0] + list(m.dist.keys())))
        pay = bid_payoffs(1.0, maxdist, bids, tie_win=1.0)
        bb = bids[max(range(len(bids)), key=lambda i: pay[i])]
        # phuc loi neu nguoi 1 bid bb (thang khi max<=bb), nguoc lai rival max thang
        w_indep = sum(q * (1.0 if mx <= bb else mx) for mx, q in maxdist.items())
        w_indep0 = sum(q * (1.0 if mx == 0 else mx) for mx, q in maxdist.items())
        print(f"kappa={k}: tuong quan W={m.welfare():.6f} a={m.a:.6f} | doc lap: "
              f"P(max=0)={maxdist.get(0.0,0):.6f} best bid={bb:.4f} loi={max(pay):.6f} "
              f"W(best)={w_indep:.6f} W(bid0)={w_indep0:.6f}")

    table("7. So rival sinh doi: 1 rival pha can bang, >=2 rival giu nguyen")
    for rivals in [1, 2, 3, 5]:
        # rival loai T bid T, doi thu bid 0 (nguoi 1) va cac twin bid T.
        # Deviation bid epsilon<T: thang neu khong co twin.
        t = 0.4
        gain = (t - 0.001) if rivals == 1 else 0.0
        print(f"rivals={rivals}: loi deviation cua rival T=0.4 xuong bid 0.001 = {gain:.3f} "
              f"(bid T loi 0)")

    table("8. Quy tac hoa: nguoi 1 thua hoa tai 0")
    for k in [0.25, 0.5, 1.0]:
        m = TightMarket(k, 256)
        w_lose = m.expected_t()  # T thang ke ca T=0 (phuc loi 0)
        print(f"kappa={k}: W thang-hoa={m.welfare():.6f} W thua-hoa(bid0)={w_lose:.6f} "
              f"chenh=a={m.a:.6f} loi bid0 thua-hoa=0, deviation epsilon loi~a")

    table("9. Theorem 4: phat eps, C_kappa no khi kappa nho (n=3, M=1)")
    for k in [0.01, 0.05, 0.25, 0.5, 1.0]:
        eps_half = p_kappa(k) / (2 * 3 * c_kappa(k))
        print(f"kappa={k}: p={p_kappa(k):.6f} C={c_kappa(k):.4f} "
              f"can eps=0.0025: {approx_bound(k,3,0.0025):.6f} "
              f"eps=0.01: {approx_bound(k,3,0.01):.6f} eps lam mat nua can={eps_half:.6f}")

    table("10. Dich chuyen App C.2: fixed-prior w=0.7 vs robust [0.5,0.9] vs informed")
    pay = [[shift_profits(w)[0], shift_profits(w)[1]] for w in (0.5, 0.9)]
    val, mix = robust_best_response(pay)
    print(f"robust maximin={val:.6f} hon hop (thap,cao)=({mix[0]:.4f},{mix[1]:.4f})")
    for w in [0.5, 0.6, 0.7, 0.8, 0.9]:
        lo, hi = shift_profits(w)
        fixed_low = 1.0 if shift_profits(0.7)[0] > shift_profits(0.7)[1] else 0.0
        informed_low = 1.0 if lo > hi else 0.0
        kap = shift_coverage(w)
        print(f"w={w}: loi thap={lo:.4f} cao={hi:.4f} kappa(w)={kap:.4f} "
              f"p_kappa={p_kappa(kap):.4f} W fixed={shift_welfare(w,fixed_low):.4f} "
              f"W robust={shift_welfare(w,mix[0]):.4f} W informed={shift_welfare(w,informed_low):.4f} "
              f"loi robust={mix[0]*lo+mix[1]*hi:.4f}")

    table("11. Can phan bo Eq.15 tren chung nhan chat vs lowest-value vs phuc loi that")
    for k, n in [(0.05, 8), (0.25, 8), (0.5, 4), (0.5, 16), (1.0, 8)]:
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
        for eps in [0.0, 0.0025, 0.01]:
            bound, mopt, ratio = allocation_bound(profiles, qm, qp, eps)
            print(f"kappa={k} N={n} eps={eps}: can LP={ratio:.6f} W that={m.welfare():.6f} "
                  f"lowest={lowest_value_share(profiles):.6f} p_kappa={m.p:.6f} "
                  f"Thm4={approx_bound(k,3,eps):.6f}")

    table("12. Chien luoc don gian tren thi truong ngau nhien tuong quan (khong phai can bang)")
    rng = random.Random(7)
    types = [0.0, 0.25, 0.5, 0.75, 1.0]
    for corr in [0.0, 0.5, 1.0]:
        prof = random_profiles(rng, 3, types, 4000, correlation=corr)
        strats = {
            "truthful": lambda i, v: v,
            "shade 2/3": lambda i, v: 2 * v / 3,
            "shade lech (1,.5,.25)": lambda i, v: v * [1.0, 0.5, 0.25][i],
            "bid 0 tat ca": lambda i, v: 0.0,
            "nguoi1 bid0, rival truthful": lambda i, v: 0.0 if i == 0 else v,
        }
        out = " | ".join(f"{name}={evaluate_market(prof, fn)['ratio']:.4f}"
                         for name, fn in strats.items())
        print(f"corr={corr}: {out} lowest={lowest_value_share(prof):.4f}")

    table("13. Sai lech forecast: thiet ke kappa nhung luat that khac (nguoi 1 van bid 0)")
    for k in [0.25, 0.5]:
        m = TightMarket(k, 256)
        for name, dist in [("dung luat", m.dist),
                           ("T=0.5 chac chan", {0.5: 1.0}),
                           ("T=0 chac chan", {0.0: 1.0}),
                           ("T=1 chac chan", {1.0: 1.0}),
                           ("deu tren luoi T", {t: 1/len(m.dist) for t in m.dist})]:
            w = sum(q * (1.0 if t == 0 else t) for t, q in dist.items())
            print(f"kappa thiet ke={k} {name}: W={w:.6f} (p_kappa={m.p:.6f})")

    table("14. Luoi bid h: gain deviation tren luoi vs lien tuc (chung nhan kappa=0.5)")
    m = TightMarket(0.5, 64)
    for h in [0.1, 0.05, 0.01, 0.002]:
        grid = [i * h for i in range(int(1 / h) + 1)]
        gain_grid = max(m.robust_profit_bid(b) for b in grid) - m.a
        print(f"h={h}: gain tren luoi={gain_grid:.2e} (can epsilon=h={h}) "
              f"gain lien tuc={m.max_deviation_gain():.2e}")

    table("15. Gop hang muc kappa khac nhau (Eq. 13): can gop vs kappa min")
    cats = [(0.6, 0.5, 1.0), (0.4, 0.05, 2.0)]  # (trong so, kappa, M_x)
    pooled = sum(w * mx * p_kappa(k) for w, k, mx in cats) / sum(w * mx for w, k, mx in cats)
    print(f"hang muc {cats}: can gop={pooled:.6f} can kappa-min={p_kappa(0.05):.6f} "
          f"can kappa TB co trong so M={p_kappa(sum(w*mx*k for w,k,mx in cats)/sum(w*mx for w,k,mx in cats)):.6f}")

    table("16. Phan chia phuc loi chung nhan: doanh thu / loi nguoi 1 / loi rival")
    for k in [0.05, 0.25, 0.5, 1.0]:
        m = TightMarket(k, 1024)
        rev = m.expected_t()  # rival thang tra T; nguoi 1 thang tra 0
        print(f"kappa={k}: W={m.welfare():.6f} doanh thu={rev:.6f} ({rev/m.welfare():.1%}) "
              f"loi nguoi1=a={m.a:.6f} ({m.a/m.welfare():.1%}) loi rival=0 "
              f"P(nguoi1 thang)=a={m.a:.6f} E[T]={m.expected_t():.6f}")

    print(f"\nTong thoi gian: {time.time()-t0:.1f} giay")


if __name__ == "__main__":
    main()
