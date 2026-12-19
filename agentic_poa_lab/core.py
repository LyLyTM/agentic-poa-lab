"""Mo phong Price of Anarchy cua dau gia first-price agentic market
duoi bat dinh phan phoi (arXiv:2612.26081).

Cai dat trung thanh cac doi tuong chinh cua bai bao:
- p_kappa: nghiem cua -log(1-p) - (1-kappa) p = kappa (Eq. 8),
  can sac phan phuc loi o can bang robust chinh xac.
- Chung nhan chat ba nha cung cap (Proposition 3, Appendix B):
  gia tri (1, T, T), bid (0, T, T), T = h ceil(X/h) voi
  F(t) = a / g(t), g = g_1, a = g(p_kappa); tap mo ho cua nguoi 1
  la doan thang noi luat that voi luat bat loi Q*.
- Oracle best-response robust: LP maximin tren hon hop bid
  (simplex tu cai, khong phu thuoc thu vien ngoai).
- Can phan bo Eq. (15): LP toi thieu phuc loi duoi rang buoc
  khich le nang bid, cho thi truong cu the.
- Vi du dich chuyen co kiem soat Appendix C.2.
"""
import math
import random
from itertools import product

# ---------------------------------------------------------------- p_kappa

def p_kappa(kappa):
    """Nghiem duy nhat p trong (0,1) cua -log(1-p)-(1-kappa)p = kappa."""
    if kappa <= 0:
        return 0.0
    if kappa >= 1:
        return 1.0 - 1.0 / math.e
    lo, hi = 0.0, 1.0 - 1e-15
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        val = -math.log(1.0 - mid) - (1.0 - kappa) * mid
        if val < kappa:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def fixed_bid_bound(kappa):
    """Can yeu 1 - exp(-kappa) tu deviation bid co dinh (Table 1)."""
    return 1.0 - math.exp(-kappa)


def c_kappa(kappa):
    """He so phat sai so xap xi C_kappa = -log(1-p_kappa)/kappa (Thm 4)."""
    if kappa <= 0:
        return math.inf
    return -math.log(1.0 - p_kappa(kappa)) / kappa


def approx_bound(kappa, n, eps, m=1.0):
    """Can Theorem 4: max(0, p_kappa - n C_kappa eps / M)."""
    if kappa <= 0:
        return 0.0
    return max(0.0, p_kappa(kappa) - n * c_kappa(kappa) * eps / m)


def g_v(v, b, kappa):
    """g_v(b) = kappa (v-b) / (kappa + (1-kappa) b/v)  (Lemma 2, Eq. 10)."""
    if v <= 0:
        return 0.0
    return kappa * (v - b) / (kappa + (1.0 - kappa) * b / v)


# ---------------------------------------------------------------- LP simplex

def lp_max(c, a_ub, b_ub):
    """max c.x  s.t. a_ub x <= b_ub, x >= 0.  b_ub >= 0.

    Simplex dang bang voi quy tac Bland. Tra (gia tri, x) hoac
    (inf, None) neu khong bi chan, (-inf, None) neu vo nghiem
    (chi xay ra khi co b_ub am, khong dung o day).
    """
    n = len(c)
    m = len(a_ub)
    # Bang: hang 0 muc tieu, m hang rang buoc; cot: n bien + m slack + RHS
    width = n + m + 1
    tab = [[0.0] * width for _ in range(m + 1)]
    for j in range(n):
        tab[0][j] = -c[j]
    for i in range(m):
        for j in range(n):
            tab[i + 1][j] = a_ub[i][j]
        tab[i + 1][n + i] = 1.0
        tab[i + 1][-1] = b_ub[i]
    basis = [n + i for i in range(m)]
    for _ in range(100000):
        # cot vao: chi so nho nhat co he so am (Bland)
        enter = -1
        for j in range(n + m):
            if tab[0][j] < -1e-11:
                enter = j
                break
        if enter < 0:
            x = [0.0] * n
            for i in range(m):
                if basis[i] < n:
                    x[basis[i]] = tab[i + 1][-1]
            return tab[0][-1], x
        # hang ra: ti so nho nhat, hoa thi chi so co so nho nhat (Bland)
        leave, best = -1, None
        for i in range(m):
            coef = tab[i + 1][enter]
            if coef > 1e-11:
                ratio = tab[i + 1][-1] / coef
                if best is None or ratio < best[0] - 1e-12 or (
                        abs(ratio - best[0]) <= 1e-12 and basis[i] < best[1]):
                    best, leave = (ratio, basis[i]), i
        if leave < 0:
            return math.inf, None
        piv = tab[leave + 1][enter]
        tab[leave + 1] = [v / piv for v in tab[leave + 1]]
        for i in range(m + 1):
            if i != leave + 1 and abs(tab[i][enter]) > 1e-14:
                factor = tab[i][enter]
                tab[i] = [a - factor * b for a, b in zip(tab[i], tab[leave + 1])]
        basis[leave] = enter
    raise RuntimeError("simplex khong hoi tu")


def lp_min(c, a_ub, b_ub, a_eq=None, b_eq=None):
    """min c.x s.t. a_ub x <= b_ub, a_eq x = b_eq, x >= 0.

    Dua ve lp_max bang doi dau; dang thuc tach thanh hai bat dang thuc
    chi dung khi b_eq >= 0 sau khi nhan -1 tung hang can thiet:
    o day moi hang dang thuc duoc viet ca hai chieu voi RHS duong
    bang cach dung bien phu? Don gian hon: dung phuong phap hai pha
    qua lp_max tren bai toan doi ngau khi chi co rang buoc <= va =.
    Cai dat truc tiep: chuyen thanh max -c.x voi cac rang buoc
    a_ub x <= b_ub, a_eq x <= b_eq, -a_eq x <= -b_eq; RHS am duoc
    xu ly bang simplex hai pha rieng ben duoi.
    """
    rows, rhs = [], []
    for row, b in zip(a_ub, b_ub):
        rows.append(list(row)); rhs.append(b)
    if a_eq:
        for row, b in zip(a_eq, b_eq):
            rows.append(list(row)); rhs.append(b)
            rows.append([-v for v in row]); rhs.append(-b)
    val, x = _lp_max_general([-v for v in c], rows, rhs)
    if x is None:
        return val, None
    return -val, x


def _lp_max_general(c, a_ub, b_ub):
    """max c.x, a_ub x <= b_ub, x >= 0, RHS tuy y: simplex hai pha
    voi bien nhan tao cho hang RHS am."""
    n = len(c)
    rows, rhs = [], []
    for row, b in zip(a_ub, b_ub):
        if b < 0:
            rows.append([-v for v in row]); rhs.append(-b)
            # bat dang thuc dao chieu: -row x >= -b  ->  row x <= b
            # giu nguyen dang <= voi RHS am khong duoc; danh dau hang >=
            rows[-1] = list(row); rhs[-1] = b
        else:
            rows.append(list(row)); rhs.append(b)
    # Neu co RHS am, dung phuong phap bien nhan tao tren dang chuan:
    if any(b < -1e-12 for b in rhs):
        return _lp_two_phase(c, rows, rhs)
    return lp_max(c, rows, rhs)


def _lp_two_phase(c, a_ub, b_ub):
    """max c.x, a_ub x <= b_ub, x>=0 bang simplex hai pha (Bland).

    Bien: x (n), slack/surplus (m), nhan tao cho hang RHS am.
    """
    n = len(c); m = len(a_ub)
    neg = [i for i in range(m) if b_ub[i] < 0]
    n_art = len(neg)
    art_of = {row: k for k, row in enumerate(neg)}
    width = n + m + n_art + 1
    tab = [[0.0] * width for _ in range(m + 1)]
    basis = []
    for i in range(m):
        sgn = -1.0 if b_ub[i] < 0 else 1.0
        for j in range(n):
            tab[i + 1][j] = sgn * a_ub[i][j]
        tab[i + 1][n + i] = sgn  # slack (+1) hoac surplus (-1)
        tab[i + 1][-1] = sgn * b_ub[i]
        if i in art_of:
            tab[i + 1][n + m + art_of[i]] = 1.0
            basis.append(n + m + art_of[i])
        else:
            basis.append(n + i)

    def pivot(leave, enter):
        piv = tab[leave + 1][enter]
        tab[leave + 1] = [v / piv for v in tab[leave + 1]]
        for i in range(m + 1):
            if i != leave + 1 and abs(tab[i][enter]) > 1e-14:
                f = tab[i][enter]
                tab[i] = [a - f * b for a, b in zip(tab[i], tab[leave + 1])]
        basis[leave] = enter

    def run(allowed):
        for _ in range(100000):
            enter = -1
            for j in allowed:
                if tab[0][j] < -1e-11:
                    enter = j; break
            if enter < 0:
                return True
            leave, best = -1, None
            for i in range(m):
                coef = tab[i + 1][enter]
                if coef > 1e-11:
                    ratio = tab[i + 1][-1] / coef
                    if best is None or ratio < best[0] - 1e-12 or (
                            abs(ratio - best[0]) <= 1e-12 and basis[i] < best[1]):
                        best, leave = (ratio, basis[i]), i
            if leave < 0:
                return False  # khong bi chan
            pivot(leave, enter)
        raise RuntimeError("simplex khong hoi tu")

    if n_art:
        # Pha 1: toi thieu tong bien nhan tao
        for k in range(n_art):
            tab[0][n + m + k] = 1.0
        for i in range(m):
            if basis[i] >= n + m:
                tab[0] = [a - b for a, b in zip(tab[0], tab[i + 1])]
        if not run(range(n + m + n_art)):
            return -math.inf, None
        if tab[0][-1] < -1e-9:
            return -math.inf, None  # vo nghiem
        # Day bien nhan tao con trong co so ra
        for i in range(m):
            if basis[i] >= n + m:
                for j in range(n + m):
                    if abs(tab[i + 1][j]) > 1e-9:
                        pivot(i, j); break
    # Pha 2
    tab[0] = [0.0] * width
    for j in range(n):
        tab[0][j] = -c[j]
    for i in range(m):
        if basis[i] < n and abs(c[basis[i]]) > 0:
            f = c[basis[i]]
            tab[0] = [a + f * b for a, b in zip(tab[0], tab[i + 1])]
    if not run(range(n + m)):
        return math.inf, None
    x = [0.0] * n
    for i in range(m):
        if basis[i] < n:
            x[basis[i]] = tab[i + 1][-1]
    return tab[0][-1], x


# ------------------------------------------------- chung nhan chat Prop. 3

class TightMarket:
    """Thi truong ba nguoi cua Proposition 3 tai (kappa, N).

    Gia tri (1, T, T); bid can bang (0, T, T); nguoi 1 thang hoa.
    T = h ceil(X/h), h = 1/N, X co CDF F(t) = a/g(t) tren [0, p].
    kappa = 0: T = 1 voi xac suat h/2, h/2 con lai.
    """

    def __init__(self, kappa, n_grid):
        self.kappa = kappa
        self.N = n_grid
        self.h = 1.0 / n_grid
        if kappa <= 0:
            self.p = 0.0
            self.a = 0.0
            self.dist = {self.h / 2: 1.0 - self.h / 2, 1.0: self.h / 2}
        else:
            self.p = p_kappa(kappa)
            self.a = g_v(1.0, self.p, kappa)
            self.dist = self._discretize()

    def cdf_x(self, t):
        """F(t) = a / g(t) tren [0, p]; F(0) = a (khoi luong tai 0)."""
        if t < 0:
            return 0.0
        if t >= self.p:
            return 1.0
        return self.a / g_v(1.0, t, self.kappa)

    def _discretize(self):
        dist = {}
        prev = 0.0
        k = 0
        while True:
            t = k * self.h
            # T <= t  <=>  X <= t (t la boi cua h, ke ca t=0)
            cdf = self.cdf_x(min(t, self.p)) if t < self.p else 1.0
            mass = cdf - prev
            if mass > 0:
                dist[t] = mass
            prev = cdf
            if cdf >= 1.0 - 1e-15:
                break
            k += 1
            if k > self.N + 2:
                break
        return dist

    def expected_t(self):
        return sum(t * q for t, q in self.dist.items())

    def welfare(self):
        """Nguoi 1 thang khi T = 0 (gia tri 1), nguoc lai rival T thang."""
        return sum(q * (1.0 if t == 0 else t) for t, q in self.dist.items())

    def profit_bid_truth(self, b):
        """Loi nhuan nguoi 1 bid b duoi luat that (thang hoa voi T)."""
        return (1.0 - b) * sum(q for t, q in self.dist.items() if t <= b + 1e-15)

    def profit_bid_qstar(self, b):
        """Loi nhuan duoi luat bat loi Q* (kappa > 0).

        Q* = kappa P_r + (1-kappa)[a delta_0 + (1-a) delta_1].
        """
        k = self.kappa
        win_truth = sum(q for t, q in self.dist.items() if t <= b + 1e-15)
        win_contam = self.a + ((1.0 - self.a) if b >= 1.0 - 1e-15 else 0.0)
        return (1.0 - b) * (k * win_truth + (1.0 - k) * win_contam)

    def robust_profit_bid(self, b):
        """Min tren doan thang [P_r, Q*]: min hai dau mut (tuyen tinh)."""
        return min(self.profit_bid_truth(b), self.profit_bid_qstar(b))

    def max_deviation_gain(self, grid=2001):
        """Loi deviation lon nhat cua nguoi 1 so voi bid 0 (robust)."""
        base = self.robust_profit_bid(0.0)
        best = max(self.robust_profit_bid(i / (grid - 1)) for i in range(grid))
        return best - base

    def coverage_qstar(self):
        """min_t Q*(t)/P(t): phai >= kappa, cham dung kappa ngoai {0,1}."""
        k = self.kappa
        ratios = []
        for t, q in self.dist.items():
            qstar = k * q
            if t == 0:
                qstar += (1 - k) * self.a
            if t == 1.0:
                qstar += (1 - k) * (1 - self.a)
            ratios.append(qstar / q)
        return min(ratios)


def continuous_welfare(kappa):
    """a + E[X] = p_kappa dang dong (chung minh Prop. 3)."""
    if kappa <= 0:
        return 0.0
    p = p_kappa(kappa)
    a = g_v(1.0, p, kappa)
    # E[X] = int_0^p (1 - F) dt, tich phan so kiem chung dang dong
    steps = 20000
    s = 0.0
    for i in range(steps):
        t = p * (i + 0.5) / steps
        s += (1.0 - a / g_v(1.0, t, kappa)) * p / steps
    return a + s


# ------------------------------------------- oracle best response robust

def robust_best_response(payoffs):
    """payoffs[q][b]: loi nhuan bid thuan b duoi forecast q.

    Tra (gia tri maximin, hon hop toi uu tren cac bid) bang LP:
    max t  s.t. sum_b x_b payoffs[q][b] >= t moi q, sum x = 1, x>=0.
    Bien (x, t+, t-); rang buoc viet dang <=.
    """
    nb = len(payoffs[0])
    # bien: x_0..x_{nb-1}, t_pos, t_neg
    c = [0.0] * nb + [1.0, -1.0]
    rows, rhs = [], []
    for q in payoffs:
        row = [-v for v in q] + [1.0, -1.0]
        rows.append(row); rhs.append(0.0)
    rows.append([1.0] * nb + [0.0, 0.0]); rhs.append(1.0)
    rows.append([-1.0] * nb + [0.0, 0.0]); rhs.append(-1.0)
    val, x = _lp_max_general(c, rows, rhs)
    return val, x[:nb]


def bid_payoffs(v, rival_max_dist, bids, tie_win=1.0):
    """Loi nhuan tung bid thuan khi bid doi thu cao nhat ~ rival_max_dist
    (dict bid -> xac suat); thang hoa voi xac suat tie_win."""
    out = []
    for b in bids:
        win = sum(q for r, q in rival_max_dist.items()
                  if r < b - 1e-15 or (abs(r - b) <= 1e-15 and tie_win))
        if tie_win not in (0.0, 1.0):
            win = sum(q for r, q in rival_max_dist.items() if r < b - 1e-15) \
                + tie_win * sum(q for r, q in rival_max_dist.items()
                                if abs(r - b) <= 1e-15)
        out.append((v - b) * win)
    return out


# ------------------------------------------------ can phan bo Eq. (15)

def allocation_bound(profiles, q_minus, q_plus, eps=0.0):
    """Can duoi phuc loi cho thi truong cu the (Eq. 15, App. C.1).

    profiles: list (xac suat, tuple gia tri). q_minus[i][v][h],
    q_plus[i][v][h]: min/max xac suat profile doi thu h tren tap mo ho
    cua nguoi i tai loai v. Bien a_j(s) xac suat thang.
    Tra (can phuc loi tuyet doi, M, ti le).
    """
    n = len(profiles[0][1])
    s_count = len(profiles)
    # bien a[s*n + j]
    c = []
    for prob, vals in profiles:
        for j in range(n):
            c.append(prob * vals[j])
    rows, rhs = [], []
    # rang buoc Eq.15: (v-t) sum_h q^-(h) sum_{j: s_j<=t} a_j(s)
    #                  - t sum_h q^+(h) a_i(s) <= eps
    # s = profile co nguoi i loai v, doi thu h.
    index = {vals: s for s, (_, vals) in enumerate(profiles)}
    for i in range(n):
        for v, qm in q_minus[i].items():
            qp = q_plus[i][v]
            thresholds = sorted({vals[j] for _, vals in profiles
                                 for j in range(n) if vals[j] < v})
            for t in thresholds:
                row = [0.0] * (s_count * n)
                for h, qminus in qm.items():
                    vals = list(h)
                    vals.insert(i, v)
                    s = index.get(tuple(vals))
                    if s is None:
                        continue
                    for j in range(n):
                        if vals[j] <= t:
                            row[s * n + j] += (v - t) * qminus
                    row[s * n + i] -= t * qp.get(h, 0.0)
                rows.append(row); rhs.append(eps)
    a_eq, b_eq = [], []
    for s in range(s_count):
        row = [0.0] * (s_count * n)
        for j in range(n):
            row[s * n + j] = 1.0
        a_eq.append(row); b_eq.append(1.0)
    val, _x = lp_min(c, rows, rhs, a_eq, b_eq)
    m_opt = sum(prob * max(vals) for prob, vals in profiles)
    return val, m_opt, (val / m_opt if m_opt > 0 else 0.0)


def lowest_value_share(profiles):
    m_opt = sum(p * max(v) for p, v in profiles)
    low = sum(p * min(v) for p, v in profiles)
    return low / m_opt if m_opt > 0 else 0.0


# --------------------------------------- vi du dich chuyen App. C.2

SHIFT_T = (0.0, 0.5, 1.0)
SHIFT_FC = (0.42, 0.02, 0.56)
SHIFT_FS = (0.02, 0.62, 0.36)


def shift_law(w):
    return tuple(w * a + (1 - w) * b for a, b in zip(SHIFT_FC, SHIFT_FS))


def shift_profits(w):
    """(loi bid thap 0+, loi bid cao 1/2+) cua nguoi 1 gia tri 1,
    rival sinh doi bid T."""
    q = shift_law(w)
    return q[0], (q[0] + q[1]) / 2.0


def shift_welfare(w, prob_low):
    """Phuc loi khi nguoi 1 bid thap voi xac suat prob_low, cao con lai.
    Bid cao thang T<=1/2 (phuc loi 1), T=1 rival thang (1): luon 1.
    Bid thap: T=0 thang (1), T=1/2 rival (1/2), T=1 rival (1)."""
    q = shift_law(w)
    low = q[0] * 1.0 + q[1] * 0.5 + q[2] * 1.0
    return prob_low * low + (1 - prob_low) * 1.0


def shift_coverage(w, w_lo=0.5, w_hi=0.9):
    """kappa(w) cua khoang mo ho [w_lo, w_hi] (chi nguoi 1, loai 1)."""
    q = shift_law(w)
    return min(shift_law(z)[k] / q[k]
               for z in (w_lo, w_hi) for k in range(3) if q[k] > 0)


# ------------------------------------------------- thi truong ngau nhien

def evaluate_market(profiles, bid_fn, tie="first"):
    """profiles: list (prob, vals); bid_fn(i, v) -> bid (tat dinh).
    Tra dict phuc loi, doanh thu, loi nhuan, M, ti le, nguoi thang."""
    welfare = revenue = 0.0
    profits = None
    m_opt = sum(p * max(v) for p, v in profiles)
    for prob, vals in profiles:
        bids = [bid_fn(i, vals[i]) for i in range(len(vals))]
        top = max(bids)
        winners = [i for i, b in enumerate(bids) if abs(b - top) < 1e-15]
        if tie == "first":
            win = {winners[0]: 1.0}
        else:  # uniform
            win = {i: 1.0 / len(winners) for i in winners}
        if profits is None:
            profits = [0.0] * len(vals)
        for i, share in win.items():
            welfare += prob * share * vals[i]
            revenue += prob * share * bids[i]
            profits[i] += prob * share * (vals[i] - bids[i])
    return {"welfare": welfare, "revenue": revenue, "profits": profits,
            "M": m_opt, "ratio": welfare / m_opt if m_opt else 0.0}


def random_profiles(rng, n, types, count, correlation=0.0):
    """Profile gia tri tu luoi types; correlation: xac suat dung chung
    mot chi so loai cho moi nguoi (tuong quan hoan hao)."""
    raw = {}
    for _ in range(count):
        if rng.random() < correlation:
            idx = [rng.randrange(len(types))] * n
        else:
            idx = [rng.randrange(len(types)) for _ in range(n)]
        vals = tuple(types[k] for k in idx)
        raw[vals] = raw.get(vals, 0.0) + 1.0 / count
    return sorted((p, v) for v, p in raw.items())


def symmetric_ipv_bid(v, n):
    """Bid can bang Bayesian IPV deu [0,1], n nguoi: (n-1)/n v."""
    return (n - 1) / n * v
