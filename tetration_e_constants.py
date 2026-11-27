"""
"e" for each hyperoperation level: the base b with F_b'(0) = 1.

  level 1: F(h+1) = b * F(h)         -> F = b^h            -> e_1 = e
  level 2: F(h+1) = b ** F(h)        -> F = sexp_b (tetration, Kneser) -> e_2
  level 3: F(h+1) = sexp_b(F(h))     -> pentation (slog-type construction) -> e_3
  normalization at every level: F(-1) = 0, F(0) = 1

Results (this script):
  e_2 = 2.3468900308   (Method B stable to ~11 digits under refinement;
                        independent Method A agrees to ~8 digits, converging slowly)
  e_3 ~ 2.2251, e_4 ~ 2.165   (single method, NOT independently verified)
Conjecture: e = e_1 > e_2 > e_3 > ... -> 2

Method A: Walker / "intuitive slog" truncated linear system (mpmath).
Method B: Kouznetsov-type Cauchy integral equation for Kneser's sexp (numpy/scipy),
          completely independent of Method A.
Requires: pip install mpmath numpy scipy
"""
import mpmath as mp
import numpy as np
from scipy.optimize import least_squares, brentq
from scipy.special import lambertw

# ---------------- Method A: intuitive slog (tetration) ----------------
def sexp_deriv0_slog(L, n=120, dps=None):
    """sexp_b'(0) for b = exp(L), via slog(z) = -1 + sum_{k=1..n} c_k z^k,
    slog(b^z) = slog(z) + 1 truncated to n equations."""
    mp.mp.dps = dps or int(1.5 * n) + 30
    A = mp.matrix(n, n); B = mp.matrix(n, 1)
    for k in range(1, n + 1):
        A[0, k - 1] = 1
    B[0] = 1
    for j in range(1, n):
        fj = mp.factorial(j)
        for k in range(1, n + 1):
            A[j, k - 1] = (k * L) ** j / fj - (1 if k == j else 0)
    c = mp.lu_solve(A, B)
    return 1 / sum((k + 1) * c[k] for k in range(n))   # = 1/slog'(1)

# ---------------- Generalization to higher levels (Method A only) -----
def _mul(a, b, M):
    r = [mp.mpf(0)] * M
    for i, x in enumerate(a[:M]):
        if x:
            for j, y in enumerate(b[:M - i]):
                r[i + j] += x * y
    return r

def _compose(f, g, M):          # f(g(w)), g[0] = 0
    r = [mp.mpf(0)] * M; p = [mp.mpf(1)] + [mp.mpf(0)] * (M - 1)
    for k in range(M):
        for i in range(M):
            r[i] += f[k] * p[i]
        p = _mul(p, g, M)
    return r

def _revert(d, M):              # series inverse, d[0] = 0
    u = [mp.mpf(0), 1 / d[1]] + [mp.mpf(0)] * (M - 2)
    for m in range(2, M):
        u[m] = -_compose(d, u, m + 1)[m] / d[1]
    return u

def _superlog(g, N):            # Taylor coeffs of g at 0 (g(0)=1) -> superlog at 1
    A = mp.matrix(N, N); B = mp.matrix(N, 1)
    p = [mp.mpf(1)] + [mp.mpf(0)] * (N - 1)
    for k in range(1, N + 1):
        p = _mul(p, g, N)
        for j in range(N):
            A[j, k - 1] = p[j] - (1 if j == k else 0)
    B[0] = 1
    c = mp.lu_solve(A, B)
    return [mp.mpf(-1)] + [c[i] for i in range(N)]

def _superfunc(c, M):           # invert superlog -> Taylor of superfunction at 0
    d = [sum(c[k] * mp.binomial(k, m) for k in range(m, len(c))) for m in range(M)]
    d[0] = mp.mpf(0)
    u = _revert(d, M); u[0] = mp.mpf(1)
    return u

def level_deriv0(L, level, N=40, dps=250):
    """F'(0) at the given hyperoperation level, base exp(L)."""
    mp.mp.dps = dps
    g = [L ** j / mp.factorial(j) for j in range(N)]   # level 1: b^z
    for _ in range(2, level + 1):
        g = _superfunc(_superlog(g, N), N)
    return g[1]

def e_level(level, N=40):
    mp.mp.dps = 250
    L = mp.findroot(lambda L: level_deriv0(L, level, N) - 1,
                    (mp.mpf('0.75'), mp.mpf('0.8')), solver='secant',
                    tol=mp.mpf(10) ** -15)
    return mp.e ** L

# ---------------- Method B: Cauchy integral (Kneser sexp) --------------
def sexp_deriv0_cauchy(b, A=24, N=200):
    lb = np.log(b)
    L = complex(-lambertw(-lb) / lb)                   # fixed point b^L = L
    if L.imag < 0: L = L.conjugate()
    x, w = np.polynomial.legendre.leggauss(N)
    t = A * (x + 1) / 2; w = w * A / 2
    Lc = np.conj(L)
    def K(z):
        return (-L * (np.log(1 + 1j*A - z) - np.log(-1 + 1j*A - z))
                + Lc * (np.log(1 - 1j*A - z) - np.log(-1 - 1j*A - z))) / (2j*np.pi)
    def Kp(z):
        return (-L * (-1/(1 + 1j*A - z) + 1/(-1 + 1j*A - z))
                + Lc * (-1/(1 - 1j*A - z) + 1/(-1 - 1j*A - z))) / (2j*np.pi)
    def F_at(z, F, der=0):
        E = np.exp(lb * F); G = np.log(F) / lb
        tt = np.concatenate([t, -t]); ww = np.concatenate([w, w])
        EE = np.concatenate([E, E.conj()]); GG = np.concatenate([G, G.conj()])
        z = np.atleast_1d(z)[:, None]; p = 1 + der
        s = (ww*EE/(1 + 1j*tt - z)**p - ww*GG/(-1 + 1j*tt - z)**p).sum(1) / (2*np.pi)
        return s + (Kp(z[:, 0]) if der else K(z[:, 0]))
    lam = np.log(L * lb)
    F0 = L + (1 - L) * np.exp(-abs(lam.imag) * t) * np.exp(1j * lam.real * t)
    def res(u):
        F = u[:N] + 1j * u[N:]
        r = F_at(1j * t, F) - F
        f0 = F_at(0, F)[0] - 1
        return np.concatenate([r.real, r.imag, [10 * f0.real]])
    s = least_squares(res, np.concatenate([F0.real, F0.imag]), method='lm',
                      xtol=1e-15, ftol=1e-15, gtol=1e-15)
    F = s.x[:N] + 1j * s.x[N:]
    return F_at(0, F, der=1)[0].real

if __name__ == '__main__':
    print("Method B, base e : sexp'(0) =", sexp_deriv0_cauchy(np.e), "(known 1.0917673513)")
    e2B = brentq(lambda b: sexp_deriv0_cauchy(b) - 1, 2.3468, 2.3470, xtol=1e-13)
    print("Method B: e_2 =", e2B)
    mp.mp.dps = 30
    L = mp.findroot(lambda L: sexp_deriv0_slog(L, 120) - 1,
                    (mp.mpf('0.85'), mp.mpf('0.86')), solver='secant')
    mp.mp.dps = 30
    print("Method A (n=120): e_2 =", mp.nstr(mp.e ** L, 12))
    for lv in (3, 4):
        print(f"e_{lv} (N=40, rough) =", mp.nstr(e_level(lv), 6))
    mp.mp.dps = 30
    print("base 2, F_n'(0):", [mp.nstr(level_deriv0(mp.log(2), n), 6) for n in (1, 2, 3, 4)])
