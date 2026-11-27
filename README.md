# An "e" for each hyperoperation level

For exponentiation, e is the base b with d/dh b^h |_{h=0} = 1.
Apply the same normalization one level up (and further):

| level | recursion (F(0)=1, F(-1)=0) | constant |
|---|---|---|
| 1 | F(h+1) = b·F(h) → b^h | e_1 = e = 2.71828… |
| 2 | F(h+1) = b^F(h) → tetration (Kneser) | **e_2 = 2.3468900308** |
| 3 | F(h+1) = sexp_b(F(h)) → pentation | e_3 ≈ 2.225 (rough) |
| 4 | next level | e_4 ≈ 2.165 (rough) |

- e_2 is computed with two independent methods (Walker's intuitive-slog matrix
  method and a Kouznetsov-type Cauchy integral solver). Method B is stable to
  ~11 digits when the discretization is refined; Method A converges slowly in the
  truncation size (n = 120 agrees to ~8 digits, n = 200 to ~9). For base e,
  sexp_e'(0) = 1.0917673513, matching known values.
- e_3, e_4 use a slog-type construction stacked on the previous level;
  NOT independently verified, only 2–3 digits reliable.
- With the linear approximation sexp(x) = 1 + x on (-1, 0], every level gives exactly e.

**Conjecture:** e = e_1 > e_2 > e_3 > … → 2.
Heuristic: for b = 2 every level passes through F(1) = 2, F(2) = 4, and
F_n'(0) at b = 2 is 0.693, 0.889, 0.945, 0.967 for n = 1..4.

## Run

```
pip install mpmath numpy scipy
python tetration_e_constants.py
```

Expected output (a few minutes):

```
Method B, base e : sexp'(0) = 1.0917673512582715 (known 1.0917673513)
Method B: e_2 = 2.3468900307582587
Method A (n=120): e_2 = 2.34688998724
e_3 (N=40, rough) = 2.22515
e_4 (N=40, rough) = 2.16466
base 2, F_n'(0): ['0.693147', '0.889365', '0.944637', '0.967347']
```
