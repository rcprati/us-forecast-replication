"""
Sensitivity of the correlated-error calibration null (Sec. 5.2 and Sec. 6) to its assumptions. Exploratory; does not change any pre-registered quantity. Seed 61.
Variants of the Gaussian-copula null of us_null_model.py (all keep the marginal P(y_i = 1) = p_i exact):
  base        : rho as in the main text (House 0.12/0.02, President 0.20, Senate 0.005; the 2026 values are the pre-registered ones)
  rho x0.5    : national and state shares halved
  rho x1.5    : national and state shares multiplied by 1.5
  +region     : an additional shared shock of a Census region (4 regions), rho_r = 0.03, on top of the base shares
  t(10), t(5) : t-copula: the whole latent error is divided by sqrt(W/nu), W ~ chi2(nu) shared by all units (tail dependence); marginals stay exact through the t quantile
  Senate rho_n = 0.12 (upper end of the range across reference forecasters), in the Senate only.
PART 1 (historical): fraction of forecaster-cycles of the JHK database (>= 30 units) that reject (p < 0.05, two-sided) for alpha-beta and for BS, per office and variant. Rho is NOT re-estimated under each variant (the point is how conclusions change if the shares were mis-specified).
PART 2 (2026): simulated [5%; 50%; 95%] of alpha-beta, BS/BS_cal and Democratic seats for the final Split Ticket capture, per variant.
Inputs (third-party data, not distributed): argument 1 = JHK file (default data/jhk/jhk_output.csv); arguments 2 and 3 = Split Ticket House and Senate files of the final capture.
Run from the repository root:  python code/us_null_sensitivity.py data/jhk/jhk_output.csv house_final.csv senate_final.csv
Outputs: outputs_local/us_null_sensitivity_hist.csv and outputs_local/us_null_sensitivity_2026.csv.
"""
import os, sys, numpy as np, pandas as pd
from scipy.stats import norm, t as tdist
import us_null_model as M
os.makedirs('outputs_local', exist_ok=True)
rng = np.random.default_rng(61)
REGION = {s: r for r, ss in {'NE': 'CT ME MA NH RI VT NJ NY PA', 'MW': 'IL IN MI OH WI IA KS MN MO NE ND SD', 'S': 'DE FL GA MD NC SC VA DC WV AL KY MS TN AR LA OK TX', 'W': 'AZ CO ID MT NV NM UT WY AK CA HI OR WA'}.items() for s in ss.split()}
def sim(p, est, rn, rs, rr, nu, B):
    n = len(p); eu = {e: i for i, e in enumerate(pd.unique(est))}; gi = np.array([eu[e] for e in est]); zn = rng.normal(size=(B, 1)); eps = rng.normal(size=(B, n))
    tot = rn + rs + rr; e = np.sqrt(rn) * zn + np.sqrt(max(1 - tot, 1e-9)) * eps
    if rs > 0: e = e + np.sqrt(rs) * rng.normal(size=(B, len(eu)))[:, gi]
    if rr > 0:
        reg = np.array([REGION.get(s, 'S') for s in est]); ur = {r: i for i, r in enumerate(sorted(set(reg)))}; ri = np.array([ur[r] for r in reg]); e = e + np.sqrt(rr) * rng.normal(size=(B, len(ur)))[:, ri]
    if nu is None: return (norm.ppf(p)[None, :] + e > 0).astype(np.float64)
    W = rng.chisquare(nu, size=(B, 1)); return (e / np.sqrt(W / nu) > -tdist.ppf(p, nu)[None, :]).astype(np.float64)
def variants(office, rho):
    rn, rs = rho; v = {'base': (rn, rs, 0, None), 'rho x0.5': (rn * .5, rs * .5, 0, None), 'rho x1.5': (rn * 1.5, rs * 1.5, 0, None), '+region 0.03': (rn, rs, 0.03, None), 't(10)': (rn, rs, 0, 10), 't(5)': (rn, rs, 0, 5)}
    if office == 'senate': v['rho_n 0.12'] = (0.12, 0, 0, None)
    return v
RHO = {'house': (0.12, 0.02), 'pres': (0.20, 0.0), 'senate': (0.005, 0.0)}
# ---------------- PART 1: historical ----------------
d = M.load_data(sys.argv[1] if len(sys.argv) > 1 else 'data/jhk/jhk_output.csv'); B = 2000; rows = []
for eid, g0 in d.groupby('election_id'):
    office = g0.office.iloc[0]
    for fc, g in g0.groupby('forecast'):
        if len(g) < 30: continue
        g = g.sort_values('s_id'); p = g.p.values; y = g.y.values; est = g.state.values; oa, ob, od, obs = M.estat1(p, y); bsc = (p * (1 - p)).mean()
        for name, (rn, rs, rr, nu) in variants(office, RHO[office]).items():
            a, b, dif, bs = M.estat(p, sim(p, est, rn, rs, rr, nu, B))
            rows.append(dict(office=office, cycle=eid, forecaster=fc, variant=name, p_diff=M.pbil(dif, od), p_BS=M.pbil(bs, obs)))
H = pd.DataFrame(rows); H.to_csv('outputs_local/us_null_sensitivity_hist.csv', index=False)
T = H.groupby(['office', 'variant']).apply(lambda x: pd.Series(dict(tests=len(x) , rej_diff=(x.p_diff < .05).mean(), rej_BS=(x.p_BS < .05).mean())))
print('Part 1: fraction of forecaster-cycles with p < 0.05 (alpha-beta, BS) by office and variant'); print(T.round(3).to_string())
# ---------------- PART 2: 2026 ----------------
rows = []
if len(sys.argv) > 3:
    for office, f, col, key in (('house', sys.argv[2], 'cd', 'house'), ('senate', sys.argv[3], 'State', 'senate')):
        R = pd.read_csv(f); p = (R.win_prob_d / 100).values; est = (R[col].str[:2] if col == 'cd' else R[col]).values; bsc = (p * (1 - p)).mean()
        for name, (rn, rs, rr, nu) in variants(office, RHO[office]).items():
            Y = sim(p, est, rn, rs, rr, nu, 5000); a, b, dif, bs = M.estat(p, Y); S = Y.sum(1)
            q = lambda v: np.percentile(v, [5, 50, 95]); rows.append(dict(office=office, variant=name, dif_5=q(dif)[0], dif_50=q(dif)[1], dif_95=q(dif)[2], ratio_5=q(bs / bsc)[0], ratio_50=q(bs / bsc)[1], ratio_95=q(bs / bsc)[2], seats_5=q(S)[0], seats_50=q(S)[1], seats_95=q(S)[2]))
    P = pd.DataFrame(rows); P.to_csv('outputs_local/us_null_sensitivity_2026.csv', index=False); print('\nPart 2: 2026 final capture, [5%; 50%; 95%]'); print(P.round(4).to_string(index=False))
