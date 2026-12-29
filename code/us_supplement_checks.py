"""
Three descriptive pieces of the supplement that no other script prints. Written after the 2026 election; nothing here is pre-registered.
PART 1 (Table S1, Section S2): per cycle and office, over the forecaster-cycles with >= 30 units and without the derived and extreme variants, the range of alpha-beta, the forecasters whose sign
        differs from that of the cycle's median, and the lowest and highest Brier scores. Probabilities as in the database (no clipping), as in us_jhk_alpha_beta.py.
PART 2 (Section S6, 'Reclassification'; main text 5.3): cycle-level BS/BS_cal (mean over cycles of the median over forecasters, t interval on C-1 d.f.) with the five outlets that published their own
        probabilities but have < 30 distinct values counted as models. Probabilities clipped to [0.0005, 0.9995], as in us_robustness.py, whose Table S5 rows it reproduces.
PART 3 (Section S13; main text 6.2, 6.3 and 7): exploratory checks of the 2026 House made AFTER seeing the results: (a) wins by forecast-probability band; (b) metrics without Tennessee's 4th district;
        (c) 5% and 95% quantiles of alpha-beta under the correlated null for larger national shares (B = 8000, seed 7; rho_s = 0.02); (d) Split Ticket against the frozen reference (expected seats,
        BS_cal, districts called for the wrong side). The bootstrap over states in (b) follows us_evaluate_2026.py (B = 5000, seed 58). The confirmatory tests are in us_evaluate_2026.py, not here.
Inputs (third-party data, not distributed), under --data (default: data): jhk/jhk_output.csv; for Part 3 also forecasters/splitticket_house_2026-11-03.csv and results/results_2026_house.csv, and
        --reference (default: ../us-preregistration/outputs/reference_2026_house_probabilities.csv, public in the pre-registration repository). Part 3 is skipped, with a message, if one of them is missing.
--check compares the numbers with those printed in the paper and exits with status 1 if one differs or if Part 3 could not be run.
Output: outputs_local/us_table_s1.csv.
Run from the repository root:  python code/us_supplement_checks.py [--data DIR] [--reference FILE] [--check]
"""
import argparse, os, random, sys
import numpy as np, pandas as pd
from scipy.stats import norm, t as tdist

EXCLUDED = ['jhk_plus', 'jhk_simple', 'leantoss', 'solid_purple']
OWN_PROBABILITIES = ['nyt', 'huff_post', 'predict_wise', 'daily_kos', 'bitecofer']
OFFICES = ('house', 'senate', 'pres')
RHO_N = (.12, .18, .20, .25, .30, .40); RHO_S = .02

# Values printed in the paper, rounded as printed: (cycle: forecasters, min, max, opposite signs, lowest BS, forecaster, highest BS, forecaster)
PAPER_S1 = {
    '2018_house': (5, .012, .027, '', .0229, 'fte', .0347, 'ddhq'), '2020_house': (6, -.062, -.044, '', .0263, 'jhk', .0361, 'ddhq'),
    '2022_house': (14, .000, .069, '', .0245, 'race_to_wh', .0451, 'rcp'), '2024_house': (13, -.020, .010, 'rcp', .0128, 'fte', .0260, 'rcp'),
    '2016_pres': (9, -.146, -.079, '', .0586, 'cook', .0899, 'huff_post'), '2020_pres': (21, -.071, .023, 'rcp', .0258, 'sabato', .0757, 'rcp'),
    '2024_pres': (14, -.114, -.035, '', .0288, 'ddhq', .0698, 'cnalysis'), '2016_senate': (4, -.052, .061, 'cook', .0451, 'sabato', .0590, 'inside'),
    '2018_senate': (6, -.108, -.046, '', .0336, 'sabato', .0726, 'cook'), '2020_senate': (15, -.102, .041, 'politico rcp rrh', .0491, 'daily_kos', .0943, 'rcp'),
    '2022_senate': (15, .044, .148, '', .0266, 'race_to_wh', .0711, 'rrh'), '2024_senate': (10, -.088, -.013, '', .0289, 'fte', .0474, 'cnalysis')}
PAPER_S6 = {('models', 'house'): (.69, .47, .91), ('models', 'senate'): (.73, .59, .88), ('models', 'pres'): (.90, .17, 1.64),
            ('models + five', 'house'): (.69, .47, .91), ('models + five', 'senate'): (.73, .59, .88), ('models + five', 'pres'): (1.03, -.24, 2.31), ('categorical - five', 'pres'): (.71, .29, 1.14)}
PAPER_BANDS = [(119, 1), (38, 2), (22, 8), (17, 10), (19, 19), (20, 20), (8, 8), (192, 192)]
PAPER_Q95 = (.036, .044, .046, .052, .056, .065)

fails = []; checked = 0
def same(what, got, paper, digits=None):
    """Record a difference between a computed value and the one printed in the paper."""
    global checked
    checked += 1; ok = got == paper if digits is None else abs(got - paper) <= .5 * 10 ** -digits + 1e-9
    if not ok: fails.append(f'{what}: computed {got}, paper {paper}')

def metrics(p, y):
    a = ((1 - p[y == 1]) ** 2).mean(); b = (p[y == 0] ** 2).mean(); bs = ((p - y) ** 2).mean(); cal = (p * (1 - p)).mean()
    return dict(alpha=a, beta=b, dif=a - b, BS=bs, BS_cal=cal, ratio=bs / cal, seats=int(y.sum()))

def load_panel(path):
    d = pd.read_csv(path); distinct = d.groupby('forecast').probwin.nunique(); rows = []
    for (e, f), g in d.dropna(subset=['probwin', 'probwin_outcome']).groupby(['election_id', 'forecast']):
        if len(g) < 30 or f in EXCLUDED: continue
        p = 1 - g.probwin.values; y = 1 - g.probwin_outcome.values
        rows.append(dict(cycle=e, office=e[5:], year=int(e[:4]), forecast=f, model=distinct[f] >= 30, distinct=distinct[f], n=len(g), pi=y.mean(), **metrics(p, y), ratio_clip=metrics(p.clip(.0005, .9995), y)['ratio']))
    return pd.DataFrame(rows)

def part1(R):
    out = []
    for o in ('house', 'pres', 'senate'):
        for e, g in R[R.office == o].groupby('cycle'):
            g = g.sort_values('BS'); lo, hi = g.iloc[0], g.iloc[-1]; opp = sorted(g.forecast[np.sign(g.dif) != np.sign(g.dif.median())])
            out.append(dict(cycle=e, units=g.n.max(), forecasters=len(g), pi=g.pi.iloc[0], dif_min=g.dif.min(), dif_max=g.dif.max(), opposite=' '.join(opp), BS_min=lo.BS, best=lo.forecast, BS_max=hi.BS, worst=hi.forecast))
            k, a, b, s, l, fl, h, fh = PAPER_S1[e]
            for what, got, paper, dg in (('forecasters', len(g), k, None), ('min', g.dif.min(), a, 3), ('max', g.dif.max(), b, 3), ('opposite', ' '.join(opp), s, None), ('lowest BS', lo.BS, l, 4), ('best', lo.forecast, fl, None), ('highest BS', hi.BS, h, 4), ('worst', hi.forecast, fh, None)): same(f'S1 {e} {what}', got, paper, dg)
    T = pd.DataFrame(out); T.to_csv('outputs_local/us_table_s1.csv', index=False)
    print(f'=== PART 1: Table S1 ({len(R)} forecaster-cycles) ==='); print(T.round(4).to_string(index=False)); same('S1 total', len(R), 132)

def part2(R):
    print('\n=== PART 2: BS/BS_cal at the cycle level, with and without reclassification ===')
    five = R.forecast.isin(OWN_PROBABILITIES); print(R[five][['cycle', 'forecast', 'distinct', 'ratio_clip']].round(2).to_string(index=False))
    for name, sel in (('models', R.model), ('models + five', R.model | five), ('categorical', ~R.model), ('categorical - five', ~R.model & ~five)):
        for o in OFFICES:
            v = R[sel & (R.office == o)].groupby('year').ratio_clip.median(); m = v.mean(); h = tdist.ppf(.975, len(v) - 1) * v.std() / np.sqrt(len(v))
            print(f'  {name:18s} {o:6s} {m:.3f} [{m - h:.2f}, {m + h:.2f}]  by cycle: ' + ', '.join(f'{k} {x:.2f}' for k, x in v.items()))
            for what, got, paper in zip(('mean', 'low', 'high'), (m, m - h, m + h), PAPER_S6.get((name, o), ())): same(f'S6 {name} {o} {what}', got, paper, 2)

def state_bootstrap(u, state, B=5000, seed=58):
    """90% interval of the mean of u by bootstrap over states, with the draws and the quantile rule of us_evaluate_2026.py."""
    G = [(u[state == s].sum(), (state == s).sum()) for s in sorted(set(state))]; rng = random.Random(seed); v = []
    for _ in range(B): k = rng.choices(G, k=len(G)); v.append(sum(x[0] for x in k) / sum(x[1] for x in k))
    v.sort(); return v[int(.05 * B)], v[int(.95 * B)]

def part3(forecast, results, reference):
    print('\n=== PART 3: 2026 House, exploratory checks made after seeing the results ===')
    F = pd.read_csv(forecast); n = len(F)
    F = F.merge(pd.read_csv(results)[['unit', 'd_side_won']], left_on='cd', right_on='unit', validate='1:1').merge(pd.read_csv(reference)[['cd', 'p_ref']], on='cd', validate='1:1')
    if not len(F) == n == 435: sys.exit('Part 3: the forecast, results and reference files do not cover the same 435 districts')
    p = F.win_prob_d.values / 100; y = F.d_side_won.values; q = F.p_ref.values; st = F.cd.str[:2].values
    b = pd.cut(F.win_prob_d, [-1, 0, 5, 25, 50, 75, 95, 99, 100], labels=['0', '1-5', '6-25', '26-50', '51-75', '76-95', '96-99', '100'])
    T = F.groupby(b, observed=False).agg(districts=('cd', 'size'), mean_forecast=('win_prob_d', 'mean'), wins=('d_side_won', 'sum')); T['share_won'] = 100 * T.wins / T.districts
    print('(a) by forecast probability (%)'); print(T.round(1).to_string()); same('S10 bands', [(int(a), int(w)) for a, w in zip(T.districts, T.wins)], PAPER_BANDS)
    k = (F.cd != 'TN-04').values; m = metrics(p[k], y[k]); u = (p - y) ** 2 - (q - y) ** 2; lo, hi = state_bootstrap(u[k], st[k])
    print(f"(b) without TN-04: BS {m['BS']:.4f}, BS/BS_cal {m['ratio']:.2f}, alpha-beta {m['dif']:+.4f}, seats {m['seats']}; BS - BS(reference) {u[k].mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
    for what, got, paper, dg in (('BS', m['BS'], .0374, 4), ('ratio', m['ratio'], 1.13, 2), ('dif', m['dif'], .0480, 4), ('seats', m['seats'], 259, None), ('dBS', u[k].mean(), -.0092, 4), ('low', lo, -.0167, 4), ('high', hi, -.0025, 4)): same(f'S13 without TN-04 {what}', got, paper, dg)
    obs = metrics(p, y)['dif']; rng = np.random.default_rng(7); B = 8000; codes = pd.factorize(pd.Series(st))[0]
    z = norm.ppf(p); nat = rng.normal(size=(B, 1)); sta = rng.normal(size=(B, codes.max() + 1))[:, codes]; eps = rng.normal(size=(B, n))
    print(f'(c) correlated null of alpha-beta by national share (observed {obs:+.4f})')
    for rn, paper in zip(RHO_N, PAPER_Q95):
        Y = (z + np.sqrt(rn) * nat + np.sqrt(RHO_S) * sta + np.sqrt(1 - rn - RHO_S) * eps > 0).astype(float)
        D = (Y * (1 - p) ** 2).sum(1) / Y.sum(1) - ((1 - Y) * p ** 2).sum(1) / (1 - Y).sum(1); lo, hi = np.quantile(D, [.05, .95])
        print(f'    rho_n {rn:.2f}: [{lo:+.4f}, {hi:+.4f}]  position of the observed value {100 * (D < obs).mean():.1f}%'); same(f'S13 rho_n {rn} q95', hi, paper, 3)
    print('(d) Split Ticket and the frozen reference')
    for name, x, paper in (('Split Ticket', p, (239.4, .0330, 21)), ('reference', q, (238.8, .0277, 29))):
        s, c, w = x.sum(), (x * (1 - x)).mean(), int(((x > .5) != (y == 1)).sum()); print(f'    {name:12s} expected seats {s:.1f}, BS_cal {c:.4f}, called for the wrong side {w}')
        same(f'S13 {name} seats', s, paper[0], 1); same(f'S13 {name} BS_cal', c, paper[1], 4); same(f'S13 {name} wrong side', w, paper[2])

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Table S1, reclassification (S6) and exploratory 2026 checks (S13)')
    ap.add_argument('--data', default='data'); ap.add_argument('--reference', default='../us-preregistration/outputs/reference_2026_house_probabilities.csv'); ap.add_argument('--check', action='store_true')
    a = ap.parse_args(); os.makedirs('outputs_local', exist_ok=True); pd.set_option('display.width', 220, 'display.max_columns', 30)
    R = load_panel(os.path.join(a.data, 'jhk/jhk_output.csv')); part1(R); part2(R)
    need = [os.path.join(a.data, 'forecasters/splitticket_house_2026-11-03.csv'), os.path.join(a.data, 'results/results_2026_house.csv'), a.reference]; missing = [f for f in need if not os.path.exists(f)]
    if missing: print('\nPART 3 skipped; missing: ' + ', '.join(missing))
    else: part3(*need)
    if a.check:
        if missing: fails.append('Part 3 was not run')
        print(f'\nCheck against the paper: {checked} values compared, {len(fails)} problem(s)'); print('\n'.join('  ' + f for f in fails)); sys.exit(bool(fails))
