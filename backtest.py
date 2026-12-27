#!/usr/bin/env python3
"""
Walk-forward backtest of the next-day predictor, on the full close history in
nifty50_state.json (~19 years, 2007->today).

Run this before changing predict_log_return() in nifty_build.py. It scores every
candidate on every session after a 5-year warm-up, using only data available on
the day of the prediction, and asserts the shipped model still beats the old one.

  python backtest.py
"""
import json, math, os, sys, collections

DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DIR)
from nifty_build import (predict_log_return, up_probability, ewma_sigma, regime, PRIOR,
                         build_o2c_features, fit_o2c_logreg, pred_o2c_logreg,
                         predict_o2c_signal, bs_price, O2C_WINDOW, O2C_L2,
                         O2C_MIN_EDGE, O2C_DTE, O2C_RT_COST, LOT_SIZE)   # shipped model

hist = json.load(open(os.path.join(DIR, 'nifty50_state.json'), encoding='utf-8'))['history']
D = [h[0] for h in hist]
C = [h[1] for h in hist]
N = len(C)
R = [0.0] + [math.log(C[i] / C[i - 1]) for i in range(1, N)]

WARMUP = 1250                                        # ~5 years
DRIFT = [0.0] * N                                    # expanding-window drift
for i in range(1, N):
    DRIFT[i] = sum(R[1:i + 1]) / i

# The shipped probability and conditional expected return for every test session,
# computed walk-forward. Each call only ever sees rows up to i.
PROB = {i: up_probability(hist[:i + 1]) for i in range(WARMUP, N - 1)}
COND_MU = {}
_sr, _tot, _tr = {}, {}, 0.0
for _i in range(1, N - 1):
    if _i >= WARMUP:
        _g_now = regime(hist, _i)
        _base_mu = _tr / max(1, _i - 1)
        COND_MU[_i] = (_sr.get(_g_now, 0.0) + PRIOR * _base_mu) / (_tot.get(_g_now, 0) + PRIOR)
    _g = regime(hist, _i)
    _r = R[_i + 1]
    _sr[_g] = _sr.get(_g, 0.0) + _r
    _tot[_g] = _tot.get(_g, 0) + 1
    _tr += _r


O = [h[2] if len(h) > 2 else None for h in hist]
HI = [h[3] if len(h) > 3 else None for h in hist]
LO = [h[4] if len(h) > 4 else None for h in hist]
VIX = [h[6] if len(h) > 6 else None for h in hist]


def shipped(i):
    """Same call as nifty_build.predict_log_return, off the cached conditional
    expected return (calling it directly for all 3,388 sessions is O(n^2)).
    check_shipped() below asserts the two stay identical."""
    return COND_MU[i]


def strong_close(i):
    return (HI[i] is not None and LO[i] is not None and HI[i] > LO[i]
            and C[i] - LO[i] > 0.8 * (HI[i] - LO[i]))


def hardcoded(i):
    """The predecessor: the same two regimes, but with their direction written
    into the code after reading this whole series. It scores higher here, and
    that is exactly the problem - the shipped model has to *learn* that a down
    streak is bearish from the sessions before each call, so it spends its early
    years not knowing. Hindsight is not accuracy."""
    if strong_close(i):
        return abs(DRIFT[i])
    return -abs(DRIFT[i]) if (R[i] < 0 and R[i - 1] < 0) else DRIFT[i]


def check_shipped():
    """The fast path above must agree with the code the app actually runs."""
    for i in (WARMUP, N // 2, N - 2):
        a, b = shipped(i), predict_log_return(hist[:i + 1])
        assert (a > 0) == (b > 0) and abs(a - b) < 1e-12, f'backtest drifted from app at {i}'
def old_drift(i):   return sum(R[i - 119:i + 1]) / 120        # pre-2026 model
def always_up(i):   return 1e-9                               # base-rate bench
def follow_yday(i): return R[i] * 0.05                        # runner-up


def mcnemar(a, b):
    """Paired sign test on the sessions where two models disagree. |z| < 2 means
    the gap between them is not distinguishable from luck."""
    w = l = 0
    for i in range(WARMUP, N - 1):
        up = C[i + 1] > C[i]
        x, y = (a(i) > 0) == up, (b(i) > 0) == up
        w += x and not y
        l += y and not x
    return w, l, (w - l) / math.sqrt(w + l) if w + l else 0.0


def score(pred):
    """Directional hit rate and mean absolute error, out of sample."""
    hits = err = 0
    for i in range(WARMUP, N - 1):
        p = C[i] * math.exp(pred(i))
        if (p > C[i]) == (C[i + 1] > C[i]):
            hits += 1
        err += abs(p - C[i + 1])
    n = N - 1 - WARMUP
    return hits / n * 100, err / n, n


def main():
    base = sum(1 for i in range(WARMUP, N - 1) if C[i + 1] > C[i]) / (N - 1 - WARMUP) * 100
    print(f'test window {D[WARMUP]} .. {D[-1]}   up-day base rate {base:.2f}%\n')
    check_shipped()
    res = {}
    for f, name in ((shipped, 'shipped model'), (hardcoded, 'hardcoded rules'),
                    (old_drift, 'old 120d drift'),
                    (always_up, 'always up'), (follow_yday, 'follow yesterday')):
        acc, mae, n = score(f)
        res[name] = acc
        print(f'{name:<18} acc {acc:5.2f}%   MAE {mae:6.1f}   n={n}')

    # Honesty check: the edge over "always up" is real in direction but small
    # relative to its own noise. Printed on every run so nobody reads 54.9% as
    # a tradeable number.
    w, l, z = mcnemar(shipped, always_up)
    print(f'\nvs always-up: shipped wins {w}, loses {l}, z={z:+.2f} '
          f'({"significant" if abs(z) > 2 else "NOT significant - inside noise"})')
    w, l, z = mcnemar(shipped, hardcoded)
    print(f'vs hardcoded: shipped wins {w}, loses {l}, z={z:+.2f} '
          f'(hindsight rules should win slightly - they were fitted here)')

    # Per-year, so a single lucky stretch can't carry the average.
    yr = collections.defaultdict(lambda: [0, 0, 0])
    for i in range(WARMUP, N - 1):
        up = C[i + 1] > C[i]
        yr[D[i][:4]][0] += (shipped(i) > 0) == up
        yr[D[i][:4]][1] += (old_drift(i) > 0) == up
        yr[D[i][:4]][2] += 1
    wins = sum(1 for a, b, _ in yr.values() if a > b)
    print('\nyear  shipped   old')
    for y in sorted(yr):
        a, b, n = yr[y]
        print(f'{y}   {a/n*100:5.1f}%  {b/n*100:5.1f}%   n={n}')
    print(f'\nshipped model wins {wins}/{len(yr)} years')

    brier()
    holdout()
    vol()
    cone()
    o2c_option()

    assert res['shipped model'] > res['old 120d drift'], 'model regressed vs old drift'
    assert res['shipped model'] > base, 'model no better than always predicting up'
    assert wins > len(yr) / 2, 'model not better in a majority of years'
    print('OK - shipped model beats the old drift, the base rate, and wins most years.')


def brier():
    """Scores the published probability, not just its direction. Brier is the
    squared error of the stated probability; the reference forecaster quotes the
    running base rate every day and knows nothing. Beating it is the whole
    justification for publishing a number instead of a verdict."""
    print('\nprobability (Brier score, lower is better):')
    idx = range(WARMUP, N - 1)
    bs = ref = 0.0
    ups = sum(1 for i in range(1, WARMUP) if C[i] > C[i - 1])
    for i in idx:
        up = C[i + 1] > C[i]
        bs += (PROB[i] - up) ** 2
        ref += (ups / i - up) ** 2      # base rate as known on the day
        ups += up
    n = len(idx)
    bs, ref = bs / n, ref / n
    print(f'  shipped   {bs:.5f}')
    print(f'  base rate {ref:.5f}   skill {(1 - bs / ref) * 100:+.2f}%')
    print('  calibration:  said    actual     n')
    off = 0.0
    for lo in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
        s = [i for i in idx if lo <= PROB[i] < lo + 0.05]
        if not s:
            continue
        said = sum(PROB[i] for i in s) / len(s)
        act = sum(1 for i in s if C[i + 1] > C[i]) / len(s)
        off += abs(said - act) * len(s)
        print(f'    {lo:.2f}-{lo + 0.05:.2f}   {said:.3f}   {act:.3f}   {len(s):5d}')
    off /= n
    lo, hi = min(PROB[i] for i in idx), max(PROB[i] for i in idx)
    print(f'  range quoted: {lo * 100:.1f}% - {hi * 100:.1f}%   weighted cal err: {off:.3f}')
    assert bs < ref, 'probability no better than quoting the base rate'
    assert off < 0.03, 'probability miscalibrated by more than 3 points'
    assert hi - lo < 0.35, 'probability claiming more certainty than the data supports'


def holdout():
    """The model was chosen by looking at this whole series, so the headline
    accuracy is flattered by selection. Splitting it is not a cure - the split
    was also chosen after the fact - but a model that only works on the half it
    was designed on is dead on arrival."""
    print('\nsplit-sample (model was selected on the full window - read with care):')
    for name, lo, hi in (('tuning  <=2019', '0000', '2019'), ('holdout 2020+', '2020', '9999')):
        s = [i for i in range(WARMUP, N - 1) if lo <= D[i][:4] <= hi]
        acc = sum(1 for i in s if (shipped(i) > 0) == (C[i + 1] > C[i])) / len(s) * 100
        base = sum(1 for i in s if C[i + 1] > C[i]) / len(s) * 100
        bs = sum((PROB[i] - (C[i + 1] > C[i])) ** 2 for i in s) / len(s)
        print(f'  {name}   acc {acc:5.2f}%   base {base:5.2f}%   '
              f'edge {acc - base:+.2f}pp   Brier {bs:.5f}   n={len(s)}')
        if name.startswith('holdout'):
            assert acc > base, 'model does not beat the base rate out of sample'


def vol():
    """The volatility the option chain and the expected-move card are priced
    off. Unlike direction, this part of the model genuinely forecasts: EWMA
    tracks tomorrow's move far better than the flat 120-day window."""
    print('\n1-day volatility estimate:')
    idx = range(WARMUP, N - 1)
    act = [abs(R[i + 1]) for i in idx]

    def sd120(i):
        seg = R[i - 119:i + 1]
        m = sum(seg) / 120
        return math.sqrt(sum((x - m) ** 2 for x in seg) / 119)

    ew, var = [0.0] * N, sum(x * x for x in R[1:251]) / 250
    gk_vix, var_gk = [0.0] * N, var
    for i in range(251, N):
        var = 0.94 * var + 0.06 * R[i] * R[i]
        ew[i] = math.sqrt(var)
        v_day = R[i] * R[i]
        if O[i] and HI[i] and LO[i] and HI[i] > LO[i] and O[i] > 0 and C[i] > 0:
            hl = math.log(HI[i] / LO[i])
            co = math.log(C[i] / O[i])
            oc = math.log(O[i] / C[i - 1])
            v_day = max(oc * oc + 0.5 * hl * hl - (2 * math.log(2) - 1) * co * co, 0.0)
        var_gk = 0.94 * var_gk + 0.06 * v_day
        sig = math.sqrt(var_gk)
        if VIX[i]:
            sig = 0.8 * sig + 0.2 * (VIX[i] / 100.0 / math.sqrt(252))
        gk_vix[i] = sig

    for i in (WARMUP, N // 2, N - 2):
        assert abs(gk_vix[i] - ewma_sigma(hist[:i + 1])) < 1e-12, f'vol backtest drifted from app at {i}'

    def corr(a, b):
        ma, mb = sum(a) / len(a), sum(b) / len(b)
        return (sum((x - ma) * (y - mb) for x, y in zip(a, b)) /
                math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)))

    out = {}
    for name, f in (('120d window', sd120), ('EWMA 0.94 (close)', lambda i: ew[i]),
                    ('GK+VIX (shipped)', lambda i: gk_vix[i])):
        c = corr([f(i) for i in idx], act)
        cov = sum(1 for i in idx if abs(R[i + 1]) <= 1.96 * f(i)) / len(idx) * 100
        out[name] = (c, cov)
        print(f'  {name:<20} corr with |next move| {c:5.3f}   95% band covers {cov:5.1f}%')
    assert out['GK+VIX (shipped)'][0] > out['EWMA 0.94 (close)'][0], 'GK+VIX no longer sharper than close EWMA'
    assert out['GK+VIX (shipped)'][0] > out['120d window'][0], 'GK+VIX no longer sharper than 120d window'
    assert abs(out['GK+VIX (shipped)'][1] - 95) < 2, 'GK+VIX band miscalibrated'


def cone(H=30, LB=120):
    """The 30-day projection cone drawn in the app: same drift question, longer
    horizon. Checks the median's direction and that the 80% band really does
    contain ~80% of outcomes."""
    print(f'\n{H}-day projection cone:')
    out = {}
    for name, drift in (('120d drift', lambda i: sum(R[i - LB + 1:i + 1]) / LB),
                        ('full history', lambda i: sum(R[1:i + 1]) / i)):
        hits = err = cov = 0
        rng = range(WARMUP, N - H)
        for i in rng:
            seg = R[i - LB + 1:i + 1]
            m = sum(seg) / len(seg)
            sd = math.sqrt(sum((x - m) ** 2 for x in seg) / (len(seg) - 1))
            mu, a = drift(i), C[i + H]
            med = C[i] * math.exp(mu * H)
            w = 1.28 * sd * math.sqrt(H)
            hits += (med > C[i]) == (a > C[i])
            err += abs(med - a)
            cov += C[i] * math.exp(mu * H - w) <= a <= C[i] * math.exp(mu * H + w)
        n = len(rng)
        out[name] = (hits / n * 100, cov / n * 100)
        print(f'  {name:<14} dir {hits/n*100:5.2f}%   MAE {err/n:6.0f}   '
              f'80% band covers {cov/n*100:5.1f}%   n={n}')
    assert out['full history'][0] > out['120d drift'][0], 'cone drift regressed'
    assert abs(out['full history'][1] - 80) < 3, 'cone band badly calibrated'


def o2c_option():
    """Walk-forward check of the tradable Open->Close intraday option model
    (rolling 750d L2 LogReg, 5->4 DTE ATM, 1.5% RT cost, active when
    |p - 0.5| >= 0.08). Verifies fast path matches predict_o2c_signal()."""
    print(f'\ntradable Open->Close option model (roll{O2C_WINDOW}, |p-0.5|>={O2C_MIN_EDGE:.2f}):')
    feats = [build_o2c_features(hist, i) for i in range(N)]
    ys = [1 if (O[i + 1] and C[i + 1] > O[i + 1]) else 0 for i in range(N - 1)]
    # Check app consistency on latest session
    lo = max(5, N - 1 - O2C_WINDOW)
    X_chk = [feats[j] for j in range(lo, N - 1) if O[j + 1]]
    y_chk = [ys[j] for j in range(lo, N - 1) if O[j + 1]]
    m_chk = fit_o2c_logreg(X_chk, y_chk, l2=O2C_L2)
    p_chk = pred_o2c_logreg(m_chk, feats[N - 1])
    app_sig = predict_o2c_signal(hist)
    assert abs(p_chk - app_sig['p_o2c']) < 1e-3, f'O->C drifted from app: {p_chk} vs {app_sig["p_o2c"]}'

    model = None
    pnls, wins, dir_hits = [], 0, 0
    for i in range(WARMUP, N - 1):
        if model is None or (i - WARMUP) % 63 == 0:
            lo_i = max(5, i - O2C_WINDOW)
            X_i = [feats[j] for j in range(lo_i, i) if O[j + 1]]
            y_i = [ys[j] for j in range(lo_i, i) if O[j + 1]]
            model = fit_o2c_logreg(X_i, y_i, l2=O2C_L2)
        p = pred_o2c_logreg(model, feats[i])
        if abs(p - 0.5) < O2C_MIN_EDGE or not O[i + 1]:
            continue
        opt = 'C' if p > 0.5 else 'P'
        dir_hits += ((C[i + 1] > O[i + 1]) == (opt == 'C'))
        iv = (VIX[i] / 100.0) if (VIX[i] and VIX[i] > 0) else 0.16
        K = round(O[i + 1] / 50.0) * 50.0
        p_in = bs_price(O[i + 1], K, O2C_DTE / 365.0, 0.065, iv, opt)
        p_out = bs_price(C[i + 1], K, (O2C_DTE - 1) / 365.0, 0.065, iv, opt)
        pnl = (p_out - p_in - p_in * O2C_RT_COST) * LOT_SIZE
        pnls.append(pnl)
        if pnl > 0:
            wins += 1
    n = len(pnls)
    tot = sum(pnls)
    gw = sum(x for x in pnls if x > 0)
    gl = -sum(x for x in pnls if x < 0)
    pf = gw / gl if gl > 0 else float('inf')
    print(f'  active trades {n} ({n/(N-1-WARMUP)*100:.1f}% of days)   dir {dir_hits/n*100:5.1f}%   '
          f'win {wins/n*100:5.1f}%   avg ₹{tot/n:+.0f}   tot ₹{tot/100000:+.2f}L   PF {pf:.2f}')
    assert tot > 0, 'roll750 O->C selective option model lost money'
    assert pf > 1.0, 'roll750 O->C profit factor <= 1'


if __name__ == '__main__':
    main()
