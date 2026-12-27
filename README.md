# Nifty 50 F&O Analyzer

Educational dashboard for the Nifty 50 index: historical charts, technical
indicators, a theoretical (Black-Scholes) option chain, a 30-day projection cone,
a plain-English sentiment gauge, a labelled 3D option-premium landscape, and a
daily prediction-accuracy scoreboard.

**Not investment advice.** All projections and option prices are model outputs,
not live market quotes. No model reliably forecasts index prices. F&O trading can
lose your entire capital.

## How it runs in the cloud (no laptop needed)

A GitHub Actions workflow (`.github/workflows/daily.yml`) runs every weekday at
13:30 UTC (19:00 IST). Each run:

1. `fetch_close.py` pulls the latest Nifty session from Yahoo (with retries):
   close plus open/high/low/volume, and the India VIX close.
2. `nifty_build.py --add <date> <close> <o,h,l,vol,vix>` scores every open
   prediction, recalibrates the drift, logs a new next-day prediction, and
   rebuilds the four pages.
3. The workflow commits the updated pages and `nifty50_state.json`.
4. GitHub Pages republishes `index.html` automatically.

`python fetch_close.py --backfill` is the one-off repair: it fills
open/high/low/volume/VIX for the whole history and appends any sessions the
daily job missed. The daily job only ever fetches the *newest* session, so an
outage would otherwise leave a permanent hole in the series.

## The prediction model, and what "accurate" means here

The app publishes a **probability**, not a verdict. `up_probability()` in
`nifty_build.py` is the whole model:

    sort each past session into one of three regimes:
      "strong close"   it closed in the top fifth of its own high-low range
      "two down days"  the last two sessions both closed lower
      "plain"          everything else
    P(up tomorrow) = how often today's regime went on to close up, over every
                     earlier session, shrunk toward the running base rate by
                     100 pseudo-observations

`predict_log_return()` then just signs the full-history drift by that
probability, so there is one direction call in one place.

**Nothing about which regime is bullish is written into the code.** The model
learns it from the sessions before each call, which means it spends its early
years not knowing what the backtest already "knows". That costs accuracy on
paper and is the entire point: a version with the same rules hardcoded scores
54.9% here, but only because those rules were chosen after reading this series.

`backtest.py` walk-forward tests every candidate over 3,388 sessions since 2012
using only data available on the day of each prediction:

| model                                    | directional accuracy |
|------------------------------------------|----------------------|
| old 120-day drift                        | 51.9%                |
| always guess "up"                        | 53.6%                |
| follow yesterday's direction              | 54.3%                |
| **shipped: learned regime probability**  | **54.5%**            |
| *same rules, hardcoded by hindsight*     | *54.9%*              |

Read that table honestly, because the headline number flatters it:

- **50% is not the bar.** Nifty closes up on 53.6% of days, so a model that
  always says "up" scores 53.6% while knowing nothing. The edge over *that* is
  0.9 points, about one extra correct call per 110 sessions.
- **That edge is not statistically significant.** On the sessions where the
  shipped model and "always up" disagree, the model wins 378 and loses 347:
  z = +1.15, p ≈ 0.25. `backtest.py` prints this line on every run. A coin
  weighted at exactly 53.6% would produce a gap this large about one time in
  four.

### Scored as a probability, not a coin flip

A hit rate cannot tell a lucky confident model from a careful one, so the app
also tracks the **Brier score** &mdash; the squared error of the stated
probability. The reference forecaster quotes the base rate every day and knows
nothing; beating it is the only thing that justifies publishing a number:

| | Brier (lower is better) |
|---|---|
| shipped probability | **0.24762** |
| always quote the base rate | 0.24894 |
| skill | **+0.53%** |

It is well calibrated, which matters more than the skill number: sessions it
calls at 57.1% close up 59.0% of the time, and sessions it calls at 49.1% close
up 47.9% of the time. It never quotes outside **48.4%&ndash;58.3%**, which is the
honest width of what daily bars support. `backtest.py` asserts all three: skill
over the base rate, calibration within 3 points, and that the quoted range never
widens past 25 points.

### Split sample

The model was selected by looking at this whole series, so the headline is
flattered by selection. Splitting it is not a cure &mdash; the split was chosen
after the fact too &mdash; but a model that only works on the half it was
designed on is dead on arrival:

| window | accuracy | base rate | edge | Brier |
|--------|----------|-----------|------|-------|
| tuning, &le;2019 | 53.91% | 53.11% | +0.80pp | 0.24773 |
| holdout, 2020+ | 55.16% | 54.12% | +1.04pp | 0.24751 |

The edge is slightly *larger* out of sample, which is reassuring and not
conclusive. `backtest.py` asserts the holdout half still beats its own base rate.

So: directionally sane, better than the old model in 10 of 15 calendar years, and
nowhere near tradeable. Daily index direction is close to unforecastable from
daily bars; this is a small, unproven lean rather than an edge, and a few dozen
live predictions will tell you nothing either way.

The **30-day projection cone** had the same bug and gained far more from the fix,
because drift dominates noise as the horizon lengthens:

| 30-day cone drift | direction | mean abs error | 80% band actually covers |
|-------------------|-----------|----------------|--------------------------|
| old 120-day       | 53.0%     | 608            | 74.0%                    |
| **full history**  | **65.1%** | **532**        | **80.0%**                |

The cone still takes its *width* from the recent 120-day volatility &mdash; that
part was right; only the centre line was being steered by noise.

## Volatility: the part that actually forecasts

Direction is nearly unforecastable; **size of move is not**. That makes
volatility the one place where "more precise" is a measurable claim, so the app
now uses a different estimate for each job:

| where | estimate | why |
|-------|----------|-----|
| expected move, 1-day bands | EWMA(&lambda;=0.94) of daily returns | correlates **0.380** with tomorrow's absolute move vs **0.203** for the old flat 20/120-day window; its 95% band covers 94.0% of outcomes |
| option chain, straddle | **India VIX** | the market's own 30-day implied vol &mdash; the input real premiums are actually priced off |
| 30-day cone width | 120-day window (unchanged) | already calibrated: its 80% band covers 80.1%. EWMA is sharper at one day but drops 30-day coverage to 76.4% |

A flat window gives a shock from four months ago the same weight as yesterday;
EWMA does not, which is the whole difference.

Using India VIX moves the chain's ATM 30-day premiums up roughly 12% versus
historical vol. That gap is the variance risk premium &mdash; options
persistently price above realised vol (VIX runs ~17% high as a 30-day realised
forecast, while correlating better with it, 0.51 vs 0.46). Historical vol is the
"fairer" number in theory and the wrong one for matching quotes, which is what
this page is for. If the VIX fetch fails the chain silently falls back to EWMA
historical vol and the card says so.

Rerun `python backtest.py` before changing any of this (it takes ~5s). It asserts
that the shipped model still beats the old drift and the always-up baseline, wins
a majority of years, still beats the base rate on the 2020+ holdout, that the
probability keeps its Brier skill and calibration, that EWMA stays sharper and
calibrated, and that the cone's 80% band holds. It also asserts its own fast path
still agrees with the function the app actually calls.

## Intraday Option Setup (`Open → Close`, `roll750`) & Simulator

The close-to-close model (`^GSPC` + domestic regimes) backtests at **59.7%** over 3,463 sessions (`2012-10-29` → `2026-12-04`, Brier `0.23784`, skill `+4.48%`), but most of that edge happens in the **09:15 IST opening gap** (70.6% gap accuracy vs. 49.4% tradable open-to-close).

To evaluate actual tradable option buying, `nifty_build.py` also runs a separate **rolling 750-day (~3 yr) L2 Logistic Regression** trained strictly on **`Open → Close`** returns using 9 causal pre-open features (`us_ret`, `has_us`, `r1`, `r2`, `r5`, `close_pos`, `vix`, `vix_chg`, `gap_prev`):

- Outputs **`NO TRADE`** whenever `|P(up O→C) − 50%| < 8%` (stays flat ~81% of days).
- Walk-forward 1-day ATM option simulation (`5 DTE → 4 DTE`, lot `75`, `1.5%` RT cost): **643 trades**, **54.3%** dir, **46.2%** win rate, **avg +₹438/lot**, **total +₹2.81L**, **PF 1.33**.
- `options.html` includes an interactive **Option Scenario & Payoff Simulator** (Greeks, breakeven, max loss, scenario P&L table, and Chart.js payoff diagram), and `predictions.html` auto-scores daily paper trades logged in `nifty50_state.json`.

> Because window and threshold selection carries mild selection bias, treat this as a paper-trading tool — not guaranteed profit or investment advice.

## One-time setup

1. Create a new **public** repo on GitHub (e.g. `nifty-fno-analyzer`).
2. Upload every file in this folder, keeping the `.github/workflows/` path intact.
3. **Settings → Actions → General → Workflow permissions →** select
   **Read and write permissions**, save. (Lets the job commit results.)
4. **Settings → Pages → Build and deployment → Source: Deploy from a branch →**
   branch `main`, folder `/ (root)`, save.
5. **Actions** tab → open "Daily Nifty Update" → **Run workflow** to test now.
6. Your app will be live at `https://<your-username>.github.io/<repo-name>/`.

Files: `index.html` (the app / Pages entry point), `nifty_build.py` (source of
truth, regenerates the HTML), `fetch_close.py` (cloud data fetch),
`nifty50_state.json` (price history + prediction log).

State rows are `[date, close, open, high, low, volume, india_vix, us_ret]`; older
shorter rows still load. Volume is stored but nothing reads it yet &mdash; it
showed no usable next-day signal (55.3% up-rate after high-volume days, z=+0.7).

Data source: Yahoo Finance (^NSEI and ^INDIAVIX), daily bars. Not affiliated
with NSE.
