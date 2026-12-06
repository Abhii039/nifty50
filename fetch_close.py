#!/usr/bin/env python3
"""
Fetch the latest Nifty 50 (^NSEI) session for the GitHub Actions job.

Reads the last date already in nifty50_state.json. If Yahoo has a newer session,
writes `date=`, `close=` and `ohlc=` (open,high,low,volume,indiavix) to
$GITHUB_OUTPUT so the workflow can call `nifty_build.py --add <date> <close>
<ohlc>`. If there is no new session, writes nothing and exits 0 (the workflow
just rebuilds). If the fetch fails entirely, exits 1 so the run visibly fails
instead of fabricating a price.

  python fetch_close.py              # daily: emit the newest session
  python fetch_close.py --premarket  # pre-market: emit overnight S&P 500 return
  python fetch_close.py --backfill   # one-off: fill OHLC/VIX/US and any missing
                                     # sessions straight into the state file
"""
import json, os, sys, time, urllib.request, datetime

STATE = 'nifty50_state.json'
UA = ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
      '(KHTML, like Gecko) Chrome/124.0 Safari/537.36')
URLS = [
    'https://query1.finance.yahoo.com/v8/finance/chart/%5ENSEI?range=5d&interval=1d',
    'https://query2.finance.yahoo.com/v8/finance/chart/%5ENSEI?range=5d&interval=1d',
]
VIX_URL = ('https://query1.finance.yahoo.com/v8/finance/chart/'
           '%5EINDIAVIX?range=5d&interval=1d')
SP_URL = ('https://query1.finance.yahoo.com/v8/finance/chart/'
          '%5EGSPC?range=5d&interval=1d')

def ist_date(epoch):
    """Yahoo timestamps are UTC; +5:30 gives the IST trading date."""
    return datetime.datetime.fromtimestamp(
        epoch + 19800, datetime.timezone.utc).strftime('%Y-%m-%d')

def us_date(epoch):
    """US Eastern trading date (-5:00) for ^GSPC bars."""
    return datetime.datetime.fromtimestamp(
        epoch - 18000, datetime.timezone.utc).strftime('%Y-%m-%d')

def latest_from_yahoo():
    """(date, close, [open, high, low, volume]) for the most recent session."""
    for url in URLS:
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={'User-Agent': UA})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    data = json.load(resp)
                r = data['chart']['result'][0]
                ts = r['timestamp']
                q = r['indicators']['quote'][0]
                for i in range(len(ts) - 1, -1, -1):
                    if q['close'][i] is not None:
                        bar = [q['open'][i], q['high'][i], q['low'][i], q['volume'][i]]
                        bar = [round(float(x), 1) if x is not None else None for x in bar]
                        return ist_date(ts[i]), round(float(q['close'][i]), 1), bar
            except Exception as e:
                sys.stderr.write(f'  {url} attempt {attempt + 1} failed: {e}\n')
                time.sleep(3)
    return None, None, None

def latest_vix():
    """India VIX close - the market's own implied volatility, used to price the
    option chain. Optional: returns None rather than failing the run."""
    try:
        req = urllib.request.Request(VIX_URL, headers={'User-Agent': UA})
        with urllib.request.urlopen(req, timeout=20) as resp:
            r = json.load(resp)['chart']['result'][0]
        cl = r['indicators']['quote'][0]['close']
        for i in range(len(cl) - 1, -1, -1):
            if cl[i] is not None:
                return ist_date(r['timestamp'][i]), round(float(cl[i]), 2)
    except Exception as e:
        sys.stderr.write(f'  india vix fetch failed: {e}\n')
    return None, None

def latest_us_ret():
    """Overnight S&P 500 (^GSPC) log return. Optional: returns None on error."""
    try:
        import math
        req = urllib.request.Request(SP_URL, headers={'User-Agent': UA})
        with urllib.request.urlopen(req, timeout=20) as resp:
            r = json.load(resp)['chart']['result'][0]
        pts = [(us_date(t), float(c))
               for t, c in zip(r['timestamp'], r['indicators']['quote'][0]['close'])
               if c is not None]
        if len(pts) >= 2:
            d1, c1 = pts[-2]
            d2, c2 = pts[-1]
            return d2, round(math.log(c2 / c1), 6)
    except Exception as e:
        sys.stderr.write(f'  ^GSPC fetch failed: {e}\n')
    return None, None

def latest_from_stooq():
    """Fallback source. Stooq serves plain CSV and tends to allow datacenter IPs.
    NOTE: if the symbol ever changes, this returns None and the job fails visibly
    rather than guessing. Verify the symbol at stooq.com if the fallback misfires."""
    url = 'https://stooq.com/q/d/l/?s=%5Ensei&i=d'
    try:
        req = urllib.request.Request(url, headers={'User-Agent': UA})
        with urllib.request.urlopen(req, timeout=20) as resp:
            text = resp.read().decode('utf-8', 'ignore').strip()
        lines = text.splitlines()
        if not lines or not lines[0].lower().startswith('date'):
            return None, None, None
        cols = lines[-1].split(',')          # Date,Open,High,Low,Close,Volume
        d = cols[0]
        c = round(float(cols[4]), 1)
        datetime.datetime.strptime(d, '%Y-%m-%d')   # validate date
        if c < 5000 or c > 100000:                  # sanity-bound the price
            return None, None, None
        bar = [round(float(cols[i]), 1) for i in (1, 2, 3, 5)]   # o, h, l, vol
        return d, c, bar
    except Exception as e:
        sys.stderr.write(f'  stooq failed: {e}\n')
        return None, None, None

# ------------------------------------------------------------- backfill ----
def history(sym, date_fn=ist_date):
    """Full daily OHLCV, {date: [o, h, l, c, vol]}. Yahoo silently downsamples
    range=max to monthly bars, so ask for explicit 2-year windows instead."""
    out = {}
    for y in range(2007, datetime.date.today().year + 1, 2):
        p1 = int(datetime.datetime(y, 1, 1, tzinfo=datetime.timezone.utc).timestamp())
        p2 = int(datetime.datetime(y + 2, 1, 1, tzinfo=datetime.timezone.utc).timestamp())
        url = (f'https://query1.finance.yahoo.com/v8/finance/chart/{sym}'
               f'?period1={p1}&period2={p2}&interval=1d')
        req = urllib.request.Request(url, headers={'User-Agent': UA})
        with urllib.request.urlopen(req, timeout=40) as resp:
            r = json.load(resp)['chart']['result'][0]
        q = r['indicators']['quote'][0]
        for i, t in enumerate(r.get('timestamp', [])):
            if q['close'][i] is not None:
                out[date_fn(t)] = [None if q[k][i] is None else round(float(q[k][i]), 2)
                                   for k in ('open', 'high', 'low', 'close', 'volume')]
        time.sleep(0.5)
    return out

def sp_returns(sp_hist):
    """Map each US trading date to its close-to-close log return."""
    import math
    dates = sorted(sp_hist)
    return {dates[i]: round(math.log(sp_hist[dates[i]][3] / sp_hist[dates[i - 1]][3]), 6)
            for i in range(1, len(dates))
            if sp_hist[dates[i]][3] and sp_hist[dates[i - 1]][3]}

def backfill():
    """Add open/high/low/volume/India-VIX/US-return to every session in the
    state file, and append any sessions the daily job missed (it only ever
    fetches the newest one, so an outage leaves a permanent hole). Closes already
    in the file win - they are what past predictions were scored against."""
    st = json.load(open(STATE, encoding='utf-8'))
    nse = history('%5ENSEI', ist_date)
    vix = history('%5EINDIAVIX', ist_date)
    us = sp_returns(history('%5EGSPC', us_date))
    if len(nse) < 4000:
        sys.stderr.write(f'BACKFILL_FAILED: only {len(nse)} sessions returned.\n')
        sys.exit(1)
    rows = {r[0]: r for r in st['history']}
    for d in sorted(set(rows) | set(nse)):
        bar = nse.get(d)
        close = rows[d][1] if d in rows else (bar and bar[3])
        if close is None:
            continue
        o, h, l, v = (bar[0], bar[1], bar[2], bar[4]) if bar else (None,) * 4
        rows[d] = [d, close, o, h, l, v, vix[d][3] if d in vix else None, us.get(d)]
    added = len(rows) - len(st['history'])
    st['history'] = [rows[d] for d in sorted(rows)]
    with open(STATE, 'w', encoding='utf-8') as f:
        json.dump(st, f, indent=0)
    have = sum(1 for r in st['history'] if r[3] is not None)
    hvix = sum(1 for r in st['history'] if r[6] is not None)
    hus = sum(1 for r in st['history'] if len(r) > 7 and r[7] is not None)
    print(f'{len(st["history"])} sessions ({added} newly added), '
          f'{have} with OHLC, {hvix} with India VIX, {hus} with US return.')

def premarket():
    """Emit overnight ^GSPC log return for the latest recorded NSE session."""
    st = json.load(open(STATE, encoding='utf-8'))
    last = st['history'][-1][0]
    ud, ur = latest_us_ret()
    if ud is None or ud < last:
        sys.stderr.write(f'NO_PREMARKET: latest US={ud} < last NSE={last}.\n')
        return
    out = os.environ.get('GITHUB_OUTPUT')
    line = f'date={last}\nus_ret={ur}\n'
    if out:
        with open(out, 'a') as f:
            f.write(line)
    sys.stderr.write(f'PREMARKET: {last} us_ret={ur}\n')

def main():
    st = json.load(open(STATE, encoding='utf-8'))
    last = st['history'][-1][0]
    d, c, bar = latest_from_yahoo()
    if d is None:
        sys.stderr.write('Yahoo unavailable, trying Stooq fallback...\n')
        d, c, bar = latest_from_stooq()
    if d is None:
        sys.stderr.write('FETCH_FAILED: could not retrieve Nifty close from Yahoo or Stooq.\n')
        sys.exit(1)
    if d <= last:
        sys.stderr.write(f'NO_NEW: latest session {d} already recorded (last={last}).\n')
        return
    vd, vx = latest_vix()
    bar = (bar or [None] * 4) + [vx if vd == d else None]
    out = os.environ.get('GITHUB_OUTPUT')
    line = f'date={d}\nclose={c}\nohlc={",".join("" if x is None else str(x) for x in bar)}\n'
    if out:
        with open(out, 'a') as f:
            f.write(line)
    sys.stderr.write(f'NEW: {d} close {c} ohlc {bar}\n')

if __name__ == '__main__':
    if '--backfill' in sys.argv:
        backfill()
    elif '--premarket' in sys.argv:
        premarket()
    else:
        main()
