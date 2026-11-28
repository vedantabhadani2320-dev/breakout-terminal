"""A strategy's results must not be changed by trades it would never take.

One made-up stock: a plain 20-day breakout, then two A-grade breakouts while the
plain trade is still open. The market filter is shut on the first A-grade day.

Run: python test_backtest.py
"""
import contextlib
import io
import json
import pickle
import sys
import tempfile
import types
from pathlib import Path

import pandas as pd

import screener

DAYS = pd.bdate_range("2025-01-01", periods=300)
PLAIN, A1, A2 = 260, 265, 270
UNIVERSE = {"X": {"industry": "i"}}


def history():
    close = [80 + 0.05 * i + (1 if i % 2 else -1) for i in range(300)]
    close[PLAIN:] = [95] + [94] * 4 + [101] + [100.5] * 4 + [103.5] + [103] * 29
    opens = close[:1] + close[:-1]
    high = [max(o, c) + 0.5 for o, c in zip(opens, close)]
    high[220] = 99      # old peak: PLAIN clears the 20-day high but not the 55-day
    low = [min(o, c) - 0.5 for o, c in zip(opens, close)]
    volume = [3e7 if i in (A1, A2) else 1e7 for i in range(300)]
    return pd.DataFrame({"Open": opens, "High": high, "Low": low, "Close": close,
                         "Volume": volume}, index=DAYS)


def test_backtest(tmp_path):
    sys.argv = ["backtest.py"]
    import backtest as bt

    riskon = pd.Series(True, index=DAYS)
    riskon.iloc[A1] = False
    got = []
    bt.load_universe = lambda: UNIVERSE
    bt.download_all = lambda symbols: {"X": history()}
    bt.benchmark = lambda: (0.0, "", "", riskon)
    bt.TRADES_CSV = tmp_path / "trades.csv"
    bt.build_report = lambda sections, *rest: got.extend(
        {s["strategy"]: s["trades"] for s in stats} for _, stats, _ in sections)
    bt.main()

    want = {"D20 (all)": 1, "D55": 1, "A-GRADE": 1, "A-GRADE risk-on": 1}
    assert got == [want, want], got      # fixed exit, then trailing exit


def test_research(tmp_path):
    (tmp_path / "hist_cache_3y.pkl").write_bytes(pickle.dumps({"X": history()}))
    nifty = pd.Series(range(1000, 1300), index=DAYS, dtype=float)
    nifty.iloc[A1] = 500
    sys.modules["yfinance"] = types.SimpleNamespace(
        download=lambda *a, **k: pd.DataFrame({"Close": nifty}))
    screener.DATA_DIR = tmp_path
    screener.load_universe = lambda: UNIVERSE
    import research

    research.stage_exits()
    research.stage_entries()
    research.stage_gates()
    rows = json.loads(research.OUT.read_text())
    got = {r["variant"]: r["trades"] for stage in rows.values() for r in stage}

    want = {"A-grade riskON | fixed": 1, "D55 all | fixed": 1,
            "A-grade riskON | next_open": 1, "A-grade | no gate": 1,
            "A-grade | nifty>50&200ema": 1}
    assert {k: got[k] for k in want} == want, {k: got[k] for k in want}


if __name__ == "__main__":
    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        for test in (test_backtest, test_research):
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    test(Path(tmp))
                print("PASS", test.__name__)
            except AssertionError as e:
                failed += 1
                print("FAIL", test.__name__, e)
    sys.exit(failed)
