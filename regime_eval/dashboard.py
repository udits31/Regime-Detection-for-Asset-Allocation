"""Builds results/dashboard.html, a single page that shows the saved results.

    python -m regime_eval.dashboard

It only reads files that reproduce.py has already written: no model is fitted,
no reported number is recalculated and nothing is added to the configuration
log. The page is self-contained and opens in any browser without a server.

The page contains daily strategy returns, which include the ETF's own returns,
so it is listed in .gitignore together with the daily returns file.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from regime_eval.config import ROOT

REAL = ROOT / "results" / "real"
SYNTHETIC = ROOT / "results" / "synthetic"
TEMPLATE = Path(__file__).with_name("dashboard_template.html")
OUTPUT = ROOT / "results" / "dashboard.html"
COSTS = {"0": "before_costs", "10": "main", "25": "cost_25bps"}


def read_table(path: Path) -> dict:
    """A results table with the comment lines that state its source, window, costs and benchmark."""
    if not path.exists():
        raise SystemExit(f"Missing {path.relative_to(ROOT)}. Run `python reproduce.py` first.")
    notes = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                break
            notes.append(line.lstrip("# ").strip())
    df = pd.read_csv(path, skiprows=len(notes))
    return {"file": path.relative_to(ROOT).as_posix(), "notes": notes,
            "rows": json.loads(df.to_json(orient="records", double_precision=10))}


def check_daily_returns(daily: pd.DataFrame, results: dict) -> None:
    """Stop if the daily returns behind the charts do not belong to the saved main table."""
    growth = (1 + daily).cumprod()
    peak = growth.cummax().clip(lower=1.0)
    drawdown = (growth / peak - 1).min()
    for row in results["rows"]:
        if abs(drawdown[row["strategy"]] - row["max_drawdown"]) > 1e-4:
            raise SystemExit(f"Daily returns do not match the saved table for {row['strategy']}. Run `python reproduce.py` again.")


def collect() -> dict:
    daily_path = REAL / "oos_daily_returns_main.csv"
    if not daily_path.exists():
        raise SystemExit("Missing results/real/oos_daily_returns_main.csv. Run `python reproduce.py` first.")
    daily = pd.read_csv(daily_path, index_col="date", parse_dates=True)
    results = {cost: read_table(REAL / f"oos_results_{tag}.csv") for cost, tag in COSTS.items()}
    check_daily_returns(daily, results["10"])
    signals = {name: pd.read_csv(REAL / f"oos_signals_{key}.csv", index_col="date", parse_dates=True)["equity_target"].reindex(daily.index)
               for key, name in (("hsmm", "Semi-Markov strategy"), ("hmm", "Plain HMM strategy"))}
    return {
        "dates": [d.strftime("%Y-%m-%d") for d in daily.index],
        "returns": {c: [round(float(x), 7) for x in daily[c]] for c in daily.columns},
        "weights": {name: [round(float(x), 4) for x in s] for name, s in signals.items()},
        "results": results,
        "differences": read_table(REAL / "oos_sharpe_differences_main.csv"),
        "subperiods": read_table(REAL / "oos_subperiods_main.csv"),
        "ladder": read_table(REAL / "ladder_results_main.csv"),
        "ladderDiff": read_table(REAL / "ladder_differences_main.csv"),
        "caps": read_table(REAL / "check_cap_results.csv"),
        "lag": read_table(REAL / "check_lag_differences.csv"),
        "sim": read_table(SYNTHETIC / "sim_e2_protocols.csv"),
        "simDiff": read_table(SYNTHETIC / "sim_e2_differences.csv"),
        "simStates": read_table(SYNTHETIC / "sim_e1_e3_selected_states.csv"),
    }


def main() -> None:
    data = json.dumps(collect(), separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    html = TEMPLATE.read_text(encoding="utf-8")
    if html.count("__DATA__") != 1:
        raise SystemExit("The template must contain __DATA__ exactly once.")
    OUTPUT.write_text(html.replace("__DATA__", data), encoding="utf-8", newline="\n")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
