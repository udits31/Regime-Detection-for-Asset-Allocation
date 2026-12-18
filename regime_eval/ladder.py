"""Protocol ladder on real data: how much do leaky evaluation choices inflate the result?

Four protocols for the plain HMM strategy, differing only in what the model
sees and when its output is acted on (settings in ladder_settings.toml):

    P0  full-sample fit, smoothed probabilities, weight applied the same day
    P1  as P0, executed as in the main evaluation (trade next close)
    P2  full-sample fit, filtered probabilities, main execution
    P3  walk-forward refits, filtered probabilities, main execution

P0-P2 use the test period to fit the model and are not achievable; they exist
only to measure inflation. Added after the main result was known (config log
entries 30 onward); nothing here changes a reported strategy result.

    python -m regime_eval.ladder
"""
from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from regime_eval import backtest as bt
from regime_eval import evaluate as ev
from regime_eval import hmm as hmm_mod
from regime_eval.bootstrap import sharpe_difference_ci
from regime_eval.config import ROOT, SETTINGS_PATH, load_settings
from regime_eval.decode import viterbi_hmm
from regime_eval.features import build_features
from regime_eval.filter import gaussian_log_emission
from regime_eval.runlog import append_log
from regime_eval.walkforward import generate_signals, state_weights

LADDER_PATH = Path(__file__).with_name("ladder_settings.toml")
OUT = ROOT / "results" / "real"


def load_ladder() -> dict:
    with open(LADDER_PATH, "rb") as f:
        return tomllib.load(f)["ladder"]


def settings_hash() -> str:
    h = hashlib.sha256()
    for p in (SETTINGS_PATH, LADDER_PATH):
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def _logsumexp(a: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m, axis=axis) + np.log(np.exp(a - m).sum(axis=axis))


def smoothed_probs(model: dict, X: np.ndarray) -> np.ndarray:
    """P(state on day t | all rows of X): forward-backward in log space. Uses the future by design."""
    Z = (X - model["scaler_mean"]) / model["scaler_std"]
    log_b = gaussian_log_emission(Z, model["means"], model["variances"])
    with np.errstate(divide="ignore"):
        log_a = np.log(model["transmat"])
        log_pi = np.log(model["startprob"])
    T, K = log_b.shape
    la = np.empty((T, K))
    lb = np.zeros((T, K))
    la[0] = log_pi + log_b[0]
    for t in range(1, T):
        la[t] = log_b[t] + _logsumexp(la[t - 1][:, None] + log_a, axis=0)
    for t in range(T - 2, -1, -1):
        lb[t] = _logsumexp(log_a + (log_b[t + 1] + lb[t + 1])[None, :], axis=1)
    g = la + lb
    g -= _logsumexp(g, axis=1)[:, None]
    return np.exp(g)


def _features(panel: pd.DataFrame, lad: dict) -> pd.DataFrame:
    f = build_features(panel).loc[lad["full_sample_start"]:lad["full_sample_end"]]
    if f.isna().any().any():
        raise ValueError("Features contain missing values")
    return f


def full_sample_signals(panel: pd.DataFrame, k: int) -> dict[str, pd.Series]:
    """Equity targets from one model fitted on the whole sample: smoothed, filtered and Viterbi."""
    cfg, lad = load_settings(), load_ladder()
    a = cfg["allocation"]
    feats = _features(panel, lad)
    X = feats.to_numpy()
    model = hmm_mod.fit_hmm(X, k, cfg["model"]["seeds"])          # scaler fitted on the full sample too
    e = state_weights(k, a["equity_weight_calmest"], a["equity_weight_most_volatile"])
    filtered, _ = hmm_mod.filter_with(model, X)
    smoothed = smoothed_probs(model, X)
    labels = viterbi_hmm(model, X)
    return {"smoothed": pd.Series(smoothed @ e, feats.index),
            "filtered": pd.Series(filtered @ e, feats.index),
            "viterbi": pd.Series(e[labels], feats.index)}


def walkforward_fixed(panel: pd.DataFrame, k: int) -> pd.DataFrame:
    """P3 with the number of states fixed: the main walk-forward loop, no state selection."""
    seeds = load_settings()["model"]["seeds"]

    def fit_block(X_window):
        return hmm_mod.fit_hmm(X_window, k, seeds), hmm_mod.filter_with, {}

    return generate_signals(panel, fit_block=fit_block)


def load_or_fit_p3(panel: pd.DataFrame, k: int, refit: bool = False) -> pd.DataFrame:
    path, meta = OUT / f"ladder_signals_p3_n{k}.csv", OUT / f"ladder_signals_p3_n{k}.meta.json"
    if path.exists() and meta.exists() and not refit:
        if json.loads(meta.read_text(encoding="utf-8")).get("settings_hash") == settings_hash():
            return pd.read_csv(path, index_col="date", parse_dates=True)
    sig = walkforward_fixed(panel, k)
    sig.to_csv(path, float_format="%.10g", lineterminator="\n")
    meta.write_text(json.dumps({"settings_hash": settings_hash(), "rows": len(sig)}, indent=2), encoding="utf-8")
    return sig


def same_day(target: pd.Series, index: pd.Index) -> pd.Series:
    """Shift so that the backtest's two-day lag lands the weight of day t on the return of day t."""
    return target.reindex(index).shift(-2)


def run(panel: pd.DataFrame, reported_hmm: pd.DataFrame, refit: bool = False):
    cfg, lad = load_settings(), load_ladder()
    b, per_year = cfg["bootstrap"], cfg["data"]["trading_days_per_year"]
    oos_index = panel.loc[cfg["windows"]["oos_start"]:cfg["windows"]["oos_end"]].index
    sig = lambda s: pd.DataFrame({"equity_target": s})

    strategies, groups = {}, {}
    for k in lad["n_states"]:
        fs = full_sample_signals(panel, k)
        p3 = load_or_fit_p3(panel, k, refit)["equity_target"]
        names = {f"P0, n = {k}": same_day(fs["smoothed"], oos_index),
                 f"P0 Viterbi, n = {k}": same_day(fs["viterbi"], oos_index),
                 f"P1, n = {k}": fs["smoothed"].reindex(oos_index),
                 f"P2, n = {k}": fs["filtered"].reindex(oos_index),
                 f"P3, n = {k}": p3.reindex(oos_index)}
        groups[k] = list(names)
        strategies.update({n: sig(s) for n, s in names.items()})
    strategies["P3, selected n (reported)"] = sig(reported_hmm["equity_target"].reindex(oos_index))

    runs = ev.run_all(panel, strategies, lad["cost_bps"])
    rf = panel["cash_ret"]
    metrics = pd.DataFrame({k: bt.summarise(v, rf, per_year) for k, v in runs.items()}).T
    metrics.index.name = "protocol"
    daily = pd.DataFrame({k: v["net_return"] for k, v in runs.items()})
    excess = daily.sub(rf.reindex(daily.index), axis=0)

    diffs = []
    for k in lad["n_states"]:
        for x, y in lad["differences"]["pairs"]:
            sx, sy = f"{x}, n = {k}", f"{y}, n = {k}"
            ci = sharpe_difference_ci(excess[sx].to_numpy(), excess[sy].to_numpy(), b["mean_block_days"],
                                      b["n_resamples"], b["seed"], per_year=per_year)
            diffs.append({"n_states": k, "pair": f"{x} - {y}", "sharpe_first": metrics.loc[sx, "sharpe"],
                          "sharpe_second": metrics.loc[sy, "sharpe"], **ci})
    return metrics, pd.DataFrame(diffs), daily


def main(panel: pd.DataFrame | None = None, reported_hmm: pd.DataFrame | None = None, refit: bool = False) -> None:
    from regime_eval.data import build
    if panel is None:
        panel = build()
    if reported_hmm is None:
        reported_hmm = pd.read_csv(OUT / "oos_signals_hmm.csv", index_col="date", parse_dates=True)
    lad = load_ladder()
    metrics, diffs, daily = run(panel, reported_hmm, refit)
    note = ("# POST HOC: protocol ladder added after the main result was known (config log entry 30). "
            "P0-P2 fit the model on the full sample, including the test period, and are not achievable strategies.\n")
    head = note + ev.header(daily, lad["cost_bps"], "Protocol ladder for the plain HMM strategy on real data.")
    ev.write_table(OUT / "ladder_results_main.csv", metrics, head)
    ev.write_table(OUT / "ladder_differences_main.csv", diffs,
                   head.replace("Protocol ladder for", "Sharpe-ratio differences between protocols for"), index=False)
    print(metrics[["annual_return", "annual_volatility", "sharpe", "max_drawdown", "annual_turnover"]].round(4).to_string())
    print(diffs.round(4).to_string(index=False))
    sh = metrics["sharpe"].round(2).to_dict()
    append_log("configuration run", "Protocol ladder on real data",
               f"Ladder settings (hash {settings_hash()}). {len(metrics)} protocol variants at {lad['cost_bps']} bps, "
               f"window {daily.index[0].date()} to {daily.index[-1].date()}, {len(daily)} days. Sharpe: {sh}.",
               "regime_eval/ladder.py", "results/real/ladder_results_main.csv; results/real/ladder_differences_main.csv")


if __name__ == "__main__":
    main()
