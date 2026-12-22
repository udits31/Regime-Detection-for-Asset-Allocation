"""Robustness checks on the reported results. POST HOC; settings in checks_settings.toml.

    python -m regime_eval.checks            use cached duration-cap signals if present
    python -m regime_eval.checks --refit    refit them (slow)

Real-data tables: results/real/check_*.csv. The bootstrap coverage test uses
simulated returns and is written to results/synthetic/.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")              # one thread per worker process

import argparse
import hashlib
import json
import tomllib
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from regime_eval import backtest as bt
from regime_eval import evaluate as ev
from regime_eval import hmm as hmm_mod
from regime_eval import hsmm as hsmm_mod
from regime_eval import ladder
from regime_eval.bootstrap import sharpe_difference_ci
from regime_eval.config import ROOT, SETTINGS_PATH, load_settings
from regime_eval.decode import viterbi_hmm, viterbi_hsmm
from regime_eval.features import build_features
from regime_eval.runlog import append_log
from regime_eval.walkforward import state_weights

CHECKS_PATH = Path(__file__).with_name("checks_settings.toml")
REAL = ROOT / "results" / "real"
SYNTHETIC = ROOT / "results" / "synthetic"
NOTE = "# POST HOC robustness check (config log entry 37); it replaces no reported result.\n"


def load_checks() -> dict:
    with open(CHECKS_PATH, "rb") as f:
        return tomllib.load(f)


def settings_hash() -> str:
    h = hashlib.sha256()
    for p in (SETTINGS_PATH, CHECKS_PATH):
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def default_workers() -> int:
    return max(1, (os.cpu_count() or 2) * 2 // 3)


# ── Walk-forward refits, one block per process ───────────────────────────────

def blocks_of(panel: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[int, int, int]]]:
    """Features from train_start on, and (block, first row, end row) exactly as in walkforward.generate_signals."""
    w = load_settings()["windows"]
    feats = build_features(panel).loc[w["train_start"]:]
    pos = np.flatnonzero((feats.index >= pd.Timestamp(w["oos_start"])) & (feats.index <= pd.Timestamp(w["oos_end"])))
    first, last, step = pos[0], pos[-1], w["refit_every_days"]
    return feats, [(b, s, min(s + step, last + 1)) for b, s in enumerate(range(first, last + 1, step))]


def fit_checks(states: np.ndarray, model: dict) -> dict:
    v = model["variances"]
    return {"min_state_days": int(np.bincount(states, minlength=model["n_states"]).min()),
            "max_variance_ratio": float((v.max(axis=1) / v.min(axis=1)).max()), "min_variance": float(v.min())}


def hsmm_block(X: np.ndarray, block: int, start: int, end: int, cap: int) -> dict:
    """One semi-Markov refit with the given duration cap: the same steps as hsmm.fit_block."""
    m = load_settings()["model"]
    fitted, _ = hmm_mod.select_and_fit(X[:start], m["n_states_grid"], m["seeds"], m["validation_fraction"],
                                       fit=partial(hsmm_mod.fit_hsmm, max_duration=cap), score=hsmm_mod.heldout_loglik)
    probs, _ = hsmm_mod.hsmm_filter(fitted, X[:end])
    a = load_settings()["allocation"]
    weights = state_weights(fitted["n_states"], a["equity_weight_calmest"], a["equity_weight_most_volatile"])
    return {"cap": cap, "block": block, "start": start, "target": (probs[start:end] @ weights).tolist(),
            "n_states": fitted["n_states"], "cap_hit_share_max": float(fitted["cap_hit_share"].max()),
            "tail_beyond_cap_max": float(fitted["tail_beyond_cap"].max()),
            **fit_checks(viterbi_hsmm(fitted, X[:start]), fitted)}


def as_hsmm(model: dict, cap: int) -> dict:
    """The plain HMM written as a semi-Markov model with geometric durations (r = 1) and the given cap."""
    return {**hsmm_mod._init_from_hmm(model), "scaler_mean": model["scaler_mean"], "scaler_std": model["scaler_std"],
            "max_duration": cap}


def hmm_block(X: np.ndarray, block: int, start: int, end: int, n_states: int, caps: list[int]) -> dict:
    """Refit the reported plain HMM of one block; its fit checks and the nesting gap for each cap."""
    s = load_settings()
    model = hmm_mod.fit_hmm(X[:start], n_states, s["model"]["seeds"])
    a = s["allocation"]
    weights = state_weights(n_states, a["equity_weight_calmest"], a["equity_weight_most_volatile"])
    plain, ll = hmm_mod.filter_with(model, X[:end])
    gaps = []
    for cap in caps:
        semi, ll_semi = hsmm_mod.hsmm_filter(as_hsmm(model, cap), X[:end])
        d = np.abs(semi - plain)[start:end]
        gaps.append({"cap": cap, "block": block, "max_probability_gap": float(d.max()),
                     "max_weight_gap": float(np.abs((semi - plain)[start:end] @ weights).max()),
                     "loglik_gap": float(ll_semi - ll),
                     "longest_mean_duration": float((1 / (1 - np.diag(model["transmat"]))).max()),
                     "largest_chance_beyond_cap": float((np.diag(model["transmat"]) ** cap).max())})
    return {"block": block, "target": (plain[start:end] @ weights).tolist(), "gaps": gaps, "n_states": n_states,
            **fit_checks(viterbi_hmm(model, X[:start]), model)}


def nesting_without_cap(X: np.ndarray, start: int, n_states: int) -> dict:
    model = hmm_mod.fit_hmm(X[:start], n_states, load_settings()["model"]["seeds"])
    plain, ll = hmm_mod.filter_with(model, X)
    semi, ll_semi = hsmm_mod.hsmm_filter(as_hsmm(model, len(X) + 1), X)
    return {"max_probability_gap": float(np.abs(semi - plain).max()), "loglik_gap": float(ll_semi - ll)}


def run_jobs(jobs: list[tuple], workers: int, partial_path: Path | None = None) -> list[dict]:
    """Run (key, function, args) jobs in parallel. With a path, finished jobs survive an interruption."""
    done = {}
    if partial_path and partial_path.exists():
        saved = json.loads(partial_path.read_text(encoding="utf-8"))
        done = saved["done"] if saved["settings_hash"] == settings_hash() else {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(f, *args): key for key, f, args in jobs if key not in done}
        for fut in as_completed(futures):
            done[futures[fut]] = fut.result()
            if partial_path:
                partial_path.write_text(json.dumps({"settings_hash": settings_hash(), "done": done}), encoding="utf-8")
    return [done[key] for key, _, _ in jobs]


def cap_signals(panel: pd.DataFrame, reported: pd.DataFrame, refit: bool, workers: int) -> tuple[dict, pd.DataFrame]:
    """Equity targets for each alternative cap, and one row of fit checks per refit (252 included)."""
    c = load_checks()["duration_cap"]
    caps = c["max_duration_days"] + [c["rerun_reported_cap"]]
    sig_path, fit_path, meta = (REAL / n for n in ("check_cap_signals.csv", "check_fits_hsmm.csv", "check_cap_signals.meta.json"))
    if not refit and meta.exists() and json.loads(meta.read_text(encoding="utf-8"))["settings_hash"] == settings_hash():
        sig = pd.read_csv(sig_path, index_col="date", parse_dates=True)
        return {cap: sig[f"cap_{cap}"] for cap in caps}, pd.read_csv(fit_path, comment="#")
    feats, blocks = blocks_of(panel)
    X = feats.to_numpy()
    # Longest jobs first, so that no worker is left alone with one at the end.
    jobs = [(f"{cap}-{b}", hsmm_block, (X, b, s, e, cap)) for cap in sorted(caps, reverse=True) for b, s, e in reversed(blocks)]
    partial_path = REAL / "check_cap_signals.partial.json"
    out = run_jobs(jobs, workers, partial_path)
    sig = pd.DataFrame(index=feats.index[blocks[0][1]:blocks[-1][2]])
    for cap in caps:
        rows = sorted((r for r in out if r["cap"] == cap), key=lambda r: r["block"])
        sig[f"cap_{cap}"] = np.concatenate([r["target"] for r in rows])
    sig.index.name = "date"
    gap = float((sig[f"cap_{c['rerun_reported_cap']}"] - reported["equity_target"]).abs().max())
    print(f"  Rerun of the reported 252-day cap: largest gap from the reported equity target {gap:.2e}")
    if gap > 1e-6:
        raise RuntimeError("This code does not reproduce the reported semi-Markov signals")
    fits = pd.DataFrame([{k: v for k, v in r.items() if k not in ("target", "start")} for r in out]).sort_values(["cap", "block"])
    sig.to_csv(sig_path, float_format="%.10g", lineterminator="\n")
    with open(fit_path, "w", encoding="utf-8", newline="") as f:
        f.write(NOTE + "# Real data. One row per semi-Markov refit and duration cap; training windows only.\n")
        fits.to_csv(f, index=False, float_format="%.6g", lineterminator="\n")
    meta.write_text(json.dumps({"settings_hash": settings_hash(), "rows": len(sig)}, indent=2), encoding="utf-8")
    partial_path.unlink()
    append_log("configuration run", "Semi-Markov strategy with other duration caps",
               f"Check settings (hash {settings_hash()}). Caps {caps}; {len(blocks)} refits each. The 252-day rerun matches the reported "
               f"equity targets to {gap:.1e}.", "regime_eval/checks.py", "results/real/check_cap_signals.csv")
    return {cap: sig[f"cap_{cap}"] for cap in caps}, fits


# ── Tables ───────────────────────────────────────────────────────────────────

def performance(panel: pd.DataFrame, targets: dict[str, pd.Series], cost: float, pairs: list[tuple]) -> tuple:
    """Metrics for each target and block-bootstrap intervals for the named pairs, exactly as in the main evaluation."""
    cfg = load_settings()
    b, per_year = cfg["bootstrap"], cfg["data"]["trading_days_per_year"]
    runs = ev.run_all(panel, {k: pd.DataFrame({"equity_target": v}) for k, v in targets.items()}, cost)
    metrics = pd.DataFrame({k: bt.summarise(v, panel["cash_ret"], per_year) for k, v in runs.items()}).T
    metrics.index.name = "strategy"
    daily = pd.DataFrame({k: v["net_return"] for k, v in runs.items()})
    ex = daily.sub(panel["cash_ret"].reindex(daily.index), axis=0)
    diffs = pd.DataFrame([{"pair": f"{x} - {y}", **sharpe_difference_ci(ex[x].to_numpy(), ex[y].to_numpy(), b["mean_block_days"],
                                                                        b["n_resamples"], b["seed"], per_year=per_year)} for x, y in pairs])
    return metrics, diffs, daily


def check_caps(panel, signals, refit, workers):
    c = load_checks()["duration_cap"]
    sig, fits = cap_signals(panel, signals[ev.HSMM_NAME], refit, workers)
    names = {cap: f"Semi-Markov, {cap}-day cap" for cap in c["max_duration_days"]}
    targets = {ev.HMM_NAME: signals[ev.HMM_NAME]["equity_target"], ev.HSMM_NAME: signals[ev.HSMM_NAME]["equity_target"],
               **{names[cap]: sig[cap] for cap in names}}
    pairs = [(n, y) for n in names.values() for y in (ev.HSMM_NAME, ev.HMM_NAME, "Buy and hold NIFTYBEES", "Static mix 50/20/30")]
    metrics, diffs, daily = performance(panel, targets, c["cost_bps"], pairs)
    base = signals[ev.HSMM_NAME]["equity_target"]
    for cap, n in names.items():
        metrics.loc[n, "mean_abs_weight_gap_from_reported"] = float((sig[cap] - base).abs().mean())
        metrics.loc[n, "max_abs_weight_gap_from_reported"] = float((sig[cap] - base).abs().max())
    head = NOTE + ev.header(daily, c["cost_bps"], "Semi-Markov strategy with other duration caps (the reported cap is 252 days).")
    ev.write_table(REAL / "check_cap_results.csv", metrics, head)
    ev.write_table(REAL / "check_cap_differences.csv", diffs, head, index=False)
    print(metrics[["annual_return", "sharpe", "max_drawdown", "annual_turnover", "mean_abs_weight_gap_from_reported",
                   "max_abs_weight_gap_from_reported"]].round(4).to_string())
    print(diffs.round(4).to_string(index=False))
    print(fits.groupby("cap")[["n_states", "cap_hit_share_max", "tail_beyond_cap_max", "min_state_days", "max_variance_ratio",
                               "min_variance"]].agg(["min", "median", "max"]).round(4).T.to_string())


def check_hmm_fits(panel, signals, workers):
    c = load_checks()["nesting"]
    feats, blocks = blocks_of(panel)
    X, reported = feats.to_numpy(), signals[ev.HMM_NAME]
    k = reported.groupby("block")["n_states"].first()
    out = run_jobs([(str(b), hmm_block, (X, b, s, e, int(k[b]), c["max_duration_days"])) for b, s, e in blocks], workers)
    gap = float(np.abs(np.concatenate([r["target"] for r in out]) - reported["equity_target"].to_numpy()).max())
    print(f"  Refitted plain HMMs: largest gap from the reported equity target {gap:.2e}")
    if gap > 1e-6:
        raise RuntimeError("This code does not reproduce the reported HMM signals")
    fits = pd.DataFrame([{x: v for x, v in r.items() if x not in ("target", "gaps")} for r in out])
    gaps = pd.DataFrame([g for r in out for g in r["gaps"]])
    b, s, _ = blocks[-1]
    free = nesting_without_cap(X, s, int(k[b]))
    print("  Without a cap (last refit):", free)
    with open(REAL / "check_fits_hmm.csv", "w", encoding="utf-8", newline="") as f:
        f.write(NOTE + "# Real data. One row per plain-HMM refit; training windows only.\n")
        fits.to_csv(f, index=False, float_format="%.6g", lineterminator="\n")
    with open(REAL / "check_nesting.csv", "w", encoding="utf-8", newline="") as f:
        f.write(NOTE + "# Real data. The plain HMM of each refit against the same model in semi-Markov form (r = 1) with a duration cap.\n"
                f"# Without a cap (last refit): largest probability gap {free['max_probability_gap']:.2e}, log-likelihood gap {free['loglik_gap']:.2e}.\n")
        gaps.to_csv(f, index=False, float_format="%.6g", lineterminator="\n")
    print(gaps.groupby("cap")[["max_probability_gap", "max_weight_gap", "loglik_gap", "longest_mean_duration",
                               "largest_chance_beyond_cap"]].agg(["min", "median", "max"]).round(5).T.to_string())
    print(fits[["n_states", "min_state_days", "max_variance_ratio", "min_variance"]].agg(["min", "median", "max"]).round(4).to_string())


def check_lag(panel):
    c = load_checks()["lag"]
    w = load_settings()["windows"]
    idx = panel.loc[w["oos_start"]:w["oos_end"]].index
    shift = 2 - c["lag_days"]                        # the backtest itself applies a lag of two days
    targets, pairs = {}, []
    for k in c["n_states"]:
        fs = ladder.full_sample_signals(panel, k)
        two = {"P1": fs["smoothed"], "P2": fs["filtered"], "P3": ladder.load_or_fit_p3(panel, k)["equity_target"]}
        targets[f"P0, n = {k}"] = ladder.same_day(fs["smoothed"], idx)
        for p in c["protocols"]:
            targets[f"{p} one-day lag, n = {k}"] = two[p].reindex(idx).shift(-shift)
            targets[f"{p}, n = {k}"] = two[p].reindex(idx)
        one = lambda p: f"{p} one-day lag, n = {k}"
        pairs += [(f"P0, n = {k}", one("P1")), (one("P1"), one("P2")), (one("P2"), one("P3")), (f"P0, n = {k}", one("P3")),
                  (one("P1"), f"P1, n = {k}"), (one("P3"), f"P3, n = {k}")]
    metrics, diffs, daily = performance(panel, targets, c["cost_bps"], pairs)
    head = (NOTE + "# P0-P2 fit the model on the full sample, including the test period, and are not achievable strategies.\n"
            + ev.header(daily, c["cost_bps"], "Protocol ladder with a one-day lag, as in the simulation; rows without 'one-day lag' use the main rule."))
    ev.write_table(REAL / "check_lag_results.csv", metrics, head)
    ev.write_table(REAL / "check_lag_differences.csv", diffs, head, index=False)
    print(metrics[["annual_return", "sharpe", "max_drawdown", "annual_turnover"]].round(4).to_string())
    print(diffs.round(4).to_string(index=False))


def _block_job(s, b, length, n_resamples, seed, per_year):
    return sharpe_difference_ci(s, b, length, n_resamples, seed, per_year=per_year)


def check_block_lengths(panel, signals, workers):
    cfg = load_settings()
    b, per_year, cost = cfg["bootstrap"], cfg["data"]["trading_days_per_year"], cfg["trading"]["cost_bps_per_unit_turnover"]
    runs = ev.run_all(panel, signals, cost)
    daily = pd.DataFrame({k: v["net_return"] for k, v in runs.items()})
    ex = daily.sub(panel["cash_ret"].reindex(daily.index), axis=0)
    rep = pd.read_csv(REAL / "oos_sharpe_differences_main.csv", comment="#")
    lengths = sorted(load_checks()["bootstrap_blocks"]["mean_block_days"] + [b["mean_block_days"]])
    keys = [(r.strategy, r.benchmark, n) for r in rep.itertuples() for n in lengths]
    res = run_jobs([(str(i), _block_job, (ex[s].to_numpy(), ex[y].to_numpy(), n, b["n_resamples"], b["seed"], per_year))
                    for i, (s, y, n) in enumerate(keys)], workers)
    t = pd.DataFrame([{"strategy": s, "benchmark": y, "mean_block_days": n, **r} for (s, y, n), r in zip(keys, res)])
    main = t[t.mean_block_days == b["mean_block_days"]].reset_index(drop=True)
    gap = float((main[["ci_low", "ci_high"]] - rep[["ci_low", "ci_high"]]).abs().to_numpy().max())
    print(f"  21-day intervals against the reported ones: largest gap {gap:.1e}")
    ev.write_table(REAL / "check_bootstrap_block_lengths.csv", t,
                   NOTE + ev.header(daily, cost, "Sharpe-ratio differences with other mean block lengths (the reported intervals use 21 days)."), index=False)
    t["interval"] = t.apply(lambda r: f"[{r.ci_low:.2f}, {r.ci_high:.2f}]", axis=1)
    print(t.pivot(index=["strategy", "benchmark"], columns="mean_block_days", values="interval").to_string())


# ── Coverage of the bootstrap on simulated returns ───────────────────────────

def simulate_excess(process: str, sharpe: tuple[float, float], c: dict, rng: np.random.Generator) -> np.ndarray:
    """(days, 2) daily excess returns whose population annual Sharpe ratios are exactly `sharpe`."""
    n, rho = c["days"], c["correlation"]
    clustered = process == "volatility clustering"
    burn = 500 if clustered else 0
    z = rng.normal(size=(n + burn, 2))
    z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho**2) * z[:, 1]
    scale = np.ones(n + burn)
    if clustered:
        df, al, be = c["innovation_df"], c["garch_alpha"], c["garch_beta"]
        z *= np.sqrt((df - 2) / rng.chisquare(df, size=n + burn))[:, None]        # bivariate t with unit variances
        h = 1.0                                                                    # variance relative to its long-run mean
        for t in range(n + burn):
            scale[t] = np.sqrt(h)
            h = (1 - al - be) + (al * z[t, 1] ** 2 + be) * h
    sd = np.array(c["annual_vol"]) / np.sqrt(252)
    return (np.array(sharpe) / np.sqrt(252) * sd + sd * scale[:, None] * z)[burn:]


def coverage_job(process: str, diff: float, seeds: list[int], c: dict) -> list[tuple]:
    out = []
    for s in seeds:
        rng = np.random.default_rng([c["seed"], int(process == "volatility clustering"), int(round(diff * 100)), s])
        x = simulate_excess(process, (c["base_sharpe"] + diff, c["base_sharpe"]), c, rng)
        r = sharpe_difference_ci(x[:, 0], x[:, 1], c["mean_block_days"], c["resamples"], seed=s)
        out.append((r["difference"], r["ci_low"], r["ci_high"]))
    return out


def check_coverage(refit, workers):
    c = load_checks()["bootstrap_coverage"]
    path = SYNTHETIC / "check_bootstrap_coverage.csv"
    stamp = f"# Settings {settings_hash()}.\n"
    if path.exists() and not refit and stamp in path.read_text(encoding="utf-8"):
        print("  using the cached result\n" + pd.read_csv(path, comment="#").round(4).to_string(index=False))
        return
    cases = [(p, d) for p in c["processes"] for d in c["sharpe_differences"]]
    chunks = np.array_split(np.arange(c["series"]), 20)
    res = run_jobs([(f"{p}|{d}|{i}", coverage_job, (p, d, ch.tolist(), c)) for p, d in cases for i, ch in enumerate(chunks)], workers)
    rows = []
    for i, (p, d) in enumerate(cases):
        r = np.array([x for part in res[i * 20:(i + 1) * 20] for x in part])
        inside = (r[:, 1] <= d) & (d <= r[:, 2])
        rows.append({"process": p, "true_difference": d, "series": len(r), "coverage_of_95pct_interval": inside.mean(),
                     "simulation_standard_error": np.sqrt(inside.mean() * (1 - inside.mean()) / len(r)),
                     "true_value_below_interval": (d < r[:, 1]).mean(), "true_value_above_interval": (d > r[:, 2]).mean(),
                     "mean_estimate": r[:, 0].mean(), "mean_interval_width": (r[:, 2] - r[:, 1]).mean(),
                     "share_excluding_zero": ((r[:, 1] > 0) | (r[:, 2] < 0)).mean()})
    t = pd.DataFrame(rows)
    SYNTHETIC.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write("# SYNTHETIC DATA: simulated returns with a known Sharpe-ratio difference. Tests the bootstrap, says nothing about any market.\n" + stamp)
        t.to_csv(f, index=False, float_format="%.6g", lineterminator="\n")
    print(t.round(4).to_string(index=False))


def main(panel=None, signals=None, refit: bool = False, workers: int | None = None, only: list[str] | None = None) -> None:
    from regime_eval.data import build
    if panel is None:
        panel = build()
    if signals is None:
        signals = {n: pd.read_csv(REAL / f"oos_signals_{m}.csv", index_col="date", parse_dates=True)
                   for m, n in (("hmm", ev.HMM_NAME), ("hsmm", ev.HSMM_NAME))}
    workers = workers or default_workers()
    steps = {"fits": ("Plain HMM: fit checks and nesting", lambda: check_hmm_fits(panel, signals, workers)),
             "lag": ("Protocol ladder with a one-day lag", lambda: check_lag(panel)),
             "blocks": ("Bootstrap block lengths", lambda: check_block_lengths(panel, signals, workers)),
             "coverage": ("Bootstrap coverage on simulated returns", lambda: check_coverage(refit, workers)),
             "caps": ("Semi-Markov duration caps", lambda: check_caps(panel, signals, refit, workers))}
    for key, (title, f) in steps.items():
        if only is None or key in only:
            print(f"\n[{title}]", flush=True)
            f()
    ran = [k for k in steps if only is None or k in only]
    append_log("configuration run", "Robustness checks (post hoc)", f"Check settings (hash {settings_hash()}). Steps: {', '.join(ran)}.",
               "regime_eval/checks.py", "results/real/check_*.csv; results/synthetic/check_bootstrap_coverage.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit", action="store_true")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--only", nargs="+", choices=["fits", "lag", "blocks", "coverage", "caps"])
    a = ap.parse_args()
    main(refit=a.refit, workers=a.workers, only=a.only)
