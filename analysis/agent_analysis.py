"""
analysis/agent_analysis.py — Post-hoc analysis of structllm_v2 agent optimization runs.

Two main analyses:
  1. compare_vanilla_vs_agent(): agent improvement over vanilla baseline
  2. round_progression(): per-round metric evolution across all rounds

Usage:
    python analysis/agent_analysis.py --runs-dir runs/7yv1 --case cases/7yv1/case.json
    python analysis/agent_analysis.py --runs-dir runs/7WMC --case cases/7wmc/case.json --plot
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
import numpy as np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_all_results(runs_dir: Path) -> list[dict]:
    """Load all result.json files from all rounds under runs_dir."""
    results = []
    for f in sorted(runs_dir.glob("round*/*/result.json")):
        try:
            d = json.loads(f.read_text())
            # Annotate with round number from directory name
            round_str = f.parent.parent.name  # e.g. "round01"
            try:
                d["_round"] = int(round_str.replace("round", ""))
            except ValueError:
                d["_round"] = 0
            d["_task_dir"] = str(f.parent)
            results.append(d)
        except Exception:
            pass
    return results


def _load_all_eval_csvs(runs_dir: Path) -> pd.DataFrame:
    """Load and concatenate all eval.csv files, adding round/tag columns."""
    dfs = []
    for f in sorted(runs_dir.glob("round*/*/eval.csv")):
        try:
            df = pd.read_csv(f)
            round_str = f.parent.parent.name
            try:
                df["round"] = int(round_str.replace("round", ""))
            except ValueError:
                df["round"] = 0
            df["tag"] = f.parent.name
            df["task_dir"] = str(f.parent)
            dfs.append(df)
        except Exception:
            pass
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def _load_vanilla(runs_dir: Path) -> dict | None:
    """Load round00/baseline_vanilla/result.json if it exists."""
    for candidate in [
        runs_dir / "round00" / "baseline_vanilla" / "result.json",
        runs_dir / "round00" / "baseline" / "result.json",
    ]:
        if candidate.exists():
            return json.loads(candidate.read_text())
    return None


def _load_state(runs_dir: Path) -> dict | None:
    """Load state.json for Pareto front info."""
    p = runs_dir / "state.json"
    return json.loads(p.read_text()) if p.exists() else None


def _fmt(v, digits=4):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{float(v):.{digits}f}"


# ---------------------------------------------------------------------------
# Analysis 1: vanilla vs agent comparison
# ---------------------------------------------------------------------------

def compare_vanilla_vs_agent(runs_dir: Path) -> pd.DataFrame:
    """
    Compare vanilla baseline against every agent candidate and overall best.

    Returns a DataFrame with one row per agent candidate showing absolute
    and relative improvement over vanilla on key metrics.
    """
    vanilla = _load_vanilla(runs_dir)
    results = _load_all_results(runs_dir)

    # Filter out baseline itself
    agent_results = [r for r in results if "baseline" not in r.get("tag", "")]
    if not agent_results:
        print("[agent_analysis] No agent results found.")
        return pd.DataFrame()

    rows = []

    def _s(r, key, default=None):
        return r.get("summary", {}).get(key, default)

    for r in agent_results:
        s = r.get("summary", {})
        row = {
            "round":            r.get("_round", "?"),
            "tag":              r.get("tag", "?"),
            "n_valid":          s.get("n_valid", 0),
            "n_total":          s.get("n_total", 0),
            "rank_best":        s.get("rank_best"),
            "crit_score_best":  s.get("crit_score_best"),
            "com_dist_best":    s.get("com_dist_best"),
            "iptm_best":        s.get("iptm_best"),
            "elapsed_s":        r.get("elapsed"),
        }
        # Improvement over vanilla
        if vanilla:
            vs = vanilla.get("summary", {})
            for metric in ["rank_best", "crit_score_best", "iptm_best"]:
                v_val = vs.get(metric) or 0.0
                a_val = s.get(metric) or 0.0
                row[f"delta_{metric}"] = round(a_val - v_val, 4) if a_val is not None else None
                row[f"pct_{metric}"] = (
                    round((a_val - v_val) / v_val * 100, 1)
                    if (v_val is not None and abs(v_val) > 0.001) else None
                )
            # com_dist: lower is better, so delta is inverted
            v_com = vs.get("com_dist_best") or 0.0
            a_com = s.get("com_dist_best") or 0.0
            row["delta_com_dist"] = round(v_com - a_com, 2) if a_com is not None else None  # positive = improvement
        rows.append(row)

    df = pd.DataFrame(rows).sort_values(["round", "tag"]).reset_index(drop=True)
    return df


def print_vanilla_comparison(runs_dir: Path) -> None:
    """Print a formatted comparison table of vanilla vs agent results."""
    vanilla = _load_vanilla(runs_dir)
    df = compare_vanilla_vs_agent(runs_dir)

    if df.empty:
        print("No agent results to compare.")
        return

    print(f"\n{'='*70}")
    print(f"  AGENT vs VANILLA COMPARISON  —  {runs_dir.name}")
    print(f"{'='*70}")

    if vanilla:
        vs = vanilla.get("summary", {})
        print(f"\n[Vanilla Baseline]")
        print(f"  n_valid     : {vs.get('n_valid', 0)}/{vs.get('n_total', 0)}")
        print(f"  rank_best   : {_fmt(vs.get('rank_best'))}")
        print(f"  crit_best   : {_fmt(vs.get('crit_score_best'), 3)}")
        print(f"  com_dist    : {_fmt(vs.get('com_dist_best'), 2)}Å")
        print(f"  iptm_best   : {_fmt(vs.get('iptm_best'), 3)}")
    else:
        print("\n[Vanilla Baseline] not found — showing agent results only")

    print(f"\n{'─'*70}")
    print(f"  {'round':>5}  {'tag':<35}  {'n_valid':>7}  {'rank_best':>9}  {'Δrank':>7}  {'crit_best':>9}  {'Δcrit':>7}")
    print(f"{'─'*70}")

    for _, row in df.iterrows():
        delta_rank = f"{row.get('delta_rank_best', 0):+.4f}" if row.get('delta_rank_best') is not None else "  —   "
        delta_crit = f"{row.get('delta_crit_score_best', 0):+.3f}" if row.get('delta_crit_score_best') is not None else "  —  "
        tag_short = str(row["tag"])[:35]
        print(
            f"  {row['round']:>5}  {tag_short:<35}  "
            f"{row.get('n_valid', 0):>3}/{row.get('n_total', 0):<3}  "
            f"{_fmt(row.get('rank_best')):>9}  {delta_rank:>7}  "
            f"{_fmt(row.get('crit_score_best'), 3):>9}  {delta_crit:>7}"
        )

    # Overall best agent result
    if "rank_best" in df.columns:
        best = df.loc[df["rank_best"].fillna(0).idxmax()]
        print(f"\n{'─'*70}")
        print(f"  BEST AGENT: round={best['round']}  tag={best['tag']}")
        print(f"    rank_best={_fmt(best.get('rank_best'))}  "
              f"crit_best={_fmt(best.get('crit_score_best'), 3)}  "
              f"com_dist={_fmt(best.get('com_dist_best'), 2)}Å  "
              f"iptm={_fmt(best.get('iptm_best'), 3)}")
        if vanilla and best.get("delta_rank_best") is not None:
            pct_rank = best.get('pct_rank_best')
            pct_crit = best.get('pct_crit_score_best')
            pct_rank_str = f"({pct_rank:+.1f}%)" if pct_rank is not None else "(vanilla=0)"
            pct_crit_str = f"({pct_crit:+.1f}%)" if pct_crit is not None else "(vanilla=0)"
            print(f"    Improvement over vanilla: "
                  f"rank {best['delta_rank_best']:+.4f} {pct_rank_str}  "
                  f"crit {best['delta_crit_score_best']:+.3f} {pct_crit_str}")
    print(f"{'='*70}\n")


# ---------------------------------------------------------------------------
# Analysis 2: round-by-round progression
# ---------------------------------------------------------------------------

def round_progression(runs_dir: Path) -> pd.DataFrame:
    """
    Compute per-round best metrics (max over all tasks in the round).

    Returns a DataFrame with one row per round showing the round's best
    result, cumulative best, and whether any improvement occurred.
    """
    results = _load_all_results(runs_dir)
    if not results:
        return pd.DataFrame()

    # Group by round
    by_round: dict[int, list] = {}
    for r in results:
        rn = r.get("_round", 0)
        by_round.setdefault(rn, []).append(r)

    metrics = ["rank_best", "crit_score_best", "com_dist_best", "iptm_best", "n_valid"]

    rows = []
    cumulative_best_rank = None

    for rn in sorted(by_round.keys()):
        rnd_results = by_round[rn]
        rnd_row = {"round": rn, "n_tasks": len(rnd_results)}

        # Per-round bests
        for m in metrics:
            vals = [r.get("summary", {}).get(m) for r in rnd_results
                    if r.get("summary", {}).get(m) is not None]
            if vals:
                rnd_row[f"round_{m}"] = (
                    max(vals) if m != "com_dist_best" else min(vals)
                )
                rnd_row[f"round_{m}_tag"] = rnd_results[
                    (max if m != "com_dist_best" else min)(
                        range(len(rnd_results)),
                        key=lambda i: (rnd_results[i].get("summary", {}).get(m) or 0)
                        * (1 if m != "com_dist_best" else -1)
                    )
                ].get("tag", "?")
            else:
                rnd_row[f"round_{m}"] = None
                rnd_row[f"round_{m}_tag"] = "—"

        # Cumulative best rank
        rnd_rank = rnd_row.get("round_rank_best")
        if rnd_rank is not None:
            if cumulative_best_rank is None or rnd_rank > cumulative_best_rank:
                cumulative_best_rank = rnd_rank
                rnd_row["new_best"] = True
            else:
                rnd_row["new_best"] = False
        rnd_row["cumulative_best_rank"] = cumulative_best_rank

        # Filter breakdown for the round
        filter_counts: dict[str, int] = {}
        n_total = 0
        for r in rnd_results:
            s = r.get("summary", {})
            n_total += s.get("n_total", 0)
            for k, v in s.get("filter_counts", {}).items():
                filter_counts[k] = filter_counts.get(k, 0) + v
        rnd_row["round_n_total"] = n_total
        rnd_row["round_n_valid_sum"] = sum(
            r.get("summary", {}).get("n_valid", 0) for r in rnd_results
        )
        rnd_row["filter_counts"] = filter_counts

        rows.append(rnd_row)

    return pd.DataFrame(rows)


def print_round_progression(runs_dir: Path) -> None:
    """Print a formatted round-by-round progression table."""
    df = round_progression(runs_dir)
    vanilla = _load_vanilla(runs_dir)

    if df.empty:
        print("No results found.")
        return

    print(f"\n{'='*80}")
    print(f"  ROUND-BY-ROUND PROGRESSION  —  {runs_dir.name}")
    print(f"{'='*80}")

    v_rank = vanilla.get("summary", {}).get("rank_best") if vanilla else None
    if v_rank is not None:
        print(f"  Vanilla baseline rank_best: {v_rank:.4f}")
    print()

    header = f"  {'rnd':>3}  {'tasks':>5}  {'best_rank':>9}  {'Δvnl':>7}  {'cum_best':>9}  {'crit_best':>9}  {'com_best':>8}  {'valid':>6}  {'new?':>4}  filters"
    print(header)
    print(f"{'─'*100}")

    for _, row in df.iterrows():
        rnd_rank = row.get("round_rank_best")
        cum_rank = row.get("cumulative_best_rank")
        delta_v = f"{rnd_rank - v_rank:+.4f}" if (rnd_rank is not None and v_rank is not None) else "  —   "
        new_flag = "★" if row.get("new_best") else ""
        fc = row.get("filter_counts", {})
        fc_str = " ".join(f"{k}={v}" for k, v in sorted(fc.items())) or "—"

        print(
            f"  {row['round']:>3}  {row['n_tasks']:>5}  "
            f"{_fmt(rnd_rank):>9}  {delta_v:>7}  "
            f"{_fmt(cum_rank):>9}  "
            f"{_fmt(row.get('round_crit_score_best'), 3):>9}  "
            f"{_fmt(row.get('round_com_dist_best'), 2):>7}Å  "
            f"{row.get('round_n_valid_sum', 0):>3}/{row.get('round_n_total', 0):<3}  "
            f"{new_flag:>4}  {fc_str}"
        )

    print(f"\n  Best round: {df.loc[df['round_rank_best'].fillna(0).idxmax(), 'round'] if 'round_rank_best' in df else '?'}")
    if v_rank is not None:
        best_rank = df["round_rank_best"].max()
        print(f"  Overall improvement over vanilla: {best_rank - v_rank:+.4f} ({(best_rank - v_rank) / max(v_rank, 1e-9) * 100:+.1f}%)")
    print(f"{'='*80}\n")


# ---------------------------------------------------------------------------
# Analysis 3: per-round top structures flat table
# ---------------------------------------------------------------------------

def top_structures_table(runs_dir: Path, top_n: int = 10) -> pd.DataFrame:
    """
    Load all eval.csv files and return the global top-N structures by rank_score.
    Only includes filter_pass=True structures.
    """
    df = _load_all_eval_csvs(runs_dir)
    if df.empty:
        return pd.DataFrame()
    valid = df[df["filter_pass"] == True].dropna(subset=["rank_score"]).copy()
    valid = valid.sort_values("rank_score", ascending=False).head(top_n).reset_index(drop=True)
    return valid[[
        "round", "tag", "sample", "rank_score", "crit_score",
        "com_dist", "clash_frac", "pep_rec_iptm", "pae_score", "task_dir"
    ]]


def print_top_structures(runs_dir: Path, top_n: int = 10) -> None:
    df = top_structures_table(runs_dir, top_n)
    if df.empty:
        print("No valid structures found.")
        return
    print(f"\n{'='*80}")
    print(f"  TOP {top_n} STRUCTURES  —  {runs_dir.name}")
    print(f"{'='*80}")
    print(f"  {'#':>2}  {'rnd':>3}  {'tag':<30}  {'sample':<25}  {'rank':>6}  {'crit':>5}  {'com':>5}  {'clash':>5}  {'iptm':>5}")
    print(f"{'─'*110}")
    for i, row in df.iterrows():
        print(
            f"  {i+1:>2}  {row['round']:>3}  {str(row['tag'])[:30]:<30}  "
            f"{str(row['sample'])[:25]:<25}  "
            f"{row['rank_score']:.4f}  {row['crit_score']:.3f}  "
            f"{row['com_dist']:.2f}  {row['clash_frac']:.3f}  {row['pep_rec_iptm']:.3f}"
        )
        # Print CIF path
        cif = Path(row["task_dir"]) / row["sample"].replace("_", "/", 1) if pd.notna(row.get("task_dir")) else None
        if cif:
            print(f"      → {cif}/model.cif")
    print(f"{'='*80}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def run_all(runs_dir: Path, plot: bool = False) -> None:
    print_vanilla_comparison(runs_dir)
    print_round_progression(runs_dir)
    print_top_structures(runs_dir, top_n=10)

    # Save CSVs
    df_cmp = compare_vanilla_vs_agent(runs_dir)
    if not df_cmp.empty:
        out = runs_dir / "analysis_vanilla_vs_agent.csv"
        df_cmp.to_csv(out, index=False)
        print(f"[agent_analysis] Saved → {out}")

    df_prog = round_progression(runs_dir)
    if not df_prog.empty:
        out = runs_dir / "analysis_round_progression.csv"
        # filter_counts is a dict, convert to string for CSV
        df_prog["filter_counts"] = df_prog["filter_counts"].apply(str)
        df_prog.to_csv(out, index=False)
        print(f"[agent_analysis] Saved → {out}")

    df_top = top_structures_table(runs_dir, top_n=20)
    if not df_top.empty:
        out = runs_dir / "analysis_top_structures.csv"
        df_top.to_csv(out, index=False)
        print(f"[agent_analysis] Saved → {out}")

    if plot:
        _plot_progression(runs_dir, df_prog)


def _compute_hypervolume(candidates: list[dict], reference: tuple = (0.0, 0.0, 0.0)) -> list[float]:
    """
    Compute cumulative hypervolume indicator over rounds.

    Objectives (all higher = better):
      - rank_best
      - n_valid / n_total  (normalized to [0,1])
      - crit_score_best

    Reference point = (0, 0, 0) (worst possible values).
    Uses exact inclusion-exclusion for 3D (feasible for <100 points).

    Returns list of hypervolume values, one per unique round (sorted).
    """
    # Build cumulative candidate list sorted by round
    by_round: dict[int, list] = {}
    for c in candidates:
        rn = c.get("round_num", 0)
        s = c.get("summary", {})
        rank = s.get("rank_best") or 0.0
        n_valid = s.get("n_valid") or 0
        n_total = max(s.get("n_total") or 1, 1)
        crit = s.get("crit_score_best") or 0.0
        by_round.setdefault(rn, []).append((float(rank), float(n_valid) / n_total, float(crit)))

    ref = np.array(reference)
    rounds_sorted = sorted(by_round.keys())
    hv_values = []
    accumulated: list[np.ndarray] = []

    for rn in rounds_sorted:
        accumulated.extend([np.array(p) for p in by_round[rn]])
        # Compute hypervolume via Monte Carlo (fast enough for <200 points, 3D)
        # Use 50k samples for stable estimate
        n_samples = 50_000
        # Upper bound = max over all dims
        upper = np.array([max(p[i] for p in accumulated) for i in range(3)])
        if np.all(upper <= ref):
            hv_values.append(0.0)
            continue
        samples = np.random.uniform(ref, upper, size=(n_samples, 3))
        # A sample is dominated if any point dominates it
        dominated = np.zeros(n_samples, dtype=bool)
        for p in accumulated:
            dominated |= np.all(samples <= p, axis=1)
        volume_box = float(np.prod(upper - ref))
        hv_values.append(volume_box * dominated.mean())

    return rounds_sorted, hv_values


def _plot_progression(runs_dir: Path, df: pd.DataFrame) -> None:
    """
    Nature-style publication-quality figure of agent optimization progression.

    Layout: 2 rows × 3 cols
      [rank_best] [crit_score_best] [com_dist_best]
      [n_valid]   [hypervolume]     [filter_breakdown]

    Nature guidelines applied:
      - Sans-serif font (Helvetica/Arial)
      - 7–8pt axis labels, 8–9pt tick labels
      - 1pt line width, minimal chartjunk
      - Color-blind safe palette (Wong 2011)
      - Figure width: 183mm (2-column Nature) at 300 dpi
      - White background, no top/right spines
    """
    try:
        import matplotlib
        import matplotlib.pyplot as plt
        import matplotlib.ticker as ticker
        from matplotlib.lines import Line2D
    except ImportError:
        print("[agent_analysis] matplotlib not installed, skipping plot")
        return

    # ── Nature style ─────────────────────────────────────────────────────────
    matplotlib.rcParams.update({
        "font.family":        "sans-serif",
        "font.sans-serif":    ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size":          7,
        "axes.labelsize":     7,
        "axes.titlesize":     8,
        "xtick.labelsize":    6,
        "ytick.labelsize":    6,
        "legend.fontsize":    6,
        "axes.linewidth":     0.8,
        "xtick.major.width":  0.8,
        "ytick.major.width":  0.8,
        "xtick.major.size":   3,
        "ytick.major.size":   3,
        "lines.linewidth":    1.2,
        "lines.markersize":   4,
        "figure.dpi":         300,
        "savefig.dpi":        300,
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "pdf.fonttype":       42,   # editable text in Illustrator
        "ps.fonttype":        42,
    })

    # Wong color-blind safe palette
    C = {
        "blue":   "#0072B2",
        "orange": "#E69F00",
        "green":  "#009E73",
        "red":    "#D55E00",
        "purple": "#CC79A7",
        "sky":    "#56B4E9",
        "yellow": "#F0E442",
        "black":  "#000000",
    }

    # Figure size: 183mm wide × 95mm tall (Nature 2-column), 5 panels
    fig_w = 183 / 25.4
    fig_h = 95 / 25.4
    # Layout: row0 = [rank, crit], row1 = [n_valid, hypervolume, filter]
    from matplotlib.gridspec import GridSpec
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs  = GridSpec(2, 6, figure=fig, hspace=0.45, wspace=0.55)
    ax_rank  = fig.add_subplot(gs[0, 0:3])
    ax_crit  = fig.add_subplot(gs[0, 3:6])
    ax_valid = fig.add_subplot(gs[1, 0:2])
    ax_hv    = fig.add_subplot(gs[1, 2:4])
    ax_filt  = fig.add_subplot(gs[1, 4:6])

    rounds = df["round"].tolist()
    all_rounds = rounds  # include round 0 (vanilla baseline)
    agent_rounds = [r for r in rounds if r > 0]

    def _vals(col, use_all=False):
        rlist = all_rounds if use_all else agent_rounds
        raw = df.loc[df["round"].isin(rlist), col].tolist()
        # Replace NaN with 0.0 for round 0 (vanilla had no valid structures)
        result = []
        for r, v in zip(rlist, raw):
            if v is None or (isinstance(v, float) and np.isnan(v)):
                result.append(0.0 if r == 0 else v)
            else:
                result.append(v)
        return result

    def _xticks(ax, use_all=False):
        rlist = all_rounds if use_all else agent_rounds
        ax.set_xticks(rlist)
        labels = [str(r) if r > 0 else "0\n(vanilla)" for r in rlist]
        ax.set_xticklabels(labels)

    def _style_ax(ax, xlabel="Round", ylabel="", use_all=False):
        ax.set_xlabel(xlabel, labelpad=3)
        ax.set_ylabel(ylabel, labelpad=3)
        _xticks(ax, use_all=use_all)
        ax.tick_params(axis="both", which="both", direction="out", pad=2)
        ax.grid(axis="y", linewidth=0.4, linestyle="--", alpha=0.5, color="#cccccc")

    new_best_rounds = df.loc[df.get("new_best", pd.Series(False)) == True, "round"].tolist()

    # ── Panel A: rank_best ───────────────────────────────────────────────────
    ax = ax_rank
    vals = _vals("round_rank_best", use_all=True)
    v0 = vals[0] if vals and all_rounds[0] == 0 else None
    ax.plot(all_rounds, vals, "o-", color=C["blue"], lw=1.2, ms=4, zorder=3)
    if v0 is not None:
        ax.plot([0], [v0], "o", color="white", ms=5,
                markeredgecolor=C["blue"], markeredgewidth=1.0, zorder=4)
    nb_vals = [v for r, v in zip(all_rounds, vals) if r in new_best_rounds]
    nb_rnds = [r for r in all_rounds if r in new_best_rounds]
    if nb_rnds:
        ax.scatter(nb_rnds, nb_vals, s=40, marker="*", color=C["orange"],
                   zorder=5, linewidths=0)
    ax.axvspan(-0.4, 0.4, alpha=0.08, color=C["black"], linewidth=0, zorder=0)
    _style_ax(ax, ylabel="rank score", use_all=True)
    ax.set_ylim(bottom=0)
    ax.set_title("A  Rank score", loc="left", fontweight="bold", pad=4)

    # ── Panel B: crit_score_best ─────────────────────────────────────────────
    ax = ax_crit
    vals = _vals("round_crit_score_best", use_all=True)
    ax.plot(all_rounds, vals, "o-", color=C["green"], lw=1.2, ms=4, zorder=3)
    ax.axvspan(-0.4, 0.4, alpha=0.08, color=C["black"], linewidth=0, zorder=0)
    _style_ax(ax, ylabel="crit score", use_all=True)
    ax.set_ylim(bottom=0)
    ax.set_title("B  SAR critical score", loc="left", fontweight="bold", pad=4)

    # ── Panel C: n_valid ─────────────────────────────────────────────────────
    ax = ax_valid
    vals = _vals("round_n_valid_sum", use_all=True)
    ax.bar(all_rounds, vals, color=C["sky"], width=0.6, zorder=3, linewidth=0)
    ax.axvspan(-0.4, 0.4, alpha=0.08, color=C["black"], linewidth=0, zorder=0)
    _style_ax(ax, ylabel="n valid (sum)", use_all=True)
    ax.set_title("C  Valid structures", loc="left", fontweight="bold", pad=4)

    # ── Panel D: Pareto hypervolume ──────────────────────────────────────────
    ax = ax_hv
    state = _load_state(runs_dir)
    if state and state.get("candidates"):
        np.random.seed(42)
        hv_rounds, hv_vals = _compute_hypervolume(state["candidates"])
        ax.plot(hv_rounds, hv_vals, "o-", color=C["purple"], lw=1.2, ms=4, zorder=3)
        ax.fill_between(hv_rounds, hv_vals, alpha=0.15, color=C["purple"], linewidth=0)
        ax.axvspan(-0.4, 0.4, alpha=0.08, color=C["black"], linewidth=0, zorder=0)
        ax.set_xticks(hv_rounds)
        ax.set_xticklabels([str(r) if r > 0 else "0\n(vanilla)" for r in hv_rounds])
        ax.set_xlabel("Round", labelpad=3)
        ax.set_ylabel("hypervolume", labelpad=3)
        ax.tick_params(axis="both", direction="out", pad=2)
        ax.grid(axis="y", lw=0.4, ls="--", alpha=0.5, color="#cccccc")
    else:
        ax.text(0.5, 0.5, "state.json not found", ha="center", va="center",
                transform=ax.transAxes, fontsize=6, color="gray")
    ax.set_ylim(bottom=0)
    ax.set_title("D  Pareto hypervolume", loc="left", fontweight="bold", pad=4)

    # ── Panel E: filter breakdown stacked bar ────────────────────────────────
    ax = ax_filt
    filter_keys = set()
    for _, row in df.iterrows():
        fc = row.get("filter_counts") or {}
        if isinstance(fc, str):
            try:
                fc = eval(fc)
            except Exception:
                fc = {}
        filter_keys.update(fc.keys())
    filter_keys = sorted(filter_keys)
    filter_colors = [C["red"], C["orange"], C["blue"], C["green"],
                     C["purple"]][:len(filter_keys)]
    bottom = np.zeros(len(all_rounds))
    for fk, fc_col in zip(filter_keys, filter_colors):
        vals = []
        for _, row in df.iterrows():
            fcd = row.get("filter_counts") or {}
            if isinstance(fcd, str):
                try:
                    fcd = eval(fcd)
                except Exception:
                    fcd = {}
            vals.append(fcd.get(fk, 0))
        ax.bar(all_rounds, vals, bottom=bottom, color=fc_col, width=0.6,
               label=fk, zorder=3, linewidth=0)
        bottom += np.array(vals, dtype=float)
    ax.axvspan(-0.4, 0.4, alpha=0.08, color=C["black"], linewidth=0, zorder=0)
    if filter_keys:
        ax.legend(frameon=False, loc="upper right", handlelength=1, handletextpad=0.4)
    _style_ax(ax, ylabel="filtered structs", use_all=True)
    ax.set_title("E  Filter breakdown", loc="left", fontweight="bold", pad=4)

    # ── Final layout ─────────────────────────────────────────────────────────
    fig.suptitle(f"structllm_v2 optimization — {runs_dir.name}",
                 fontsize=8, y=1.02, fontweight="bold")

    # Legend for new-best marker (panel A)
    legend_elements = [
        Line2D([0], [0], color=C["blue"], lw=1.2, marker="o", ms=4, label="round best"),
        Line2D([0], [0], color=C["orange"], lw=0, marker="*", ms=6, label="new cumulative best"),
    ]
    ax_rank.legend(handles=legend_elements, frameon=False,
                   loc="lower right", handlelength=1)

    plt.tight_layout(pad=0.8, h_pad=1.2, w_pad=1.0)

    # Save PNG + PDF (Nature accepts both)
    for ext in ["png", "pdf"]:
        out = runs_dir / f"analysis_progression.{ext}"
        plt.savefig(out, bbox_inches="tight",
                    facecolor="white", edgecolor="none")
        print(f"[agent_analysis] Plot saved → {out}")
    plt.close()


# ---------------------------------------------------------------------------
# Multi-case comparison plot
# ---------------------------------------------------------------------------

def plot_all_cases(runs_root: Path, plot: bool = True) -> None:
    """
    Nature-style multi-case comparison figure.

    Same layout as single-case progression plot, but each line = one case.
    Each point = best metric value for that case in that round.
    X-axis = round number (0 = vanilla baseline, hollow marker).

    Scales to many cases: each case gets its own colored line.

    Usage:
        python analysis/agent_analysis.py --all-runs-dir runs/ --plot
    """
    # Discover cases
    case_dirs = sorted([
        d for d in runs_root.iterdir()
        if d.is_dir() and (d / "state.json").exists()
    ])
    if not case_dirs:
        print(f"[agent_analysis] No case directories with state.json found under {runs_root}")
        return

    print(f"[agent_analysis] Found {len(case_dirs)} cases: {[d.name for d in case_dirs]}")

    # Collect per-round data per case + run individual plots
    case_dfs: dict[str, pd.DataFrame] = {}
    for cd in case_dirs:
        df = round_progression(cd)
        if not df.empty:
            case_dfs[cd.name] = df
            run_all(cd, plot=plot)

    if not case_dfs:
        print("[agent_analysis] No progression data found.")
        return

    if not plot:
        return

    try:
        import matplotlib
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError:
        print("[agent_analysis] matplotlib not installed, skipping multi-case plot")
        return

    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 8,
        "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "lines.linewidth": 1.2, "lines.markersize": 4,
        "figure.dpi": 300, "savefig.dpi": 300,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })

    PALETTE = [
        "#0072B2", "#E69F00", "#009E73", "#D55E00",
        "#CC79A7", "#56B4E9", "#F0E442", "#000000",
        "#8B4513", "#2F4F4F",
    ]

    # 3 panels: rank, crit, n_valid
    panels_def = [
        ("round_rank_best",       "rank score",    "A  Rank score"),
        ("round_crit_score_best", "crit score",    "B  SAR critical score"),
        ("round_n_valid_sum",     "n valid (sum)", "C  Valid structures"),
    ]

    fig_w = 183 / 25.4
    fig_h = 70 / 25.4
    fig, axes = plt.subplots(1, 3, figsize=(fig_w, fig_h))

    # Find global round range
    all_rounds_set: set[int] = set()
    for df in case_dfs.values():
        all_rounds_set.update(df["round"].tolist())
    global_rounds = sorted(all_rounds_set)

    for ax, (col, ylabel, title) in zip(axes, panels_def):
        for i, (case_name, df) in enumerate(case_dfs.items()):
            color = PALETTE[i % len(PALETTE)]
            rounds = df["round"].tolist()
            raw = df[col].tolist()
            # NaN → 0 for round 0
            vals = [
                0.0 if (r == 0 and (v is None or (isinstance(v, float) and np.isnan(v)))) else v
                for r, v in zip(rounds, raw)
            ]
            ax.plot(rounds, vals, "o-", color=color, lw=1.2, ms=4,
                    label=case_name, zorder=3)
            # hollow marker for round 0
            if rounds and rounds[0] == 0:
                ax.plot([0], [vals[0]], "o", color="white", ms=5,
                        markeredgecolor=color, markeredgewidth=1.0, zorder=4)

        ax.axvspan(-0.4, 0.4, alpha=0.08, color="#000000", linewidth=0, zorder=0)
        ax.axvline(0.5, color="#999999", lw=0.5, linestyle=":", zorder=0)
        ax.set_xlabel("Round", labelpad=3)
        ax.set_ylabel(ylabel, labelpad=3)
        ax.set_ylim(bottom=0)
        ax.set_xticks(global_rounds)
        ax.set_xticklabels([str(r) if r > 0 else "0\n(vnl)" for r in global_rounds])
        ax.tick_params(axis="both", direction="out", pad=2)
        ax.grid(axis="y", lw=0.4, ls="--", alpha=0.5, color="#cccccc")
        ax.set_title(title, loc="left", fontweight="bold", pad=4)

    # Shared case legend
    handles = [
        Line2D([0], [0], color=PALETTE[i % len(PALETTE)], lw=1.2,
               marker="o", ms=4, label=name)
        for i, name in enumerate(case_dfs.keys())
    ]
    fig.legend(handles=handles, frameon=False, loc="lower center",
               ncol=min(len(handles), 6), bbox_to_anchor=(0.5, -0.12),
               handlelength=1.2, columnspacing=1.0)

    fig.suptitle("structllm_v2 — multi-case comparison",
                 fontsize=8, y=1.02, fontweight="bold")
    plt.tight_layout(pad=0.8, w_pad=1.2)

    for ext in ["png", "pdf"]:
        out = runs_root / f"analysis_all_cases.{ext}"
        plt.savefig(out, bbox_inches="tight", facecolor="white", edgecolor="none")
        print(f"[agent_analysis] Multi-case plot saved → {out}")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyze structllm_v2 agent optimization results"
    )
    parser.add_argument("--runs-dir", default=None,
                        help="Path to runs/<case_id>/ for single-case analysis")
    parser.add_argument("--all-runs-dir", default=None,
                        help="Path to runs/ parent directory for multi-case comparison")
    parser.add_argument("--top-n", type=int, default=10,
                        help="Number of top structures to show (default 10)")
    parser.add_argument("--plot", action="store_true",
                        help="Generate matplotlib progression plot (requires matplotlib)")
    args = parser.parse_args()

    if args.all_runs_dir:
        plot_all_cases(Path(args.all_runs_dir), plot=args.plot)
    elif args.runs_dir:
        runs_dir = Path(args.runs_dir)
        if not runs_dir.exists():
            print(f"ERROR: runs-dir not found: {runs_dir}")
            sys.exit(1)
        run_all(runs_dir, plot=args.plot)
    else:
        print("ERROR: provide --runs-dir or --all-runs-dir")
        sys.exit(1)
