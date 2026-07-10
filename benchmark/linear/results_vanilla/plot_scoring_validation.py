"""
plot_scoring_validation.py
Demonstrates that our scoring system:
  (a) filters out structurally bad samples (com_dist / clash)
  (b) ranks the remaining samples toward higher DockQ (within-case top-1)

Steps:
  1. For each case load case.json -> pep chain, rec chains, epitope residues,
     scoring params (com_filter_factor, max_clash_frac, clash_atoms_per_res,
     clash_cutoff_aa).
  2. For each sample compute rg (from first sample CIF), com_dist, clash_frac.
  3. Compute rank_score = 0.5*pep_iptm + 0.5*pae_score  (pae_score=1/(1+pae/5))
  4. Apply filters: com_dist <= com_filter_factor*rg  AND  clash_frac <= max_clash_frac
  5. Panel a: DockQ distribution — filtered-out vs passed
  6. Panel b: within-case top-1 DockQ — oracle / score-selected / random

Output: results_vanilla/scoring_validation.png
        results_vanilla/scoring_validation.csv  (augmented)
"""

import json
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
from scoring.metrics import compute_com_dist, compute_clash, compute_rg, compute_sar_contacts
from scoring.score_fn import compute_crit_score

# ── paths ──────────────────────────────────────────────────────────────────────
OUTPUT_DIR = Path("/data/kelsey/code/agent/structllm_v2/benchmark/linear/pure_af3_epi/output_d5_tmin3")
CASES_DIR  = Path("/data/kelsey/code/agent/structllm_v2/benchmark/linear/cases")
RES_DIR    = Path("/data/kelsey/code/agent/structllm_v2/benchmark/linear/results_vanilla")
CORR_CSV   = RES_DIR / "dockq_correlation.csv"

# ── colours ────────────────────────────────────────────────────────────────────
PASS_C   = "#228833"
FAIL_C   = "#CC3311"
ORA_C    = "#EE7733"
SCORE_C  = "#4477AA"
RAND_C   = "#AAAAAA"
GRY_DK   = "#555555"


# ── per-sample worker ──────────────────────────────────────────────────────────
def _compute_sample(args):
    (case_id, sample_name, cif_path, pep_chain, rec_chains_str,
     epi_residues, rg, clash_cutoff, clash_atoms, com_factor,
     must_contact, sar_weights, crit_threshold, crit_lambda,
     ca_filter_dist, contact_cutoff, min_rec_atoms) = args
    try:
        com_dist   = compute_com_dist(str(cif_path), pep_chain, epi_residues)
        n_clash, n_pep = compute_clash(str(cif_path), pep_chain,
                                       tuple(rec_chains_str),
                                       cutoff=clash_cutoff,
                                       atoms_per_res=clash_atoms)
        clash_frac = n_clash / n_pep if n_pep > 0 else 1.0
        com_pass   = int(com_dist <= com_factor * rg)
        clash_pass = int(clash_frac <= 0.3)

        # crit_score using must_contact residues as sar_weights
        contacts = compute_sar_contacts(
            str(cif_path), pep_chain, tuple(rec_chains_str), epi_residues,
            ca_filter_dist=ca_filter_dist,
            contact_cutoff=contact_cutoff,
            min_rec_atoms=min_rec_atoms,
        )
        crit_score = compute_crit_score(
            contacts, sar_weights,
            crit_threshold=crit_threshold,
            lam=crit_lambda,
        )
        crit_pass  = int(crit_score >= 0.5)

        return (case_id, sample_name, com_dist, clash_frac,
                crit_score, com_pass, clash_pass, crit_pass)
    except Exception as e:
        return (case_id, sample_name, float("nan"), float("nan"),
                float("nan"), 0, 0, 0)


def build_geometry_df() -> pd.DataFrame:
    """Compute com_dist, clash_frac and crit_score for every sample."""
    jobs = []

    for case_dir in sorted(OUTPUT_DIR.iterdir()):
        if not case_dir.is_dir():
            continue
        case_id = case_dir.name

        cjson = CASES_DIR / case_id / "case.json"
        if not cjson.exists():
            continue
        cfg = json.loads(cjson.read_text())

        pep_asym   = int(cfg["pep_asym_id"])
        pep_chain  = chr(64 + pep_asym)
        rec_chains = [chr(64 + int(x)) for x in cfg["rec_chains"]]

        raw_epi = cfg.get("epitope_residues", [])
        if raw_epi and isinstance(raw_epi[0], (list, tuple)):
            epi_residues = [[chr(64 + int(e[0])), int(e[1])] for e in raw_epi]
        else:
            epi_chain = chr(64 + int((cfg.get("epi_asym_ids") or [1])[0]))
            epi_residues = [[epi_chain, int(r)] for r in raw_epi]

        sc             = cfg.get("scoring", {})
        clash_cutoff   = float(sc.get("clash_cutoff_aa", 2.5))
        clash_atoms    = int(sc.get("clash_atoms_per_res", 3))
        com_factor     = float(sc.get("com_filter_factor", 2.0))
        ca_filter_dist = float(sc.get("ca_filter_dist", 5.0))
        contact_cutoff = float(sc.get("contact_cutoff", 4.0))
        min_rec_atoms  = int(sc.get("min_rec_atoms", 3))
        crit_threshold = 2.3   # weight >= 2.3 → critical
        crit_lambda    = float(sc.get("crit_lambda", 5.0))

        # build sar_weights from must_contact: each residue gets weight 3.0
        must_contact = [int(r) for r in sc.get("must_contact", [])]
        sar_weights  = {str(r): 3.0 for r in must_contact}  # 3.0 >= crit_threshold

        inner_dirs = [d for d in case_dir.iterdir()
                      if d.is_dir() and d.name != "logs"]
        if not inner_dirs:
            continue
        inner = inner_dirs[0]

        rg = None
        sample_dirs = sorted(d for d in inner.iterdir()
                             if d.is_dir() and d.name.startswith("seed-"))
        for sd in sample_dirs:
            cif = sd / "model.cif"
            if cif.exists():
                try:
                    rg = compute_rg(str(cif), pep_chain)
                    break
                except Exception:
                    pass
        if rg is None:
            continue

        for sd in sample_dirs:
            cif = sd / "model.cif"
            if not cif.exists():
                continue
            jobs.append((case_id, sd.name, cif, pep_chain, rec_chains,
                         epi_residues, rg, clash_cutoff, clash_atoms, com_factor,
                         must_contact, sar_weights, crit_threshold, crit_lambda,
                         ca_filter_dist, contact_cutoff, min_rec_atoms))

    print(f"Computing geometry + crit_score for {len(jobs)} samples …")
    with Pool(processes=16) as pool:
        results = pool.map(_compute_sample, jobs)

    return pd.DataFrame(results,
                        columns=["case_id", "sample",
                                 "com_dist", "clash_frac", "crit_score",
                                 "com_pass", "clash_pass", "crit_pass"])


# ── main ───────────────────────────────────────────────────────────────────────
def main():
    geo_csv = RES_DIR / "scoring_validation.csv"

    # if cache already has crit_score (fully computed), use it directly
    if geo_csv.exists():
        tmp = pd.read_csv(geo_csv, nrows=0)
        if "crit_score" in tmp.columns and "pae_inter" in tmp.columns:
            print(f"Loading cached full data from {geo_csv}")
            df = pd.read_csv(geo_csv)
            print(f"Loaded: {len(df)} samples, {df['case_id'].nunique()} cases")
        else:
            print(f"Cache missing crit_score — recomputing …")
            corr = pd.read_csv(CORR_CSV)
            geo  = build_geometry_df()
            df   = corr.merge(geo, on=["case_id", "sample"], how="inner")
            print(f"Merged: {len(df)} samples, {df['case_id'].nunique()} cases")
    else:
        corr = pd.read_csv(CORR_CSV)
        geo  = build_geometry_df()
        df   = corr.merge(geo, on=["case_id", "sample"], how="inner")
        print(f"Merged: {len(df)} samples, {df['case_id'].nunique()} cases")

    # 4. scoring
    df["pae_score"]   = 1.0 / (1.0 + df["pae_inter"] / 5.0)
    df["rank_score"]  = 0.5 * df["pep_iptm"] + 0.5 * df["pae_score"]
    df["filter_pass"] = (df["com_pass"] == 1) & (df["clash_pass"] == 1) & (df["crit_pass"] == 1)

    # save augmented CSV
    df.to_csv(geo_csv, index=False)
    print(f"Saved → {geo_csv}")

    # ── filter stats ─────────────────────────────────────────────────────────
    n_total  = len(df)
    n_pass   = df["filter_pass"].sum()
    n_fail   = n_total - n_pass
    pct_fail = 100 * n_fail / n_total
    print(f"\nFilter: {n_pass}/{n_total} pass ({100-pct_fail:.1f}%), "
          f"{n_fail} filtered ({pct_fail:.1f}%)")
    print(f"  DockQ passed : mean={df[df['filter_pass']]['DockQ'].mean():.3f}  "
          f"median={df[df['filter_pass']]['DockQ'].median():.3f}")
    print(f"  DockQ filtered: mean={df[~df['filter_pass']]['DockQ'].mean():.3f}  "
          f"median={df[~df['filter_pass']]['DockQ'].median():.3f}")

    # ── within-case top-1 ────────────────────────────────────────────────────
    rows_oracle, rows_score, rows_rand = [], [], []
    spearman_rs = []

    for cid, g in df.groupby("case_id"):
        g_pass = g[g["filter_pass"]]
        if len(g_pass) == 0:
            continue  # skip cases where all samples filtered out

        # oracle
        rows_oracle.append(g_pass["DockQ"].max())
        # score-selected top-1
        rows_score.append(g_pass.loc[g_pass["rank_score"].idxmax(), "DockQ"])
        # random baseline (mean)
        rows_rand.append(g_pass["DockQ"].mean())

        # within-case spearman
        if len(g_pass) >= 4:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r, _ = stats.spearmanr(g_pass["rank_score"], g_pass["DockQ"])
            if np.isfinite(r):
                spearman_rs.append(r)

    oracle = np.array(rows_oracle)
    score  = np.array(rows_score)
    rand   = np.array(rows_rand)
    sp_rs  = np.array(spearman_rs)

    print(f"\nTop-1 DockQ (n={len(oracle)} cases):")
    print(f"  Oracle : mean={oracle.mean():.3f}  median={np.median(oracle):.3f}")
    print(f"  Score  : mean={score.mean():.3f}  median={np.median(score):.3f}")
    print(f"  Random : mean={rand.mean():.3f}  median={np.median(rand):.3f}")
    _, p_sr = stats.wilcoxon(score, rand)
    _, p_so = stats.wilcoxon(oracle, score)
    print(f"  Score vs Random Wilcoxon p={p_sr:.3e}")
    print(f"  Oracle vs Score Wilcoxon p={p_so:.3e}")

    print(f"\nWithin-case Spearman r (n={len(sp_rs)} cases):")
    print(f"  median={np.median(sp_rs):.3f}  "
          f"r>0: {(sp_rs>0).mean()*100:.1f}%  "
          f"r>0.3: {(sp_rs>0.3).mean()*100:.1f}%")

    # ── figure ───────────────────────────────────────────────────────────────
    from scipy.stats import gaussian_kde

    matplotlib.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.88, bottom=0.14, wspace=0.42)

    # ── Panel a: KDE — filtered vs passed ───────────────────────────────────
    ax = axes[0]
    passed   = df[df["filter_pass"]]["DockQ"].values
    filtered = df[~df["filter_pass"]]["DockQ"].values

    xg = np.linspace(0, 1, 300)
    y_max = 0.0
    kde_data = []
    for data, col, label in [
        (filtered, FAIL_C, f"Filtered  n={len(filtered)} ({pct_fail:.0f}%)"),
        (passed,   PASS_C, f"Passed  n={len(passed)} ({100-pct_fail:.0f}%)"),
    ]:
        kde = gaussian_kde(data, bw_method=0.15)
        y   = kde(xg)
        y_max = max(y_max, y.max())
        kde_data.append((data, col, label, y))

    for data, col, label, y in kde_data:
        ax.fill_between(xg, y, alpha=0.18, color=col)
        ax.plot(xg, y, color=col, lw=1.8, label=label)
        med = np.median(data)
        ax.axvline(med, color=col, lw=1.0, ls="--", alpha=0.8)
        # place median label just above x-axis (5% of y range)
        ax.text(med + 0.01, y_max * 0.05,
                f"med={med:.2f}", color=col, fontsize=6.5, va="bottom")

    _, p_filt = stats.mannwhitneyu(passed, filtered, alternative="greater")
    sig = "***" if p_filt < 0.001 else "**" if p_filt < 0.01 else "*" if p_filt < 0.05 else "n.s."
    ax.text(0.03, 0.97, f"Mann-Whitney\np={p_filt:.1e} {sig}",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=6.5, color=GRY_DK)
    ax.set_xlabel("DockQ")
    ax.set_ylabel("Density")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, y_max * 1.25)
    ax.legend(loc="upper right", fontsize=6.5)
    ax.set_title("Filter effect on DockQ distribution")
    ax.text(-0.18, 1.10, "a", transform=ax.transAxes,
            fontsize=11, fontweight="bold", va="top")

    # ── Panel b: strip + box — random / score / oracle ───────────────────────
    ax = axes[1]
    datasets  = [rand, score, oracle]
    colors    = [RAND_C, SCORE_C, ORA_C]
    labels    = ["Random\n(mean)", "Score\n(top-1)", "Oracle\n(top-1)"]
    positions = [1, 2, 3]

    rng = np.random.default_rng(42)
    for pos, data, col in zip(positions, datasets, colors):
        # strip
        jitter = rng.uniform(-0.18, 0.18, size=len(data))
        alpha  = 0.55 if col == SCORE_C else 0.30
        size   = 10   if col == SCORE_C else 7
        ax.scatter(pos + jitter, data, color=col, s=size,
                   alpha=alpha, linewidths=0, zorder=3)
        # IQR box + whiskers
        q25, med, q75 = np.percentile(data, [25, 50, 75])
        iqr = q75 - q25
        lo  = max(data[data >= q25 - 1.5*iqr].min(), data.min())
        hi  = min(data[data <= q75 + 1.5*iqr].max(), data.max())
        ax.add_patch(mpatches.FancyBboxPatch(
            (pos - 0.15, q25), 0.30, iqr,
            boxstyle="square,pad=0", lw=1.2,
            edgecolor=col, facecolor="white", zorder=4, alpha=0.85))
        ax.plot([pos - 0.15, pos + 0.15], [med, med],
                color=col, lw=2.0, zorder=5)
        ax.plot([pos, pos], [lo, q25], color=col, lw=0.9, zorder=4)
        ax.plot([pos, pos], [q75, hi], color=col, lw=0.9, zorder=4)
        mn = data.mean()
        ax.scatter(pos, mn, marker="D", s=14, color=col,
                   zorder=6, lw=0.3, edgecolors="white")
        ax.text(pos, hi + 0.015, f"med={med:.3f}",
                ha="center", va="bottom", fontsize=6.0, color=col, zorder=6)

    # significance bar: score vs random
    top = 1.06
    ax.plot([1, 1, 2, 2], [top-0.02, top, top, top-0.02], color=GRY_DK, lw=0.8)
    sig_sr = "***" if p_sr < 0.001 else "**" if p_sr < 0.01 else "*" if p_sr < 0.05 else "n.s."
    ax.text(1.5, top + 0.005, sig_sr, ha="center", va="bottom",
            fontsize=8, color=GRY_DK)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("DockQ")
    ax.set_ylim(0, 1.20)
    ax.set_xlim(0.4, 3.6)
    ax.set_title(f"Top-1 selection per case (n={len(oracle)})")
    ax.text(-0.18, 1.10, "b", transform=ax.transAxes,
            fontsize=11, fontweight="bold", va="top")

    fig.suptitle("Scoring system validation  (output_d5_tmin3)", fontsize=10)
    out_png = RES_DIR / "scoring_validation.png"
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    print(f"\nSaved → {out_png}")
    plt.close(fig)


if __name__ == "__main__":
    main()
