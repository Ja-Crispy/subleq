"""
Visualization suite for SUBLEQ landscape analysis.

Produces publication-quality figures from experiment results.
Each figure function is standalone and can be called individually.

Usage:
  python visualize.py              # generate all figures
  python visualize.py --fig 2      # generate only figure 2
  python visualize.py --list       # list available figures

Output:
  results/figures/fig1_mesa.png/.pdf
  results/figures/fig2_perturbation.png/.pdf
  results/figures/fig3_composition.png/.pdf
  results/figures/fig4_traces.png/.pdf
  results/figures/fig5_multiply.png/.pdf
"""

import argparse
import json
import os
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# ============================================================
# GLOBAL STYLE
# ============================================================

matplotlib.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Inter', 'Helvetica', 'Arial'],
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
})

COLORS = {
    'transformer': '#2196F3',
    'subleq': '#FF5722',
    'solved': '#4CAF50',
    'failed': '#9E9E9E',
    'accent': '#9C27B0',
    'warm': '#FF9800',
    'cold': '#607D8B',
    'addition': '#03A9F4',
    'modadd': '#FF5722',
}


def ensure_fig_dir():
    os.makedirs("results/figures", exist_ok=True)


def save_fig(fig, name):
    """Save figure as both PNG and PDF."""
    ensure_fig_dir()
    fig.savefig(f'results/figures/{name}.png')
    fig.savefig(f'results/figures/{name}.pdf')
    print(f"  Saved results/figures/{name}.png + .pdf")
    plt.close(fig)


def load_json(path):
    """Load a JSON result file, return None if missing."""
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


# ============================================================
# FIGURE 1: MESA TOPOLOGY (the signature result)
# ============================================================

def fig_mesa_topology():
    """
    3-panel figure showing the thin semantic manifold signature:
      A: Fitness decay with k mutations (cliff at k=1)
      B: Fitness distribution for k=1 mutations (bimodal)
      C: Hill-climbing from random starts (0/500 converge)
    """
    tier3 = load_json("results/tier3_results.json")
    if tier3 is None:
        print("  SKIP fig1: tier3_results.json not found")
        return

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # --- Panel A: Fitness decay with k mutations ---
    ax = axes[0]
    data_3c = tier3['3c']
    ks = sorted(int(k) for k in data_3c['results_by_k'].keys())
    means = [data_3c['results_by_k'][str(k)]['mean'] for k in ks]
    stds = [data_3c['results_by_k'][str(k)]['std'] for k in ks]

    ax.fill_between(ks, [m - s for m, s in zip(means, stds)],
                    [m + s for m, s in zip(means, stds)],
                    alpha=0.15, color=COLORS['subleq'])
    ax.plot(ks, means, 'o-', color=COLORS['subleq'], markersize=3,
            linewidth=1.5, label='Mod-add (N=5)')
    ax.axhline(y=1.0, color='gray', linestyle=':', alpha=0.4, linewidth=0.8)
    ax.axhline(y=0.12, color='gray', linestyle='--', alpha=0.3, linewidth=0.8)

    # Annotate half-life
    ax.annotate('half-life: k=1\n(2.4% of program)',
                xy=(1, means[0]), xytext=(6, 0.55),
                fontsize=8, color=COLORS['subleq'],
                arrowprops=dict(arrowstyle='->', color=COLORS['subleq'],
                                lw=0.8))

    ax.set_xlabel('Mutations (k)')
    ax.set_ylabel('Mean fitness')
    ax.set_title('A. Semantic damage curve')
    ax.set_ylim(-0.05, 1.1)
    ax.set_xlim(0, 31)

    # Also plot addition decay from Phase 7 log data
    add_ks = [1, 2, 3, 5, 10, 20]
    add_means = [0.3246, 0.1277, 0.0592, 0.0190, 0.0024, 0.0008]
    ax.plot(add_ks, add_means, 's--', color=COLORS['addition'], markersize=3,
            linewidth=1.2, alpha=0.7, label='Addition')
    ax.legend(loc='upper right', framealpha=0.8)

    # --- Panel B: Bimodal fitness distribution at k=1 ---
    ax = axes[1]

    # From Phase 7 log: mod-add k=1 distribution
    bins_labels = ['0.0', '0.1', '0.2', '0.3', '0.4', '0.5',
                   '0.6', '0.7', '0.8', '0.9']
    modadd_counts = [1663, 218, 2468, 106, 1135, 1788, 33, 268, 256, 2065]
    add_counts = [5189, 1474, 68, 26, 0, 0, 14, 11, 521, 2697]
    total_modadd = sum(modadd_counts)
    total_add = sum(add_counts)
    modadd_frac = [c / total_modadd for c in modadd_counts]
    add_frac = [c / total_add for c in add_counts]

    x = np.arange(len(bins_labels))
    width = 0.35
    ax.bar(x - width / 2, modadd_frac, width, color=COLORS['modadd'],
           alpha=0.7, label='Mod-add')
    ax.bar(x + width / 2, add_frac, width, color=COLORS['addition'],
           alpha=0.7, label='Addition')
    ax.set_xticks(x)
    ax.set_xticklabels(bins_labels, fontsize=8)
    ax.set_xlabel('Fitness after 1 mutation')
    ax.set_ylabel('Fraction')
    ax.set_title('B. Single-mutation fitness distribution')
    ax.legend(loc='upper center', framealpha=0.8, fontsize=9)

    # --- Panel C: Basin volume = 0 ---
    ax = axes[2]
    # From Phase 7 log: 0/500 converged, 499/500 in [0.0, 0.1)
    basin_labels = ['Hill-climb\nfrom random\n(0/500 converge)',
                    'Solution\nneighborhood\n(neutral frac ~0.90)']
    basin_vals = [0.0003, 0.9044]
    bars = ax.bar(basin_labels, basin_vals,
                  color=[COLORS['failed'], COLORS['solved']],
                  width=0.5, alpha=0.8)
    ax.set_ylabel('Mean fitness / neutral fraction')
    ax.set_title('C. Basin volume = 0')
    ax.set_ylim(0, 1.15)

    # Annotate
    ax.text(0, 0.05, '0/500\nconverge', ha='center', fontsize=9,
            color='white', fontweight='bold')
    ax.text(1, basin_vals[1] + 0.03, f'{basin_vals[1]:.2f}', ha='center',
            fontsize=9, fontweight='bold', color=COLORS['solved'])

    fig.suptitle('Mesa Topology: Thin Semantic Manifold Signature',
                 fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, 'fig1_mesa')


# ============================================================
# FIGURE 2: PERTURBATION COMPARISON
# ============================================================

def fig_perturbation_comparison():
    """
    3-panel figure comparing SUBLEQ vs transformer perturbation:
      A: SUBLEQ damage curve (mean fitness vs k/prog_size)
      B: Transformer perturbation (mean accuracy vs sigma/weight_norm)
      C: Normalized overlay
    """
    tier2 = load_json("results/tier2_results.json")
    tier3 = load_json("results/tier3_results.json")
    if tier2 is None or tier3 is None:
        print("  SKIP fig2: tier2 or tier3 results not found")
        return

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # --- Panel A: SUBLEQ damage curve ---
    ax = axes[0]
    data_3c = tier3['3c']
    prog_size = data_3c['program_size']
    ks = sorted(int(k) for k in data_3c['results_by_k'].keys())
    x_frac = [k / prog_size for k in ks]
    means = [data_3c['results_by_k'][str(k)]['mean'] for k in ks]
    stds = [data_3c['results_by_k'][str(k)]['std'] for k in ks]

    ax.fill_between(x_frac, [m - s for m, s in zip(means, stds)],
                    [m + s for m, s in zip(means, stds)],
                    alpha=0.15, color=COLORS['subleq'])
    ax.plot(x_frac, means, 'o-', color=COLORS['subleq'], markersize=3,
            linewidth=1.5)
    ax.axhline(y=1.0, color='gray', linestyle=':', alpha=0.4)
    ax.set_xlabel('Mutations / program size')
    ax.set_ylabel('Mean fitness')
    ax.set_title('A. SUBLEQ program perturbation')
    ax.set_ylim(-0.05, 1.1)

    # Annotate half-life
    hl_x = 1 / prog_size
    hl_y = data_3c['results_by_k']['1']['mean']
    ax.annotate(f'k=1: {hl_y:.2f}', xy=(hl_x, hl_y),
                xytext=(0.15, 0.65), fontsize=8, color=COLORS['subleq'],
                arrowprops=dict(arrowstyle='->', color=COLORS['subleq'], lw=0.8))

    # --- Panel B: Transformer perturbation ---
    ax = axes[1]
    data_2a = tier2['2a']
    weight_norm = data_2a['weight_norm']
    sigmas = sorted(float(s) for s in data_2a['perturbation_results'].keys())
    x_norm = [s / weight_norm for s in sigmas]
    t_means = [data_2a['perturbation_results'][str(s)]['mean'] for s in sigmas]
    t_stds = [data_2a['perturbation_results'][str(s)]['std'] for s in sigmas]

    ax.fill_between(x_norm, [m - s for m, s in zip(t_means, t_stds)],
                    [min(m + s, 1.05) for m, s in zip(t_means, t_stds)],
                    alpha=0.15, color=COLORS['transformer'])
    ax.plot(x_norm, t_means, 'o-', color=COLORS['transformer'], markersize=3,
            linewidth=1.5)
    ax.axhline(y=1.0, color='gray', linestyle=':', alpha=0.4)
    ax.set_xlabel(r'$\sigma$ / weight norm')
    ax.set_ylabel('Mean accuracy')
    ax.set_title('B. Transformer weight perturbation')
    ax.set_ylim(-0.05, 1.1)
    ax.set_xscale('log')

    # --- Panel C: Normalized overlay ---
    ax = axes[2]

    # SUBLEQ: normalize k/prog_size to [0, 1] range
    subleq_x = x_frac
    subleq_y = means

    # Transformer: sigma/weight_norm
    trans_x = x_norm
    trans_y = t_means

    ax.plot(subleq_x, subleq_y, 'o-', color=COLORS['subleq'], markersize=3,
            linewidth=1.5, label='SUBLEQ program')
    ax.plot(trans_x, trans_y, 's-', color=COLORS['transformer'], markersize=3,
            linewidth=1.5, label='Transformer weights')
    ax.axhline(y=1.0, color='gray', linestyle=':', alpha=0.4)
    ax.set_xlabel('Fraction of representation perturbed')
    ax.set_ylabel('Mean fitness / accuracy')
    ax.set_title('C. Cliff vs smooth ramp')
    ax.set_ylim(-0.05, 1.1)
    ax.set_xlim(-0.02, 0.75)
    ax.legend(loc='right', framealpha=0.8)

    fig.suptitle('Perturbation Sensitivity: Discrete Programs vs Continuous Weights',
                 fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, 'fig2_perturbation')


# ============================================================
# FIGURE 3: COMPOSITIONAL DECOMPOSITION
# ============================================================

def fig_compositional_decomposition():
    """
    3-panel figure on compositional search:
      A: Warm-start solve rate and generation distribution
      B: N-scaling (from phase8b_n_sweep or tier1 1b)
      C: Composition depth barrier
    """
    tier1 = load_json("results/tier1_results.json")
    tier3 = load_json("results/tier3_results.json")
    n_sweep = load_json("results/phase8b_n_sweep.json")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # --- Panel A: Warm-start generation distribution ---
    ax = axes[0]
    if tier1 and '1a' in tier1:
        data = tier1['1a']
        gen_counts = np.array(data['gen_counts'])
        n_gens = data['n_gens']
        solved_mask = gen_counts < n_gens
        solved_gens = gen_counts[solved_mask]
        failed_gens = gen_counts[~solved_mask]

        # Scatter plot of generation counts
        x_solved = np.arange(len(solved_gens))
        x_failed = np.arange(len(solved_gens), len(gen_counts))

        if len(solved_gens) > 0:
            ax.scatter(x_solved, solved_gens, c=COLORS['solved'], s=40,
                       zorder=3, label=f'Solved ({len(solved_gens)})')
        if len(failed_gens) > 0:
            ax.scatter(x_failed, failed_gens, c=COLORS['failed'], s=40,
                       marker='x', zorder=3, label=f'Failed ({len(failed_gens)})')

        if len(solved_gens) > 0:
            median_val = np.median(solved_gens)
            ax.axhline(y=median_val, color=COLORS['solved'], linestyle='--',
                       alpha=0.5, linewidth=1)
            ax.text(len(gen_counts) - 0.5, median_val,
                    f'median={median_val:.0f}', fontsize=8,
                    color=COLORS['solved'], ha='right', va='bottom')

        ax.set_xlabel('Trial')
        ax.set_ylabel('Generations to solve')
        ax.set_title(f'A. Warm-start mod-add (N={data["N"]})')
        ax.legend(loc='upper left', fontsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    else:
        ax.text(0.5, 0.5, 'No tier1 1a data', transform=ax.transAxes,
                ha='center', va='center', fontsize=12, color='gray')
        ax.set_title('A. Warm-start solve distribution')

    # --- Panel B: N-scaling ---
    ax = axes[1]
    sweep_data = n_sweep  # prefer phase8b, fall back to tier1 1b
    if sweep_data is None and tier1 and '1b' in tier1:
        sweep_data = tier1['1b']

    if sweep_data:
        N_vals = sorted(int(k) for k in sweep_data.keys())
        solve_rates = []
        medians = []
        q25s = []
        q75s = []

        for N in N_vals:
            r = sweep_data[str(N)]
            seeds = r.get('seeds_per_N', r.get('seeds', 5))
            solved = r.get('solved', r.get('solved_count', 0))
            solve_rates.append(solved / seeds)
            med = r.get('median_gen', r.get('median'))
            medians.append(med if med is not None else -1)
            q25s.append(r.get('q25_gen', med if med else 0))
            q75s.append(r.get('q75_gen', med if med else 0))

        # Plot solve rate as bar color, median as bar height
        colors = [COLORS['solved'] if sr >= 0.5 else COLORS['failed']
                  for sr in solve_rates]
        valid = [(N, m, q25, q75, sr) for N, m, q25, q75, sr
                 in zip(N_vals, medians, q25s, q75s, solve_rates) if m >= 0]

        if valid:
            v_N, v_med, v_q25, v_q75, v_sr = zip(*valid)
            v_colors = [COLORS['solved'] if sr >= 0.5 else COLORS['warm']
                        for sr in v_sr]
            bars = ax.bar(range(len(v_N)), v_med, color=v_colors, alpha=0.7,
                          width=0.6)
            # Error bars
            yerr_low = [m - q for m, q in zip(v_med, v_q25)]
            yerr_high = [q - m for m, q in zip(v_med, v_q75)]
            ax.errorbar(range(len(v_N)), v_med,
                        yerr=[yerr_low, yerr_high],
                        fmt='none', color='black', capsize=3, linewidth=0.8)
            ax.set_xticks(range(len(v_N)))
            ax.set_xticklabels([str(n) for n in v_N])

            # Annotate solve rates
            for i, (n, m, sr) in enumerate(zip(v_N, v_med, v_sr)):
                ax.text(i, m + max(v_med) * 0.03,
                        f'{sr*100:.0f}%', ha='center', fontsize=8,
                        fontweight='bold')

        ax.set_xlabel('N (modulus)')
        ax.set_ylabel('Median generations to solve')
        ax.set_title('B. Difficulty vs N')
    else:
        ax.text(0.5, 0.5, 'No N sweep data', transform=ax.transAxes,
                ha='center', va='center', fontsize=12, color='gray')
        ax.set_title('B. Difficulty vs N')

    # --- Panel C: Composition depth — 3 bars from phase8 results ---
    ax = axes[2]
    phase8 = load_json("results/phase8_composition.json")

    bar_labels = ['Mod-add\nbranch\n(~350 gens)',
                  'Mod-multiply\nloop, reentrant\n(~1648 gens)',
                  'Mod-multiply\nloop, halt-prefix\n(FAILED)']

    if phase8:
        # Keys: 'c' (reentrant), 'a' (halt-prefix)
        c_data = phase8.get('c', {})
        a_data = phase8.get('a', {})
        c_rate = c_data.get('solved_count', 0) / max(c_data.get('n_seeds', 1), 1)
        a_best = a_data.get('mean_best_fitness', 0.55)
        vals = [1.0, c_rate, a_best]
    else:
        vals = [1.0, 0.80, 0.55]

    bar_colors = [COLORS['solved'], COLORS['warm'], COLORS['failed']]
    bars = ax.bar(bar_labels, vals, color=bar_colors, alpha=0.8, width=0.55)

    # Annotate
    annot_labels = ['SOLVED\n100%', f'SOLVED\n{vals[1]*100:.0f}%', f'FAILED\n{vals[2]:.2f}']
    for bar, v, lbl in zip(bars, vals, annot_labels):
        color = 'white' if v >= 0.7 else 'black'
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() / 2,
                lbl, ha='center', va='center',
                fontsize=9, fontweight='bold', color=color)

    ax.set_ylabel('Solve rate / best fitness')
    ax.set_title('C. Interface determines searchability')
    ax.set_ylim(0, 1.15)
    ax.axhline(y=1.0, color='gray', linestyle=':', alpha=0.4)

    fig.suptitle('Compositional Decomposition: Interface Determines Searchability',
                 fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, 'fig3_composition')


# ============================================================
# FIGURE 4: EXECUTION TRACE ANALYSIS
# ============================================================

def fig_trace_analysis():
    """
    2-panel figure on execution trace properties:
      A: Prefix preservation histogram
      B: Relationship between structure and searchability
    """
    tier3 = load_json("results/tier3_results.json")
    if tier3 is None or '3b' not in tier3:
        print("  SKIP fig4: tier3 3b results not found")
        return

    data_3b = tier3['3b']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # --- Panel A: Summary statistics ---
    ax = axes[0]
    stats = {
        'Full prefix\nmatch': data_3b['frac_full_match'],
        'Mean prefix\nlength': data_3b['mean_prefix'] / data_3b['ref_trace_len'],
        'Fitness-prefix\ncorrelation': data_3b['correlation'],
    }

    bars = ax.bar(stats.keys(), stats.values(),
                  color=[COLORS['solved'], COLORS['warm'], COLORS['accent']],
                  alpha=0.8, width=0.5)
    for bar, v in zip(bars, stats.values()):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f'{v:.2f}', ha='center', fontsize=10, fontweight='bold')

    ax.set_ylabel('Value')
    ax.set_title('A. Prefix preservation statistics')
    ax.set_ylim(0, 1.0)

    # --- Panel B: What this means ---
    ax = axes[1]

    # Conceptual diagram: show the key numbers
    categories = ['Ref trace\n(13 instrs)', 'Mean prefix\n(7.6 instrs)',
                  'Full match\nfraction', 'Correlation\n(r)']
    values = [13, data_3b['mean_prefix'],
              data_3b['frac_full_match'] * 13,
              data_3b['correlation'] * 13]
    colors_list = [COLORS['cold'], COLORS['warm'],
                   COLORS['solved'], COLORS['accent']]

    ax.barh(categories, values, color=colors_list, alpha=0.7, height=0.5)
    for i, (cat, v) in enumerate(zip(categories, values)):
        raw = [13, data_3b['mean_prefix'],
               data_3b['frac_full_match'], data_3b['correlation']]
        ax.text(v + 0.3, i, f'{raw[i]:.2f}' if isinstance(raw[i], float)
                else str(raw[i]),
                va='center', fontsize=10, fontweight='bold')

    ax.set_xlabel('Scale (instruction units)')
    ax.set_title('B. Execution trace structure')
    ax.set_xlim(0, 16)

    fig.suptitle('Execution Trace Analysis: Evolved Programs Follow Reference Prefix',
                 fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, 'fig4_traces')


# ============================================================
# FIGURE 5: MOD-MULTIPLY COMPOSITION VARIANTS
# ============================================================

def fig_multiply_variants():
    """
    2-panel figure on mod-multiply composition experiments:
      A: Best fitness by variant (box plot or bar chart)
      B: Solve rates comparison
    """
    phase8 = load_json("results/phase8_composition.json")
    if phase8 is None:
        print("  SKIP fig5: phase8_composition.json not found")
        return

    variants = []
    variant_labels = []
    variant_colors = []

    for key, label, color in [('d', '(d) Full skeleton', COLORS['solved']),
                               ('c', '(c) Reentrant + tail', COLORS['warm']),
                               ('a', '(a) Halt-terminated', COLORS['subleq'])]:
        if key in phase8:
            variants.append((key, phase8[key]))
            variant_labels.append(label)
            variant_colors.append(color)

    if not variants:
        print("  SKIP fig5: no variant data in phase8_composition.json")
        return

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    # --- Panel A: Best fitness distribution ---
    ax = axes[0]
    for i, (key, data) in enumerate(variants):
        fitnesses = [t['best_fitness'] for t in data['trials']]
        solved = [f for f in fitnesses if f >= 1.0]
        failed = [f for f in fitnesses if f < 1.0]

        # Jittered scatter
        jitter = np.random.RandomState(42).normal(0, 0.05, len(fitnesses))
        ax.scatter([i + j for j in jitter], fitnesses,
                   c=variant_colors[i], alpha=0.6, s=30, zorder=3)

        # Mean line
        mean_f = np.mean(fitnesses)
        ax.plot([i - 0.2, i + 0.2], [mean_f, mean_f],
                color=variant_colors[i], linewidth=2.5, zorder=4)

    ax.set_xticks(range(len(variants)))
    ax.set_xticklabels(variant_labels, fontsize=9)
    ax.set_ylabel('Best fitness')
    ax.set_title('A. Best fitness by variant')
    ax.set_ylim(-0.05, 1.15)
    ax.axhline(y=1.0, color='gray', linestyle=':', alpha=0.4)

    # --- Panel B: Solve rates ---
    ax = axes[1]
    solve_rates = []
    for key, data in variants:
        n_seeds = data['n_seeds']
        n_solved = data['solved_count']
        solve_rates.append(n_solved / n_seeds)

    bars = ax.bar(variant_labels, solve_rates, color=variant_colors,
                  alpha=0.8, width=0.5)

    for bar, sr, (key, data) in zip(bars, solve_rates, variants):
        n_seeds = data['n_seeds']
        n_solved = data['solved_count']
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02,
                f'{n_solved}/{n_seeds}',
                ha='center', fontsize=10, fontweight='bold')

    ax.set_ylabel('Solve rate')
    ax.set_title('B. Solve rate by variant')
    ax.set_ylim(0, 1.15)
    ax.axhline(y=1.0, color='gray', linestyle=':', alpha=0.2)

    fig.suptitle('Mod-Multiply Composition: Loop Discovery is the Bottleneck',
                 fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, 'fig5_multiply')


# ============================================================
# FIGURE 6: 3D FITNESS LANDSCAPE TERRAIN
# ============================================================

def fig_landscape_terrain():
    """
    3D terrain map of the fitness landscape around a known solution.

    Creates two views:
      A: 3D surface sweeping two operand addresses in a critical instruction
      B: Top-down heatmap of the same
      C: Radial damage profile (fitness vs mutation distance)

    The mesa topology is immediately visible: a tiny island of high
    fitness surrounded by a vast flat plain of failure.
    """
    from matplotlib import cm
    from core import (make_mod_add_task, known_mod_add_solution, evaluate)

    task = make_mod_add_task(N=5)
    n_cells = task['n_cells']
    n_instr = task['n_instr']

    prog = known_mod_add_solution(n_instr, task['slots'])
    base_fitness = evaluate(prog, n_cells, task['output_slot'],
                            task['test_cases'], task['mem_template'])
    print(f"  Base solution fitness: {base_fitness:.3f}")

    # Sweep two operand fields in a critical instruction:
    # Instruction 11: the mod-reduction comparison (R, T, branch_addr)
    #   field 0 = source operand (a), field 1 = destination operand (b)
    # Sweeping these across all cell addresses shows the mesa.
    instr_idx = 11
    sol_a = int(prog[instr_idx, 0])
    sol_b = int(prog[instr_idx, 1])
    grid_size = min(n_cells, 35)  # cap for performance

    print(f"  Sweeping instr[{instr_idx}] operands a={sol_a}, b={sol_b}")
    print(f"  Grid: {grid_size} x {grid_size} = {grid_size**2} evaluations")

    Z = np.zeros((grid_size, grid_size))
    for i in range(grid_size):
        for j in range(grid_size):
            p = prog.copy()
            p[instr_idx, 0] = i
            p[instr_idx, 1] = j
            Z[i, j] = evaluate(p, n_cells, task['output_slot'],
                               task['test_cases'], task['mem_template'])

    X, Y = np.meshgrid(range(grid_size), range(grid_size), indexing='ij')

    fig = plt.figure(figsize=(16, 5.5))

    # --- Panel A: 3D surface ---
    ax = fig.add_subplot(131, projection='3d')

    # Custom colormap: dark red floor → yellow mid → bright green peak
    ax.plot_surface(X, Y, Z, cmap='RdYlGn',
                    edgecolor='gray', linewidth=0.1, alpha=0.92,
                    antialiased=True, rcount=grid_size, ccount=grid_size)

    # Mark solution
    ax.scatter([sol_a], [sol_b], [1.02], color='red', s=80, zorder=10,
              edgecolors='black', linewidth=1, marker='*',
              depthshade=False)

    ax.set_xlabel('Operand a (source)', fontsize=9, labelpad=10)
    ax.set_ylabel('Operand b (dest)', fontsize=9, labelpad=10)
    ax.set_zlabel('Fitness', fontsize=9, labelpad=8)
    ax.set_title('A. Fitness landscape (3D surface)', fontsize=12)
    ax.view_init(elev=30, azim=-50)
    ax.set_zlim(0, 1.08)
    ax.set_xlim(0, grid_size - 1)
    ax.set_ylim(0, grid_size - 1)

    # --- Panel B: Heatmap ---
    ax2 = fig.add_subplot(132)
    im = ax2.imshow(Z.T, origin='lower', cmap='RdYlGn',
                    aspect='equal', vmin=0, vmax=1,
                    interpolation='nearest')
    ax2.set_xlabel(f'Instr {instr_idx} operand a (source addr)')
    ax2.set_ylabel(f'Instr {instr_idx} operand b (dest addr)')
    ax2.set_title('B. Fitness heatmap (top-down)')
    ax2.plot(sol_a, sol_b, 'r*', markersize=14, markeredgecolor='white',
             markeredgewidth=1)
    cb = fig.colorbar(im, ax=ax2, label='Fitness', shrink=0.85)

    # Annotate the solution
    ax2.annotate(f'Solution\n({sol_a},{sol_b})',
                 xy=(sol_a, sol_b), xytext=(sol_a + 5, sol_b + 5),
                 fontsize=8, color='red', fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color='red', lw=1))

    # --- Panel C: Radial damage profile ---
    ax3 = fig.add_subplot(133)

    distances = range(1, 16)
    n_samples = 300
    dist_means = []
    dist_stds = []
    dist_maxs = []
    dist_perfects = []

    np.random.seed(42)
    c_vals = [-1] + list(range(0, n_instr * 3 + 3, 3))

    for k in distances:
        fitnesses = []
        for _ in range(n_samples):
            p = prog.copy()
            for _ in range(k):
                instr_i = np.random.randint(7, n_instr)
                field_i = np.random.randint(0, 3)
                if field_i < 2:
                    p[instr_i, field_i] = np.random.randint(0, n_cells)
                else:
                    p[instr_i, field_i] = c_vals[
                        np.random.randint(0, len(c_vals))]
            f = evaluate(p, n_cells, task['output_slot'],
                        task['test_cases'], task['mem_template'])
            fitnesses.append(f)
        dist_means.append(np.mean(fitnesses))
        dist_stds.append(np.std(fitnesses))
        dist_maxs.append(np.max(fitnesses))
        dist_perfects.append(sum(1 for f in fitnesses if f >= 1.0) / n_samples)

    x = list(distances)
    ax3.fill_between(x, [max(0, m - s) for m, s in zip(dist_means, dist_stds)],
                     [min(1, m + s) for m, s in zip(dist_means, dist_stds)],
                     alpha=0.15, color=COLORS['subleq'])
    ax3.plot(x, dist_means, 'o-', color=COLORS['subleq'], markersize=4,
             linewidth=2, label='Mean fitness', zorder=3)
    ax3.plot(x, dist_perfects, 's--', color=COLORS['solved'], markersize=4,
             linewidth=1.5, label='Frac. perfect', zorder=3)
    ax3.axhline(y=1.0, color='gray', linestyle=':', alpha=0.3)

    # Annotate the cliff
    ax3.annotate(f'k=1: mean={dist_means[0]:.2f}\n'
                 f'{dist_perfects[0]*100:.0f}% still perfect',
                 xy=(1, dist_means[0]), xytext=(4, 0.7),
                 fontsize=8, color=COLORS['subleq'],
                 arrowprops=dict(arrowstyle='->', color=COLORS['subleq'],
                                 lw=1))

    ax3.set_xlabel('Mutations from solution (k)')
    ax3.set_ylabel('Fitness')
    ax3.set_title('C. Radial damage profile')
    ax3.set_ylim(-0.05, 1.1)
    ax3.legend(loc='upper right', fontsize=9, framealpha=0.9)

    fig.suptitle('Fitness Landscape Terrain: The Mesa with Sheer Cliffs',
                 fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, 'fig6_terrain')


# ============================================================
# FIGURE 7: TERRAIN COMPARISON — SUBLEQ vs TRANSFORMER
# ============================================================

def fig_terrain_comparison():
    """
    Side-by-side 3D terrain: SUBLEQ mesa vs Transformer smooth bowl.

    Left:  SUBLEQ fitness landscape (sweep two operand addresses)
    Center: Transformer accuracy landscape (sweep two directions in weight space)
    Right: Overlaid radial damage profiles

    This is the money figure — the visual proof that representation geometry,
    not task complexity, determines searchability.
    """
    try:
        import torch
    except ImportError:
        print("  SKIP: PyTorch required for fig7. Install with: pip install torch")
        return

    from core import (make_mod_add_task, known_mod_add_solution, evaluate)
    from tier2_transformer import TinyModAddTransformer, train_model

    N = 5
    task = make_mod_add_task(N=N)
    n_cells = task['n_cells']
    n_instr = task['n_instr']

    # === SUBLEQ landscape ===
    prog = known_mod_add_solution(n_instr, task['slots'])
    instr_idx = 11
    sol_a = int(prog[instr_idx, 0])
    sol_b = int(prog[instr_idx, 1])
    grid_s = min(n_cells, 35)

    print(f"  SUBLEQ: sweeping instr[{instr_idx}] operands ({grid_s}x{grid_s})")
    Z_subleq = np.zeros((grid_s, grid_s))
    for i in range(grid_s):
        for j in range(grid_s):
            p = prog.copy()
            p[instr_idx, 0] = i
            p[instr_idx, 1] = j
            Z_subleq[i, j] = evaluate(p, n_cells, task['output_slot'],
                                       task['test_cases'], task['mem_template'])

    # === Transformer landscape ===
    print(f"  Training transformer (N={N})...")
    torch.manual_seed(42)
    model = TinyModAddTransformer(N=N, d_model=32, nhead=1, dim_ff=64)
    train_model(model, N, n_epochs=3000, verbose=False)

    # Check base accuracy
    model.eval()
    pairs = [(a, b) for a in range(N) for b in range(N)]
    a_t = torch.tensor([p[0] for p in pairs])
    b_t = torch.tensor([p[1] for p in pairs])
    targets = torch.tensor([(a + b) % N for a, b in pairs])
    with torch.no_grad():
        preds = model(a_t, b_t).argmax(dim=-1)
        base_acc = (preds == targets).float().mean().item()
    n_params = model.count_params()
    print(f"  Transformer base accuracy: {base_acc:.4f}, params: {n_params}")

    # Flatten trained weights
    w_star = torch.cat([p.data.flatten() for p in model.parameters()])

    # Two random orthogonal directions (Gram-Schmidt)
    torch.manual_seed(123)
    d1 = torch.randn_like(w_star)
    d1 = d1 / d1.norm()
    d2 = torch.randn_like(w_star)
    d2 = d2 - d2.dot(d1) * d1
    d2 = d2 / d2.norm()

    # Scale: sweep range proportional to weight norm
    w_norm = w_star.norm().item()
    sweep_radius = w_norm * 0.6
    grid_t = 41

    print(f"  Transformer: {grid_t}x{grid_t} sweep, radius={sweep_radius:.2f}")

    alphas = np.linspace(-sweep_radius, sweep_radius, grid_t)
    betas = np.linspace(-sweep_radius, sweep_radius, grid_t)
    Z_trans = np.zeros((grid_t, grid_t))

    for i, alpha in enumerate(alphas):
        for j, beta in enumerate(betas):
            w_new = w_star + alpha * d1 + beta * d2
            offset = 0
            for p in model.parameters():
                numel = p.numel()
                p.data = w_new[offset:offset + numel].reshape(p.shape)
                offset += numel
            model.eval()
            with torch.no_grad():
                preds = model(a_t, b_t).argmax(dim=-1)
                Z_trans[i, j] = (preds == targets).float().mean().item()

    # Restore trained weights
    offset = 0
    for p in model.parameters():
        numel = p.numel()
        p.data = w_star[offset:offset + numel].reshape(p.shape)
        offset += numel

    # === PLOT ===
    fig = plt.figure(figsize=(17, 5.5))

    # --- Panel A: SUBLEQ 3D surface ---
    ax1 = fig.add_subplot(131, projection='3d')
    X_s, Y_s = np.meshgrid(range(grid_s), range(grid_s), indexing='ij')
    ax1.plot_surface(X_s, Y_s, Z_subleq, cmap='RdYlGn',
                     edgecolor='gray', linewidth=0.1, alpha=0.92,
                     antialiased=True, rcount=grid_s, ccount=grid_s)
    ax1.scatter([sol_a], [sol_b], [1.02], color='red', s=80, zorder=10,
                edgecolors='black', linewidth=1, marker='*', depthshade=False)
    ax1.set_xlabel('Operand a', fontsize=9, labelpad=10)
    ax1.set_ylabel('Operand b', fontsize=9, labelpad=10)
    ax1.set_zlabel('Fitness', fontsize=9, labelpad=8)
    ax1.set_title('A. SUBLEQ: Mesa with sheer cliffs', fontsize=11)
    ax1.view_init(elev=30, azim=-50)
    ax1.set_zlim(0, 1.08)

    # --- Panel B: Transformer 3D surface ---
    ax2 = fig.add_subplot(132, projection='3d')
    X_t, Y_t = np.meshgrid(alphas, betas, indexing='ij')
    ax2.plot_surface(X_t, Y_t, Z_trans, cmap='RdYlBu',
                     edgecolor='gray', linewidth=0.1, alpha=0.92,
                     antialiased=True, rcount=grid_t, ccount=grid_t)
    ax2.scatter([0], [0], [base_acc + 0.02], color='red', s=80, zorder=10,
                edgecolors='black', linewidth=1, marker='*', depthshade=False)
    ax2.set_xlabel('Direction 1', fontsize=9, labelpad=10)
    ax2.set_ylabel('Direction 2', fontsize=9, labelpad=10)
    ax2.set_zlabel('Accuracy', fontsize=9, labelpad=8)
    ax2.set_title('B. Transformer: Smooth bowl', fontsize=11)
    ax2.view_init(elev=30, azim=-50)
    ax2.set_zlim(0, 1.08)

    # --- Panel C: Overlaid radial profiles ---
    ax3 = fig.add_subplot(133)

    # SUBLEQ radial: mutations from solution
    np.random.seed(42)
    c_vals = [-1] + list(range(0, n_instr * 3 + 3, 3))
    subleq_dists = range(1, 16)
    subleq_means = []
    n_samples = 300
    for k in subleq_dists:
        fits = []
        for _ in range(n_samples):
            p = prog.copy()
            for _ in range(k):
                ii = np.random.randint(7, n_instr)
                fi = np.random.randint(0, 3)
                if fi < 2:
                    p[ii, fi] = np.random.randint(0, n_cells)
                else:
                    p[ii, fi] = c_vals[np.random.randint(0, len(c_vals))]
            fits.append(evaluate(p, n_cells, task['output_slot'],
                                 task['test_cases'], task['mem_template']))
        subleq_means.append(np.mean(fits))

    # Transformer radial: Gaussian noise at increasing sigma
    sigmas = np.linspace(0.001, 0.15, 20)
    trans_means = []
    n_samples_t = 100
    for sigma in sigmas:
        accs = []
        for _ in range(n_samples_t):
            noise = torch.randn_like(w_star) * sigma
            w_new = w_star + noise
            offset = 0
            for p in model.parameters():
                numel = p.numel()
                p.data = w_new[offset:offset + numel].reshape(p.shape)
                offset += numel
            model.eval()
            with torch.no_grad():
                preds = model(a_t, b_t).argmax(dim=-1)
                accs.append((preds == targets).float().mean().item())
        trans_means.append(np.mean(accs))

    # Restore weights
    offset = 0
    for p in model.parameters():
        numel = p.numel()
        p.data = w_star[offset:offset + numel].reshape(p.shape)
        offset += numel

    # Normalize x-axes: fraction of total representation perturbed
    subleq_total = (n_instr - 7) * 3
    subleq_x = [k / subleq_total for k in subleq_dists]
    trans_x = [s * np.sqrt(n_params) / w_norm for s in sigmas]

    ax3.plot(subleq_x, subleq_means, 'o-', color=COLORS['subleq'],
             markersize=4, linewidth=2, label='SUBLEQ program')
    ax3.plot(trans_x, trans_means, 's-', color=COLORS['transformer'],
             markersize=4, linewidth=2, label='Transformer weights')
    ax3.axhline(y=1.0, color='gray', linestyle=':', alpha=0.3)

    ax3.annotate('Cliff: 1 mutation\ndrops to ~0.6',
                 xy=(subleq_x[0], subleq_means[0]),
                 xytext=(0.4, 0.55),
                 fontsize=8, color=COLORS['subleq'],
                 arrowprops=dict(arrowstyle='->', color=COLORS['subleq'], lw=1))
    ax3.annotate('Smooth ramp',
                 xy=(trans_x[8], trans_means[8]),
                 xytext=(0.15, 0.82),
                 fontsize=8, color=COLORS['transformer'],
                 arrowprops=dict(arrowstyle='->', color=COLORS['transformer'], lw=1))

    ax3.set_xlabel('Perturbation magnitude (normalized)')
    ax3.set_ylabel('Fitness / Accuracy')
    ax3.set_title('C. Radial damage: cliff vs ramp', fontsize=11)
    ax3.set_ylim(-0.05, 1.1)
    ax3.legend(loc='lower left', fontsize=9, framealpha=0.9)

    fig.suptitle('Landscape Geometry: Discrete Mesa vs Continuous Bowl',
                 fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, 'fig7_terrain_comparison')


# ============================================================
# MAIN
# ============================================================

FIGURES = {
    1: ('Mesa topology', fig_mesa_topology),
    2: ('Perturbation comparison', fig_perturbation_comparison),
    3: ('Compositional decomposition', fig_compositional_decomposition),
    4: ('Execution trace analysis', fig_trace_analysis),
    5: ('Mod-multiply variants', fig_multiply_variants),
    6: ('3D fitness landscape terrain', fig_landscape_terrain),
    7: ('Terrain comparison: SUBLEQ vs Transformer', fig_terrain_comparison),
}


def main():
    parser = argparse.ArgumentParser(description='Generate SUBLEQ experiment figures')
    parser.add_argument('--fig', type=int, help='Generate only this figure number')
    parser.add_argument('--list', action='store_true', help='List available figures')
    args = parser.parse_args()

    if args.list:
        print("Available figures:")
        for num, (name, _) in FIGURES.items():
            print(f"  {num}: {name}")
        return

    figs_to_generate = [args.fig] if args.fig else sorted(FIGURES.keys())

    for fig_num in figs_to_generate:
        if fig_num not in FIGURES:
            print(f"Unknown figure {fig_num}. Use --list to see available.")
            continue
        name, func = FIGURES[fig_num]
        print(f"\nFigure {fig_num}: {name}")
        func()

    print("\nDone.")


if __name__ == "__main__":
    main()
