"""
Phase 9 C2: Information-Theoretic Analysis

Measure mutual information between individual program values and fitness.
Quantifies how much "signal" each byte carries about program correctness.

Compares with the critical instruction map (A2) which measures sensitivity
FROM the solution. MI measures signal FROM random programs.

Usage:
  python phase9_c2_information.py
  python phase9_c2_information.py --quick
  python phase9_c2_information.py --fig-only

Output:
  results/phase9/c2_information.json
  results/figures/fig15_information.png/.pdf
"""

import argparse
import json
import os
import numpy as np
import time

from core import (make_mod_add_task, known_mod_add_solution, evaluate,
                  flow_through_seed)


def mutual_information(x, y, x_bins=None, y_bins=None):
    """Compute mutual information I(X; Y) using histogram binning."""
    if x_bins is None:
        x_bins = len(set(x))
    if y_bins is None:
        y_bins = 20

    # Discretize
    if isinstance(y_bins, int):
        y_edges = np.linspace(min(y) - 1e-9, max(y) + 1e-9, y_bins + 1)
        y_disc = np.digitize(y, y_edges)
    else:
        y_disc = y

    x_arr = np.array(x)
    y_arr = np.array(y_disc)
    n = len(x_arr)

    # Joint distribution
    x_vals = sorted(set(x_arr))
    y_vals = sorted(set(y_arr))
    x_map = {v: i for i, v in enumerate(x_vals)}
    y_map = {v: i for i, v in enumerate(y_vals)}

    joint = np.zeros((len(x_vals), len(y_vals)))
    for xi, yi in zip(x_arr, y_arr):
        joint[x_map[xi], y_map[yi]] += 1
    joint /= n

    # Marginals
    px = joint.sum(axis=1)
    py = joint.sum(axis=0)

    # MI
    mi = 0.0
    for i in range(len(x_vals)):
        for j in range(len(y_vals)):
            if joint[i, j] > 0 and px[i] > 0 and py[j] > 0:
                mi += joint[i, j] * np.log2(joint[i, j] / (px[i] * py[j]))
    return max(0.0, mi)


def run_experiment(quick=False):
    """Run information-theoretic analysis."""
    N = 5
    n_samples = 10000 if quick else 50000

    task = make_mod_add_task(N=N)
    n_instr = task['n_instr']
    n_cells = task['n_cells']
    c_vals = [-1] + list(range(0, n_instr * 3 + 3, 3))
    seed = flow_through_seed(n_instr, task['slots'])

    print(f"  N={N}, sampling {n_samples} random programs...")
    t0 = time.time()

    # Sample random programs and evaluate
    programs = np.zeros((n_samples, n_instr, 3), dtype=np.int32)
    fitnesses = np.zeros(n_samples)

    for i in range(n_samples):
        p = seed.copy()
        for ii in range(7, n_instr):
            p[ii, 0] = np.random.randint(0, n_cells)
            p[ii, 1] = np.random.randint(0, n_cells)
            p[ii, 2] = c_vals[np.random.randint(0, len(c_vals))]
        programs[i] = p
        fitnesses[i] = evaluate(p, n_cells, task['output_slot'],
                                task['test_cases'], task['mem_template'])

    print(f"    Sampled in {time.time()-t0:.1f}s")
    print(f"    Fitness: mean={np.mean(fitnesses):.4f}, "
          f"max={np.max(fitnesses):.4f}, "
          f"frac>0={np.mean(fitnesses > 0):.4f}")

    # Discretize fitness for MI computation
    # Use bins: 0, (0,0.2], (0.2,0.4], ..., (0.8,1.0), 1.0
    fitness_bins = [-0.01, 0.001, 0.2, 0.4, 0.6, 0.8, 0.999, 1.001]
    fitness_disc = np.digitize(fitnesses, fitness_bins)

    # --- Individual MI ---
    print(f"\n  Computing individual MI for {n_instr * 3} program values...")
    t0 = time.time()
    mi_map = np.zeros((n_instr, 3))

    for ii in range(n_instr):
        for fi in range(3):
            values = programs[:, ii, fi].tolist()
            mi = mutual_information(values, fitness_disc, y_bins=fitness_disc)
            mi_map[ii, fi] = mi

    print(f"    Done ({time.time()-t0:.1f}s)")

    # Protected head should have 0 MI (constant values)
    print(f"    Protected head MI (should be ~0):")
    for ii in range(7):
        print(f"      instr {ii}: {mi_map[ii].tolist()}")
    print(f"    Mutable region MI range: "
          f"{mi_map[7:].min():.4f} to {mi_map[7:].max():.4f}")

    # --- Top synergistic pairs ---
    print(f"\n  Computing pairwise MI for top-valued positions...")
    t0 = time.time()

    # Only compute pairwise MI for positions with non-trivial individual MI
    flat_mi = []
    for ii in range(7, n_instr):
        for fi in range(3):
            flat_mi.append((mi_map[ii, fi], ii, fi))
    flat_mi.sort(reverse=True)

    # Top 10 positions
    top_positions = [(ii, fi) for _, ii, fi in flat_mi[:10]]

    synergy = {}
    for idx1 in range(len(top_positions)):
        for idx2 in range(idx1 + 1, len(top_positions)):
            ii1, fi1 = top_positions[idx1]
            ii2, fi2 = top_positions[idx2]

            # Joint values (combine into single variable)
            v1 = programs[:, ii1, fi1]
            v2 = programs[:, ii2, fi2]
            # Create joint variable
            joint_val = (v1 * 100 + v2).tolist()
            joint_mi = mutual_information(joint_val, fitness_disc,
                                          y_bins=fitness_disc)
            individual_sum = mi_map[ii1, fi1] + mi_map[ii2, fi2]
            syn = joint_mi - individual_sum

            key = f"({ii1},{fi1})-({ii2},{fi2})"
            synergy[key] = {
                'joint_mi': float(joint_mi),
                'individual_sum': float(individual_sum),
                'synergy': float(syn),
            }

    print(f"    Done ({time.time()-t0:.1f}s)")

    # Top synergistic pairs
    syn_sorted = sorted(synergy.items(), key=lambda x: x[1]['synergy'],
                        reverse=True)
    print(f"\n  Top synergistic pairs:")
    for key, val in syn_sorted[:5]:
        print(f"    {key}: synergy={val['synergy']:.4f} "
              f"(joint={val['joint_mi']:.4f}, sum={val['individual_sum']:.4f})")

    # Load A2 results for comparison if available
    a2_importance = None
    try:
        with open("results/phase9/a2_critical_map.json") as f:
            a2 = json.load(f)
        a2_importance = np.array(a2['importance'])  # 14×3 nested list
        print(f"\n  Loaded A2 importance for comparison (shape {a2_importance.shape})")
    except (FileNotFoundError, KeyError, ValueError) as e:
        print(f"\n  A2 results not loaded: {e}")

    results = {
        'N': N,
        'n_samples': n_samples,
        'n_instr': n_instr,
        'mi_map': mi_map.tolist(),
        'top_synergistic': {k: v for k, v in syn_sorted[:20]},
        'fitness_stats': {
            'mean': float(np.mean(fitnesses)),
            'max': float(np.max(fitnesses)),
            'frac_positive': float(np.mean(fitnesses > 0)),
            'frac_perfect': float(np.mean(fitnesses >= 1.0)),
        },
        'a2_importance': a2_importance.tolist() if a2_importance is not None else None,
    }

    os.makedirs("results/phase9", exist_ok=True)
    with open("results/phase9/c2_information.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved results/phase9/c2_information.json")
    return results


def generate_figure(results=None):
    """Generate fig15_information.png."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from visualize import COLORS, save_fig

    if results is None:
        with open("results/phase9/c2_information.json") as f:
            results = json.load(f)

    mi_map = np.array(results['mi_map'])
    n_instr = results['n_instr']
    has_a2 = results.get('a2_importance') is not None

    n_panels = 3 if has_a2 else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 6))

    # --- Panel A: MI heatmap ---
    ax = axes[0]
    im = ax.imshow(mi_map, aspect='auto', cmap='YlOrRd', origin='lower')
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(['a (src)', 'b (dst)', 'c (branch)'])
    ax.set_ylabel('Instruction index')
    ax.set_title('A. MI(value; fitness) per position')
    plt.colorbar(im, ax=ax, shrink=0.7, label='MI (bits)')

    # Mark protected region
    ax.axhline(y=6.5, color='white', linestyle='--', linewidth=2)
    ax.text(2.5, 3, 'protected\nhead', fontsize=8, color='white',
            ha='right', va='center', fontweight='bold')

    # --- Panel B: MI scatter vs A2 importance ---
    if has_a2:
        ax = axes[1]
        a2_imp = np.array(results['a2_importance'])

        # Only mutable positions
        mi_vals = mi_map[7:].flatten()
        imp_vals = a2_imp[7:].flatten()

        ax.scatter(imp_vals, mi_vals, s=30, alpha=0.6,
                   c=COLORS['subleq'], edgecolors='black', linewidth=0.3)

        # Correlation
        corr = np.corrcoef(imp_vals, mi_vals)[0, 1]
        ax.set_xlabel('Importance (from solution, A2)')
        ax.set_ylabel('MI (from random programs)')
        ax.set_title(f'B. MI vs Importance (r={corr:.3f})')

        # Add diagonal guide
        ax.plot([0, max(imp_vals)], [0, max(mi_vals)], '--', color='gray',
                alpha=0.3, label='guide')

        panel_c_idx = 2
    else:
        panel_c_idx = 1

    # --- Panel C: Top synergistic pairs ---
    ax = axes[panel_c_idx]
    syn = results['top_synergistic']
    if syn:
        pairs = list(syn.keys())[:10]
        syn_vals = [syn[p]['synergy'] for p in pairs]
        joint_vals = [syn[p]['joint_mi'] for p in pairs]
        sum_vals = [syn[p]['individual_sum'] for p in pairs]

        y = range(len(pairs))
        ax.barh(y, joint_vals, height=0.4, left=0,
                color=COLORS['subleq'], alpha=0.7, label='Joint MI')
        ax.barh([yi + 0.4 for yi in y], sum_vals, height=0.4,
                color=COLORS['warm'], alpha=0.7, label='Sum of individual')

        ax.set_yticks([yi + 0.2 for yi in y])
        ax.set_yticklabels(pairs, fontsize=7)
        ax.set_xlabel('Mutual information (bits)')
        ax.set_title(f'{"C" if has_a2 else "B"}. Top position pairs')
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, 'No synergistic pairs computed',
                transform=ax.transAxes, ha='center', va='center')

    fig.suptitle('Information Landscape: How Much Signal Per Byte?',
                 fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, 'fig15_information')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--fig-only', action='store_true')
    args = parser.parse_args()

    if args.fig_only:
        generate_figure()
    else:
        np.random.seed(42)
        print("Running C2: Information-Theoretic Analysis...")
        results = run_experiment(quick=args.quick)
        print("\nGenerating figure...")
        generate_figure(results)
        print("Done.")
