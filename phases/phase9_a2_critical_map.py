"""
Phase 9 A2: Critical Instruction Map

For each of the 42 values in a 14-instruction SUBLEQ program,
randomize ONLY that value 1000 times, evaluate, and compute
importance = 1.0 - mean_fitness_when_randomized.

High importance = load-bearing byte. Low importance = junk.

Also runs the same analysis on the addition-only program (first 7 instructions).

Usage:
  python phase9_a2_critical_map.py
  python phase9_a2_critical_map.py --quick    # 200 samples instead of 1000
  python phase9_a2_critical_map.py --fig-only # regenerate figure from saved data

Output:
  results/phase9/a2_critical_map.json
  results/figures/fig9_critical_map.png/.pdf
"""

import argparse
import json
import os
import numpy as np
import time

from core import (make_mod_add_task, known_mod_add_solution,
                  flow_through_seed, evaluate)


def compute_importance_matrix(prog, task, n_samples=1000, protect_head=0):
    """
    For each (instruction, field) in the program, randomize that single value
    n_samples times and compute mean fitness.

    Returns:
      importance: (n_instr, 3) array of importance scores (1.0 - mean_fitness)
      raw_means: (n_instr, 3) array of mean fitness when randomized
    """
    n_instr = prog.shape[0]
    n_cells = task['n_cells']
    c_vals = [-1] + list(range(0, n_instr * 3 + 3, 3))

    raw_means = np.zeros((n_instr, 3))

    for i in range(n_instr):
        for f in range(3):
            fitnesses = []
            for _ in range(n_samples):
                p = prog.copy()
                if f < 2:  # a or b field: address
                    p[i, f] = np.random.randint(0, n_cells)
                else:  # c field: branch target
                    p[i, f] = c_vals[np.random.randint(0, len(c_vals))]
                fit = evaluate(p, n_cells, task['output_slot'],
                               task['test_cases'], task['mem_template'])
                fitnesses.append(fit)
            raw_means[i, f] = np.mean(fitnesses)

    importance = 1.0 - raw_means
    return importance, raw_means


def get_instruction_labels(slots):
    """Human-readable labels for the known mod-add solution instructions."""
    return [
        "clear R",           # 0: R -= R
        "clear T",           # 1: T -= T
        "T = -A",            # 2: A → T (negate)
        "R += A",            # 3: T → R (add)
        "clear T",           # 4: T -= T
        "T = -B",            # 5: B → T (negate)
        "R += B",            # 6: T → R (add)
        "clear T",           # 7: T -= T
        "clear T2",          # 8: T2 -= T2
        "T2 = -N",           # 9: N → T2
        "T = N",             # 10: T2 → T
        "branch: N-R≤0?",    # 11: R → T, branch
        "halt (no reduce)",  # 12: halt
        "R -= N (reduce)",   # 13: reduce, halt
    ]


def get_addition_labels():
    """Labels for just the addition part (instructions 0-6)."""
    return [
        "clear R",
        "clear T",
        "T = -A",
        "R += A",
        "clear T",
        "T = -B",
        "R += B",
    ]


def run_experiment(n_samples=1000):
    """Run the critical map analysis."""
    task = make_mod_add_task(N=5)
    n_instr = task['n_instr']
    slots = task['slots']

    # === Full mod-add solution ===
    print(f"  Analyzing known mod-add solution ({n_instr} instructions)...")
    prog = known_mod_add_solution(n_instr, slots)
    base_fitness = evaluate(prog, task['n_cells'], task['output_slot'],
                            task['test_cases'], task['mem_template'])
    print(f"  Base fitness: {base_fitness:.3f}")

    t0 = time.time()
    importance, raw_means = compute_importance_matrix(prog, task, n_samples)
    elapsed = time.time() - t0
    print(f"  Full solution: {elapsed:.1f}s ({n_instr * 3 * n_samples} evaluations)")

    # === Addition-only program (first 7 instructions) ===
    # Use flow-through seed and treat instructions 0-6 as the program
    print(f"  Analyzing addition program (instructions 0-6)...")
    add_prog = flow_through_seed(n_instr, slots)
    add_base = evaluate(add_prog, task['n_cells'], task['output_slot'],
                        task['test_cases'], task['mem_template'])
    print(f"  Addition base fitness: {add_base:.3f}")

    t0 = time.time()
    add_importance, add_raw = compute_importance_matrix(add_prog, task, n_samples)
    elapsed = time.time() - t0
    print(f"  Addition: {elapsed:.1f}s")

    # === Summary stats ===
    critical_threshold = 0.5
    n_critical = int(np.sum(importance > critical_threshold))
    n_total = n_instr * 3
    print(f"\n  Critical values (importance > {critical_threshold}): "
          f"{n_critical}/{n_total}")

    # Rank all 42 values
    flat_imp = importance.flatten()
    ranked_indices = np.argsort(flat_imp)[::-1]
    labels = get_instruction_labels(slots)
    field_names = ['a (src)', 'b (dst)', 'c (branch)']

    print(f"\n  Top 15 most important values:")
    for rank, idx in enumerate(ranked_indices[:15]):
        instr_i = idx // 3
        field_i = idx % 3
        print(f"    {rank+1:2d}. instr[{instr_i:2d}].{field_names[field_i]:10s} "
              f"= {int(prog[instr_i, field_i]):3d}  "
              f"importance={flat_imp[idx]:.3f}  ({labels[instr_i]})")

    results = {
        'n_samples': n_samples,
        'base_fitness': float(base_fitness),
        'importance': importance.tolist(),
        'raw_means': raw_means.tolist(),
        'n_critical': n_critical,
        'critical_threshold': critical_threshold,
        'add_base_fitness': float(add_base),
        'add_importance': add_importance.tolist(),
        'add_raw_means': add_raw.tolist(),
        'instruction_labels': labels,
    }

    os.makedirs("results/phase9", exist_ok=True)
    with open("results/phase9/a2_critical_map.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved results/phase9/a2_critical_map.json")

    return results


def generate_figure(results=None):
    """Generate fig9_critical_map.png."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Import style and helpers from visualize.py (style applied on import)
    from visualize import COLORS, save_fig

    if results is None:
        with open("results/phase9/a2_critical_map.json") as f:
            results = json.load(f)

    importance = np.array(results['importance'])
    add_importance = np.array(results['add_importance'])
    labels = results['instruction_labels']
    n_instr = importance.shape[0]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5),
                             gridspec_kw={'width_ratios': [1.2, 1, 1]})

    # --- Panel A: Heatmap for full mod-add solution ---
    ax = axes[0]
    im = ax.imshow(importance, cmap='YlOrRd', aspect='auto',
                   vmin=0, vmax=1, interpolation='nearest')
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(['a (source)', 'b (dest)', 'c (branch)'])
    ax.set_yticks(range(n_instr))
    ax.set_yticklabels([f'{i}: {labels[i]}' for i in range(n_instr)],
                       fontsize=8)
    ax.set_title('A. Critical instruction map', fontsize=11)
    ax.set_xlabel('Field')
    ax.set_ylabel('Instruction')

    # Annotate cells with values
    for i in range(n_instr):
        for j in range(3):
            val = importance[i, j]
            color = 'white' if val > 0.6 else 'black'
            ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                    fontsize=7, color=color, fontweight='bold')

    # Protected head separator
    ax.axhline(y=6.5, color='white', linewidth=2, linestyle='--')
    ax.text(2.6, 3, 'addition\nhead', fontsize=7, color='gray',
            ha='left', va='center', style='italic')
    ax.text(2.6, 10, 'mod\nreduction', fontsize=7, color='gray',
            ha='left', va='center', style='italic')

    cb = fig.colorbar(im, ax=ax, label='Importance (1 - mean fitness)',
                      shrink=0.85)

    # --- Panel B: Rank-ordered importance values ---
    ax = axes[1]
    flat_imp = importance.flatten()
    sorted_imp = np.sort(flat_imp)[::-1]
    n_total = len(sorted_imp)

    # Color by threshold
    threshold = results['critical_threshold']
    n_critical = results['n_critical']
    colors_bar = ['#d62728' if v > threshold else '#aec7e8' for v in sorted_imp]

    ax.bar(range(n_total), sorted_imp, color=colors_bar, width=0.8)
    ax.axhline(y=threshold, color='gray', linestyle='--', linewidth=1, alpha=0.7)
    ax.text(n_total - 1, threshold + 0.03, f'threshold={threshold}',
            fontsize=8, ha='right', color='gray')

    # Mark the knee
    ax.annotate(f'Effective dim: {n_critical}/{n_total}\nvalues matter',
                xy=(n_critical - 0.5, sorted_imp[n_critical - 1]),
                xytext=(n_critical + 5, 0.7),
                fontsize=9, fontweight='bold',
                arrowprops=dict(arrowstyle='->', lw=1.5, color='#d62728'),
                color='#d62728')

    ax.set_xlabel('Rank')
    ax.set_ylabel('Importance score')
    ax.set_title('B. Rank-ordered importance', fontsize=11)
    ax.set_ylim(-0.05, 1.05)

    # --- Panel C: Addition program comparison ---
    ax = axes[2]
    # Show only instructions 0-6 (the addition part) side by side
    add_labels = [f'{i}: {labels[i]}' for i in range(7)]

    # Two grouped bars: full solution vs addition-only
    x = np.arange(7)
    width = 0.35

    # Mean importance per instruction (average over 3 fields)
    full_means = [np.mean(importance[i]) for i in range(7)]
    add_means = [np.mean(add_importance[i]) for i in range(7)]

    bars1 = ax.barh(x + width/2, full_means, width, label='In mod-add solution',
                    color=COLORS['subleq'], alpha=0.8)
    bars2 = ax.barh(x - width/2, add_means, width, label='In addition-only',
                    color=COLORS['solved'], alpha=0.8)

    ax.set_yticks(x)
    ax.set_yticklabels(add_labels, fontsize=8)
    ax.set_xlabel('Mean importance (across 3 fields)')
    ax.set_title('C. Addition head: same code,\ndifferent importance', fontsize=11)
    ax.legend(loc='lower right', fontsize=8, framealpha=0.9)
    ax.set_xlim(0, 1.05)
    ax.invert_yaxis()

    fig.suptitle('Critical Instruction Map: Which Bytes Are Load-Bearing?',
                 fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, 'fig9_critical_map')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Critical instruction map analysis')
    parser.add_argument('--quick', action='store_true', help='200 samples instead of 1000')
    parser.add_argument('--fig-only', action='store_true', help='Regenerate figure from saved data')
    args = parser.parse_args()

    if args.fig_only:
        print("Regenerating figure from saved data...")
        generate_figure()
    else:
        n_samples = 200 if args.quick else 1000
        print(f"Running critical map analysis ({n_samples} samples per value)...")
        np.random.seed(42)
        results = run_experiment(n_samples=n_samples)
        print("\nGenerating figure...")
        generate_figure(results)
        print("Done.")
