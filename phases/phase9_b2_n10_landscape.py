"""
Phase 9 B2: N=10 Landscape Deep Dive

Why is N=10 peak difficulty in the non-monotonic scaling?
Compare landscape properties for N=3, N=10, N=20.

Analyses:
  - Damage curves (k-mutation fitness decay)
  - Neutral network size (random walks from solution preserving fitness)
  - Fitness distribution of single-mutation neighbors
  - Fitness granularity (step size in fitness values)

Usage:
  python phase9_b2_n10_landscape.py
  python phase9_b2_n10_landscape.py --quick
  python phase9_b2_n10_landscape.py --fig-only

Output:
  results/phase9/b2_n10_landscape.json
  results/figures/fig12_n10_puzzle.png/.pdf
"""

import argparse
import json
import os
import numpy as np
import time

from core import (make_mod_add_task, known_mod_add_solution, evaluate,
                  flow_through_seed, mutate_single)


def damage_curve(N, n_mutations_range=None, n_samples=500):
    """k-mutation damage curve for mod-add at given N."""
    if n_mutations_range is None:
        n_mutations_range = range(1, 16)

    task = make_mod_add_task(N=N)
    prog = known_mod_add_solution(task['n_instr'], task['slots'])
    n_cells = task['n_cells']
    n_instr = task['n_instr']
    c_vals = [-1] + list(range(0, n_instr * 3 + 3, 3))

    results = {}
    for k in n_mutations_range:
        fitnesses = []
        for _ in range(n_samples):
            p = prog.copy()
            for _ in range(k):
                ii = np.random.randint(7, n_instr)
                fi = np.random.randint(0, 3)
                if fi < 2:
                    p[ii, fi] = np.random.randint(0, n_cells)
                else:
                    p[ii, fi] = c_vals[np.random.randint(0, len(c_vals))]
            f = evaluate(p, n_cells, task['output_slot'],
                         task['test_cases'], task['mem_template'])
            fitnesses.append(f)
        results[k] = {
            'mean': float(np.mean(fitnesses)),
            'std': float(np.std(fitnesses)),
            'frac_perfect': float(np.mean([f >= 1.0 for f in fitnesses])),
        }
    return results


def neutral_walk(N, n_steps=200, n_walks=20):
    """
    Random walks from the known solution preserving perfect fitness.
    At each step, try a single mutation. Accept if fitness stays 1.0.
    Returns drift distances.
    """
    task = make_mod_add_task(N=N)
    prog = known_mod_add_solution(task['n_instr'], task['slots'])
    n_cells = task['n_cells']
    n_instr = task['n_instr']
    c_vals = [-1] + list(range(0, n_instr * 3 + 3, 3))

    walk_drifts = []
    for _ in range(n_walks):
        p = prog.copy()
        drifts = [0]
        for step in range(n_steps):
            candidate = p.copy()
            ii = np.random.randint(7, n_instr)
            fi = np.random.randint(0, 3)
            if fi < 2:
                candidate[ii, fi] = np.random.randint(0, n_cells)
            else:
                candidate[ii, fi] = c_vals[np.random.randint(0, len(c_vals))]

            f = evaluate(candidate, n_cells, task['output_slot'],
                         task['test_cases'], task['mem_template'])
            if f >= 1.0:
                p = candidate
            drifts.append(int(np.sum(p != prog)))
        walk_drifts.append(drifts)
    return walk_drifts


def neighbor_fitness_distribution(N, n_samples=2000):
    """
    Fitness distribution of single-mutation neighbors of the known solution.
    Returns list of fitness values.
    """
    task = make_mod_add_task(N=N)
    prog = known_mod_add_solution(task['n_instr'], task['slots'])
    n_cells = task['n_cells']
    n_instr = task['n_instr']
    c_vals = [-1] + list(range(0, n_instr * 3 + 3, 3))

    fitnesses = []
    for _ in range(n_samples):
        p = prog.copy()
        ii = np.random.randint(7, n_instr)
        fi = np.random.randint(0, 3)
        if fi < 2:
            p[ii, fi] = np.random.randint(0, n_cells)
        else:
            p[ii, fi] = c_vals[np.random.randint(0, len(c_vals))]
        f = evaluate(p, n_cells, task['output_slot'],
                     task['test_cases'], task['mem_template'])
        fitnesses.append(f)
    return fitnesses


def run_experiment(quick=False):
    """Run landscape comparison for N=3, N=10, N=20."""
    N_values = [3, 10, 20]
    n_samples = 200 if quick else 500
    n_walks = 5 if quick else 20
    n_walk_steps = 100 if quick else 200
    n_neighbor_samples = 500 if quick else 2000

    all_results = {}

    for N in N_values:
        print(f"\n  N={N}:")
        t0 = time.time()

        print(f"    Damage curve...")
        dc = damage_curve(N, n_samples=n_samples)

        print(f"    Neutral walks ({n_walks} walks, {n_walk_steps} steps)...")
        walks = neutral_walk(N, n_steps=n_walk_steps, n_walks=n_walks)

        print(f"    Neighbor fitness distribution ({n_neighbor_samples} samples)...")
        neighbors = neighbor_fitness_distribution(N, n_samples=n_neighbor_samples)

        # Fitness granularity: unique fitness values among neighbors
        unique_fitnesses = sorted(set(round(f, 6) for f in neighbors))
        n_tests = N * N
        min_step = 1.0 / n_tests  # smallest possible fitness increment

        elapsed = time.time() - t0
        print(f"    Done ({elapsed:.1f}s)")

        all_results[str(N)] = {
            'N': N,
            'n_tests': n_tests,
            'min_fitness_step': min_step,
            'damage_curve': {str(k): v for k, v in dc.items()},
            'neutral_walks': {
                'final_drifts': [w[-1] for w in walks],
                'mean_final_drift': float(np.mean([w[-1] for w in walks])),
                'max_final_drift': int(max(w[-1] for w in walks)),
                'walk_drifts': walks,  # full trajectories
            },
            'neighbor_distribution': {
                'fitnesses': neighbors,
                'mean': float(np.mean(neighbors)),
                'frac_perfect': float(np.mean([f >= 1.0 for f in neighbors])),
                'n_unique_levels': len(unique_fitnesses),
                'unique_fitnesses': unique_fitnesses[:50],  # save first 50
            },
        }

    os.makedirs("results/phase9", exist_ok=True)
    with open("results/phase9/b2_n10_landscape.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Saved results/phase9/b2_n10_landscape.json")
    return all_results


def generate_figure(results=None):
    """Generate fig12_n10_puzzle.png."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from visualize import COLORS, save_fig

    if results is None:
        with open("results/phase9/b2_n10_landscape.json") as f:
            results = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    N_vals = [3, 10, 20]
    colors_map = {3: '#4CAF50', 10: '#FF5722', 20: '#2196F3'}
    labels_map = {3: 'N=3 (easy)', 10: 'N=10 (hardest)', 20: 'N=20 (easy again)'}

    # --- Panel A: Overlaid damage curves ---
    ax = axes[0]
    for N in N_vals:
        d = results[str(N)]
        dc = d['damage_curve']
        ks = sorted(int(k) for k in dc.keys())
        means = [dc[str(k)]['mean'] for k in ks]
        ax.plot(ks, means, 'o-', color=colors_map[N], markersize=4,
                linewidth=2, label=labels_map[N])

    ax.axhline(y=1.0, color='gray', linestyle=':', alpha=0.3)
    ax.set_xlabel('Mutations from solution (k)')
    ax.set_ylabel('Mean fitness')
    ax.set_title('A. Damage curves by N')
    ax.set_ylim(-0.05, 1.1)
    ax.legend(fontsize=9)

    # --- Panel B: Neutral walk drift ---
    ax = axes[1]
    for N in N_vals:
        d = results[str(N)]
        walks = d['neutral_walks']['walk_drifts']
        # Plot mean drift with shading
        max_len = max(len(w) for w in walks)
        # Pad walks to same length
        padded = np.zeros((len(walks), max_len))
        for i, w in enumerate(walks):
            padded[i, :len(w)] = w
            padded[i, len(w):] = w[-1]  # hold last value
        mean_drift = np.mean(padded, axis=0)
        std_drift = np.std(padded, axis=0)
        steps = range(max_len)
        ax.fill_between(steps,
                         np.maximum(0, mean_drift - std_drift),
                         mean_drift + std_drift,
                         alpha=0.15, color=colors_map[N])
        ax.plot(steps, mean_drift, '-', color=colors_map[N],
                linewidth=2, label=labels_map[N])

    ax.set_xlabel('Walk steps')
    ax.set_ylabel('Hamming distance from solution')
    ax.set_title('B. Neutral network drift')
    ax.legend(fontsize=9)

    # --- Panel C: Neighbor fitness distributions ---
    ax = axes[2]
    for i, N in enumerate(N_vals):
        d = results[str(N)]
        fitnesses = d['neighbor_distribution']['fitnesses']
        n_tests = d['n_tests']

        # Histogram
        bins = np.linspace(0, 1, min(50, n_tests + 1))
        ax.hist(fitnesses, bins=bins, alpha=0.5, color=colors_map[N],
                label=f'N={N} ({n_tests} tests, step={1/n_tests:.3f})',
                density=True)

    ax.set_xlabel('Fitness of 1-mutation neighbor')
    ax.set_ylabel('Density')
    ax.set_title('C. Neighbor fitness granularity')
    ax.legend(fontsize=8)

    # Annotate key insight
    ax.text(0.98, 0.98,
            'N=3: 11% steps (coarse but easy)\n'
            'N=10: 1% steps (dead zone)\n'
            'N=20: 0.25% steps (fine gradient)',
            transform=ax.transAxes, fontsize=8, va='top', ha='right',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

    fig.suptitle('The N=10 Puzzle: Why Medium Modulus Is Hardest',
                 fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, 'fig12_n10_puzzle')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--fig-only', action='store_true')
    args = parser.parse_args()

    if args.fig_only:
        generate_figure()
    else:
        np.random.seed(42)
        results = run_experiment(quick=args.quick)
        print("\nGenerating figure...")
        generate_figure(results)
        print("Done.")
