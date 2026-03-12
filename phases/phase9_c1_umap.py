"""
Phase 9 C1: UMAP Landscape Visualization

Visualize the solution manifold (or lack thereof) in program space.
Sample random programs + neutral walk programs, compute Hamming distances,
project with UMAP, color by fitness.

Usage:
  python phase9_c1_umap.py
  python phase9_c1_umap.py --quick
  python phase9_c1_umap.py --fig-only

Output:
  results/phase9/c1_umap.json
  results/figures/fig14_landscape_umap.png/.pdf
"""

import argparse
import json
import os
import numpy as np
import time

from core import (make_mod_add_task, known_mod_add_solution, evaluate,
                  flow_through_seed)

try:
    from umap import UMAP
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

try:
    from sklearn.manifold import MDS
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


def sample_random_programs(task, n_samples=5000):
    """Sample random programs and evaluate fitness."""
    n_instr = task['n_instr']
    n_cells = task['n_cells']
    c_vals = [-1] + list(range(0, n_instr * 3 + 3, 3))
    seed = flow_through_seed(n_instr, task['slots'])

    programs = []
    fitnesses = []
    for _ in range(n_samples):
        p = seed.copy()
        # Randomize mutable region (instructions 7+)
        for ii in range(7, n_instr):
            p[ii, 0] = np.random.randint(0, n_cells)
            p[ii, 1] = np.random.randint(0, n_cells)
            p[ii, 2] = c_vals[np.random.randint(0, len(c_vals))]
        f = evaluate(p, n_cells, task['output_slot'],
                     task['test_cases'], task['mem_template'])
        programs.append(p.flatten().tolist())
        fitnesses.append(float(f))

    return programs, fitnesses


def neutral_walk_programs(task, n_walks=20, n_steps=100):
    """Programs from neutral walks starting at the known solution."""
    prog = known_mod_add_solution(task['n_instr'], task['slots'])
    n_cells = task['n_cells']
    n_instr = task['n_instr']
    c_vals = [-1] + list(range(0, n_instr * 3 + 3, 3))

    programs = [prog.flatten().tolist()]
    fitnesses = [1.0]

    for _ in range(n_walks):
        p = prog.copy()
        for _ in range(n_steps):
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

            # Save every 10 steps
            if (_ + 1) % 10 == 0:
                f_curr = evaluate(p, n_cells, task['output_slot'],
                                  task['test_cases'], task['mem_template'])
                programs.append(p.flatten().tolist())
                fitnesses.append(float(f_curr))

    return programs, fitnesses


def near_solution_programs(task, n_samples=2000):
    """Programs near the known solution (1-5 mutations)."""
    prog = known_mod_add_solution(task['n_instr'], task['slots'])
    n_cells = task['n_cells']
    n_instr = task['n_instr']
    c_vals = [-1] + list(range(0, n_instr * 3 + 3, 3))

    programs = []
    fitnesses = []

    for _ in range(n_samples):
        p = prog.copy()
        k = np.random.randint(1, 6)
        for _ in range(k):
            ii = np.random.randint(7, n_instr)
            fi = np.random.randint(0, 3)
            if fi < 2:
                p[ii, fi] = np.random.randint(0, n_cells)
            else:
                p[ii, fi] = c_vals[np.random.randint(0, len(c_vals))]
        f = evaluate(p, n_cells, task['output_slot'],
                     task['test_cases'], task['mem_template'])
        programs.append(p.flatten().tolist())
        fitnesses.append(float(f))

    return programs, fitnesses


def compute_hamming_subsample(programs, max_size=5000):
    """Compute Hamming distance matrix (subsample if too large)."""
    arr = np.array(programs)
    n = len(arr)
    if n > max_size:
        idx = np.random.choice(n, max_size, replace=False)
        arr = arr[idx]
        n = max_size
    else:
        idx = np.arange(n)

    # Only compare mutable region (instructions 7+, so indices 21+)
    mutable = arr[:, 21:]
    dist = np.zeros((n, n), dtype=np.int32)
    for i in range(n):
        for j in range(i + 1, n):
            d = int(np.sum(mutable[i] != mutable[j]))
            dist[i, j] = d
            dist[j, i] = d

    return dist, idx


def run_experiment(quick=False):
    """Run UMAP landscape visualization."""
    N = 5
    n_random = 2000 if quick else 10000
    n_near = 500 if quick else 2000
    n_walks = 5 if quick else 20
    n_walk_steps = 50 if quick else 100

    task = make_mod_add_task(N=N)
    print(f"  N={N}")

    # Sample programs from different regions
    print(f"  Sampling {n_random} random programs...")
    t0 = time.time()
    rand_progs, rand_fits = sample_random_programs(task, n_random)
    print(f"    Done ({time.time()-t0:.1f}s)")

    print(f"  Neutral walk programs ({n_walks} walks, {n_walk_steps} steps)...")
    t0 = time.time()
    walk_progs, walk_fits = neutral_walk_programs(task, n_walks, n_walk_steps)
    print(f"    {len(walk_progs)} programs ({time.time()-t0:.1f}s)")

    print(f"  Near-solution programs ({n_near})...")
    t0 = time.time()
    near_progs, near_fits = near_solution_programs(task, n_near)
    print(f"    Done ({time.time()-t0:.1f}s)")

    # Combine all programs
    all_progs = rand_progs + walk_progs + near_progs
    all_fits = rand_fits + walk_fits + near_fits
    labels = (['random'] * len(rand_progs) +
              ['neutral_walk'] * len(walk_progs) +
              ['near_solution'] * len(near_progs))

    print(f"\n  Total: {len(all_progs)} programs")
    print(f"  Fitness distribution:")
    print(f"    Perfect (1.0): {sum(1 for f in all_fits if f >= 1.0)}")
    print(f"    Partial (0<f<1): {sum(1 for f in all_fits if 0 < f < 1.0)}")
    print(f"    Zero: {sum(1 for f in all_fits if f == 0)}")

    # Compute Hamming distance matrix
    max_embed = 3000 if quick else 5000
    print(f"\n  Computing Hamming distances (subsample to {max_embed})...")
    t0 = time.time()
    dist_matrix, subset_idx = compute_hamming_subsample(all_progs, max_embed)
    print(f"    Done ({time.time()-t0:.1f}s)")

    subset_fits = [all_fits[i] for i in subset_idx]
    subset_labels = [labels[i] for i in subset_idx]

    # Dimensionality reduction
    coords = None
    method = None

    if HAS_UMAP:
        print(f"  Running UMAP...")
        t0 = time.time()
        reducer = UMAP(metric='precomputed', n_components=2,
                       n_neighbors=15, min_dist=0.1, random_state=42)
        coords = reducer.fit_transform(dist_matrix.astype(float))
        method = 'UMAP'
        print(f"    Done ({time.time()-t0:.1f}s)")
    elif HAS_SKLEARN:
        print(f"  UMAP not available, using MDS...")
        t0 = time.time()
        mds = MDS(n_components=2, dissimilarity='precomputed', random_state=42,
                  n_init=1, max_iter=300)
        coords = mds.fit_transform(dist_matrix.astype(float))
        method = 'MDS'
        print(f"    Done ({time.time()-t0:.1f}s)")
    else:
        print("  WARNING: Neither umap-learn nor sklearn available!")
        method = 'none'

    results = {
        'N': N,
        'n_random': n_random,
        'n_near': n_near,
        'n_walks': n_walks,
        'n_walk_steps': n_walk_steps,
        'total_programs': len(all_progs),
        'subset_size': len(subset_fits),
        'method': method,
        'n_perfect': sum(1 for f in all_fits if f >= 1.0),
        'n_partial': sum(1 for f in all_fits if 0 < f < 1.0),
        'n_zero': sum(1 for f in all_fits if f == 0),
        'coords': coords.tolist() if coords is not None else None,
        'fitnesses': subset_fits,
        'labels': subset_labels,
    }

    os.makedirs("results/phase9", exist_ok=True)
    with open("results/phase9/c1_umap.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved results/phase9/c1_umap.json")
    return results


def generate_figure(results=None):
    """Generate fig14_landscape_umap.png."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from visualize import COLORS, save_fig

    if results is None:
        with open("results/phase9/c1_umap.json") as f:
            results = json.load(f)

    if results['coords'] is None:
        print("  No coordinates available, skipping figure.")
        return

    coords = np.array(results['coords'])
    fits = np.array(results['fitnesses'])
    labels = results['labels']

    fig = plt.figure(figsize=(14, 6))

    # --- Main panel: UMAP/MDS scatter ---
    ax1 = fig.add_axes([0.05, 0.1, 0.55, 0.8])

    # Sort by fitness so high-fitness points are on top
    order = np.argsort(fits)
    coords_sorted = coords[order]
    fits_sorted = fits[order]

    # Use custom colormap
    scatter = ax1.scatter(coords_sorted[:, 0], coords_sorted[:, 1],
                          c=fits_sorted, cmap='inferno',
                          s=3, alpha=0.5, rasterized=True)

    # Overlay perfect-fitness points
    perfect_mask = fits >= 1.0
    if np.any(perfect_mask):
        ax1.scatter(coords[perfect_mask, 0], coords[perfect_mask, 1],
                    c='lime', s=20, marker='*', alpha=0.9, zorder=10,
                    label=f'Perfect (n={int(np.sum(perfect_mask))})')
        ax1.legend(fontsize=9, loc='upper right')

    cbar = plt.colorbar(scatter, ax=ax1, shrink=0.8)
    cbar.set_label('Fitness', fontsize=10)

    method = results['method']
    ax1.set_xlabel(f'{method} dimension 1')
    ax1.set_ylabel(f'{method} dimension 2')
    ax1.set_title(f'Program Space Landscape (N={results["N"]}, '
                  f'{results["subset_size"]} programs)')

    # --- Side panel: Fitness histogram ---
    ax2 = fig.add_axes([0.68, 0.1, 0.28, 0.8])

    all_fits = results['fitnesses']
    bins = np.linspace(0, 1, 51)
    ax2.hist(all_fits, bins=bins, color=COLORS['subleq'],
             alpha=0.7, edgecolor='black', linewidth=0.3)
    ax2.set_xlabel('Fitness')
    ax2.set_ylabel('Count')
    ax2.set_title('Fitness Distribution')
    ax2.set_yscale('log')

    # Annotate zero mass
    n_zero = sum(1 for f in all_fits if f == 0)
    n_perfect = sum(1 for f in all_fits if f >= 1.0)
    total = len(all_fits)
    ax2.text(0.95, 0.95,
             f'Zero: {n_zero}/{total} ({100*n_zero/total:.1f}%)\n'
             f'Perfect: {n_perfect}/{total} ({100*n_perfect/total:.2f}%)',
             transform=ax2.transAxes, fontsize=9, va='top', ha='right',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

    fig.suptitle('The Thin Manifold: Solution Space in SUBLEQ Program Space',
                 fontsize=14, fontweight='bold', y=0.98)
    save_fig(fig, 'fig14_landscape_umap')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--fig-only', action='store_true')
    args = parser.parse_args()

    if args.fig_only:
        generate_figure()
    else:
        np.random.seed(42)
        print("Running C1: UMAP Landscape Visualization...")
        results = run_experiment(quick=args.quick)
        print("\nGenerating figure...")
        generate_figure(results)
        print("Done.")
