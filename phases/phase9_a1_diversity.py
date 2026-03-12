"""
Phase 9 A1: Program Diversity Analysis

Determines whether evolution discovers one algorithm or many across seeds.
Re-runs evolution for several N values, saving solved programs, then:
  - Computes pairwise Hamming distances
  - Clusters programs (agglomerative on Hamming distance)
  - Projects to 2D via MDS

Usage:
  python phase9_a1_diversity.py
  python phase9_a1_diversity.py --quick     # fewer seeds, one N value
  python phase9_a1_diversity.py --fig-only  # regenerate figure

Output:
  results/phase9/a1_diversity.json
  results/figures/fig8_diversity.png/.pdf
"""

import argparse
import json
import os
import numpy as np
import time

from core import (make_mod_add_task, flow_through_seed, evaluate,
                  hamming_distance, Evolver, HAS_NUMBA)

if HAS_NUMBA:
    from core import encode_test_cases, _evaluate_population_numba


def collect_solved_programs(N, n_seeds=20, pop_size=300, n_gens=5000,
                             protect_head=7, verbose=True):
    """Run evolution n_seeds times, return list of solved programs."""
    task = make_mod_add_task(N=N)
    seed_prog = flow_through_seed(task['n_instr'], task['slots'])
    n_cells = task['n_cells']
    n_instr = task['n_instr']

    evo = Evolver(n_cells, n_instr, pop_size=pop_size, protect_head=protect_head)

    _use_numba = HAS_NUMBA
    if _use_numba:
        _input_slots, _input_values, _expected = encode_test_cases(task['test_cases'])
        _mem_arr = np.array(task['mem_template'], dtype=np.int64)

    solved_programs = []
    gen_counts = []

    for trial in range(n_seeds):
        np.random.seed(trial * 100 + 7)
        pop = evo.init_pop([seed_prog])
        best_ever = 0.0
        best_prog = None
        solved = False

        for gen in range(n_gens):
            if _use_numba:
                pop_flat = pop.reshape(pop_size, -1).astype(np.int64)
                fitness = _evaluate_population_numba(
                    pop_flat, n_cells, task['output_slot'],
                    _input_slots, _input_values, _expected, _mem_arr, 300)
            else:
                fitness = np.array([evaluate(pop[i], n_cells, task['output_slot'],
                                             task['test_cases'], task['mem_template'])
                                    for i in range(pop_size)])

            bi = int(np.argmax(fitness))
            if fitness[bi] > best_ever:
                best_ever = float(fitness[bi])
                best_prog = pop[bi].copy()

            if best_ever >= 1.0:
                solved_programs.append(best_prog)
                gen_counts.append(gen)
                solved = True
                if verbose:
                    print(f"    Trial {trial+1}: SOLVED at gen {gen}")
                break

            pop = evo.step(pop, fitness)

        if not solved:
            gen_counts.append(-1)
            if verbose:
                print(f"    Trial {trial+1}: FAILED (best={best_ever:.3f})")

    return solved_programs, gen_counts


def run_experiment(N_values=None, n_seeds=20, quick=False):
    """Collect solved programs across multiple N values."""
    if N_values is None:
        N_values = [3, 5, 7, 10] if not quick else [5]

    if quick:
        n_seeds = 10
        pop_size = 300
        n_gens = 3000
    else:
        pop_size = 300
        n_gens = 5000

    all_results = {}

    for N in N_values:
        print(f"\n  N={N}:")
        t0 = time.time()
        programs, gen_counts = collect_solved_programs(
            N, n_seeds=n_seeds, pop_size=pop_size, n_gens=n_gens)
        elapsed = time.time() - t0

        # Compute pairwise Hamming distances
        n_solved = len(programs)
        if n_solved >= 2:
            dist_matrix = np.zeros((n_solved, n_solved), dtype=int)
            for i in range(n_solved):
                for j in range(i + 1, n_solved):
                    d = hamming_distance(programs[i], programs[j])
                    dist_matrix[i, j] = d
                    dist_matrix[j, i] = d

            # Count unique programs
            unique_count = len(set(tuple(p.flatten()) for p in programs))

            all_results[str(N)] = {
                'N': N,
                'n_seeds': n_seeds,
                'n_solved': n_solved,
                'n_unique': unique_count,
                'gen_counts': gen_counts,
                'programs': [p.flatten().tolist() for p in programs],
                'dist_matrix': dist_matrix.tolist(),
                'mean_hamming': float(np.mean(dist_matrix[np.triu_indices(n_solved, k=1)])),
                'max_hamming': int(np.max(dist_matrix)),
                'min_hamming_nonzero': int(np.min(dist_matrix[dist_matrix > 0])) if np.any(dist_matrix > 0) else 0,
                'elapsed_s': round(elapsed, 1),
            }
            print(f"    {n_solved}/{n_seeds} solved, {unique_count} unique")
            print(f"    Mean Hamming: {all_results[str(N)]['mean_hamming']:.1f}, "
                  f"Max: {all_results[str(N)]['max_hamming']}")
        else:
            all_results[str(N)] = {
                'N': N, 'n_seeds': n_seeds, 'n_solved': n_solved,
                'gen_counts': gen_counts, 'elapsed_s': round(elapsed, 1),
            }
            print(f"    Only {n_solved} solved — skipping distance analysis")

    os.makedirs("results/phase9", exist_ok=True)
    with open("results/phase9/a1_diversity.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Saved results/phase9/a1_diversity.json")

    return all_results


def generate_figure(results=None):
    """Generate fig8_diversity.png."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.cluster.hierarchy import dendrogram, linkage
    from scipy.spatial.distance import squareform
    from sklearn.manifold import MDS
    from visualize import COLORS, save_fig

    if results is None:
        with open("results/phase9/a1_diversity.json") as f:
            results = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))

    # --- Panel A: Hamming distance heatmap with dendrogram for N=5 ---
    ax = axes[0]
    key = '5' if '5' in results else list(results.keys())[0]
    data = results[key]

    if 'dist_matrix' in data and data['n_solved'] >= 3:
        dist = np.array(data['dist_matrix'])
        n = dist.shape[0]

        # Agglomerative clustering
        condensed = squareform(dist)
        Z = linkage(condensed, method='average')

        # Reorder by dendrogram leaves
        from scipy.cluster.hierarchy import leaves_list
        order = leaves_list(Z)
        dist_ordered = dist[np.ix_(order, order)]

        im = ax.imshow(dist_ordered, cmap='YlOrRd_r', aspect='equal',
                       interpolation='nearest')
        ax.set_xlabel('Program index (clustered)')
        ax.set_ylabel('Program index (clustered)')
        ax.set_title(f'A. Pairwise Hamming distance (N={key})')
        fig.colorbar(im, ax=ax, label='Hamming distance', shrink=0.85)

        ax.text(0.02, 0.98, f'{data["n_solved"]} programs\n'
                f'{data["n_unique"]} unique\n'
                f'mean dist={data["mean_hamming"]:.1f}',
                transform=ax.transAxes, fontsize=8, va='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    else:
        ax.text(0.5, 0.5, f'N={key}: {data.get("n_solved", 0)} solved\n(need >=3)',
                transform=ax.transAxes, ha='center', va='center', fontsize=12)
        ax.set_title(f'A. Pairwise Hamming (N={key})')

    # --- Panel B: Violin plot of distances across N values ---
    ax = axes[1]
    violin_data = []
    violin_labels = []

    for k in sorted(results.keys(), key=int):
        d = results[k]
        if 'dist_matrix' in d and d['n_solved'] >= 2:
            dm = np.array(d['dist_matrix'])
            upper = dm[np.triu_indices(dm.shape[0], k=1)]
            violin_data.append(upper)
            violin_labels.append(f'N={k}')

    if violin_data:
        parts = ax.violinplot(violin_data, positions=range(len(violin_data)),
                              showmeans=True, showmedians=True)
        for pc in parts['bodies']:
            pc.set_facecolor(COLORS['subleq'])
            pc.set_alpha(0.6)
        ax.set_xticks(range(len(violin_data)))
        ax.set_xticklabels(violin_labels)
        ax.set_ylabel('Pairwise Hamming distance')
        ax.set_title('B. Distance distribution by N')

        # Reference lines
        n_mutable = (14 - 7) * 3  # 21 mutable values
        ax.axhline(y=n_mutable, color='gray', linestyle=':', alpha=0.4)
        ax.text(len(violin_data) - 0.5, n_mutable + 0.5,
                f'max mutable={n_mutable}', fontsize=8, color='gray', ha='right')
    else:
        ax.text(0.5, 0.5, 'Insufficient data', transform=ax.transAxes,
                ha='center', va='center')
        ax.set_title('B. Distance distribution by N')

    # --- Panel C: MDS 2D projection ---
    ax = axes[2]
    # Combine all programs across N values, color by N
    all_programs = []
    all_N_labels = []
    cmap_values = []

    N_list = sorted([int(k) for k in results.keys()])
    for ki, k in enumerate(N_list):
        d = results[str(k)]
        if 'programs' in d:
            for prog in d['programs']:
                all_programs.append(prog)
                all_N_labels.append(k)
                cmap_values.append(ki)

    if len(all_programs) >= 4:
        # Compute Hamming distance matrix
        n_prog = len(all_programs)
        full_dist = np.zeros((n_prog, n_prog), dtype=int)
        for i in range(n_prog):
            for j in range(i + 1, n_prog):
                pi = np.array(all_programs[i], dtype=np.int32)
                pj = np.array(all_programs[j], dtype=np.int32)
                d = int(np.sum(pi != pj))
                full_dist[i, j] = d
                full_dist[j, i] = d

        mds = MDS(n_components=2, dissimilarity='precomputed', random_state=42,
                  normalized_stress='auto')
        coords = mds.fit_transform(full_dist)

        scatter = ax.scatter(coords[:, 0], coords[:, 1], c=cmap_values,
                             cmap='tab10', s=40, alpha=0.7, edgecolors='white',
                             linewidth=0.5)

        # Legend
        unique_N = sorted(set(all_N_labels))
        for ki, n_val in enumerate(unique_N):
            mask = [nl == n_val for nl in all_N_labels]
            ax.scatter([], [], c=[plt.cm.tab10(ki / max(len(unique_N) - 1, 1))],
                       s=40, label=f'N={n_val}')
        ax.legend(loc='best', fontsize=8, framealpha=0.9)
        ax.set_xlabel('MDS dimension 1')
        ax.set_ylabel('MDS dimension 2')
        ax.set_title('C. Program space (MDS projection)')
    else:
        ax.text(0.5, 0.5, 'Insufficient programs', transform=ax.transAxes,
                ha='center', va='center')
        ax.set_title('C. Program space (MDS)')

    fig.suptitle('Program Diversity: Many Algorithms or Convergent Evolution?',
                 fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, 'fig8_diversity')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Program diversity analysis')
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--fig-only', action='store_true')
    args = parser.parse_args()

    if args.fig_only:
        print("Regenerating figure from saved data...")
        generate_figure()
    else:
        print("Running program diversity analysis...")
        if args.quick:
            results = run_experiment(quick=True)
        else:
            results = run_experiment()
        print("\nGenerating figure...")
        generate_figure(results)
        print("Done.")
