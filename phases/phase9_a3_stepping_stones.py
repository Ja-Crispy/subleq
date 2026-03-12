"""
Phase 9 A3: Evolutionary Stepping Stones

Visualize how evolution navigates program space during successful runs.
Saves the best program every 10 generations, then analyzes:
  - Fitness trajectory (punctuated equilibrium)
  - Hamming distance from start over time
  - Which instruction slots change (heatmap)
  - Identification of "jump" events

Usage:
  python phase9_a3_stepping_stones.py
  python phase9_a3_stepping_stones.py --quick     # 3 seeds, 2000 gens
  python phase9_a3_stepping_stones.py --fig-only  # regenerate figure

Output:
  results/phase9/a3_stepping_stones.json
  results/figures/fig10_stepping_stones.png/.pdf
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


def run_evolution_with_checkpoints(task, seed_prog, protect_head=7,
                                    pop_size=500, n_gens=5000,
                                    checkpoint_every=10, verbose=True):
    """
    Run evolution saving best program every `checkpoint_every` generations.

    Returns:
      checkpoints: list of (gen, fitness, program_flat)
      solved_gen: int (-1 if not solved)
    """
    n_cells = task['n_cells']
    n_instr = task['n_instr']
    output_slot = task['output_slot']
    test_cases = task['test_cases']
    mem_template = task['mem_template']

    evo = Evolver(n_cells, n_instr, pop_size=pop_size,
                  protect_head=protect_head)
    pop = evo.init_pop([seed_prog])

    checkpoints = []
    best_ever = 0.0
    best_prog = None
    solved_gen = -1

    _use_numba = HAS_NUMBA
    if _use_numba:
        _input_slots, _input_values, _expected = encode_test_cases(test_cases)
        _mem_arr = np.array(mem_template, dtype=np.int64)

    for gen in range(n_gens):
        if _use_numba:
            pop_flat = pop.reshape(pop_size, -1).astype(np.int64)
            fitness = _evaluate_population_numba(
                pop_flat, n_cells, output_slot,
                _input_slots, _input_values, _expected,
                _mem_arr, 300)
        else:
            fitness = np.array([evaluate(pop[i], n_cells, output_slot,
                                         test_cases, mem_template)
                                for i in range(pop_size)])

        bi = int(np.argmax(fitness))
        if fitness[bi] > best_ever:
            best_ever = float(fitness[bi])
            best_prog = pop[bi].copy()

        # Save checkpoint
        if gen % checkpoint_every == 0 or fitness[bi] >= 1.0:
            checkpoints.append((gen, float(best_ever), best_prog.flatten().tolist()))

        if best_ever >= 1.0:
            solved_gen = gen
            if verbose:
                print(f"    SOLVED at gen {gen}")
            break

        pop = evo.step(pop, fitness)

    return checkpoints, solved_gen


def run_experiment(n_seeds=5, pop_size=500, n_gens=5000, checkpoint_every=10):
    """Run evolution with checkpoints for multiple seeds."""
    task = make_mod_add_task(N=5)
    seed_prog = flow_through_seed(task['n_instr'], task['slots'])

    all_trajectories = []
    n_solved = 0

    for trial in range(n_seeds):
        np.random.seed(trial * 1000 + 42)
        print(f"  Trial {trial + 1}/{n_seeds}...")
        t0 = time.time()

        checkpoints, solved_gen = run_evolution_with_checkpoints(
            task, seed_prog, protect_head=7,
            pop_size=pop_size, n_gens=n_gens,
            checkpoint_every=checkpoint_every)

        elapsed = time.time() - t0
        if solved_gen >= 0:
            n_solved += 1

        # Compute Hamming distances from start
        n_instr = task['n_instr']
        start_flat = seed_prog.flatten()
        hamming_from_start = []
        hamming_consecutive = []
        prev_prog = None

        for gen, fit, prog_flat in checkpoints:
            prog_arr = np.array(prog_flat, dtype=np.int32).reshape(n_instr, 3)
            h_start = hamming_distance(seed_prog, prog_arr)
            hamming_from_start.append(h_start)
            if prev_prog is not None:
                h_consec = hamming_distance(prev_prog, prog_arr)
                hamming_consecutive.append(h_consec)
            else:
                hamming_consecutive.append(0)
            prev_prog = prog_arr

        # Identify jumps (consecutive Hamming distance >= 3)
        jumps = []
        for idx, (gen, fit, _) in enumerate(checkpoints):
            if hamming_consecutive[idx] >= 3:
                jumps.append({'gen': gen, 'fitness': fit,
                              'hamming_jump': hamming_consecutive[idx]})

        trajectory = {
            'trial': trial,
            'solved_gen': solved_gen,
            'n_checkpoints': len(checkpoints),
            'gens': [c[0] for c in checkpoints],
            'fitnesses': [c[1] for c in checkpoints],
            'programs': [c[2] for c in checkpoints],
            'hamming_from_start': hamming_from_start,
            'hamming_consecutive': hamming_consecutive,
            'jumps': jumps,
            'elapsed_s': round(elapsed, 1),
        }
        all_trajectories.append(trajectory)
        print(f"    {'SOLVED' if solved_gen >= 0 else 'FAILED'} "
              f"({elapsed:.1f}s, {len(jumps)} jumps)")

    results = {
        'N': 5,
        'n_seeds': n_seeds,
        'n_solved': n_solved,
        'pop_size': pop_size,
        'n_gens': n_gens,
        'checkpoint_every': checkpoint_every,
        'protect_head': 7,
        'n_instr': task['n_instr'],
        'trajectories': all_trajectories,
    }

    os.makedirs("results/phase9", exist_ok=True)
    # Save without program arrays (too large) — keep them in a separate key
    results_slim = {k: v for k, v in results.items() if k != 'trajectories'}
    results_slim['trajectories'] = []
    for t in all_trajectories:
        t_slim = {k: v for k, v in t.items() if k != 'programs'}
        results_slim['trajectories'].append(t_slim)

    with open("results/phase9/a3_stepping_stones.json", "w") as f:
        json.dump(results_slim, f, indent=2)
    print(f"\n  Saved results/phase9/a3_stepping_stones.json")
    print(f"  Solved: {n_solved}/{n_seeds}")

    return results


def generate_figure(results=None):
    """Generate fig10_stepping_stones.png."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from visualize import COLORS, save_fig

    if results is None:
        with open("results/phase9/a3_stepping_stones.json") as f:
            results = json.load(f)

    trajectories = results['trajectories']
    n_instr = results['n_instr']
    protect_head = results['protect_head']

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # --- Panel A: Fitness trajectories with jump markers ---
    ax = axes[0]
    for t in trajectories:
        color = COLORS['solved'] if t['solved_gen'] >= 0 else COLORS['failed']
        alpha = 0.8 if t['solved_gen'] >= 0 else 0.4
        ax.plot(t['gens'], t['fitnesses'], '-', color=color,
                alpha=alpha, linewidth=1.2)
        # Mark jumps
        for j in t.get('jumps', []):
            ax.plot(j['gen'], j['fitness'], 'rv', markersize=5,
                    alpha=0.6, zorder=5)

    ax.axhline(y=1.0, color='gray', linestyle=':', alpha=0.3)
    ax.set_xlabel('Generation')
    ax.set_ylabel('Best fitness')
    ax.set_title('A. Fitness trajectories')
    ax.set_ylim(-0.05, 1.1)

    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color=COLORS['solved'], lw=1.5, label='Solved'),
        Line2D([0], [0], color=COLORS['failed'], lw=1.5, alpha=0.5, label='Failed'),
        Line2D([0], [0], marker='v', color='red', lw=0, markersize=6, label='Jump event'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=9)

    # --- Panel B: Hamming distance from start ---
    ax = axes[1]
    for t in trajectories:
        color = COLORS['solved'] if t['solved_gen'] >= 0 else COLORS['failed']
        alpha = 0.8 if t['solved_gen'] >= 0 else 0.4
        ax.plot(t['gens'], t['hamming_from_start'], '-', color=color,
                alpha=alpha, linewidth=1.2)

    ax.set_xlabel('Generation')
    ax.set_ylabel('Hamming distance from seed')
    ax.set_title('B. Drift from starting program')
    ax.axhline(y=0, color='gray', linestyle=':', alpha=0.3)

    # --- Panel C: Program heatmap for first solved trajectory ---
    ax = axes[2]
    solved_trajs = [t for t in trajectories if t['solved_gen'] >= 0]

    if solved_trajs and 'programs' in solved_trajs[0]:
        traj = solved_trajs[0]
        programs = traj['programs']
        gens = traj['gens']

        # Build heatmap: rows = 42 values, columns = checkpoints
        n_checkpoints = len(programs)
        heatmap = np.zeros((n_instr * 3, n_checkpoints))
        for ci, prog_flat in enumerate(programs):
            for vi in range(n_instr * 3):
                heatmap[vi, ci] = prog_flat[vi]

        im = ax.imshow(heatmap, aspect='auto', cmap='viridis',
                       interpolation='nearest')
        ax.axhline(y=protect_head * 3 - 0.5, color='white',
                   linewidth=2, linestyle='--')
        ax.text(n_checkpoints * 0.02, protect_head * 3 - 2,
                'protected head', fontsize=8, color='white', style='italic')

        # X-axis: generation labels (sparse)
        n_labels = min(10, n_checkpoints)
        label_indices = np.linspace(0, n_checkpoints - 1, n_labels, dtype=int)
        ax.set_xticks(label_indices)
        ax.set_xticklabels([str(gens[i]) for i in label_indices],
                           fontsize=8, rotation=45)

        ax.set_xlabel('Generation')
        ax.set_ylabel('Program value index')
        ax.set_title(f'C. Program evolution (trial {traj["trial"]})')
        fig.colorbar(im, ax=ax, label='Value', shrink=0.85)
    else:
        # Fallback: consecutive Hamming distance distribution
        all_consec = []
        for t in trajectories:
            all_consec.extend([h for h in t['hamming_consecutive'] if h > 0])
        if all_consec:
            ax.hist(all_consec, bins=range(0, max(all_consec) + 2),
                    color=COLORS['subleq'], alpha=0.7, edgecolor='white')
            ax.set_xlabel('Consecutive Hamming distance')
            ax.set_ylabel('Count')
            ax.set_title('C. Step size distribution')
        else:
            ax.text(0.5, 0.5, 'No data', transform=ax.transAxes,
                    ha='center', va='center')

    fig.suptitle('Evolutionary Stepping Stones: Punctuated Equilibrium in Program Space',
                 fontsize=13, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, 'fig10_stepping_stones')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Evolutionary stepping stones')
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--fig-only', action='store_true')
    args = parser.parse_args()

    if args.fig_only:
        print("Regenerating figure from saved data...")
        generate_figure()
    else:
        if args.quick:
            results = run_experiment(n_seeds=3, pop_size=300, n_gens=2000,
                                     checkpoint_every=10)
        else:
            results = run_experiment(n_seeds=5, pop_size=500, n_gens=5000,
                                     checkpoint_every=10)
        print("\nGenerating figure...")
        generate_figure(results)
        print("Done.")
