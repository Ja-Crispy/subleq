"""
Phase 9 B3: Curriculum Evolution

Test whether staged curriculum helps evolution (like Papailiopoulos needed
for his transformer interpreter).

Curriculum for mod-add (N=7):
  Stage 1 (gens 0-500): only test cases where a+b < N (no reduction)
  Stage 2 (gens 500-1000): cases where a+b < 2N (one reduction at most)
  Stage 3 (gens 1000+): full test suite

Compare with flat evaluation at same total compute.

Usage:
  python phase9_b3_curriculum.py
  python phase9_b3_curriculum.py --quick
  python phase9_b3_curriculum.py --fig-only

Output:
  results/phase9/b3_curriculum.json
  results/figures/fig13_curriculum.png/.pdf
"""

import argparse
import json
import os
import numpy as np
import time

from core import (make_mod_add_task, flow_through_seed, evaluate,
                  Evolver, HAS_NUMBA)

if HAS_NUMBA:
    from core import encode_test_cases, _evaluate_population_numba


def make_staged_test_cases(N):
    """Create curriculum stages for mod-add."""
    all_cases = [({0: a, 1: b}, (a + b) % N)
                 for a in range(N) for b in range(N)]

    # Need to use actual slot addresses from the task
    task = make_mod_add_task(N=N)
    A = task['slots']['A']
    B = task['slots']['B']

    stage1 = [({A: a, B: b}, (a + b) % N)
              for a in range(N) for b in range(N) if a + b < N]
    stage2 = [({A: a, B: b}, (a + b) % N)
              for a in range(N) for b in range(N) if a + b < 2 * N]
    stage3 = task['test_cases']  # full

    return [stage1, stage2, stage3], task


def run_curriculum_evolution(task, stages, stage_boundaries, seed_prog,
                              protect_head=7, pop_size=500, n_gens=5000):
    """Evolution with curriculum stages."""
    n_cells = task['n_cells']
    n_instr = task['n_instr']
    output_slot = task['output_slot']
    mem_template = task['mem_template']

    evo = Evolver(n_cells, n_instr, pop_size=pop_size, protect_head=protect_head)
    pop = evo.init_pop([seed_prog])

    best_ever = 0.0
    best_prog = None
    solved_gen = -1
    fitness_history = []

    # Pre-encode all stages for Numba
    _use_numba = HAS_NUMBA
    encoded_stages = []
    if _use_numba:
        for stage_cases in stages:
            _is, _iv, _ex = encode_test_cases(stage_cases)
            _mem = np.array(mem_template, dtype=np.int64)
            encoded_stages.append((_is, _iv, _ex, _mem))

    for gen in range(n_gens):
        # Determine current stage
        stage_idx = 0
        for i, boundary in enumerate(stage_boundaries):
            if gen >= boundary:
                stage_idx = i + 1
        stage_idx = min(stage_idx, len(stages) - 1)
        current_cases = stages[stage_idx]

        if _use_numba:
            pop_flat = pop.reshape(pop_size, -1).astype(np.int64)
            _is, _iv, _ex, _mem = encoded_stages[stage_idx]
            fitness = _evaluate_population_numba(
                pop_flat, n_cells, output_slot,
                _is, _iv, _ex, _mem, 300)
        else:
            fitness = np.array([evaluate(pop[i], n_cells, output_slot,
                                         current_cases, mem_template)
                                for i in range(pop_size)])

        bi = int(np.argmax(fitness))

        # Always evaluate best on FULL test suite for comparison
        full_fitness = evaluate(pop[bi], n_cells, output_slot,
                                 stages[-1], mem_template)
        if full_fitness > best_ever:
            best_ever = float(full_fitness)
            best_prog = pop[bi].copy()

        if gen % 50 == 0:
            fitness_history.append((gen, float(full_fitness), stage_idx))

        if best_ever >= 1.0:
            solved_gen = gen
            break

        pop = evo.step(pop, fitness)

    return best_prog, best_ever, solved_gen, fitness_history


def run_flat_evolution(task, seed_prog, protect_head=7, pop_size=500, n_gens=5000):
    """Standard evolution with full test suite (no curriculum)."""
    n_cells = task['n_cells']
    n_instr = task['n_instr']
    output_slot = task['output_slot']
    test_cases = task['test_cases']
    mem_template = task['mem_template']

    evo = Evolver(n_cells, n_instr, pop_size=pop_size, protect_head=protect_head)
    pop = evo.init_pop([seed_prog])

    best_ever = 0.0
    best_prog = None
    solved_gen = -1
    fitness_history = []

    _use_numba = HAS_NUMBA
    if _use_numba:
        _is, _iv, _ex = encode_test_cases(test_cases)
        _mem = np.array(mem_template, dtype=np.int64)

    for gen in range(n_gens):
        if _use_numba:
            pop_flat = pop.reshape(pop_size, -1).astype(np.int64)
            fitness = _evaluate_population_numba(
                pop_flat, n_cells, output_slot,
                _is, _iv, _ex, _mem, 300)
        else:
            fitness = np.array([evaluate(pop[i], n_cells, output_slot,
                                         test_cases, mem_template)
                                for i in range(pop_size)])

        bi = int(np.argmax(fitness))
        if fitness[bi] > best_ever:
            best_ever = float(fitness[bi])
            best_prog = pop[bi].copy()

        if gen % 50 == 0:
            fitness_history.append((gen, float(best_ever), -1))

        if best_ever >= 1.0:
            solved_gen = gen
            break

        pop = evo.step(pop, fitness)

    return best_prog, best_ever, solved_gen, fitness_history


def run_experiment(quick=False):
    """Run curriculum vs flat comparison."""
    N = 7
    n_seeds = 5 if quick else 10
    pop_size = 300 if quick else 500
    n_gens = 2000 if quick else 5000
    stage_boundaries = [500, 1000]

    stages, task = make_staged_test_cases(N)
    seed_prog = flow_through_seed(task['n_instr'], task['slots'])

    print(f"  N={N}, {n_seeds} seeds, pop={pop_size}, gens={n_gens}")
    print(f"  Stage sizes: {[len(s) for s in stages]} test cases")
    print(f"  Stage boundaries: gens {stage_boundaries}")

    curriculum_results = []
    flat_results = []

    for trial in range(n_seeds):
        np.random.seed(trial * 777 + 42)
        print(f"\n  Trial {trial + 1}/{n_seeds}:")

        # Curriculum
        t0 = time.time()
        _, best_fit_c, gen_c, hist_c = run_curriculum_evolution(
            task, stages, stage_boundaries, seed_prog,
            pop_size=pop_size, n_gens=n_gens)
        time_c = time.time() - t0

        # Flat (same seed)
        np.random.seed(trial * 777 + 42)
        t0 = time.time()
        _, best_fit_f, gen_f, hist_f = run_flat_evolution(
            task, seed_prog, pop_size=pop_size, n_gens=n_gens)
        time_f = time.time() - t0

        curriculum_results.append({
            'solved_gen': gen_c,
            'best_fitness': best_fit_c,
            'elapsed_s': round(time_c, 1),
            'history': hist_c,
        })
        flat_results.append({
            'solved_gen': gen_f,
            'best_fitness': best_fit_f,
            'elapsed_s': round(time_f, 1),
            'history': hist_f,
        })

        c_status = f"gen {gen_c}" if gen_c >= 0 else f"FAIL ({best_fit_c:.3f})"
        f_status = f"gen {gen_f}" if gen_f >= 0 else f"FAIL ({best_fit_f:.3f})"
        print(f"    Curriculum: {c_status}  |  Flat: {f_status}")

    # Summary
    c_solved = sum(1 for r in curriculum_results if r['solved_gen'] >= 0)
    f_solved = sum(1 for r in flat_results if r['solved_gen'] >= 0)
    c_gens = [r['solved_gen'] for r in curriculum_results if r['solved_gen'] >= 0]
    f_gens = [r['solved_gen'] for r in flat_results if r['solved_gen'] >= 0]

    results = {
        'N': N,
        'n_seeds': n_seeds,
        'pop_size': pop_size,
        'n_gens': n_gens,
        'stage_boundaries': stage_boundaries,
        'stage_sizes': [len(s) for s in stages],
        'curriculum': {
            'solved': c_solved,
            'median_gen': float(np.median(c_gens)) if c_gens else -1,
            'mean_gen': float(np.mean(c_gens)) if c_gens else -1,
            'trials': curriculum_results,
        },
        'flat': {
            'solved': f_solved,
            'median_gen': float(np.median(f_gens)) if f_gens else -1,
            'mean_gen': float(np.mean(f_gens)) if f_gens else -1,
            'trials': flat_results,
        },
    }

    print(f"\n  Summary:")
    print(f"    Curriculum: {c_solved}/{n_seeds} solved"
          f"{f', median gen {np.median(c_gens):.0f}' if c_gens else ''}")
    print(f"    Flat:       {f_solved}/{n_seeds} solved"
          f"{f', median gen {np.median(f_gens):.0f}' if f_gens else ''}")

    os.makedirs("results/phase9", exist_ok=True)
    with open("results/phase9/b3_curriculum.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved results/phase9/b3_curriculum.json")
    return results


def generate_figure(results=None):
    """Generate fig13_curriculum.png."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from visualize import COLORS, save_fig

    if results is None:
        with open("results/phase9/b3_curriculum.json") as f:
            results = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # --- Panel A: Fitness curves ---
    ax = axes[0]
    for trial in results['curriculum']['trials']:
        hist = trial['history']
        if hist:
            gens = [h[0] for h in hist]
            fits = [h[1] for h in hist]
            ax.plot(gens, fits, '-', color=COLORS['warm'], alpha=0.4, linewidth=1)

    for trial in results['flat']['trials']:
        hist = trial['history']
        if hist:
            gens = [h[0] for h in hist]
            fits = [h[1] for h in hist]
            ax.plot(gens, fits, '-', color=COLORS['subleq'], alpha=0.4, linewidth=1)

    # Stage boundaries
    for boundary in results['stage_boundaries']:
        ax.axvline(x=boundary, color='gray', linestyle='--', alpha=0.3)

    # Dummy legend
    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([0], [0], color=COLORS['warm'], lw=2, label='Curriculum'),
        Line2D([0], [0], color=COLORS['subleq'], lw=2, label='Flat'),
    ], fontsize=10)

    ax.axhline(y=1.0, color='gray', linestyle=':', alpha=0.3)
    ax.set_xlabel('Generation')
    ax.set_ylabel('Best fitness (full test suite)')
    ax.set_title('A. Fitness curves: curriculum vs flat')
    ax.set_ylim(-0.05, 1.1)

    # --- Panel B: Solve rate comparison ---
    ax = axes[1]
    c_solved = results['curriculum']['solved']
    f_solved = results['flat']['solved']
    n_seeds = results['n_seeds']

    labels = ['Curriculum', 'Flat']
    rates = [c_solved / n_seeds, f_solved / n_seeds]
    bar_colors = [COLORS['warm'], COLORS['subleq']]

    bars = ax.bar(labels, rates, color=bar_colors, alpha=0.8, width=0.4)
    for bar, rate, solved in zip(bars, rates, [c_solved, f_solved]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.03,
                f'{solved}/{n_seeds}',
                ha='center', fontsize=12, fontweight='bold')

    # Add median gen if available
    c_med = results['curriculum']['median_gen']
    f_med = results['flat']['median_gen']
    if c_med > 0:
        ax.text(0, rates[0] / 2, f'median\n{c_med:.0f} gens',
                ha='center', va='center', fontsize=9, color='white',
                fontweight='bold')
    if f_med > 0:
        ax.text(1, rates[1] / 2, f'median\n{f_med:.0f} gens',
                ha='center', va='center', fontsize=9, color='white',
                fontweight='bold')

    ax.set_ylabel('Solve rate')
    ax.set_title(f'B. Solve rate (N={results["N"]})')
    ax.set_ylim(0, 1.15)
    ax.axhline(y=1.0, color='gray', linestyle=':', alpha=0.3)

    fig.suptitle('Curriculum Evolution: Does Staged Training Help?',
                 fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, 'fig13_curriculum')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--fig-only', action='store_true')
    args = parser.parse_args()

    if args.fig_only:
        generate_figure()
    else:
        results = run_experiment(quick=args.quick)
        print("\nGenerating figure...")
        generate_figure(results)
        print("Done.")
