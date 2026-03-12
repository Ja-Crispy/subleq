"""
Phase 9 C3: Genetic Code Robustness — Gray Code Encoding Comparison

Does the encoding matter? Standard binary mutations can flip a high bit
turning address 3 into address 35 (catastrophic). Gray code ensures
single-bit flips produce numerically adjacent values.

If Gray code improves searchability, representation geometry is partially
a design choice — the strongest version of our thesis.

Usage:
  python phase9_c3_encoding.py
  python phase9_c3_encoding.py --quick
  python phase9_c3_encoding.py --fig-only

Output:
  results/phase9/c3_encoding.json
  results/figures/fig16_encoding.png/.pdf
"""

import argparse
import json
import os
import numpy as np
import time

from core import (make_mod_add_task, known_mod_add_solution, evaluate,
                  flow_through_seed, Evolver, HAS_NUMBA)

if HAS_NUMBA:
    from core import encode_test_cases, _evaluate_population_numba


# ============================================================
# GRAY CODE UTILITIES
# ============================================================

def to_gray(n):
    """Convert integer to Gray code."""
    return n ^ (n >> 1)

def from_gray(g):
    """Convert Gray code to integer."""
    n = g
    mask = n >> 1
    while mask:
        n ^= mask
        mask >>= 1
    return n

def n_bits_needed(max_val):
    """Number of bits to represent 0..max_val."""
    if max_val <= 0:
        return 1
    return max_val.bit_length()

def gray_mutate_single(prog, n_cells, n_instr, c_vals, protect_head=7):
    """Single Gray-code bit-flip mutation.

    Instead of replacing a value with a random one, flip one random bit
    in the Gray code representation. This ensures the new value is
    numerically adjacent to the old value (1-bit Hamming distance in Gray space).
    """
    p = prog.copy()
    ii = np.random.randint(protect_head, n_instr)
    fi = np.random.randint(0, 3)

    if fi < 2:  # address field
        old_val = int(p[ii, fi])
        n_bits = n_bits_needed(n_cells - 1)
        gray_val = to_gray(max(0, min(old_val, n_cells - 1)))
        bit = np.random.randint(0, n_bits)
        new_gray = gray_val ^ (1 << bit)
        new_val = from_gray(new_gray)
        # Clamp to valid range
        new_val = max(0, min(new_val, n_cells - 1))
        p[ii, fi] = new_val
    else:  # branch target
        old_val = int(p[ii, fi])
        # Find old_val's index in c_vals
        if old_val in c_vals:
            idx = c_vals.index(old_val)
        else:
            idx = np.random.randint(0, len(c_vals))
        n_bits = n_bits_needed(len(c_vals) - 1)
        gray_idx = to_gray(idx)
        bit = np.random.randint(0, n_bits)
        new_gray = gray_idx ^ (1 << bit)
        new_idx = from_gray(new_gray)
        new_idx = max(0, min(new_idx, len(c_vals) - 1))
        p[ii, fi] = c_vals[new_idx]

    return p


def standard_mutate_single(prog, n_cells, n_instr, c_vals, protect_head=7):
    """Standard uniform random mutation (matches core.py behavior)."""
    p = prog.copy()
    ii = np.random.randint(protect_head, n_instr)
    fi = np.random.randint(0, 3)
    if fi < 2:
        p[ii, fi] = np.random.randint(0, n_cells)
    else:
        p[ii, fi] = c_vals[np.random.randint(0, len(c_vals))]
    return p


# ============================================================
# DAMAGE CURVES
# ============================================================

def damage_curve(N, mutate_fn, n_mutations_range=None, n_samples=500):
    """k-mutation damage curve using specified mutation function."""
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
                p = mutate_fn(p, n_cells, n_instr, c_vals)
            f = evaluate(p, n_cells, task['output_slot'],
                         task['test_cases'], task['mem_template'])
            fitnesses.append(f)
        results[k] = {
            'mean': float(np.mean(fitnesses)),
            'std': float(np.std(fitnesses)),
            'frac_perfect': float(np.mean([f >= 1.0 for f in fitnesses])),
        }
    return results


# ============================================================
# EVOLUTION WITH GRAY CODE MUTATIONS
# ============================================================

class GrayEvolver:
    """Evolution using Gray code bit-flip mutations."""

    def __init__(self, n_cells, n_instr, c_vals, pop_size=500,
                 protect_head=7, tournament_k=3, crossover_rate=0.3,
                 elite_frac=0.02):
        self.n_cells = n_cells
        self.n_instr = n_instr
        self.c_vals = c_vals
        self.pop_size = pop_size
        self.protect_head = protect_head
        self.tournament_k = tournament_k
        self.crossover_rate = crossover_rate
        self.n_elite = max(1, int(elite_frac * pop_size))

    def init_pop(self, seeds):
        """Initialize population from seed programs."""
        pop = np.zeros((self.pop_size, self.n_instr, 3), dtype=np.int32)
        for i in range(self.pop_size):
            pop[i] = seeds[i % len(seeds)].copy()
        return pop

    def step(self, pop, fitness):
        """One generation: selection, crossover, Gray code mutation."""
        new_pop = np.zeros_like(pop)
        elite_idx = np.argsort(fitness)[-self.n_elite:]
        for i, ei in enumerate(elite_idx):
            new_pop[i] = pop[ei].copy()

        for i in range(self.n_elite, self.pop_size):
            # Tournament selection
            candidates = np.random.randint(0, self.pop_size, self.tournament_k)
            parent = pop[candidates[np.argmax(fitness[candidates])]].copy()

            # Crossover
            if np.random.random() < self.crossover_rate:
                candidates2 = np.random.randint(0, self.pop_size, self.tournament_k)
                parent2 = pop[candidates2[np.argmax(fitness[candidates2])]]
                pt = np.random.randint(self.protect_head, self.n_instr)
                parent[pt:] = parent2[pt:]

            # Gray code mutation (1-3 mutations)
            n_muts = np.random.randint(1, 4)
            for _ in range(n_muts):
                parent = gray_mutate_single(parent, self.n_cells, self.n_instr,
                                            self.c_vals, self.protect_head)
            new_pop[i] = parent

        return new_pop


def _eval_pop(pop, n_cells, output_slot, test_cases, mem_template, pop_size,
              _use_numba, _encoded):
    """Evaluate population using Numba if available."""
    if _use_numba:
        pop_flat = pop.reshape(pop_size, -1).astype(np.int64)
        _is, _iv, _ex, _mem = _encoded
        return _evaluate_population_numba(pop_flat, n_cells, output_slot,
                                          _is, _iv, _ex, _mem, 300)
    return np.array([evaluate(pop[i], n_cells, output_slot,
                              test_cases, mem_template)
                     for i in range(pop_size)])


def run_evolution_gray(task, seed_prog, pop_size=500, n_gens=5000, protect_head=7):
    """Run evolution with Gray code mutations."""
    n_cells = task['n_cells']
    n_instr = task['n_instr']
    output_slot = task['output_slot']
    test_cases = task['test_cases']
    mem_template = task['mem_template']
    c_vals = [-1] + list(range(0, n_instr * 3 + 3, 3))

    _use_numba = HAS_NUMBA
    _encoded = None
    if _use_numba:
        _is, _iv, _ex = encode_test_cases(test_cases)
        _mem = np.array(mem_template, dtype=np.int64)
        _encoded = (_is, _iv, _ex, _mem)

    evo = GrayEvolver(n_cells, n_instr, c_vals, pop_size=pop_size,
                      protect_head=protect_head)
    pop = evo.init_pop([seed_prog])

    best_ever = 0.0
    best_prog = None
    solved_gen = -1

    for gen in range(n_gens):
        fitness = _eval_pop(pop, n_cells, output_slot, test_cases,
                            mem_template, pop_size, _use_numba, _encoded)
        bi = int(np.argmax(fitness))
        if fitness[bi] > best_ever:
            best_ever = float(fitness[bi])
            best_prog = pop[bi].copy()

        if best_ever >= 1.0:
            solved_gen = gen
            break

        pop = evo.step(pop, fitness)

    return best_prog, best_ever, solved_gen


def run_evolution_standard(task, seed_prog, pop_size=500, n_gens=5000, protect_head=7):
    """Run evolution with standard mutations (for fair comparison)."""
    n_cells = task['n_cells']
    output_slot = task['output_slot']
    test_cases = task['test_cases']
    mem_template = task['mem_template']

    _use_numba = HAS_NUMBA
    _encoded = None
    if _use_numba:
        _is, _iv, _ex = encode_test_cases(test_cases)
        _mem = np.array(mem_template, dtype=np.int64)
        _encoded = (_is, _iv, _ex, _mem)

    evo = Evolver(n_cells, task['n_instr'], pop_size=pop_size,
                  protect_head=protect_head)
    pop = evo.init_pop([seed_prog])

    best_ever = 0.0
    best_prog = None
    solved_gen = -1

    for gen in range(n_gens):
        fitness = _eval_pop(pop, n_cells, output_slot, test_cases,
                            mem_template, pop_size, _use_numba, _encoded)
        bi = int(np.argmax(fitness))
        if fitness[bi] > best_ever:
            best_ever = float(fitness[bi])
            best_prog = pop[bi].copy()

        if best_ever >= 1.0:
            solved_gen = gen
            break

        pop = evo.step(pop, fitness)

    return best_prog, best_ever, solved_gen


# ============================================================
# MAIN
# ============================================================

def run_experiment(quick=False):
    """Run Gray code vs standard encoding comparison."""
    N = 5
    n_seeds = 5 if quick else 15
    pop_size = 300 if quick else 500
    n_gens = 2000 if quick else 5000
    n_damage_samples = 200 if quick else 500
    n_mutations_range = range(1, 11)

    task = make_mod_add_task(N=N)
    seed_prog = flow_through_seed(task['n_instr'], task['slots'])
    n_cells = task['n_cells']
    n_instr = task['n_instr']
    c_vals = [-1] + list(range(0, n_instr * 3 + 3, 3))

    print(f"  N={N}, {n_seeds} seeds, pop={pop_size}, gens={n_gens}")

    # --- Damage curves ---
    print(f"\n  Damage curve (standard mutations)...")
    dc_standard = damage_curve(N, standard_mutate_single,
                               n_mutations_range, n_damage_samples)

    print(f"  Damage curve (Gray code mutations)...")
    dc_gray = damage_curve(N, gray_mutate_single,
                           n_mutations_range, n_damage_samples)

    for k in sorted(dc_standard.keys()):
        print(f"    k={k}: standard={dc_standard[k]['mean']:.4f}, "
              f"gray={dc_gray[k]['mean']:.4f}")

    # --- Evolution comparison ---
    print(f"\n  Evolution comparison ({n_seeds} seeds)...")
    standard_results = []
    gray_results = []

    for trial in range(n_seeds):
        print(f"\n    Trial {trial+1}/{n_seeds}:")

        # Standard evolution
        np.random.seed(trial * 777 + 42)
        t0 = time.time()
        _, best_f_s, gen_s = run_evolution_standard(
            task, seed_prog, pop_size=pop_size, n_gens=n_gens)
        time_s = time.time() - t0
        standard_results.append({
            'solved_gen': gen_s,
            'best_fitness': best_f_s,
            'elapsed_s': round(time_s, 1),
        })

        # Gray code evolution
        np.random.seed(trial * 777 + 42)
        t0 = time.time()
        _, best_f_g, gen_g = run_evolution_gray(
            task, seed_prog, pop_size=pop_size, n_gens=n_gens)
        time_g = time.time() - t0
        gray_results.append({
            'solved_gen': gen_g,
            'best_fitness': best_f_g,
            'elapsed_s': round(time_g, 1),
        })

        s_status = f"gen {gen_s}" if gen_s >= 0 else f"FAIL ({best_f_s:.3f})"
        g_status = f"gen {gen_g}" if gen_g >= 0 else f"FAIL ({best_f_g:.3f})"
        print(f"      Standard: {s_status}  |  Gray: {g_status}")

    # Summary
    s_solved = sum(1 for r in standard_results if r['solved_gen'] >= 0)
    g_solved = sum(1 for r in gray_results if r['solved_gen'] >= 0)
    s_gens = [r['solved_gen'] for r in standard_results if r['solved_gen'] >= 0]
    g_gens = [r['solved_gen'] for r in gray_results if r['solved_gen'] >= 0]

    results = {
        'N': N,
        'n_seeds': n_seeds,
        'pop_size': pop_size,
        'n_gens': n_gens,
        'damage_curve': {
            'standard': {str(k): v for k, v in dc_standard.items()},
            'gray': {str(k): v for k, v in dc_gray.items()},
        },
        'evolution': {
            'standard': {
                'solved': s_solved,
                'median_gen': float(np.median(s_gens)) if s_gens else -1,
                'mean_gen': float(np.mean(s_gens)) if s_gens else -1,
                'trials': standard_results,
            },
            'gray': {
                'solved': g_solved,
                'median_gen': float(np.median(g_gens)) if g_gens else -1,
                'mean_gen': float(np.mean(g_gens)) if g_gens else -1,
                'trials': gray_results,
            },
        },
    }

    print(f"\n  Summary:")
    print(f"    Standard: {s_solved}/{n_seeds} solved"
          f"{f', median gen {np.median(s_gens):.0f}' if s_gens else ''}")
    print(f"    Gray:     {g_solved}/{n_seeds} solved"
          f"{f', median gen {np.median(g_gens):.0f}' if g_gens else ''}")

    os.makedirs("results/phase9", exist_ok=True)
    with open("results/phase9/c3_encoding.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved results/phase9/c3_encoding.json")
    return results


def generate_figure(results=None):
    """Generate fig16_encoding.png."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from visualize import COLORS, save_fig

    if results is None:
        with open("results/phase9/c3_encoding.json") as f:
            results = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # --- Panel A: Damage curves ---
    ax = axes[0]
    dc = results['damage_curve']

    ks_s = sorted(int(k) for k in dc['standard'].keys())
    means_s = [dc['standard'][str(k)]['mean'] for k in ks_s]
    stds_s = [dc['standard'][str(k)]['std'] for k in ks_s]

    ks_g = sorted(int(k) for k in dc['gray'].keys())
    means_g = [dc['gray'][str(k)]['mean'] for k in ks_g]
    stds_g = [dc['gray'][str(k)]['std'] for k in ks_g]

    ax.fill_between(ks_s, [max(0, m-s) for m, s in zip(means_s, stds_s)],
                    [min(1, m+s) for m, s in zip(means_s, stds_s)],
                    alpha=0.15, color=COLORS['subleq'])
    ax.plot(ks_s, means_s, 'o-', color=COLORS['subleq'], markersize=4,
            linewidth=2, label='Standard (uniform random)')

    ax.fill_between(ks_g, [max(0, m-s) for m, s in zip(means_g, stds_g)],
                    [min(1, m+s) for m, s in zip(means_g, stds_g)],
                    alpha=0.15, color='#4CAF50')
    ax.plot(ks_g, means_g, 's-', color='#4CAF50', markersize=4,
            linewidth=2, label='Gray code (bit-flip)')

    ax.axhline(y=1.0, color='gray', linestyle=':', alpha=0.3)
    ax.set_xlabel('Mutations from solution (k)')
    ax.set_ylabel('Mean fitness')
    ax.set_title('A. Damage curves by encoding')
    ax.set_ylim(-0.05, 1.1)
    ax.legend(fontsize=10)

    # --- Panel B: Evolution solve rates ---
    ax = axes[1]
    evo = results['evolution']
    s_solved = evo['standard']['solved']
    g_solved = evo['gray']['solved']
    n_seeds = results['n_seeds']

    labels = ['Standard', 'Gray code']
    rates = [s_solved / n_seeds, g_solved / n_seeds]
    bar_colors = [COLORS['subleq'], '#4CAF50']

    bars = ax.bar(labels, rates, color=bar_colors, alpha=0.8, width=0.4)
    for bar, rate, solved in zip(bars, rates, [s_solved, g_solved]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.03,
                f'{solved}/{n_seeds}',
                ha='center', fontsize=12, fontweight='bold')

    # Add median gen if available
    s_med = evo['standard']['median_gen']
    g_med = evo['gray']['median_gen']
    if s_med > 0 and rates[0] > 0:
        ax.text(0, rates[0] / 2, f'median\n{s_med:.0f} gens',
                ha='center', va='center', fontsize=9, color='white',
                fontweight='bold')
    if g_med > 0 and rates[1] > 0:
        ax.text(1, rates[1] / 2, f'median\n{g_med:.0f} gens',
                ha='center', va='center', fontsize=9, color='white',
                fontweight='bold')

    ax.set_ylabel('Solve rate')
    ax.set_title(f'B. Evolution performance (N={results["N"]})')
    ax.set_ylim(0, 1.15)
    ax.axhline(y=1.0, color='gray', linestyle=':', alpha=0.3)

    fig.suptitle('Encoding Geometry: Does Gray Code Help?',
                 fontsize=14, fontweight='bold', y=1.02)
    fig.tight_layout()
    save_fig(fig, 'fig16_encoding')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--fig-only', action='store_true')
    args = parser.parse_args()

    if args.fig_only:
        generate_figure()
    else:
        np.random.seed(42)
        print("Running C3: Gray Code Encoding Comparison...")
        results = run_experiment(quick=args.quick)
        print("\nGenerating figure...")
        generate_figure(results)
        print("Done.")
