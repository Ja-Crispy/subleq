"""
Phase 8b: N sweep replication with 20 seeds per N.

Replicates experiment 1b with higher statistical power (20 seeds vs 5)
to confirm or refute the non-monotonic difficulty observation at N=20.

N values: 3, 5, 7, 10, 13, 20, 30

Usage:
  python phase8b_n_sweep.py              # full run (20 seeds per N)
  python phase8b_n_sweep.py --quick      # reduced (5 seeds, fewer N values)
  python phase8b_n_sweep.py --N 7 --N 10 # specific N values only

Output:
  results/phase8b_n_sweep.json
"""

import argparse
import json
import os
import time
import numpy as np
from core import (
    make_mod_add_task, flow_through_seed,
    run_evolution, HAS_NUMBA
)


def ensure_results_dir():
    os.makedirs("results", exist_ok=True)


def run_n_sweep(N_values, seeds_per_N=20, pop_size=300, n_gens=5000):
    """Run mod-add evolution for each N with multiple seeds."""
    print("=" * 70)
    print(f"N SWEEP — {seeds_per_N} seeds per N")
    print(f"  N values: {N_values}")
    print(f"  pop={pop_size}, max_gens={n_gens}")
    print(f"  Numba: {'ON' if HAS_NUMBA else 'OFF'}")
    print("=" * 70)

    results_by_N = {}
    t_total_start = time.time()

    for N in N_values:
        task = make_mod_add_task(N=N)
        seed_prog = flow_through_seed(task['n_instr'], task['slots'])

        print(f"\n{'='*60}")
        print(f"  N={N}: {task['n_total']} test cases, "
              f"{task['n_reduce']} need reduction ({task['reduce_frac']*100:.1f}%)")
        print(f"{'='*60}")

        gens = []
        solved = 0
        best_fitnesses = []
        t_start = time.time()

        for trial in range(seeds_per_N):
            rng_seed = N * 10000 + trial * 137 + 42
            np.random.seed(rng_seed)
            print(f"\n    Trial {trial+1}/{seeds_per_N} (seed={rng_seed})")

            prog, fitness, gen = run_evolution(
                task['n_cells'], task['n_instr'], task['output_slot'],
                task['test_cases'], task['mem_template'],
                seeds=[seed_prog], pop_size=pop_size, n_gens=n_gens,
                mut_rate=0.15, protect_head=7, verbose=True
            )

            best_fitnesses.append(fitness)
            if gen >= 0:
                gens.append(gen)
                solved += 1
                print(f"    Trial {trial+1}: SOLVED gen {gen}")
            else:
                gens.append(-1)
                print(f"    Trial {trial+1}: FAILED (best={fitness:.3f})")

        elapsed = time.time() - t_start
        solved_gens = [g for g in gens if g >= 0]

        result = {
            'N': N,
            'n_total': task['n_total'],
            'n_reduce': task['n_reduce'],
            'reduce_frac': task['reduce_frac'],
            'seeds_per_N': seeds_per_N,
            'pop_size': pop_size,
            'n_gens': n_gens,
            'solved': solved,
            'gen_counts': gens,
            'best_fitnesses': best_fitnesses,
            'elapsed_s': round(elapsed, 1),
        }

        if solved_gens:
            result['median_gen'] = float(np.median(solved_gens))
            result['mean_gen'] = float(np.mean(solved_gens))
            result['std_gen'] = float(np.std(solved_gens))
            result['q25_gen'] = float(np.percentile(solved_gens, 25))
            result['q75_gen'] = float(np.percentile(solved_gens, 75))
            result['min_gen'] = int(np.min(solved_gens))
            result['max_gen'] = int(np.max(solved_gens))

        results_by_N[str(N)] = result

        print(f"\n  N={N} done: {solved}/{seeds_per_N} solved", end="")
        if solved_gens:
            print(f", median={np.median(solved_gens):.0f}", end="")
        print(f" ({elapsed:.1f}s)")

    total_elapsed = time.time() - t_total_start

    # Summary table
    print(f"\n{'='*70}")
    print(f"N SWEEP RESULTS ({total_elapsed:.0f}s total):")
    print(f"{'N':>5s} {'Tests':>6s} {'Reduce%':>8s} "
          f"{'Solved':>8s} {'Median':>8s} {'Q25-Q75':>12s} {'Time':>8s}")
    print(f"{'-'*62}")

    for N in N_values:
        r = results_by_N[str(N)]
        solved_str = f"{r['solved']}/{r['seeds_per_N']}"
        med_str = f"{r.get('median_gen', 'N/A')}"
        if isinstance(r.get('median_gen'), float):
            med_str = f"{r['median_gen']:.0f}"
        q_str = ""
        if 'q25_gen' in r:
            q_str = f"{r['q25_gen']:.0f}-{r['q75_gen']:.0f}"
        print(f"{N:5d} {r['n_total']:6d} {r['reduce_frac']*100:7.1f}% "
              f"{solved_str:>8s} {med_str:>8s} {q_str:>12s} "
              f"{r['elapsed_s']:7.1f}s")

    print(f"{'='*70}")

    return results_by_N


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--N', type=int, action='append',
                        help='Specific N values (can repeat)')
    args = parser.parse_args()

    ensure_results_dir()

    if args.N:
        N_values = sorted(args.N)
    elif args.quick:
        N_values = [3, 5, 7, 13]
    else:
        N_values = [3, 5, 7, 10, 13, 20, 30]

    seeds_per_N = 5 if args.quick else 20
    pop_size = 200 if args.quick else 300
    n_gens = 2000 if args.quick else 5000

    results = run_n_sweep(N_values, seeds_per_N=seeds_per_N,
                          pop_size=pop_size, n_gens=n_gens)

    with open("results/phase8b_n_sweep.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to results/phase8b_n_sweep.json")


if __name__ == "__main__":
    main()
