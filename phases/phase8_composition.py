"""
Phase 8: Composition variants for mod-multiply.

Tests whether iterative composition (loops) is discoverable by evolution
given different levels of pre-wired structure.

Variants:
  (a) Current: halt-terminated mod-add prefix. Fails at ~0.60. (from Tier 3a)
  (c) Reentrant mod-add + return mechanism. Evolution discovers the loop.
  (d) Full skeleton: loop + reentrant subroutine. Upper bound test.

The reentrant subroutine computes R = (R + A) mod N without clearing R
on re-entry. The loop tail calls it B times for multiplication.

Usage:
  python phase8_composition.py                   # run all variants
  python phase8_composition.py --quick            # reduced run
  python phase8_composition.py --variant c        # just variant c
  python phase8_composition.py --variant d        # just variant d

Output:
  results/phase8_composition.json
"""

import argparse
import json
import os
import time
import numpy as np
from core import (
    run_evolution, evaluate, evaluate_detailed, subleq_run,
    Evolver, HAS_NUMBA
)


def ensure_results_dir():
    os.makedirs("results", exist_ok=True)


# ============================================================
# TASK: MOD-MULTIPLY
# ============================================================

def make_mod_multiply_task(N=5, n_instr=30, n_extra=6):
    """
    Modular multiplication: y = (a * b) mod N.
    Same layout as tier3's version but with extra slots.
    """
    code_size = n_instr * 3
    A = code_size         # operand a
    B = code_size + 1     # operand b (also loop counter)
    N_slot = code_size + 2  # modulus
    T = code_size + 3     # temp
    R = code_size + 4     # result/accumulator
    T2 = code_size + 5    # temp2
    Z = code_size + 6     # zero cell
    ONE = code_size + 7   # constant 1 (for decrementing)
    COUNTER = code_size + 8  # loop counter (copy of B)
    RET = code_size + 9   # return address cell
    n_cells = code_size + 10 + n_extra

    test_cases = [({A: a, B: b}, (a * b) % N)
                  for a in range(N) for b in range(N)]

    mem_template = [0] * n_cells
    mem_template[N_slot] = N
    mem_template[ONE] = 1

    slots = {
        'A': A, 'B': B, 'N': N_slot, 'T': T, 'R': R,
        'T2': T2, 'Z': Z, 'ONE': ONE, 'COUNTER': COUNTER, 'RET': RET,
    }

    return {
        'N': N,
        'n_cells': n_cells,
        'n_instr': n_instr,
        'output_slot': R,
        'test_cases': test_cases,
        'mem_template': mem_template,
        'slots': slots,
        'code_size': code_size,
    }


# ============================================================
# VARIANT (a): HALT-TERMINATED MOD-ADD (baseline)
# ============================================================

def seed_variant_a(task):
    """Original halt-terminated mod-add prefix. From Tier 3a."""
    s = task['slots']
    A, B, N_slot, T, R, T2, Z = s['A'], s['B'], s['N'], s['T'], s['R'], s['T2'], s['Z']
    n_instr = task['n_instr']

    prog = np.zeros((n_instr, 3), dtype=np.int32)
    # Mod-add: R = (A + B) mod N, then halt
    prog[0] = [R, R, 3]          # clear R
    prog[1] = [T, T, 6]          # clear T
    prog[2] = [A, T, 9]          # T = -A
    prog[3] = [T, R, 12]         # R += A
    prog[4] = [T, T, 15]         # clear T
    prog[5] = [B, T, 18]         # T = -B
    prog[6] = [T, R, 21]         # R += B  (R = A + B)
    # Mod reduction
    prog[7] = [T, T, 24]         # clear T
    prog[8] = [T2, T2, 27]       # clear T2
    prog[9] = [N_slot, T2, 30]   # T2 = -N
    prog[10] = [T2, T, 33]       # T = N
    prog[11] = [R, T, 39]        # T = N - R; if <= 0 goto 39 (reduce)
    prog[12] = [Z, Z, -1]        # halt (no reduction needed)
    prog[13] = [N_slot, R, -1]   # R -= N, halt

    # Fill rest with no-ops
    for i in range(14, n_instr - 1):
        prog[i] = [Z, Z, (i + 1) * 3]
    prog[n_instr - 1] = [Z, Z, -1]

    return prog, 14  # protect_head = 14


# ============================================================
# VARIANT (c): REENTRANT MOD-ADD + RETURN
# ============================================================

def seed_variant_c(task):
    """
    Reentrant single-operand mod-add subroutine.

    The subroutine computes R = (R + A) mod N WITHOUT clearing R first.
    On the first call, R starts at 0 (cleared in the prologue).
    On re-entry (jumping to instruction 2), R keeps its accumulated value.

    Layout:
      instr 0:  R, R, 3           # prologue: clear R (first entry only)
      instr 1:  Z, Z, 6           # skip to subroutine body
      --- subroutine entry point: instruction 2 (address 6) ---
      instr 2:  T, T, 9           # clear T
      instr 3:  A, T, 12          # T = -A
      instr 4:  T, R, 15          # R += A
      --- mod reduction ---
      instr 5:  T, T, 18          # clear T
      instr 6:  T2, T2, 21        # clear T2
      instr 7:  N, T2, 24         # T2 = -N
      instr 8:  T2, T, 27         # T = N
      instr 9:  R, T, 33          # T = N - R; if <= 0 goto 33 (reduce)
      instr 10: Z, Z, 36          # no reduction, goto return
      instr 11: N, R, 36          # R -= N, fall through to return
      --- return: jump to tail ---
      instr 12: Z, Z, 42          # jump to tail (instruction 14)
      instr 13: Z, Z, -1          # safety halt
      --- evolvable tail: instructions 14-29 ---
      Evolution needs to discover:
        - Copy B to COUNTER (once, at the start)
        - Decrement COUNTER
        - If COUNTER > 0, jump back to subroutine entry (address 6)
        - If COUNTER <= 0, halt

    Protect instructions 0-13. Evolve 14-29.
    """
    s = task['slots']
    A, N_slot, T, R, T2, Z = s['A'], s['N'], s['T'], s['R'], s['T2'], s['Z']
    n_instr = task['n_instr']
    TAIL_ADDR = 14 * 3  # address 42

    prog = np.zeros((n_instr, 3), dtype=np.int32)

    # Prologue (executed once)
    prog[0] = [R, R, 3]            # clear R
    prog[1] = [Z, Z, 6]            # jump to subroutine body

    # Subroutine body: R += A (reentrant - does NOT clear R)
    prog[2] = [T, T, 9]            # clear T
    prog[3] = [A, T, 12]           # T = -A
    prog[4] = [T, R, 15]           # R += A

    # Mod reduction: if R >= N then R -= N
    prog[5] = [T, T, 18]           # clear T
    prog[6] = [T2, T2, 21]         # clear T2
    prog[7] = [N_slot, T2, 24]     # T2 = -N
    prog[8] = [T2, T, 27]          # T = N
    prog[9] = [R, T, 33]           # T = N - R; if N-R <= 0 goto 33 (reduce)
    prog[10] = [Z, Z, 36]          # no reduction needed, goto return
    prog[11] = [N_slot, R, 36]     # R -= N, fall through to return

    # Return: jump to tail
    prog[12] = [Z, Z, TAIL_ADDR]   # jump to evolvable tail
    prog[13] = [Z, Z, -1]          # safety halt

    # Evolvable tail: fill with no-ops
    for i in range(14, n_instr - 1):
        prog[i] = [Z, Z, (i + 1) * 3]
    prog[n_instr - 1] = [Z, Z, -1]  # halt

    return prog, 14  # protect_head = 14


# ============================================================
# VARIANT (d): FULL SKELETON (loop pre-wired)
# ============================================================

def seed_variant_d(task):
    """
    Full skeleton: reentrant mod-add + pre-wired loop.
    Evolution has nothing to discover — this is the upper bound test.

    Layout:
      --- prologue ---
      instr 0:  R, R, 3                # clear R
      instr 1:  COUNTER, COUNTER, 6    # clear COUNTER
      instr 2:  T, T, 9                # clear T (for copy)
      instr 3:  B, T, 12               # T = -B
      instr 4:  T, COUNTER, 15         # COUNTER = B
      --- while-loop guard ---
      instr 5:  Z, COUNTER, HALT(54)   # if COUNTER <= 0, halt (handles b=0)
      --- subroutine: R += A mod N (reentrant) ---
      instr 6:  T, T, 21              # clear T
      instr 7:  A, T, 24              # T = -A
      instr 8:  T, R, 27              # R += A
      --- mod reduction ---
      instr 9:  T, T, 30              # clear T
      instr 10: T2, T2, 33            # clear T2
      instr 11: N, T2, 36             # T2 = -N (always branches to next)
      instr 12: T2, T, 39             # T = N
      instr 13: R, T, 45              # T = N-R; if <= 0 goto 45 (reduce)
      instr 14: Z, Z, 48              # no reduction, goto loop control
      instr 15: N, R, 48              # R -= N, fall to loop control
      --- loop control ---
      instr 16: ONE, COUNTER, 54      # COUNTER -= 1; if <= 0 goto halt(54)
      instr 17: Z, Z, 18              # loop back to subroutine (instr 6)
      --- done ---
      instr 18: Z, Z, -1              # halt
    """
    s = task['slots']
    A, B, N_slot, T, R, T2, Z = (
        s['A'], s['B'], s['N'], s['T'], s['R'], s['T2'], s['Z'])
    ONE, COUNTER = s['ONE'], s['COUNTER']
    n_instr = task['n_instr']
    HALT_ADDR = 18 * 3  # = 54

    prog = np.zeros((n_instr, 3), dtype=np.int32)

    # Prologue: clear R, copy B to COUNTER
    prog[0] = [R, R, 3]               # clear R
    prog[1] = [COUNTER, COUNTER, 6]   # clear COUNTER
    prog[2] = [T, T, 9]               # clear T
    prog[3] = [B, T, 12]              # T = -B
    prog[4] = [T, COUNTER, 15]        # COUNTER = B

    # While-loop guard: skip subroutine if COUNTER <= 0
    prog[5] = [Z, COUNTER, HALT_ADDR] # COUNTER -= 0; if <= 0, halt

    # Subroutine: R += A mod N (reentrant — no R clear)
    prog[6] = [T, T, 21]              # clear T
    prog[7] = [A, T, 24]              # T = -A
    prog[8] = [T, R, 27]              # R += A

    # Mod reduction: if R >= N then R -= N
    prog[9] = [T, T, 30]              # clear T
    prog[10] = [T2, T2, 33]           # clear T2
    prog[11] = [N_slot, T2, 36]       # T2 = -N (always branches, same as next)
    prog[12] = [T2, T, 39]            # T = N
    prog[13] = [R, T, 45]             # T = N-R; if <= 0 goto 45 (reduce)
    prog[14] = [Z, Z, 48]             # no reduction, goto loop control
    prog[15] = [N_slot, R, 48]        # R -= N, fall to loop control

    # Loop control
    prog[16] = [ONE, COUNTER, HALT_ADDR]  # COUNTER -= 1; if <= 0, halt
    prog[17] = [Z, Z, 18]                 # loop back to subroutine (addr 18)

    # Halt
    prog[18] = [Z, Z, -1]             # halt

    # Fill remaining with no-ops
    for i in range(19, n_instr - 1):
        prog[i] = [Z, Z, (i + 1) * 3]
    if n_instr > 19:
        prog[n_instr - 1] = [Z, Z, -1]

    # Protect everything — nothing for evolution to discover
    return prog, 19


# ============================================================
# VARIANT (c) REVISED: match variant (d)'s prologue structure
# ============================================================

def seed_variant_c_v2(task):
    """
    Variant (c) with the same prologue as (d) (copy B to COUNTER, init R=0),
    including while-loop guard, but loop control is evolvable.

    Protected: instructions 0-15 (prologue + guard + subroutine + mod reduction)
    Evolvable: instructions 16-29 (loop logic)

    Evolution needs to discover (2 instructions):
      - ONE, COUNTER, <halt_addr>   # decrement; if done, halt
      - Z, Z, 18                    # loop back to subroutine (instr 6)

    This is structurally similar to the original mod-add tail discovery:
    one conditional branch + one unconditional jump.
    """
    s = task['slots']
    A, B, N_slot, T, R, T2, Z = (
        s['A'], s['B'], s['N'], s['T'], s['R'], s['T2'], s['Z'])
    COUNTER = s['COUNTER']
    n_instr = task['n_instr']
    HALT_ADDR = (n_instr - 1) * 3  # last instruction = halt

    prog = np.zeros((n_instr, 3), dtype=np.int32)

    # Prologue: clear R, copy B to COUNTER (same as variant d)
    prog[0] = [R, R, 3]               # clear R
    prog[1] = [COUNTER, COUNTER, 6]   # clear COUNTER
    prog[2] = [T, T, 9]               # clear T
    prog[3] = [B, T, 12]              # T = -B
    prog[4] = [T, COUNTER, 15]        # COUNTER = B

    # While-loop guard: skip subroutine if COUNTER <= 0 (handles b=0)
    prog[5] = [Z, COUNTER, HALT_ADDR] # COUNTER -= 0; if <= 0, halt

    # Subroutine: R += A mod N (reentrant, same as variant d)
    prog[6] = [T, T, 21]              # clear T
    prog[7] = [A, T, 24]              # T = -A
    prog[8] = [T, R, 27]              # R += A

    # Mod reduction (same as variant d)
    prog[9] = [T, T, 30]              # clear T
    prog[10] = [T2, T2, 33]           # clear T2
    prog[11] = [N_slot, T2, 36]       # T2 = -N
    prog[12] = [T2, T, 39]            # T = N
    prog[13] = [R, T, 45]             # T = N-R; if <= 0 goto 45 (reduce)
    prog[14] = [Z, Z, 48]             # no reduction, goto evolvable tail
    prog[15] = [N_slot, R, 48]        # R -= N, fall to evolvable tail

    # Evolvable tail starts at instruction 16 (address 48)
    for i in range(16, n_instr - 1):
        prog[i] = [Z, Z, (i + 1) * 3]
    prog[n_instr - 1] = [Z, Z, -1]    # halt

    return prog, 16  # protect_head = 16


# ============================================================
# EXPERIMENT RUNNER
# ============================================================

def run_variant(name, task, seed_prog, protect_head, n_seeds=10,
                pop_size=500, n_gens=10000):
    """Run one composition variant with multiple seeds."""
    print(f"\n{'='*70}")
    print(f"  Variant ({name}): protect_head={protect_head}")
    print(f"  n_seeds={n_seeds}, pop={pop_size}, max_gens={n_gens}")
    print(f"{'='*70}")

    # Verify seed on the task
    seed_fitness = evaluate(seed_prog, task['n_cells'], task['output_slot'],
                            task['test_cases'], task['mem_template'])
    print(f"  Seed fitness on mod-multiply: {seed_fitness:.3f}")

    results = {
        'protect_head': protect_head,
        'n_seeds': n_seeds,
        'pop_size': pop_size,
        'n_gens': n_gens,
        'seed_fitness': seed_fitness,
        'trials': [],
    }

    solved_count = 0
    gen_counts = []
    best_fitnesses = []

    for trial in range(n_seeds):
        print(f"\n  --- Trial {trial+1}/{n_seeds} (seed={42 + trial*137}) ---")
        np.random.seed(42 + trial * 137)

        prog, fitness, gen = run_evolution(
            task['n_cells'], task['n_instr'], task['output_slot'],
            task['test_cases'], task['mem_template'],
            seeds=[seed_prog], pop_size=pop_size, n_gens=n_gens,
            mut_rate=0.15, protect_head=protect_head, verbose=True
        )

        trial_result = {
            'seed': 42 + trial * 137,
            'best_fitness': fitness,
            'gen_solved': gen,
        }
        results['trials'].append(trial_result)
        gen_counts.append(gen)
        best_fitnesses.append(fitness)

        if gen >= 0:
            solved_count += 1
            print(f"  Trial {trial+1}: SOLVED gen {gen}")
        else:
            print(f"  Trial {trial+1}: FAILED (best={fitness:.3f})")

    results['solved_count'] = solved_count
    results['mean_best_fitness'] = float(np.mean(best_fitnesses))

    solved_gens = [g for g in gen_counts if g >= 0]
    if solved_gens:
        results['median_gen'] = float(np.median(solved_gens))
        results['mean_gen'] = float(np.mean(solved_gens))
    else:
        results['median_gen'] = None
        results['mean_gen'] = None

    print(f"\n  {'='*60}")
    print(f"  Variant ({name}) RESULTS:")
    print(f"    Solved: {solved_count}/{n_seeds}")
    print(f"    Mean best fitness: {np.mean(best_fitnesses):.3f}")
    if solved_gens:
        print(f"    Median gens (solved): {np.median(solved_gens):.0f}")
    print(f"  {'='*60}")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', type=str, default='all',
                        choices=['all', 'a', 'c', 'd'])
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--N', type=int, default=5)
    args = parser.parse_args()

    ensure_results_dir()
    print(f"Numba acceleration: {'ON' if HAS_NUMBA else 'OFF'}")

    n_seeds = 3 if args.quick else 10
    pop_size = 200 if args.quick else 500
    n_gens = 2000 if args.quick else 10000

    task = make_mod_multiply_task(N=args.N, n_instr=30)
    print(f"\nTask: (a * b) mod {args.N}")
    print(f"Test cases: {len(task['test_cases'])}")
    print(f"Instructions: {task['n_instr']}, Memory cells: {task['n_cells']}")

    all_results = {'N': args.N, 'n_instr': task['n_instr']}

    if args.variant in ('all', 'd'):
        # Run (d) first — if it doesn't solve, the seed is broken
        prog_d, ph_d = seed_variant_d(task)
        all_results['d'] = run_variant('d', task, prog_d, ph_d,
                                       n_seeds=n_seeds, pop_size=pop_size,
                                       n_gens=n_gens)

    if args.variant in ('all', 'c'):
        prog_c, ph_c = seed_variant_c_v2(task)
        all_results['c'] = run_variant('c', task, prog_c, ph_c,
                                       n_seeds=n_seeds, pop_size=pop_size,
                                       n_gens=n_gens)

    if args.variant in ('all', 'a'):
        prog_a, ph_a = seed_variant_a(task)
        all_results['a'] = run_variant('a', task, prog_a, ph_a,
                                       n_seeds=min(5, n_seeds),
                                       pop_size=pop_size, n_gens=n_gens)

    with open("results/phase8_composition.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to results/phase8_composition.json")


if __name__ == "__main__":
    main()
