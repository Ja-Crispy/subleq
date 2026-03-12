"""
Phase 6b: Fixed Warm-Start + Scaled Cold-Start

Phase 7 landscape analysis revealed:
  - The addition seed halts at instruction 7. Tail never executes.
  - No mutation to instructions 8-13 can change fitness. Valley is structural.
  - Fix: flow-through seed where instruction 7 continues into a no-op chain.
  - Also: flat-reward cold-start hit 0.880 at pop=200/200gens. Scale it.

Usage:
  python phase6b_fixed.py --N 5 --pop 2000 --gens 10000
  python phase6b_fixed.py --N 5 --pop 2000 --gens 10000 --cold-only
"""

import argparse
import time
import numpy as np


# ============================================================
# SUBLEQ INTERPRETER
# ============================================================

def subleq_run(mem, max_steps=300):
    mem = list(mem)
    pc = 0
    for step in range(max_steps):
        if pc < 0 or pc + 2 >= len(mem):
            return mem, step
        a, b, c = mem[pc], mem[pc+1], mem[pc+2]
        if a < 0 or a >= len(mem) or b < 0 or b >= len(mem):
            return mem, step
        mem[b] -= mem[a]
        if mem[b] <= 0:
            if c < 0:
                return mem, step + 1
            pc = c
        else:
            pc += 3
    return mem, max_steps


def evaluate(prog, n_cells, output_slot, test_cases, mem_template, max_steps=300):
    n_instr = prog.shape[0]
    passed = 0
    for inputs_dict, expected in test_cases:
        mem = list(mem_template)
        for i in range(n_instr):
            mem[i*3] = int(prog[i,0])
            mem[i*3+1] = int(prog[i,1])
            mem[i*3+2] = int(prog[i,2])
        for slot, val in inputs_dict.items():
            mem[slot] = val
        mem[output_slot] = 0
        try:
            result_mem, steps = subleq_run(mem, max_steps=max_steps)
            if result_mem[output_slot] == expected:
                passed += 1
        except:
            pass
    return passed / len(test_cases)


# ============================================================
# TASK + SEEDS
# ============================================================

def make_task(N=5):
    n_instr = 14
    code_size = n_instr * 3  # 42
    A = code_size
    B = code_size + 1
    N_slot = code_size + 2
    T = code_size + 3
    R = code_size + 4
    T2 = code_size + 5
    Z = code_size + 6
    n_cells = code_size + 10  # 52

    test_cases = [({A: a, B: b}, (a+b) % N) for a in range(N) for b in range(N)]

    mem_template = [0] * n_cells
    mem_template[N_slot] = N

    slots = {'A': A, 'B': B, 'N': N_slot, 'T': T, 'R': R, 'T2': T2, 'Z': Z}
    return n_cells, n_instr, R, test_cases, mem_template, slots


def flow_through_seed(n_instr, slots):
    """
    Addition seed that does NOT halt at instruction 7.
    Instead it falls through into a no-op chain.
    
    Instructions 0-6: compute R = A + B (same as before)
    Instruction 7: Z Z 24 (clear Z, always branches to 24 = instr 8)
    Instructions 8-12: Z Z next (no-ops, each clears Z and falls through)
    Instruction 13: Z Z -1 (halt)
    
    Key: mutations to instructions 8-12 now EXECUTE and affect R.
    A mutation like (N, R, 39) at instruction 8 would do R -= N.
    Evolution can now discover the reduction block.
    """
    A, B, T, R, T2, Z = slots['A'], slots['B'], slots['T'], slots['R'], slots['T2'], slots['Z']

    prog = np.zeros((n_instr, 3), dtype=np.int32)
    # Addition block
    prog[0] = [R, R, 3]       # clear R
    prog[1] = [T, T, 6]       # clear T
    prog[2] = [A, T, 9]       # T = -A
    prog[3] = [T, R, 12]      # R += A
    prog[4] = [T, T, 15]      # clear T
    prog[5] = [B, T, 18]      # T = -B
    prog[6] = [T, R, 21]      # R += B (R = A+B now)

    # Flow-through: no-ops that execute but don't change R
    # Z Z <next_instr> clears Z (already 0) and always branches (0 <= 0)
    for i in range(7, n_instr - 1):
        prog[i] = [Z, Z, (i+1) * 3]  # goto next instruction
    prog[n_instr - 1] = [Z, Z, -1]    # halt

    return prog


def known_solution(n_instr, slots):
    """Ground truth mod-add solution."""
    A, B, N_slot, T, R, T2, Z = (
        slots['A'], slots['B'], slots['N'], slots['T'],
        slots['R'], slots['T2'], slots['Z'])

    prog = np.zeros((n_instr, 3), dtype=np.int32)
    prog[0] = [R, R, 3]
    prog[1] = [T, T, 6]
    prog[2] = [A, T, 9]
    prog[3] = [T, R, 12]
    prog[4] = [T, T, 15]
    prog[5] = [B, T, 18]
    prog[6] = [T, R, 21]
    prog[7] = [T, T, 24]
    prog[8] = [T2, T2, 27]
    prog[9] = [N_slot, T2, 30]
    prog[10] = [T2, T, 33]
    prog[11] = [R, T, 39]       # N-R <= 0? goto reduce(39), else halt(36)
    prog[12] = [Z, Z, -1]       # halt
    prog[13] = [N_slot, R, 36]  # R -= N, goto halt(36)
    return prog


# ============================================================
# EVOLUTION ENGINE
# ============================================================

class Evolver:
    def __init__(self, n_cells, n_instr, pop_size=500, mut_rate=0.15,
                 cross_rate=0.3, tourn_size=5, elite_frac=0.05,
                 protect_head=0):
        self.n_cells = n_cells
        self.n_instr = n_instr
        self.pop_size = pop_size
        self.mut_rate = mut_rate
        self.cross_rate = cross_rate
        self.tourn_size = tourn_size
        self.n_elite = max(1, int(elite_frac * pop_size))
        self.protect_head = protect_head  # don't mutate instructions 0..protect_head-1
        self.c_values = list(range(-1, n_instr * 3 + 3, 3))

    def random_program(self):
        prog = np.zeros((self.n_instr, 3), dtype=np.int32)
        for i in range(self.n_instr):
            prog[i, 0] = np.random.randint(0, self.n_cells)
            prog[i, 1] = np.random.randint(0, self.n_cells)
            prog[i, 2] = self.c_values[np.random.randint(0, len(self.c_values))]
        return prog

    def mutate(self, prog):
        p = prog.copy()
        for i in range(self.n_instr):
            if i < self.protect_head:
                continue
            for j in range(3):
                if np.random.random() < self.mut_rate:
                    if j < 2:
                        p[i, j] = np.random.randint(0, self.n_cells)
                    else:
                        p[i, j] = self.c_values[np.random.randint(0, len(self.c_values))]
        return p

    def crossover(self, p1, p2):
        pt = np.random.randint(max(1, self.protect_head), self.n_instr)
        return np.concatenate([p1[:pt], p2[pt:]], axis=0)

    def init_pop(self, seeds=None):
        pop = np.zeros((self.pop_size, self.n_instr, 3), dtype=np.int32)
        idx = 0
        if seeds:
            for s in seeds:
                if idx >= self.pop_size:
                    break
                pop[idx] = s.copy()
                idx += 1
            # Mutated variants
            while idx < self.pop_size // 2:
                base = seeds[idx % len(seeds)].copy()
                pop[idx] = self.mutate(base)
                idx += 1
        for i in range(idx, self.pop_size):
            pop[i] = self.random_program()
        return pop

    def step(self, pop, fitness):
        new_pop = np.zeros_like(pop)
        elite_idx = np.argsort(fitness)[-self.n_elite:]
        for i, ei in enumerate(elite_idx):
            new_pop[i] = pop[ei].copy()

        for i in range(self.n_elite, self.pop_size):
            # Tournament
            ti = np.random.randint(0, self.pop_size, self.tourn_size)
            p1 = pop[ti[np.argmax(fitness[ti])]].copy()

            if np.random.random() < self.cross_rate:
                ti2 = np.random.randint(0, self.pop_size, self.tourn_size)
                p2 = pop[ti2[np.argmax(fitness[ti2])]].copy()
                child = self.crossover(p1, p2)
            else:
                child = p1

            new_pop[i] = self.mutate(child)
        return new_pop


def run_experiment(name, n_cells, n_instr, output_slot, test_cases, mem_template,
                   seeds, pop_size, n_gens, mut_rate=0.15, protect_head=0):
    print(f"\n  --- {name} ---")

    evo = Evolver(n_cells, n_instr, pop_size=pop_size, mut_rate=mut_rate,
                  protect_head=protect_head)
    pop = evo.init_pop(seeds)

    best_ever = 0.0
    best_prog = None
    t0 = time.time()

    for gen in range(n_gens):
        fitness = np.array([evaluate(pop[i], n_cells, output_slot, test_cases, mem_template)
                            for i in range(pop_size)])

        bi = np.argmax(fitness)
        if fitness[bi] > best_ever:
            best_ever = fitness[bi]
            best_prog = pop[bi].copy()

        if gen % max(1, n_gens // 20) == 0 or gen < 5 or best_ever >= 1.0:
            elapsed = time.time() - t0
            print(f"    gen {gen:5d}: best={fitness[bi]:.3f}, avg={np.mean(fitness):.3f}, "
                  f"best_ever={best_ever:.3f} ({elapsed:.1f}s)")

        if best_ever >= 1.0:
            elapsed = time.time() - t0
            print(f"    SOLVED at gen {gen}! ({elapsed:.1f}s)")
            break

        pop = evo.step(pop, fitness)

    # Verify
    if best_prog is not None:
        n_total = len(test_cases)
        passed = int(round(best_ever * n_total))
        print(f"\n  Result: {passed}/{n_total} ({best_ever*100:.1f}%)")
        if best_ever >= 0.9:
            print(f"  Program:")
            for i in range(n_instr):
                marker = " *" if seeds and not np.array_equal(best_prog[i], seeds[0][i]) else ""
                print(f"    instr {i:2d}: ({best_prog[i,0]:2d}, {best_prog[i,1]:2d}, {best_prog[i,2]:3d}){marker}")

    return best_prog, best_ever


# ============================================================
# QUICK LANDSCAPE CHECK: verify flow-through seed fixes the valley
# ============================================================

def verify_valley_fix(n_cells, n_instr, output_slot, test_cases, mem_template, slots):
    """Check that mutations to the tail now affect fitness."""
    print("\n  --- Valley fix verification ---")

    old_seed = flow_through_seed(n_instr, slots)
    # Replace halt with flow-through was already done in flow_through_seed

    base_f = evaluate(old_seed, n_cells, output_slot, test_cases, mem_template)
    print(f"  Flow-through seed fitness: {base_f:.3f}")

    # Mutate only tail (instructions 7-13)
    c_values = list(range(-1, n_instr * 3 + 3, 3))
    improvements = 0
    best_tail_f = base_f
    n_samples = 5000

    for _ in range(n_samples):
        mutant = old_seed.copy()
        # Single mutation in tail
        instr_idx = np.random.randint(7, n_instr)
        field_idx = np.random.randint(0, 3)
        if field_idx < 2:
            mutant[instr_idx, field_idx] = np.random.randint(0, n_cells)
        else:
            mutant[instr_idx, field_idx] = c_values[np.random.randint(0, len(c_values))]

        f = evaluate(mutant, n_cells, output_slot, test_cases, mem_template)
        if f > base_f + 0.01:
            improvements += 1
            if f > best_tail_f:
                best_tail_f = f
                best_mutant = mutant.copy()

    print(f"  Tail-only mutations: {improvements}/{n_samples} improved ({100*improvements/n_samples:.1f}%)")
    print(f"  Best tail-only fitness: {best_tail_f:.3f}")

    if improvements > 0:
        print(f"  VALLEY BRIDGED. Tail mutations now visible to selection.")
        return True
    else:
        print(f"  Valley persists. Flow-through alone is insufficient.")
        return False


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--N', type=int, default=5)
    parser.add_argument('--pop', type=int, default=500)
    parser.add_argument('--gens', type=int, default=5000)
    parser.add_argument('--cold-only', action='store_true')
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()

    if args.quick:
        args.pop = min(args.pop, 200)
        args.gens = min(args.gens, 500)

    N = args.N
    n_cells, n_instr, R, test_cases, mem_template, slots = make_task(N)

    print("=" * 70)
    print(f"PHASE 6b: FIXED WARM-START + COLD-START (N={N})")
    print(f"Population: {args.pop}, Generations: {args.gens}")
    print(f"Test cases: {len(test_cases)} ({N}×{N} exhaustive)")
    print("=" * 70)

    # Verify known solution
    ks = known_solution(n_instr, slots)
    ks_f = evaluate(ks, n_cells, R, test_cases, mem_template)
    print(f"\n  Known solution fitness: {ks_f:.3f}")

    # Verify flow-through seed
    ft = flow_through_seed(n_instr, slots)
    ft_f = evaluate(ft, n_cells, R, test_cases, mem_template)
    print(f"  Flow-through seed fitness: {ft_f:.3f}")

    # Check valley fix
    bridged = verify_valley_fix(n_cells, n_instr, R, test_cases, mem_template, slots)

    results = {}

    if not args.cold_only:
        # Experiment A: Flow-through warm-start (protect addition head)
        prog_a, reward_a = run_experiment(
            "A: Flow-through seed, protect head (instr 0-6)",
            n_cells, n_instr, R, test_cases, mem_template,
            seeds=[ft], pop_size=args.pop, n_gens=args.gens,
            mut_rate=0.15, protect_head=7
        )
        results['warm_protect'] = reward_a

        # Experiment B: Flow-through warm-start (mutate everything)
        prog_b, reward_b = run_experiment(
            "B: Flow-through seed, mutate all",
            n_cells, n_instr, R, test_cases, mem_template,
            seeds=[ft], pop_size=args.pop, n_gens=args.gens,
            mut_rate=0.12, protect_head=0
        )
        results['warm_all'] = reward_b

    # Experiment C: Cold start (no seed, fully random)
    prog_c, reward_c = run_experiment(
        "C: Cold start (random init)",
        n_cells, n_instr, R, test_cases, mem_template,
        seeds=None, pop_size=args.pop, n_gens=args.gens,
        mut_rate=0.15, protect_head=0
    )
    results['cold'] = reward_c

    # Experiment D: Cold start with known solution in population (sanity check)
    prog_d, reward_d = run_experiment(
        "D: Cold start + known solution seeded (sanity check)",
        n_cells, n_instr, R, test_cases, mem_template,
        seeds=[ks], pop_size=args.pop, n_gens=args.gens,
        mut_rate=0.10, protect_head=0
    )
    results['cold_seeded'] = reward_d

    # Summary
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    for name, r in results.items():
        status = "SOLVED" if r >= 1.0 else f"{r:.3f}"
        print(f"  {name}: {status}")

    print(f"""
    Analysis:
    
    A (warm, protect head): Tests whether the reduction block can be
       evolved independently when addition is frozen.
       {"PASSED" if results.get('warm_protect', 0) >= 1.0 else "Result: " + str(results.get('warm_protect', 'skipped'))}
    
    B (warm, mutate all): Tests whether co-evolution of head+tail
       finds a different solution (possibly self-modifying).
       {"PASSED" if results.get('warm_all', 0) >= 1.0 else "Result: " + str(results.get('warm_all', 'skipped'))}
    
    C (cold): Tests whether evolution discovers mod-add from scratch.
       Phase 5 found addition in 933 gens. Mod-add is harder.
       {"PASSED" if results.get('cold', 0) >= 1.0 else "Result: " + str(results.get('cold', 'skipped'))}
    
    D (cold + known seed): Sanity check. If this fails, mutation is
       too destructive. If it passes trivially, elitism works.
       {"PASSED" if results.get('cold_seeded', 0) >= 1.0 else "Result: " + str(results.get('cold_seeded', 'skipped'))}
    
    The key comparison is A vs C:
    - If A solves and C doesn't: curriculum warm-start is necessary.
    - If C solves and A doesn't: compositional decomposition fails,
      self-modifying solutions dominate.
    - If both solve: the task is within evolutionary reach either way.
    - If neither solves: scale up (pop, gens) or different search.
    """)

    # Save
    for label, prog in [('A', prog_a if not args.cold_only else None),
                         ('B', prog_b if not args.cold_only else None),
                         ('C', prog_c), ('D', prog_d)]:
        if prog is not None:
            np.save(f'best_modadd_{label}_N{N}.npy', prog)


if __name__ == "__main__":
    main()
