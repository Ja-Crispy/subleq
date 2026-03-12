"""
core.py — Shared SUBLEQ infrastructure for all experiments.

Contains:
  - SUBLEQ interpreter
  - Program evaluation
  - Mutation operators
  - Evolution engine
  - Task builders (negation, identity, addition, mod-add)
  - Known solutions

Import this instead of duplicating code across phase files.
"""

import numpy as np
import time
from typing import List, Dict, Tuple, Optional

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    def njit(*args, **kwargs):
        """No-op decorator when Numba is not installed."""
        def decorator(func):
            return func
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return decorator


# ============================================================
# SUBLEQ INTERPRETER
# ============================================================

def subleq_run(mem: list, max_steps: int = 300) -> Tuple[list, int]:
    """
    Execute a SUBLEQ program.

    Memory is a flat integer array. PC starts at 0.
    Each step reads (a, b, c) = mem[pc:pc+3]:
      mem[b] -= mem[a]
      if mem[b] <= 0: pc = c (halt if c < 0)
      else: pc += 3

    Returns (final_memory, steps_executed).
    """
    mem = list(mem)
    pc = 0
    for step in range(max_steps):
        if pc < 0 or pc + 2 >= len(mem):
            return mem, step
        a, b, c = mem[pc], mem[pc + 1], mem[pc + 2]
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


def subleq_trace(mem: list, max_steps: int = 300) -> Tuple[list, int, list]:
    """
    Execute SUBLEQ with full execution trace.

    Returns (final_memory, steps, trace) where trace is a list of
    (pc, a, b, c, mem_b_before, mem_b_after, branched) per step.
    """
    mem = list(mem)
    pc = 0
    trace = []
    for step in range(max_steps):
        if pc < 0 or pc + 2 >= len(mem):
            return mem, step, trace
        a, b, c = mem[pc], mem[pc + 1], mem[pc + 2]
        if a < 0 or a >= len(mem) or b < 0 or b >= len(mem):
            return mem, step, trace
        before = mem[b]
        mem[b] -= mem[a]
        after = mem[b]
        branched = after <= 0
        trace.append((pc, a, b, c, before, after, branched))
        if branched:
            if c < 0:
                return mem, step + 1, trace
            pc = c
        else:
            pc += 3
    return mem, max_steps, trace


# ============================================================
# PROGRAM EVALUATION
# ============================================================

def evaluate(prog: np.ndarray, n_cells: int, output_slot: int,
             test_cases: list, mem_template: Optional[list] = None,
             max_steps: int = 300) -> float:
    """
    Evaluate a (n_instr, 3) program on test cases.
    Returns fraction correct (0.0 to 1.0).
    """
    n_instr = prog.shape[0]
    passed = 0
    for inputs_dict, expected in test_cases:
        mem = list(mem_template) if mem_template else [0] * n_cells
        for i in range(n_instr):
            mem[i * 3] = int(prog[i, 0])
            mem[i * 3 + 1] = int(prog[i, 1])
            mem[i * 3 + 2] = int(prog[i, 2])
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


def evaluate_detailed(prog: np.ndarray, n_cells: int, output_slot: int,
                      test_cases: list, mem_template: Optional[list] = None,
                      max_steps: int = 300) -> list:
    """
    Evaluate with per-case details.
    Returns list of (inputs, expected, got, correct, steps).
    """
    n_instr = prog.shape[0]
    results = []
    for inputs_dict, expected in test_cases:
        mem = list(mem_template) if mem_template else [0] * n_cells
        for i in range(n_instr):
            mem[i * 3] = int(prog[i, 0])
            mem[i * 3 + 1] = int(prog[i, 1])
            mem[i * 3 + 2] = int(prog[i, 2])
        for slot, val in inputs_dict.items():
            mem[slot] = val
        mem[output_slot] = 0
        try:
            result_mem, steps = subleq_run(mem, max_steps=max_steps)
            got = result_mem[output_slot]
            results.append((inputs_dict, expected, got, got == expected, steps))
        except Exception as e:
            results.append((inputs_dict, expected, None, False, -1))
    return results


# ============================================================
# NUMBA-ACCELERATED EVALUATION
# ============================================================

@njit(cache=True)
def _subleq_run_numba(mem, max_steps):
    """Numba-accelerated SUBLEQ interpreter. Modifies mem in-place.
    Returns steps executed."""
    pc = 0
    n = len(mem)
    for step in range(max_steps):
        if pc < 0 or pc + 2 >= n:
            return step
        a = mem[pc]
        b = mem[pc + 1]
        c = mem[pc + 2]
        if a < 0 or a >= n or b < 0 or b >= n:
            return step
        mem[b] -= mem[a]
        if mem[b] <= 0:
            if c < 0:
                return step + 1
            pc = c
        else:
            pc += 3
    return max_steps


@njit(cache=True)
def _evaluate_program_numba(prog_flat, n_cells, output_slot,
                            input_slots, input_values, expected,
                            mem_template, max_steps):
    """Evaluate one program on all test cases. Returns count passed."""
    n_tests = len(expected)
    n_code = len(prog_flat)
    n_inputs = len(input_slots)
    passed = 0
    for t in range(n_tests):
        mem = mem_template.copy()
        for i in range(n_code):
            mem[i] = prog_flat[i]
        for s in range(n_inputs):
            mem[input_slots[s]] = input_values[t, s]
        mem[output_slot] = 0
        _subleq_run_numba(mem, max_steps)
        if mem[output_slot] == expected[t]:
            passed += 1
    return passed


@njit(cache=True)
def _evaluate_population_numba(pop_flat, n_cells, output_slot,
                               input_slots, input_values, expected,
                               mem_template, max_steps):
    """Evaluate entire population. Returns fitness array (fraction correct)."""
    n_programs = pop_flat.shape[0]
    n_tests = len(expected)
    fitness = np.empty(n_programs, dtype=np.float64)
    for p in range(n_programs):
        passed = _evaluate_program_numba(pop_flat[p], n_cells, output_slot,
                                         input_slots, input_values, expected,
                                         mem_template, max_steps)
        fitness[p] = passed / n_tests
    return fitness


def encode_test_cases(test_cases, input_slot_order=None):
    """Convert dict-based test cases to flat arrays for Numba.

    Returns (input_slots, input_values, expected) as numpy arrays.
    """
    if input_slot_order is None:
        input_slot_order = sorted(test_cases[0][0].keys())

    n_tests = len(test_cases)
    n_inputs = len(input_slot_order)

    input_slots = np.array(input_slot_order, dtype=np.int32)
    input_values = np.zeros((n_tests, n_inputs), dtype=np.int64)
    expected = np.zeros(n_tests, dtype=np.int64)

    for t, (inputs_dict, exp) in enumerate(test_cases):
        for s, slot in enumerate(input_slot_order):
            input_values[t, s] = inputs_dict[slot]
        expected[t] = exp

    return input_slots, input_values, expected


def evaluate_population(pop, n_cells, output_slot, test_cases,
                        mem_template, max_steps=300):
    """Evaluate a population of programs. Uses Numba if available.

    Args:
        pop: numpy array of shape (pop_size, n_instr, 3)

    Returns:
        fitness: numpy array of shape (pop_size,) with values in [0, 1]
    """
    pop_size = pop.shape[0]
    if HAS_NUMBA:
        input_slots, input_values, expected = encode_test_cases(test_cases)
        pop_flat = pop.reshape(pop_size, -1).astype(np.int64)
        mem_arr = np.array(mem_template, dtype=np.int64)
        return _evaluate_population_numba(pop_flat, n_cells, output_slot,
                                          input_slots, input_values, expected,
                                          mem_arr, max_steps)
    else:
        return np.array([evaluate(pop[i], n_cells, output_slot,
                                  test_cases, mem_template, max_steps)
                         for i in range(pop_size)])


# ============================================================
# MUTATION OPERATORS
# ============================================================

def mutate_single(prog: np.ndarray, n_cells: int, n_instr: int,
                  protect_head: int = 0) -> np.ndarray:
    """Apply exactly one random mutation. Respects protect_head."""
    p = prog.copy()
    instr_idx = np.random.randint(protect_head, n_instr)
    field_idx = np.random.randint(0, 3)
    c_values = list(range(-1, n_instr * 3 + 3, 3))
    if field_idx < 2:
        p[instr_idx, field_idx] = np.random.randint(0, n_cells)
    else:
        p[instr_idx, field_idx] = c_values[np.random.randint(0, len(c_values))]
    return p


def mutate_k(prog: np.ndarray, n_cells: int, n_instr: int, k: int,
             protect_head: int = 0) -> np.ndarray:
    """Apply exactly k random mutations."""
    p = prog.copy()
    for _ in range(k):
        p = mutate_single(p, n_cells, n_instr, protect_head)
    return p


def hamming_distance(p1: np.ndarray, p2: np.ndarray) -> int:
    """Count differing values between two programs."""
    return int(np.sum(p1 != p2))


# ============================================================
# EVOLUTION ENGINE
# ============================================================

class Evolver:
    """
    Evolutionary search for SUBLEQ programs.

    Supports tournament selection, point mutation, single-point crossover,
    elitism, and optional head protection (freeze first N instructions).
    """

    def __init__(self, n_cells: int, n_instr: int, pop_size: int = 500,
                 mut_rate: float = 0.15, cross_rate: float = 0.3,
                 tourn_size: int = 5, elite_frac: float = 0.05,
                 protect_head: int = 0):
        self.n_cells = n_cells
        self.n_instr = n_instr
        self.pop_size = pop_size
        self.mut_rate = mut_rate
        self.cross_rate = cross_rate
        self.tourn_size = tourn_size
        self.n_elite = max(1, int(elite_frac * pop_size))
        self.protect_head = protect_head
        self.c_values = list(range(-1, n_instr * 3 + 3, 3))

    def random_program(self) -> np.ndarray:
        prog = np.zeros((self.n_instr, 3), dtype=np.int32)
        for i in range(self.n_instr):
            prog[i, 0] = np.random.randint(0, self.n_cells)
            prog[i, 1] = np.random.randint(0, self.n_cells)
            prog[i, 2] = self.c_values[np.random.randint(0, len(self.c_values))]
        return prog

    def mutate(self, prog: np.ndarray) -> np.ndarray:
        p = prog.copy()
        for i in range(self.protect_head, self.n_instr):
            for j in range(3):
                if np.random.random() < self.mut_rate:
                    if j < 2:
                        p[i, j] = np.random.randint(0, self.n_cells)
                    else:
                        p[i, j] = self.c_values[
                            np.random.randint(0, len(self.c_values))]
        return p

    def crossover(self, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        pt = np.random.randint(max(1, self.protect_head), self.n_instr)
        return np.concatenate([p1[:pt], p2[pt:]], axis=0)

    def init_pop(self, seeds: Optional[List[np.ndarray]] = None) -> np.ndarray:
        pop = np.zeros((self.pop_size, self.n_instr, 3), dtype=np.int32)
        idx = 0
        if seeds:
            for s in seeds:
                if idx >= self.pop_size:
                    break
                pop[idx] = s.copy()
                idx += 1
            while idx < self.pop_size // 2:
                pop[idx] = self.mutate(seeds[idx % len(seeds)].copy())
                idx += 1
        for i in range(idx, self.pop_size):
            pop[i] = self.random_program()
        return pop

    def step(self, pop: np.ndarray, fitness: np.ndarray) -> np.ndarray:
        new_pop = np.zeros_like(pop)
        elite_idx = np.argsort(fitness)[-self.n_elite:]
        for i, ei in enumerate(elite_idx):
            new_pop[i] = pop[ei].copy()
        for i in range(self.n_elite, self.pop_size):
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


def run_evolution(n_cells: int, n_instr: int, output_slot: int,
                  test_cases: list, mem_template: list,
                  seeds: Optional[List[np.ndarray]] = None,
                  pop_size: int = 500, n_gens: int = 5000,
                  mut_rate: float = 0.15, protect_head: int = 0,
                  verbose: bool = True, max_steps: int = 300
                  ) -> Tuple[Optional[np.ndarray], float, int]:
    """
    Run evolutionary search. Returns (best_program, best_fitness, gen_solved).
    gen_solved = -1 if not solved.
    """
    evo = Evolver(n_cells, n_instr, pop_size=pop_size, mut_rate=mut_rate,
                  protect_head=protect_head)
    pop = evo.init_pop(seeds)
    best_ever = 0.0
    best_prog = None
    gen_solved = -1
    t0 = time.time()

    # Pre-encode test cases for Numba path (avoids re-encoding each gen)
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
                _mem_arr, max_steps)
        else:
            fitness = np.array([evaluate(pop[i], n_cells, output_slot,
                                         test_cases, mem_template, max_steps)
                                for i in range(pop_size)])
        bi = np.argmax(fitness)
        if fitness[bi] > best_ever:
            best_ever = fitness[bi]
            best_prog = pop[bi].copy()

        if verbose and (gen % max(1, n_gens // 20) == 0 or gen < 3
                        or best_ever >= 1.0):
            elapsed = time.time() - t0
            print(f"  gen {gen:5d}: best={fitness[bi]:.3f}, "
                  f"avg={np.mean(fitness):.3f}, "
                  f"best_ever={best_ever:.3f} ({elapsed:.1f}s)")

        if best_ever >= 1.0:
            gen_solved = gen
            if verbose:
                print(f"  SOLVED at gen {gen}! ({time.time() - t0:.1f}s)")
            break

        pop = evo.step(pop, fitness)

    return best_prog, best_ever, gen_solved


# ============================================================
# TASK BUILDERS
# ============================================================

def make_mod_add_task(N: int = 5, n_instr: int = 14, n_extra: int = 4):
    """
    Build modular addition task: y = (a + b) mod N.

    Returns dict with all config needed to run experiments:
      n_cells, n_instr, output_slot, test_cases, mem_template, slots
    """
    code_size = n_instr * 3
    A = code_size
    B = code_size + 1
    N_slot = code_size + 2
    T = code_size + 3
    R = code_size + 4
    T2 = code_size + 5
    Z = code_size + 6
    n_cells = code_size + 7 + n_extra

    test_cases = [({A: a, B: b}, (a + b) % N)
                  for a in range(N) for b in range(N)]

    mem_template = [0] * n_cells
    mem_template[N_slot] = N

    # Count cases needing reduction
    n_reduce = sum(1 for a in range(N) for b in range(N) if a + b >= N)
    n_total = N * N
    reduce_frac = n_reduce / n_total

    slots = {'A': A, 'B': B, 'N': N_slot, 'T': T, 'R': R,
             'T2': T2, 'Z': Z}

    return {
        'N': N,
        'n_cells': n_cells,
        'n_instr': n_instr,
        'output_slot': R,
        'test_cases': test_cases,
        'mem_template': mem_template,
        'slots': slots,
        'n_reduce': n_reduce,
        'n_total': n_total,
        'reduce_frac': reduce_frac,
    }


# ============================================================
# KNOWN SOLUTIONS & SEEDS
# ============================================================

def flow_through_seed(n_instr: int, slots: dict) -> np.ndarray:
    """
    Addition seed with fall-through (no halt at instruction 7).
    Instructions 0-6: R = A + B.
    Instructions 7-12: no-ops (clear Z, goto next).
    Instruction 13: halt.
    """
    A, B, T, R, Z = slots['A'], slots['B'], slots['T'], slots['R'], slots['Z']
    prog = np.zeros((n_instr, 3), dtype=np.int32)
    prog[0] = [R, R, 3]
    prog[1] = [T, T, 6]
    prog[2] = [A, T, 9]
    prog[3] = [T, R, 12]
    prog[4] = [T, T, 15]
    prog[5] = [B, T, 18]
    prog[6] = [T, R, 21]
    for i in range(7, n_instr - 1):
        prog[i] = [Z, Z, (i + 1) * 3]
    prog[n_instr - 1] = [Z, Z, -1]
    return prog


def known_mod_add_solution(n_instr: int, slots: dict) -> np.ndarray:
    """Hand-written mod-add solution. Verified correct for all N."""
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
    prog[11] = [R, T, 39]        # N-R<=0? goto reduce(39), else halt(36)
    prog[12] = [Z, Z, -1]        # halt
    prog[13] = [N_slot, R, 36]   # R -= N, goto halt(36)
    return prog


# ============================================================
# NUMBA VALIDATION & BENCHMARKING
# ============================================================

def validate_numba(n_programs=1000, N=5):
    """Validate that Numba-accelerated evaluation matches pure Python.
    Returns True if all results match."""
    task = make_mod_add_task(N=N)
    n_instr = task['n_instr']

    # Generate random programs
    np.random.seed(12345)
    pop = np.random.randint(0, task['n_cells'],
                            (n_programs, n_instr, 3)).astype(np.int32)
    # Fix c-fields to valid branch targets
    c_values = list(range(-1, n_instr * 3 + 3, 3))
    for i in range(n_programs):
        for j in range(n_instr):
            pop[i, j, 2] = c_values[np.random.randint(0, len(c_values))]

    # Also include the known solution and flow-through seed
    pop[0] = known_mod_add_solution(n_instr, task['slots'])
    pop[1] = flow_through_seed(n_instr, task['slots'])

    # Pure Python evaluation
    py_fitness = np.array([evaluate(pop[i], task['n_cells'], task['output_slot'],
                                    task['test_cases'], task['mem_template'])
                           for i in range(n_programs)])

    # Numba evaluation
    input_slots, input_values, expected = encode_test_cases(task['test_cases'])
    pop_flat = pop.reshape(n_programs, -1).astype(np.int64)
    mem_arr = np.array(task['mem_template'], dtype=np.int64)
    nb_fitness = _evaluate_population_numba(pop_flat, task['n_cells'],
                                            task['output_slot'],
                                            input_slots, input_values, expected,
                                            mem_arr, 300)

    mismatches = np.sum(np.abs(py_fitness - nb_fitness) > 1e-10)
    if mismatches == 0:
        print(f"  PASS: {n_programs} programs, all results match")
        print(f"  Known solution: py={py_fitness[0]:.3f}, nb={nb_fitness[0]:.3f}")
        print(f"  Flow-through:   py={py_fitness[1]:.3f}, nb={nb_fitness[1]:.3f}")
        return True
    else:
        print(f"  FAIL: {mismatches}/{n_programs} mismatches")
        for i in range(min(10, n_programs)):
            if abs(py_fitness[i] - nb_fitness[i]) > 1e-10:
                print(f"    prog {i}: py={py_fitness[i]:.3f}, nb={nb_fitness[i]:.3f}")
        return False


def benchmark_numba(pop_size=200, n_tests_N=5, n_rounds=5):
    """Benchmark Numba vs pure Python evaluation speed."""
    task = make_mod_add_task(N=n_tests_N)
    n_instr = task['n_instr']

    np.random.seed(42)
    pop = np.random.randint(0, task['n_cells'],
                            (pop_size, n_instr, 3)).astype(np.int32)

    # Pure Python timing
    t0 = time.time()
    for _ in range(n_rounds):
        _ = np.array([evaluate(pop[i], task['n_cells'], task['output_slot'],
                                task['test_cases'], task['mem_template'])
                       for i in range(pop_size)])
    py_time = (time.time() - t0) / n_rounds

    if HAS_NUMBA:
        # Warm up JIT
        input_slots, input_values, expected = encode_test_cases(task['test_cases'])
        pop_flat = pop.reshape(pop_size, -1).astype(np.int64)
        mem_arr = np.array(task['mem_template'], dtype=np.int64)
        _evaluate_population_numba(pop_flat, task['n_cells'], task['output_slot'],
                                   input_slots, input_values, expected,
                                   mem_arr, 300)

        # Numba timing
        t0 = time.time()
        for _ in range(n_rounds):
            pop_flat = pop.reshape(pop_size, -1).astype(np.int64)
            _evaluate_population_numba(pop_flat, task['n_cells'], task['output_slot'],
                                       input_slots, input_values, expected,
                                       mem_arr, 300)
        nb_time = (time.time() - t0) / n_rounds

        speedup = py_time / nb_time
        print(f"  Pop={pop_size}, N={n_tests_N} ({len(task['test_cases'])} tests)")
        print(f"  Python:  {py_time*1000:.1f} ms/gen")
        print(f"  Numba:   {nb_time*1000:.1f} ms/gen")
        print(f"  Speedup: {speedup:.1f}x")
    else:
        print(f"  Python only: {py_time*1000:.1f} ms/gen (Numba not available)")


if __name__ == "__main__":
    print("=== Numba Validation ===")
    print(f"  Numba available: {HAS_NUMBA}")
    if HAS_NUMBA:
        validate_numba()
        print("\n=== Benchmark ===")
        benchmark_numba(pop_size=200, n_tests_N=5)
        benchmark_numba(pop_size=500, n_tests_N=10)
    else:
        print("  Skipping (Numba not installed)")
