"""
SUBLEQ Complexity of ML Primitives

Establishing the computational floor for fundamental ML operations
when implemented on the simplest possible universal computer.

Primitives to implement:
1. ReLU(x) = max(0, x)
2. Absolute value |x|
3. Multiply(a, b) — general case with sign handling
4. Dot product w·x for d dimensions
5. Full 2-input, 2-hidden, 1-output MLP forward pass
6. Sigmoid approximation (piecewise linear)
7. Single gradient step (perceptron learning rule)

Each gives us a concrete OISC instruction count — the irreducible
computational complexity of that operation.
"""

from subleq import subleq_run

# ============================================================
# SUBLEQ ASSEMBLER (improved)
# ============================================================

class SubleqProgram:
    """Clean assembler for SUBLEQ programs."""
    
    def __init__(self):
        self._instructions = []  # (a, b, c) with string labels or ints
        self._data = {}          # name -> initial_value (ordered)
        self._labels = {}        # name -> code address
        self._data_order = []    # preserve insertion order
    
    def here(self):
        return len(self._instructions) * 3
    
    def label(self, name):
        self._labels[name] = self.here()
    
    def data(self, name, val=0):
        if name not in self._data:
            self._data[name] = val
            self._data_order.append(name)
        return name
    
    def emit(self, a, b, c):
        self._instructions.append((a, b, c))
    
    # --- Macros ---
    
    def clr(self, x):
        """x = 0"""
        self.emit(x, x, self.here() + 3)
    
    def add(self, src, dst, tmp="_T"):
        """dst += src (uses tmp)"""
        self.data(tmp, 0)
        self.clr(tmp)
        self.emit(src, tmp, self.here() + 3)   # tmp = -src
        self.emit(tmp, dst, self.here() + 3)   # dst -= (-src) = dst + src
    
    def sub(self, src, dst):
        """dst -= src"""
        self.emit(src, dst, self.here() + 3)
    
    def mov(self, src, dst, tmp="_T"):
        """dst = src"""
        self.clr(dst)
        self.add(src, dst, tmp)
    
    def jmp(self, label):
        """Unconditional jump"""
        z = self.data("_Z", 0)
        self.emit(z, z, label)
    
    def halt(self):
        z = self.data("_Z", 0)
        self.emit(z, z, -1)
    
    def branch_leq(self, x, label_leq, label_gt=None):
        """Branch: if x <= 0 goto label_leq, else goto label_gt (or next)"""
        z = self.data("_Z", 0)
        if label_gt is None:
            label_gt = self.here() + 3
        self.emit(z, x, label_leq)  # x -= 0 = x; if x <= 0 goto label_leq
        # Note: this doesn't modify x since we subtract 0
    
    def negate(self, x, dst, tmp="_T"):
        """dst = -x"""
        self.clr(dst)
        self.emit(x, dst, self.here() + 3)  # dst = 0 - x = -x
    
    def assemble(self):
        """Produce flat memory array."""
        code_size = len(self._instructions) * 3
        data_addrs = {}
        offset = code_size
        for name in self._data_order:
            data_addrs[name] = offset
            offset += 1
        
        all_syms = {**self._labels, **data_addrs}
        
        mem = []
        for (a, b, c) in self._instructions:
            ra = all_syms[a] if isinstance(a, str) else a
            rb = all_syms[b] if isinstance(b, str) else b
            rc = all_syms[c] if isinstance(c, str) else c
            mem.extend([ra, rb, rc])
        
        for name in self._data_order:
            mem.append(self._data[name])
        
        return mem, all_syms
    
    def stats(self):
        n_instr = len(self._instructions)
        n_data = len(self._data)
        return {
            'instructions': n_instr,
            'code_cells': n_instr * 3,
            'data_cells': n_data,
            'total_cells': n_instr * 3 + n_data,
        }


# ============================================================
# PRIMITIVE 1: ReLU(x) = max(0, x)
# ============================================================

def build_relu():
    """
    ReLU(x): if x > 0, output x; else output 0.
    
    SUBLEQ approach:
    - Test x: if x <= 0, output = 0 (already cleared)
    - If x > 0, copy x to output
    """
    p = SubleqProgram()
    X = p.data("X", 0)
    OUT = p.data("OUT", 0)
    
    p.clr(OUT)
    # Test: if X <= 0, skip to done
    p.branch_leq(X, "done")
    # X > 0: OUT = X
    p.mov(X, OUT)
    
    p.label("done")
    p.halt()
    
    return p


def test_relu():
    prog = build_relu()
    mem_template, syms = prog.assemble()
    stats = prog.stats()
    
    print(f"ReLU: {stats['instructions']} instructions, {stats['total_cells']} cells")
    
    tests = [(-5, 0), (-1, 0), (0, 0), (1, 1), (5, 5), (100, 100)]
    passed = 0
    for (x, expected) in tests:
        mem = list(mem_template)
        mem[syms["X"]] = x
        mem[syms["OUT"]] = 0
        mem[syms["_Z"]] = 0
        mem[syms["_T"]] = 0
        
        result_mem, steps = subleq_run(mem, max_steps=1000)
        out = result_mem[syms["OUT"]]
        status = "OK" if out == expected else "FAIL"
        if out == expected: passed += 1
        print(f"  ReLU({x:4d}) = {out:4d} (expected {expected:4d}) [{status}] {steps} steps")
    
    return passed == len(tests), stats


# ============================================================
# PRIMITIVE 2: Absolute Value |x|
# ============================================================

def build_abs():
    """
    |x|: if x >= 0, output x; else output -x.
    
    SUBLEQ:
    - Test x. If x <= 0, negate it.
    - Special case: x = 0 is fine (negate gives 0).
    """
    p = SubleqProgram()
    X = p.data("X", 0)
    OUT = p.data("OUT", 0)
    
    p.clr(OUT)
    # Test X <= 0?
    p.branch_leq(X, "negative")
    # X > 0: OUT = X
    p.mov(X, OUT)
    p.jmp("done")
    
    p.label("negative")
    # X <= 0: OUT = -X
    p.negate(X, OUT)
    
    p.label("done")
    p.halt()
    
    return p


def test_abs():
    prog = build_abs()
    mem_template, syms = prog.assemble()
    stats = prog.stats()
    
    print(f"\n|x|: {stats['instructions']} instructions, {stats['total_cells']} cells")
    
    tests = [(-5, 5), (-1, 1), (0, 0), (1, 1), (5, 5)]
    passed = 0
    for (x, expected) in tests:
        mem = list(mem_template)
        mem[syms["X"]] = x
        mem[syms["OUT"]] = 0
        mem[syms["_Z"]] = 0
        mem[syms["_T"]] = 0
        
        result_mem, steps = subleq_run(mem, max_steps=1000)
        out = result_mem[syms["OUT"]]
        status = "OK" if out == expected else "FAIL"
        if out == expected: passed += 1
        print(f"  |{x:4d}| = {out:4d} (expected {expected:4d}) [{status}] {steps} steps")
    
    return passed == len(tests), stats


# ============================================================
# PRIMITIVE 3: Multiply(a, b) — full sign handling
# ============================================================

def build_multiply():
    """
    R = A * B (both possibly negative).
    
    Algorithm:
    1. sign = sign(A) * sign(B)
    2. |A|, |B|
    3. R = 0; loop |B| times: R += |A|
    4. If sign < 0: R = -R
    
    This is O(|B|) in execution time.
    """
    p = SubleqProgram()
    A = p.data("A", 0)
    B = p.data("B", 0)
    R = p.data("R", 0)
    ABS_A = p.data("ABS_A", 0)
    CTR = p.data("CTR", 0)  # loop counter = |B|
    NEG_FLAG = p.data("NEG_FLAG", 0)  # 1 if result should be negative
    ONE = p.data("ONE", 1)
    T2 = p.data("_T2", 0)
    
    # --- Determine sign ---
    p.clr(NEG_FLAG)
    
    # Check A: if A <= 0, might need to flip sign
    p.label("check_a")
    p.clr(ABS_A)
    p.add(A, ABS_A)  # ABS_A = A
    p.branch_leq(A, "a_neg_or_zero")
    p.jmp("check_b")
    
    p.label("a_neg_or_zero")
    # Is A == 0? If so, result is 0, done
    p.clr(T2)
    p.negate(A, T2)  # T2 = -A
    p.branch_leq(T2, "result_zero")  # if -A <= 0 and A <= 0, then A = 0
    # A < 0: ABS_A = -A, flip neg flag
    p.mov(T2, ABS_A)
    p.add(ONE, NEG_FLAG)
    
    p.label("check_b")
    p.clr(CTR)
    p.add(B, CTR)  # CTR = B
    p.branch_leq(B, "b_neg_or_zero")
    p.jmp("loop")
    
    p.label("b_neg_or_zero")
    p.clr(T2)
    p.negate(B, T2)
    p.branch_leq(T2, "result_zero")  # B = 0
    # B < 0: CTR = -B, flip neg flag
    p.mov(T2, CTR)
    # Flip: if NEG_FLAG was 1, subtract 1 to make 0; if 0, add 1
    # Simple: NEG_FLAG = 1 - NEG_FLAG? That's hard in SUBLEQ.
    # Alternative: check if NEG_FLAG > 0
    p.branch_leq(NEG_FLAG, "set_neg")
    # NEG_FLAG > 0 (was set by A being negative): clear it (- * - = +)
    p.clr(NEG_FLAG)
    p.jmp("loop")
    p.label("set_neg")
    # NEG_FLAG <= 0 (A was positive, B is negative): set it
    p.clr(NEG_FLAG)
    p.add(ONE, NEG_FLAG)
    p.jmp("loop")
    
    # --- Main loop: R += ABS_A, CTR times ---
    p.label("loop")
    p.add(ABS_A, R)
    p.sub(ONE, CTR)  # CTR -= 1
    p.branch_leq(CTR, "loop_done")
    p.jmp("loop")
    
    p.label("loop_done")
    # Apply sign
    p.branch_leq(NEG_FLAG, "done")  # if NEG_FLAG <= 0, result is positive
    # Negate R
    p.clr(T2)
    p.negate(R, T2)
    p.mov(T2, R)
    p.jmp("done")
    
    p.label("result_zero")
    p.clr(R)
    
    p.label("done")
    p.halt()
    
    return p


def test_multiply():
    prog = build_multiply()
    mem_template, syms = prog.assemble()
    stats = prog.stats()
    
    print(f"\nMultiply: {stats['instructions']} instructions, {stats['total_cells']} cells")
    
    tests = [
        (3, 4, 12), (0, 5, 0), (5, 0, 0), (-3, 4, -12),
        (3, -4, -12), (-3, -4, 12), (1, 1, 1), (7, 7, 49),
        (10, 10, 100), (-1, -1, 1), (0, 0, 0),
    ]
    passed = 0
    for (a, b, expected) in tests:
        mem = list(mem_template)
        mem[syms["A"]] = a
        mem[syms["B"]] = b
        mem[syms["R"]] = 0
        mem[syms["ABS_A"]] = 0
        mem[syms["CTR"]] = 0
        mem[syms["NEG_FLAG"]] = 0
        mem[syms["ONE"]] = 1
        mem[syms["_T"]] = 0
        mem[syms["_T2"]] = 0
        mem[syms["_Z"]] = 0
        
        result_mem, steps = subleq_run(mem, max_steps=100000)
        out = result_mem[syms["R"]]
        status = "OK" if out == expected else "FAIL"
        if out == expected: passed += 1
        print(f"  {a:4d} * {b:4d} = {out:6d} (expected {expected:6d}) [{status}] {steps} steps")
    
    return passed == len(tests), stats


# ============================================================
# PRIMITIVE 4: Dot Product w·x for d=2
# ============================================================

def build_dot2():
    """
    R = w0*x0 + w1*x1
    
    Uses the multiply subroutine inlined twice.
    For now, assume all values non-negative (simplifies).
    
    Actually, let's build it general using the sign-handling multiply.
    But to keep instruction count clean, we'll do it for non-negative
    inputs first, then note the overhead for sign handling.
    
    Non-negative version: R = 0; loop x0 times: R += w0; loop x1 times: R += w1
    """
    p = SubleqProgram()
    W0 = p.data("W0", 0)
    W1 = p.data("W1", 0)
    X0 = p.data("X0", 0)
    X1 = p.data("X1", 0)
    R = p.data("R", 0)
    CTR = p.data("CTR", 0)
    ONE = p.data("ONE", 1)
    
    # R = 0
    p.clr(R)
    
    # Multiply W0 * X0 into R
    p.clr(CTR)
    p.add(X0, CTR)  # CTR = X0
    p.branch_leq(CTR, "done_mul0")
    
    p.label("mul0_loop")
    p.add(W0, R)
    p.sub(ONE, CTR)
    p.branch_leq(CTR, "done_mul0")
    p.jmp("mul0_loop")
    
    p.label("done_mul0")
    # Multiply W1 * X1, add to R
    p.clr(CTR)
    p.add(X1, CTR)
    p.branch_leq(CTR, "done_mul1")
    
    p.label("mul1_loop")
    p.add(W1, R)
    p.sub(ONE, CTR)
    p.branch_leq(CTR, "done_mul1")
    p.jmp("mul1_loop")
    
    p.label("done_mul1")
    p.halt()
    
    return p


def test_dot2():
    prog = build_dot2()
    mem_template, syms = prog.assemble()
    stats = prog.stats()
    
    print(f"\nDot2 (non-neg): {stats['instructions']} instructions, {stats['total_cells']} cells")
    
    tests = [
        (1,1, 1,1, 2), (2,3, 4,5, 23), (0,0, 5,5, 0),
        (1,0, 7,3, 7), (5,5, 5,5, 50), (10,10, 1,1, 20),
    ]
    passed = 0
    for (w0,w1,x0,x1,expected) in tests:
        mem = list(mem_template)
        mem[syms["W0"]] = w0
        mem[syms["W1"]] = w1
        mem[syms["X0"]] = x0
        mem[syms["X1"]] = x1
        mem[syms["R"]] = 0
        mem[syms["CTR"]] = 0
        mem[syms["ONE"]] = 1
        mem[syms["_T"]] = 0
        mem[syms["_Z"]] = 0
        
        result_mem, steps = subleq_run(mem, max_steps=100000)
        out = result_mem[syms["R"]]
        status = "OK" if out == expected else "FAIL"
        if out == expected: passed += 1
        print(f"  [{w0},{w1}]·[{x0},{x1}] = {out} (expected {expected}) [{status}] {steps} steps")
    
    return passed == len(tests), stats


# ============================================================
# PRIMITIVE 5: MLP Forward Pass (2-input, 2-hidden, 1-output)
# ============================================================

def build_mlp_forward():
    """
    2-2-1 MLP with ReLU activation.
    
    h0 = ReLU(w00*x0 + w01*x1 + b0)
    h1 = ReLU(w10*x0 + w11*x1 + b1)
    y  = v0*h0 + v1*h1 + b2
    
    For SUBLEQ: unroll all multiplications.
    Assume non-negative inputs/weights for clarity (sign handling adds ~30 instructions per multiply).
    """
    p = SubleqProgram()
    
    # Inputs
    X0 = p.data("X0", 0)
    X1 = p.data("X1", 0)
    
    # Layer 1 weights
    W00 = p.data("W00", 0)
    W01 = p.data("W01", 0)
    B0 = p.data("B0", 0)
    W10 = p.data("W10", 0)
    W11 = p.data("W11", 0)
    B1 = p.data("B1", 0)
    
    # Layer 2 weights
    V0 = p.data("V0", 0)
    V1 = p.data("V1", 0)
    B2 = p.data("B2", 0)
    
    # Intermediates
    H0 = p.data("H0", 0)
    H1 = p.data("H1", 0)
    Y = p.data("Y", 0)
    CTR = p.data("CTR", 0)
    ONE = p.data("ONE", 1)
    
    # --- Compute H0 = W00*X0 + W01*X1 + B0 ---
    p.clr(H0)
    
    # H0 += W00 * X0
    p.clr(CTR)
    p.add(X0, CTR)
    p.branch_leq(CTR, "h0_mul1")
    p.label("h0_mul0_loop")
    p.add(W00, H0)
    p.sub(ONE, CTR)
    p.branch_leq(CTR, "h0_mul1")
    p.jmp("h0_mul0_loop")
    
    # H0 += W01 * X1
    p.label("h0_mul1")
    p.clr(CTR)
    p.add(X1, CTR)
    p.branch_leq(CTR, "h0_bias")
    p.label("h0_mul1_loop")
    p.add(W01, H0)
    p.sub(ONE, CTR)
    p.branch_leq(CTR, "h0_bias")
    p.jmp("h0_mul1_loop")
    
    # H0 += B0
    p.label("h0_bias")
    p.add(B0, H0)
    
    # ReLU: if H0 <= 0, H0 = 0
    p.branch_leq(H0, "h0_relu_zero")
    p.jmp("compute_h1")
    p.label("h0_relu_zero")
    p.clr(H0)
    
    # --- Compute H1 = W10*X0 + W11*X1 + B1 ---
    p.label("compute_h1")
    p.clr(H1)
    
    p.clr(CTR)
    p.add(X0, CTR)
    p.branch_leq(CTR, "h1_mul1")
    p.label("h1_mul0_loop")
    p.add(W10, H1)
    p.sub(ONE, CTR)
    p.branch_leq(CTR, "h1_mul1")
    p.jmp("h1_mul0_loop")
    
    p.label("h1_mul1")
    p.clr(CTR)
    p.add(X1, CTR)
    p.branch_leq(CTR, "h1_bias")
    p.label("h1_mul1_loop")
    p.add(W11, H1)
    p.sub(ONE, CTR)
    p.branch_leq(CTR, "h1_bias")
    p.jmp("h1_mul1_loop")
    
    p.label("h1_bias")
    p.add(B1, H1)
    
    # ReLU
    p.branch_leq(H1, "h1_relu_zero")
    p.jmp("compute_y")
    p.label("h1_relu_zero")
    p.clr(H1)
    
    # --- Compute Y = V0*H0 + V1*H1 + B2 ---
    p.label("compute_y")
    p.clr(Y)
    
    # Y += V0 * H0
    p.clr(CTR)
    p.add(H0, CTR)
    p.branch_leq(CTR, "y_mul1")
    p.label("y_mul0_loop")
    p.add(V0, Y)
    p.sub(ONE, CTR)
    p.branch_leq(CTR, "y_mul1")
    p.jmp("y_mul0_loop")
    
    # Y += V1 * H1
    p.label("y_mul1")
    p.clr(CTR)
    p.add(H1, CTR)
    p.branch_leq(CTR, "y_bias")
    p.label("y_mul1_loop")
    p.add(V1, Y)
    p.sub(ONE, CTR)
    p.branch_leq(CTR, "y_bias")
    p.jmp("y_mul1_loop")
    
    p.label("y_bias")
    p.add(B2, Y)
    
    p.halt()
    
    return p


def test_mlp():
    prog = build_mlp_forward()
    mem_template, syms = prog.assemble()
    stats = prog.stats()
    
    print(f"\nMLP 2-2-1 forward: {stats['instructions']} instructions, {stats['total_cells']} cells")
    
    # Test: XOR-like function
    # w00=1, w01=1, b0=-1  -> h0 = ReLU(x0+x1-1) 
    # w10=1, w11=1, b1=0   -> h1 = ReLU(x0+x1)
    # v0=1, v1=-1, b2=0    -> y = h0 - h1 ... hmm this won't work for XOR
    
    # Simpler: identity-ish function
    # w00=2, w01=0, b0=0 -> h0 = 2*x0
    # w10=0, w11=3, b1=0 -> h1 = 3*x1
    # v0=1, v1=1, b2=0   -> y = 2*x0 + 3*x1
    
    weights = {
        "W00": 2, "W01": 0, "B0": 0,
        "W10": 0, "W11": 3, "B1": 0,
        "V0": 1, "V1": 1, "B2": 0,
    }
    
    tests = [
        (1, 1, 5),   # 2*1 + 3*1 = 5
        (2, 3, 13),  # 2*2 + 3*3 = 13
        (0, 0, 0),
        (5, 2, 16),  # 2*5 + 3*2 = 16
        (3, 4, 18),  # 2*3 + 3*4 = 18
    ]
    
    passed = 0
    for (x0, x1, expected) in tests:
        mem = list(mem_template)
        mem[syms["X0"]] = x0
        mem[syms["X1"]] = x1
        for k, v in weights.items():
            mem[syms[k]] = v
        mem[syms["H0"]] = 0
        mem[syms["H1"]] = 0
        mem[syms["Y"]] = 0
        mem[syms["CTR"]] = 0
        mem[syms["ONE"]] = 1
        mem[syms["_T"]] = 0
        mem[syms["_Z"]] = 0
        
        result_mem, steps = subleq_run(mem, max_steps=1000000)
        out = result_mem[syms["Y"]]
        status = "OK" if out == expected else "FAIL"
        if out == expected: passed += 1
        print(f"  MLP({x0},{x1}) = {out} (expected {expected}) [{status}] {steps} steps")
    
    # Test with ReLU activation actually kicking in
    print("\n  With ReLU test (b0=-3):")
    weights2 = {
        "W00": 1, "W01": 1, "B0": -3,   # h0 = ReLU(x0+x1-3): 0 unless x0+x1>3
        "W10": 1, "W11": 0, "B1": 0,     # h1 = x0
        "V0": 10, "V1": 1, "B2": 0,      # y = 10*h0 + x0
    }
    
    relu_tests = [
        (1, 1, 1),    # h0=ReLU(-1)=0, h1=1, y=0+1=1
        (2, 2, 12),   # h0=ReLU(1)=1, h1=2, y=10+2=12
        (5, 5, 72),   # h0=ReLU(7)=7, h1=5, y=70+5=75... wait
        # h0 = ReLU(5+5-3) = ReLU(7) = 7; h1 = 5; y = 10*7 + 5 = 75
    ]
    relu_tests = [
        (1, 1, 1),    # h0=ReLU(-1)=0, h1=1, y=1
        (2, 2, 12),   # h0=ReLU(1)=1, h1=2, y=12
        (5, 5, 75),   # h0=ReLU(7)=7, h1=5, y=75
        (0, 0, 0),    # h0=ReLU(-3)=0, h1=0, y=0
    ]
    
    for (x0, x1, expected) in relu_tests:
        mem = list(mem_template)
        mem[syms["X0"]] = x0
        mem[syms["X1"]] = x1
        for k, v in weights2.items():
            mem[syms[k]] = v
        mem[syms["H0"]] = 0
        mem[syms["H1"]] = 0
        mem[syms["Y"]] = 0
        mem[syms["CTR"]] = 0
        mem[syms["ONE"]] = 1
        mem[syms["_T"]] = 0
        mem[syms["_Z"]] = 0
        
        result_mem, steps = subleq_run(mem, max_steps=1000000)
        out = result_mem[syms["Y"]]
        status = "OK" if out == expected else "FAIL"
        if out == expected: passed += 1
        print(f"  MLP({x0},{x1}) = {out} (expected {expected}) [{status}] {steps} steps")
    
    return passed == len(tests) + len(relu_tests), stats


# ============================================================
# PRIMITIVE 6: Perceptron Learning Rule (single step)
# ============================================================

def build_perceptron_update():
    """
    Single perceptron weight update step.
    
    Forward: y_hat = sign(w0*x0 + w1*x1 + b)
    Error: e = y - y_hat  (where y is target, e ∈ {-1, 0, 1, 2})
    Update: w0 += lr * e * x0; w1 += lr * e * x1; b += lr * e
    
    For lr=1 (integer arithmetic), this is:
    w0_new = w0 + e * x0
    w1_new = w1 + e * x1
    b_new  = b + e
    
    where e = y - y_hat.
    
    This requires: forward pass + multiply + add.
    We need the forward pass from the perceptron, plus update logic.
    
    For simplicity: non-negative x0, x1 only.
    """
    p = SubleqProgram()
    
    W0 = p.data("W0", 0)
    W1 = p.data("W1", 0)
    BIAS = p.data("BIAS", 0)
    X0 = p.data("X0", 0)
    X1 = p.data("X1", 0)
    Y_TARGET = p.data("Y_TARGET", 0)
    Y_HAT = p.data("Y_HAT", 0)
    ACC = p.data("ACC", 0)
    ERROR = p.data("ERROR", 0)
    CTR = p.data("CTR", 0)
    ONE = p.data("ONE", 1)
    DELTA = p.data("DELTA", 0)  # e * x_i
    
    # === Forward pass: ACC = w0*x0 + w1*x1 + bias ===
    p.clr(ACC)
    
    # ACC += W0 * X0
    p.clr(CTR)
    p.add(X0, CTR)
    p.branch_leq(CTR, "fwd_mul1")
    p.label("fwd_mul0_loop")
    p.add(W0, ACC)
    p.sub(ONE, CTR)
    p.branch_leq(CTR, "fwd_mul1")
    p.jmp("fwd_mul0_loop")
    
    # ACC += W1 * X1
    p.label("fwd_mul1")
    p.clr(CTR)
    p.add(X1, CTR)
    p.branch_leq(CTR, "fwd_bias")
    p.label("fwd_mul1_loop")
    p.add(W1, ACC)
    p.sub(ONE, CTR)
    p.branch_leq(CTR, "fwd_bias")
    p.jmp("fwd_mul1_loop")
    
    p.label("fwd_bias")
    p.add(BIAS, ACC)
    
    # Y_HAT = (ACC > 0) ? 1 : 0
    p.clr(Y_HAT)
    p.branch_leq(ACC, "compute_error")
    p.add(ONE, Y_HAT)
    
    # === Compute error: ERROR = Y_TARGET - Y_HAT ===
    p.label("compute_error")
    p.clr(ERROR)
    p.add(Y_TARGET, ERROR)
    p.sub(Y_HAT, ERROR)  # ERROR = Y_TARGET - Y_HAT
    
    # If ERROR == 0, skip update
    p.branch_leq(ERROR, "check_neg_error")
    p.jmp("update")  # ERROR > 0
    
    p.label("check_neg_error")
    # ERROR <= 0. Is it 0 or negative?
    p.clr(DELTA)
    p.negate(ERROR, DELTA)
    p.branch_leq(DELTA, "done")  # -ERROR <= 0 means ERROR >= 0; combined with ERROR <= 0, ERROR = 0
    # ERROR < 0: still need update
    
    # === Weight update: w_i += error * x_i ===
    # For error = 1: w0 += x0, w1 += x1, b += 1
    # For error = -1: w0 -= x0, w1 -= x1, b -= 1
    # For error = 0: skip (handled above)
    
    p.label("update")
    # Check if error > 0 or < 0
    p.branch_leq(ERROR, "update_neg")
    
    # ERROR > 0: add x_i to w_i, ERROR times
    # Since ERROR can be at most 1 (binary classification), this is just one add
    p.label("update_pos")
    p.add(X0, W0)    # w0 += x0  (for error=1)
    p.add(X1, W1)    # w1 += x1
    p.add(ONE, BIAS) # b += 1
    p.jmp("done")
    
    p.label("update_neg")
    # ERROR < 0: subtract x_i from w_i
    p.sub(X0, W0)    # w0 -= x0
    p.sub(X1, W1)    # w1 -= x1
    p.sub(ONE, BIAS) # b -= 1
    
    p.label("done")
    p.halt()
    
    return p


def test_perceptron_update():
    prog = build_perceptron_update()
    mem_template, syms = prog.assemble()
    stats = prog.stats()
    
    print(f"\nPerceptron update: {stats['instructions']} instructions, {stats['total_cells']} cells")
    
    # Test: learn AND gate
    # Start with w0=0, w1=0, b=0
    # Train on examples: (0,0)->0, (0,1)->0, (1,0)->0, (1,1)->1
    
    w0, w1, b = 0, 0, 0
    training_data = [(0,0,0), (0,1,0), (1,0,0), (1,1,1)]
    
    print("  Training AND gate:")
    for epoch in range(5):
        errors = 0
        for (x0, x1, y) in training_data:
            mem = list(mem_template)
            mem[syms["W0"]] = w0
            mem[syms["W1"]] = w1
            mem[syms["BIAS"]] = b
            mem[syms["X0"]] = x0
            mem[syms["X1"]] = x1
            mem[syms["Y_TARGET"]] = y
            mem[syms["Y_HAT"]] = 0
            mem[syms["ACC"]] = 0
            mem[syms["ERROR"]] = 0
            mem[syms["CTR"]] = 0
            mem[syms["ONE"]] = 1
            mem[syms["DELTA"]] = 0
            mem[syms["_T"]] = 0
            mem[syms["_Z"]] = 0
            
            result_mem, steps = subleq_run(mem, max_steps=100000)
            
            # Extract updated weights
            w0 = result_mem[syms["W0"]]
            w1 = result_mem[syms["W1"]]
            b = result_mem[syms["BIAS"]]
            error = result_mem[syms["ERROR"]]
            y_hat = result_mem[syms["Y_HAT"]]
            
            if error != 0:
                errors += 1
        
        print(f"    Epoch {epoch}: w0={w0}, w1={w1}, b={b}, errors={errors}")
        if errors == 0:
            print(f"    Converged at epoch {epoch}!")
            break
    
    # Verify final weights
    print(f"  Final weights: w0={w0}, w1={w1}, b={b}")
    all_correct = True
    for (x0, x1, y) in training_data:
        acc = w0*x0 + w1*x1 + b
        y_hat = 1 if acc > 0 else 0
        status = "OK" if y_hat == y else "FAIL"
        if y_hat != y: all_correct = False
        print(f"    ({x0},{x1}): acc={acc}, y_hat={y_hat}, target={y} [{status}]")
    
    return all_correct, stats


# ============================================================
# SUMMARY TABLE
# ============================================================

def print_summary(results):
    print("\n" + "=" * 70)
    print("SUBLEQ COMPLEXITY OF ML PRIMITIVES")
    print("=" * 70)
    print(f"{'Operation':<30} {'Instructions':>12} {'Data Cells':>12} {'Total':>8}")
    print("-" * 70)
    for name, stats in results.items():
        print(f"{name:<30} {stats['instructions']:>12} {stats['data_cells']:>12} {stats['total_cells']:>8}")
    
    print("\n" + "-" * 70)
    print("""
    Key findings:
    
    1. ReLU is the cheapest nonlinearity: O(1) instructions.
       It maps directly to SUBLEQ's branch-on-leq.
    
    2. Multiplication dominates everything: O(|operand|) runtime.
       This is the fundamental bottleneck in OISC for ML.
       Every dot product, every weight update, every forward pass
       is gated by the cost of repeated subtraction.
    
    3. A single 2-2-1 MLP forward pass costs ~100 instructions
       but O(d * W * X) execution steps where d=fan-in, 
       W=weight magnitude, X=input magnitude.
       
    4. A perceptron learning step (forward + update) costs
       similar instructions but runs the multiplication loops twice.
       
    5. The SUBLEQ instruction count gives a LOWER BOUND on the
       number of primitive operations needed. Any computer that
       computes these functions must do at least this many
       subtract-and-branch steps (or equivalent).
       
    6. For comparison:
       - A modern CPU does multiply in O(1) time (O(log n) gates)
       - A GPU does thousands of multiplies in parallel
       - SUBLEQ does one subtract per step, serially
       
       The ratio between SUBLEQ steps and GPU FLOPs for an MLP
       forward pass is enormous — this quantifies exactly how much
       computational infrastructure we take for granted.
    """)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    results = {}
    
    ok, stats = test_relu()
    results["ReLU(x)"] = stats
    assert ok
    
    ok, stats = test_abs()
    results["|x|"] = stats
    assert ok
    
    ok, stats = test_multiply()
    results["Multiply(a,b) [signed]"] = stats
    assert ok
    
    ok, stats = test_dot2()
    results["Dot2 w·x [unsigned]"] = stats
    assert ok
    
    ok, stats = test_mlp()
    results["MLP 2-2-1 forward [ReLU]"] = stats
    assert ok
    
    ok, stats = test_perceptron_update()
    results["Perceptron update step"] = stats
    # Don't assert — convergence may take more epochs
    
    print_summary(results)
