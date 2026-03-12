"""
SUBLEQ: SUBtract and branch if Less-than or EQual to zero.
One instruction: mem[b] = mem[b] - mem[a]; if mem[b] <= 0: goto c; else: next.

We build:
1. A SUBLEQ interpreter
2. A SUBLEQ program for 10-digit addition
3. A SUBLEQ program for a single perceptron forward pass
"""

# ============================================================
# SUBLEQ INTERPRETER
# ============================================================

def subleq_run(mem, max_steps=1_000_000, trace=False, halt_addr=-1):
    """
    Execute SUBLEQ program in memory.
    Program counter starts at 0.
    Halt when PC goes negative (convention: c = -1 or any negative).
    mem is modified in place.
    """
    mem = list(mem)  # copy
    pc = 0
    steps = 0
    while 0 <= pc < len(mem):
        if steps >= max_steps:
            raise RuntimeError(f"Exceeded {max_steps} steps")
        a, b, c = mem[pc], mem[pc+1], mem[pc+2]
        if trace:
            print(f"  step={steps} pc={pc} a={a} b={b} c={c} mem[a]={mem[a]} mem[b]={mem[b]}")
        mem[b] = mem[b] - mem[a]
        if mem[b] <= 0:
            pc = c
        else:
            pc += 3
        steps += 1
        if pc < 0:
            break
    return mem, steps


# ============================================================
# SUBLEQ PRIMITIVES (macros that compile to SUBLEQ triples)
# ============================================================

class SubleqAssembler:
    """Assembler that compiles high-level ops into SUBLEQ triples."""
    
    def __init__(self):
        self.code = []  # list of (a, b, c) or symbolic refs
        self.data_section = {}  # label -> value
        self.labels = {}  # label -> address
        self._temp_counter = 0
        self._data_counter = 0
    
    def _alloc_temp(self, value=0):
        """Allocate a temporary memory cell with initial value."""
        name = f"_t{self._temp_counter}"
        self._temp_counter += 1
        self.data_section[name] = value
        return name
    
    def _alloc_data(self, name, value=0):
        """Allocate a named data cell."""
        self.data_section[name] = value
        return name
    
    def here(self):
        """Current code position (in triples)."""
        return len(self.code) * 3
    
    def label(self, name):
        """Mark current position with a label."""
        self.labels[name] = self.here()
    
    def emit(self, a, b, c):
        """Emit one SUBLEQ instruction."""
        self.code.append((a, b, c))
    
    def assemble(self):
        """
        Resolve all symbolic references and produce flat memory.
        Data section follows code section.
        """
        # First pass: assign addresses to data
        data_start = len(self.code) * 3
        data_addrs = {}
        offset = data_start
        for name, val in self.data_section.items():
            data_addrs[name] = offset
            offset += 1
        
        # Merge labels
        all_syms = {**self.labels, **data_addrs}
        
        # Second pass: resolve
        mem = []
        for (a, b, c) in self.code:
            ra = all_syms[a] if isinstance(a, str) else a
            rb = all_syms[b] if isinstance(b, str) else b
            rc = all_syms[c] if isinstance(c, str) else c
            mem.extend([ra, rb, rc])
        
        # Append data section
        for name, val in self.data_section.items():
            mem.append(val)
        
        return mem, all_syms


def build_addition_program():
    """
    SUBLEQ program that adds two 10-digit numbers.
    
    Strategy: We work digit-by-digit from least significant to most significant.
    For each digit position i (0=ones, 9=ten-billions):
        result[i] = digit_a[i] + digit_b[i] + carry_in
        if result[i] >= 10: result[i] -= 10; carry = 1
        else: carry = 0
    
    In SUBLEQ, we don't have addition directly, but:
        To add X to Y: subtract (-X) from Y, i.e. Y = Y - (-X)
    
    So we negate first, then subtract.
    
    We store digits in memory, plus constants we need.
    """
    # Rather than use the assembler for clarity, let's build it more directly.
    # We'll construct memory manually with careful addressing.
    
    # --- Data Layout ---
    # We'll put data first for simplicity, then code after.
    # Actually, SUBLEQ convention: code and data share the same memory.
    # Let's put data at high addresses and code at low addresses.
    
    # For a clean implementation, let's use the assembler.
    
    asm = SubleqAssembler()
    
    # Allocate data cells
    ZERO = asm._alloc_data("ZERO", 0)
    ONE = asm._alloc_data("ONE", 1)
    NEG_ONE = asm._alloc_data("NEG_ONE", -1)
    TEN = asm._alloc_data("TEN", 10)
    NEG_TEN = asm._alloc_data("NEG_TEN", -10)
    CARRY = asm._alloc_data("CARRY", 0)
    TEMP = asm._alloc_data("TEMP", 0)
    TEMP2 = asm._alloc_data("TEMP2", 0)
    NEG_TEMP = asm._alloc_data("NEG_TEMP", 0)
    
    # Input digits (least significant first): A[0..9], B[0..9]
    A = [asm._alloc_data(f"A{i}", 0) for i in range(10)]
    B = [asm._alloc_data(f"B{i}", 0) for i in range(10)]
    # Output: R[0..10] (11 digits for potential overflow)
    R = [asm._alloc_data(f"R{i}", 0) for i in range(11)]
    
    # SUBLEQ macros using emit:
    # CLR(x): x = 0  ->  sub x,x,next (x = x - x = 0)
    def CLR(x):
        asm.emit(x, x, asm.here() + 3)  # x -= x; always <= 0, goto next
    
    # We need forward references, so let's build this differently.
    # The assembler approach with string labels is better.
    
    # Actually, let's just write raw SUBLEQ. It'll be more honest and educational.
    # I'll build the memory array directly.
    
    pass  # abandon assembler approach, go raw


def build_addition_raw():
    """
    Raw SUBLEQ 10-digit addition.
    
    This is intentionally kept simple (not loop-unrolled for minimal instructions).
    We'll unroll all 10 digit positions since SUBLEQ loops require self-modifying code.
    
    Memory layout:
      0-N: code (SUBLEQ triples)
      Then data cells at known addresses.
    
    SUBLEQ primitives we need:
      CLR(x):     x x ?+3          (x = x - x = 0, always <=0, goto next)
      MOV(x,y):   CLR(y); NEG(x,T); NEG(T,y)  -- but this is getting complex
      
    Simpler approach: since we have 10 fixed digit positions, just unroll.
    For each position i:
      1. R[i] = A[i] + B[i] + carry
      2. if R[i] >= 10: R[i] -= 10, carry = 1 else carry = 0
    
    In SUBLEQ:
      "R[i] += A[i]" means: negate A[i] into temp, then sub temp from R[i]
      But we don't want to destroy A[i], so we need a copy.
      
    This gets verbose fast. Let me just write it systematically.
    """
    
    # Let's use a builder that tracks addresses
    mem = []
    
    def addr():
        return len(mem)
    
    def emit(a, b, c):
        mem.extend([a, b, c])
    
    # Reserve data cells first by pre-allocating space
    # We'll patch code addresses after
    
    # Actually, the cleanest approach: allocate data at the END,
    # write code referencing those addresses, knowing them in advance.
    
    # Let's pre-calculate data addresses.
    # We'll have at most ~200 instructions (600 memory cells for code).
    # Place data at address 900 for safety.
    
    D = 900  # data section start
    
    # Data layout starting at D:
    ZERO = D + 0    # always 0
    ONE = D + 1     # always 1
    NEG1 = D + 2    # always -1
    TEN = D + 3     # always 10
    N10 = D + 4     # always -10
    CARRY = D + 5   # carry flag
    T1 = D + 6      # temp 1
    T2 = D + 7      # temp 2
    T3 = D + 8      # temp 3
    # A[0]..A[9]: digits of first number (LSD first)
    A_BASE = D + 9
    # B[0]..B[9]: digits of second number  
    B_BASE = D + 19
    # R[0]..R[10]: result digits (11 for overflow)
    R_BASE = D + 29
    
    def A(i): return A_BASE + i
    def B(i): return B_BASE + i
    def R(i): return R_BASE + i
    
    # SUBLEQ macros (each is a sequence of triples):
    
    def clr(x):
        """x = 0"""
        emit(x, x, addr() + 3)
    
    def sub_into(src, dst):
        """dst -= src (dst = dst - mem[src])"""
        emit(src, dst, addr() + 3)  # if dst <= 0, still go to next
    
    def negate_to(src, dst):
        """dst = -src (assumes dst is 0)"""
        # dst -= src means dst = 0 - src = -src
        emit(src, dst, addr() + 3)
    
    def add_to(src, dst):
        """dst += src using temp T1.
        T1 = 0; T1 = -src; dst -= T1 (= dst + src)"""
        clr(T1)
        negate_to(src, T1)     # T1 = -src
        sub_into(T1, dst)      # dst -= (-src) = dst + src
    
    def copy_to(src, dst):
        """dst = src using T1"""
        clr(dst)
        add_to(src, dst)
    
    def sub_from(src, dst):
        """dst -= src"""
        sub_into(src, dst)
    
    # For each digit position i (0 = ones, 9 = MSB):
    #   R[i] = A[i] + B[i] + CARRY
    #   Then handle carry: if R[i] >= 10, R[i] -= 10, CARRY = 1, else CARRY = 0
    
    # Carry check in SUBLEQ:
    #   We need: if R[i] >= 10 then R[i] -= 10, carry=1
    #   Equivalent: T2 = R[i] - 10; if T2 >= 0 then R[i] = T2, carry = 1
    #   In SUBLEQ: compute T2 = R[i] - 10
    #     If T2 <= 0: no carry (but T2=0 means exactly 10, which IS carry)
    #   
    #   Actually: T2 = R[i]; T2 -= 10;
    #     If T2 < 0: no carry, CARRY = 0
    #     If T2 >= 0: R[i] = T2, CARRY = 1
    #
    #   SUBLEQ branch: sub(TEN, T2, label_if_leq0)
    #   But we want branch on T2 >= 0, which is "not (T2 <= 0 after sub)"
    #   i.e., we fall through if T2 > 0 after the subtract.
    #
    #   Let's think differently:
    #   T2 = R[i] - 10
    #   SUBLEQ: sub TEN from copy_of_R[i]
    #   After: if result <= 0, goto no_carry; else fall through to has_carry
    #   But result <= 0 means R[i] <= 10... we want carry when R[i] >= 10.
    #   Hmm, R[i] can be at most 9+9+1=19.
    #
    #   Let's use: T2 = -(R[i]); T2 += 10; if T2 <= 0 means 10 - R[i] <= 0 means R[i] >= 10
    
    for i in range(10):
        # Step 1: R[i] = A[i] + B[i] + CARRY
        clr(R(i))
        add_to(A(i), R(i))     # R[i] = A[i]
        add_to(B(i), R(i))     # R[i] = A[i] + B[i]
        add_to(CARRY, R(i))    # R[i] = A[i] + B[i] + carry
        
        # Step 2: Check carry
        # T2 = 10 - R[i]; if T2 <= 0 then carry
        clr(T2)
        add_to(TEN, T2)        # T2 = 10
        sub_into(R(i), T2)     # T2 = 10 - R[i]; branch if T2 <= 0
        
        # At this point SUBLEQ branched based on last instruction.
        # But we need to structure this as actual SUBLEQ instructions with branch targets.
        # The sub_into above will go to addr()+3 regardless (we coded it that way).
        # We need to fix this: the last sub_into should branch to carry_label if T2 <= 0.
        
        # Let me restructure: instead of using macros that always fall through,
        # I need to manually emit the critical branch.
        
        # Actually, let me rewrite the carry check manually.
        # Undo the last two operations:
        mem.pop(); mem.pop(); mem.pop()  # undo sub_into
        mem.pop(); mem.pop(); mem.pop()  # undo clr(T1) inside add_to
        mem.pop(); mem.pop(); mem.pop()  # undo negate inside add_to  
        mem.pop(); mem.pop(); mem.pop()  # undo sub inside add_to
        mem.pop(); mem.pop(); mem.pop()  # undo clr(T2)
        
        # Redo carry check properly:
        clr(T2)
        clr(T1)
        negate_to(R(i), T1)    # T1 = -R[i]
        emit(T1, T2, addr()+3) # T2 -= T1 = T2 + R[i] = R[i]; always continue
        # Wait this is getting tangled. Let me restart with a cleaner approach.
        # Pop everything and redo.
        # ... this is getting messy with the raw approach.
        break
    
    # The raw approach is too error-prone. Let me use a proper two-pass assembler.
    return None


def build_addition_v2():
    """
    Clean two-pass SUBLEQ 10-digit adder.
    
    Pass 1: emit symbolic instructions
    Pass 2: resolve addresses
    """
    
    program = []  # list of (a, b, c) with string labels or ints
    data = {}     # label -> initial_value
    label_defs = {}  # label -> instruction_index
    
    def emit(a, b, c):
        program.append((a, b, c))
    
    def here():
        return len(program) * 3
    
    def deflabel(name):
        label_defs[name] = here()
    
    def defdata(name, val=0):
        data[name] = val
    
    # --- Data declarations ---
    defdata("Z", 0)       # zero constant
    defdata("ONE", 1)
    defdata("TEN", 10)
    defdata("CARRY", 0)
    defdata("T1", 0)
    defdata("T2", 0)
    for i in range(10):
        defdata(f"A{i}", 0)  # will be filled before execution
        defdata(f"B{i}", 0)
    for i in range(11):
        defdata(f"R{i}", 0)
    
    # --- Macros ---
    def clr(x):
        """x = 0"""
        emit(x, x, here() + 3)
    
    def add(src, dst):
        """dst += src, using T1"""
        clr("T1")
        emit(src, "T1", here() + 3)  # T1 = 0 - src = -src; T1 <= 0 most likely, goto next
        emit("T1", dst, here() + 3)  # dst -= T1 = dst - (-src) = dst + src
    
    # For each digit position:
    for i in range(10):
        # R[i] = A[i] + B[i] + CARRY
        clr(f"R{i}")
        add(f"A{i}", f"R{i}")
        add(f"B{i}", f"R{i}")
        add("CARRY", f"R{i}")
        
        # Carry detection: is R[i] >= 10?
        # Compute T2 = R[i] - 10. If T2 >= 0, we have carry.
        # SUBLEQ way: T2 = -10; T2 += R[i]; so T2 = R[i] - 10
        # Then test: if T2 >= 0 (carry), set CARRY=1, R[i]=T2
        #            if T2 < 0 (no carry), set CARRY=0
        
        # But SUBLEQ branches on <=0, not <0. T2=0 means R[i]=10 exactly, which IS a carry.
        # So: if T2 <= 0 AND T2 != 0 => no carry. if T2 > 0 OR T2 == 0 => carry.
        # Reframe: subtract T2 from Z. If Z-T2 <= 0 (i.e., T2 >= 0) => carry.
        # But that modifies Z...
        
        # Cleaner: T2 = -(R[i]); T2 += 10; now T2 = 10 - R[i]
        # If T2 <= 0, then R[i] >= 10 => carry
        # If T2 > 0, then R[i] < 10 => no carry
        # This is a natural SUBLEQ branch!
        
        no_carry = f"no_carry_{i}"
        has_carry = f"has_carry_{i}"
        done_carry = f"done_carry_{i}"
        
        clr("T2")
        emit(f"R{i}", "T2", here() + 3)  # T2 = 0 - R[i] = -R[i]
        # Now add 10 to T2: T2 += 10
        clr("T1")
        emit("TEN", "T1", here() + 3)    # T1 = -10
        emit("T1", "T2", has_carry)       # T2 -= T1 = T2 + 10 = 10 - R[i]
                                            # if T2 <= 0 (R[i] >= 10): goto has_carry
                                            # else (R[i] < 10): fall through
        
        # --- No carry path ---
        deflabel(no_carry)
        clr("CARRY")
        emit("Z", "Z", done_carry)  # unconditional jump to done_carry (0-0=0 <= 0)
        
        # --- Has carry path ---
        deflabel(has_carry)
        # R[i] -= 10
        emit("TEN", f"R{i}", here() + 3)   # R[i] -= 10
        # CARRY = 1
        clr("CARRY")
        clr("T1")
        emit("ONE", "T1", here() + 3)       # T1 = -1
        emit("T1", "CARRY", here() + 3)     # CARRY = 0 - (-1) = 1
        
        deflabel(done_carry)
    
    # R[10] = CARRY (final overflow digit)
    clr("R10")
    add("CARRY", "R10")
    
    # HALT
    emit("Z", "Z", -1)
    
    # --- Resolve ---
    code_size = len(program) * 3
    data_addrs = {}
    offset = code_size
    for name in data:
        data_addrs[name] = offset
        offset += 1
    
    all_syms = {**label_defs, **data_addrs}
    
    mem = []
    for (a, b, c) in program:
        ra = all_syms[a] if isinstance(a, str) else a
        rb = all_syms[b] if isinstance(b, str) else b
        rc = all_syms[c] if isinstance(c, str) else c
        mem.extend([ra, rb, rc])
    
    for name, val in data.items():
        mem.append(val)
    
    return mem, all_syms


def test_addition():
    """Test the SUBLEQ addition program."""
    import random
    
    mem, syms = build_addition_v2()
    
    test_cases = [
        (1234567890, 9876543210),
        (9999999999, 1),
        (0, 0),
        (5555555555, 4444444444),
        (9999999999, 9999999999),
        (1000000000, 1000000000),
    ]
    
    # Add random test cases
    for _ in range(20):
        a = random.randint(0, 9999999999)
        b = random.randint(0, 9999999999)
        test_cases.append((a, b))
    
    passed = 0
    failed = 0
    
    for (num_a, num_b) in test_cases:
        # Load digits (LSD first)
        test_mem = list(mem)
        digits_a = [int(d) for d in str(num_a).zfill(10)][::-1]  # reverse for LSD first
        digits_b = [int(d) for d in str(num_b).zfill(10)][::-1]
        
        for i in range(10):
            test_mem[syms[f"A{i}"]] = digits_a[i]
            test_mem[syms[f"B{i}"]] = digits_b[i]
        
        # Clear result and carry
        for i in range(11):
            test_mem[syms[f"R{i}"]] = 0
        test_mem[syms["CARRY"]] = 0
        test_mem[syms["T1"]] = 0
        test_mem[syms["T2"]] = 0
        
        # Run
        result_mem, steps = subleq_run(test_mem, max_steps=100000)
        
        # Extract result (LSD first)
        result_digits = [result_mem[syms[f"R{i}"]] for i in range(11)]
        result = sum(d * (10**i) for i, d in enumerate(result_digits))
        
        expected = num_a + num_b
        
        if result == expected:
            passed += 1
        else:
            failed += 1
            print(f"FAIL: {num_a} + {num_b} = {expected}, got {result}")
            print(f"  digits: {result_digits}")
    
    print(f"\nResults: {passed} passed, {failed} failed out of {len(test_cases)} tests")
    print(f"Program size: {len(mem)} memory cells ({len(mem) - len(syms)} code + {len(syms)} data)")
    
    # Count SUBLEQ instructions
    code_instrs = (len(mem) - len(syms)) // 3
    print(f"SUBLEQ instructions: {code_instrs}")
    
    return passed == len(test_cases)


# ============================================================
# SUBLEQ PERCEPTRON (Option 3: ML primitive in OISC)
# ============================================================

def build_perceptron_subleq():
    """
    SUBLEQ program implementing a single perceptron forward pass:
    y = sign(w0*x0 + w1*x1 + ... + wn*xn + bias)
    
    Challenge: SUBLEQ only has subtraction and conditional branch.
    Multiplication requires repeated addition (which is repeated subtraction of negatives).
    
    For simplicity: 2-input perceptron with integer weights and inputs.
    Computes: acc = w0*x0 + w1*x1 + bias
    Output: 1 if acc > 0, else 0
    
    Multiplication w*x (both possibly negative) via repeated addition:
    - if x >= 0: add w to acc, x times
    - if x < 0: subtract w from acc, |x| times
    
    We implement a loop counter for the multiplication.
    Self-modifying code is needed for the loop.
    """
    
    program = []
    data = {}
    label_defs = {}
    
    def emit(a, b, c):
        program.append((a, b, c))
    
    def here():
        return len(program) * 3
    
    def deflabel(name):
        label_defs[name] = here()
    
    def defdata(name, val=0):
        data[name] = val
    
    # Data
    defdata("Z", 0)
    defdata("ONE", 1)
    defdata("NEG1", -1)
    defdata("W0", 0)    # weight 0
    defdata("W1", 0)    # weight 1
    defdata("X0", 0)    # input 0
    defdata("X1", 0)    # input 1
    defdata("BIAS", 0)  # bias
    defdata("ACC", 0)   # accumulator
    defdata("CTR", 0)   # loop counter
    defdata("T1", 0)
    defdata("T2", 0)
    defdata("SIGN", 0)  # tracks if we're adding or subtracting
    defdata("OUTPUT", 0)
    defdata("WTEMP", 0) # copy of current weight for multiplication
    
    # Helper macros
    def clr(x):
        emit(x, x, here() + 3)
    
    def add(src, dst):
        clr("T1")
        emit(src, "T1", here() + 3)
        emit("T1", dst, here() + 3)
    
    def jmp(label):
        emit("Z", "Z", label)
    
    # === Multiply W0 * X0, add to ACC ===
    # Strategy: CTR = |X0|, then loop: ACC += W0 (or ACC -= W0), CTR times
    
    # Copy X0 to CTR
    deflabel("mul0_start")
    clr("CTR")
    add("X0", "CTR")
    
    # If CTR <= 0, check if negative
    # T2 = -CTR, if T2 < 0 (CTR > 0), CTR is positive -> add loop
    # if T2 >= 0 (CTR <= 0), negate CTR and subtract in loop
    clr("T2")
    emit("CTR", "T2", here() + 3)   # T2 = -CTR
    # if CTR == 0, skip multiplication
    # Check: is CTR == 0? T2 == 0 means CTR == 0
    # We'll handle this: if CTR <= 0 after the copy, maybe it's 0 or negative
    
    # Test CTR: subtract Z from CTR. CTR = CTR - 0 = CTR. if CTR <= 0, goto handle_neg
    emit("Z", "CTR", "mul0_neg_or_zero")  # if CTR <= 0
    # CTR > 0: loop adding W0
    deflabel("mul0_pos_loop")
    add("W0", "ACC")
    emit("ONE", "CTR", "mul0_done")    # CTR -= 1; if CTR <= 0, done
    jmp("mul0_pos_loop")
    
    deflabel("mul0_neg_or_zero")
    # Restore CTR (it was modified by the test)
    # Actually the test `emit("Z", "CTR", ...)` does CTR -= 0, no modification. Good.
    # But CTR <= 0. If CTR == 0, skip. If CTR < 0, negate and subtract.
    # Check if CTR == 0
    clr("T2")
    emit("CTR", "T2", here() + 3)   # T2 = -CTR
    emit("Z", "T2", "mul0_done")     # if T2 <= 0 (T2 = -CTR <= 0, CTR >= 0; combined with CTR <= 0, CTR = 0)
    # T2 > 0 means CTR < 0. Negate CTR.
    clr("CTR")
    add("T2", "CTR")                 # CTR = -old_CTR = |X0|
    
    deflabel("mul0_neg_loop")
    # Subtract W0 from ACC
    emit("W0", "ACC", here() + 3)    # ACC -= W0
    emit("ONE", "CTR", "mul0_done")  # CTR--; if <= 0, done
    jmp("mul0_neg_loop")
    
    deflabel("mul0_done")
    
    # === Multiply W1 * X1, add to ACC ===
    clr("CTR")
    add("X1", "CTR")
    
    emit("Z", "CTR", "mul1_neg_or_zero")
    
    deflabel("mul1_pos_loop")
    add("W1", "ACC")
    emit("ONE", "CTR", "mul1_done")
    jmp("mul1_pos_loop")
    
    deflabel("mul1_neg_or_zero")
    clr("T2")
    emit("CTR", "T2", here() + 3)
    emit("Z", "T2", "mul1_done")
    clr("CTR")
    add("T2", "CTR")
    
    deflabel("mul1_neg_loop")
    emit("W1", "ACC", here() + 3)
    emit("ONE", "CTR", "mul1_done")
    jmp("mul1_neg_loop")
    
    deflabel("mul1_done")
    
    # === Add bias ===
    add("BIAS", "ACC")
    
    # === Compute sign: OUTPUT = 1 if ACC > 0, else 0 ===
    clr("OUTPUT")
    # Test ACC: if ACC <= 0, output stays 0
    emit("Z", "ACC", "perceptron_done")  # if ACC <= 0, skip
    # ACC > 0: set OUTPUT = 1
    add("ONE", "OUTPUT")
    
    deflabel("perceptron_done")
    emit("Z", "Z", -1)  # HALT
    
    # --- Resolve ---
    code_size = len(program) * 3
    data_addrs = {}
    offset = code_size
    for name in data:
        data_addrs[name] = offset
        offset += 1
    
    all_syms = {**label_defs, **data_addrs}
    
    mem = []
    for (a, b, c) in program:
        ra = all_syms.get(a, a) if isinstance(a, str) else a
        rb = all_syms.get(b, b) if isinstance(b, str) else b
        rc = all_syms.get(c, c) if isinstance(c, str) else c
        mem.extend([ra, rb, rc])
    
    for name, val in data.items():
        mem.append(val)
    
    return mem, all_syms


def test_perceptron():
    """Test SUBLEQ perceptron: AND gate (w0=1, w1=1, bias=-1)"""
    mem, syms = build_perceptron_subleq()
    
    print("Testing SUBLEQ Perceptron (AND gate: w0=1, w1=1, bias=-1)")
    print(f"Program size: {len(mem)} cells, {(len(mem) - len(syms))//3} instructions")
    
    # AND gate: w0=1, w1=1, bias=-1.5 (use -1 for integer; threshold at 1.5)
    # Actually AND: output=1 when both inputs=1
    # w0=1, w1=1, bias=-1: ACC = x0 + x1 - 1 > 0 iff x0+x1 > 1 iff both = 1
    
    test_cases = [(0,0,0), (0,1,0), (1,0,0), (1,1,1)]
    
    passed = 0
    for (x0, x1, expected) in test_cases:
        test_mem = list(mem)
        test_mem[syms["W0"]] = 1
        test_mem[syms["W1"]] = 1
        test_mem[syms["BIAS"]] = -1
        test_mem[syms["X0"]] = x0
        test_mem[syms["X1"]] = x1
        test_mem[syms["ACC"]] = 0
        test_mem[syms["CTR"]] = 0
        test_mem[syms["T1"]] = 0
        test_mem[syms["T2"]] = 0
        test_mem[syms["OUTPUT"]] = 0
        test_mem[syms["Z"]] = 0
        test_mem[syms["ONE"]] = 1
        
        result_mem, steps = subleq_run(test_mem, max_steps=10000)
        output = result_mem[syms["OUTPUT"]]
        acc = result_mem[syms["ACC"]]
        
        status = "PASS" if output == expected else "FAIL"
        if output == expected:
            passed += 1
        print(f"  x0={x0}, x1={x1}: ACC={acc}, output={output}, expected={expected} [{status}] ({steps} steps)")
    
    # Test OR gate: w0=1, w1=1, bias=0 -> output=1 when x0+x1 > 0
    print("\nTesting SUBLEQ Perceptron (OR gate: w0=1, w1=1, bias=0)")
    test_cases_or = [(0,0,0), (0,1,1), (1,0,1), (1,1,1)]
    for (x0, x1, expected) in test_cases_or:
        test_mem = list(mem)
        test_mem[syms["W0"]] = 1
        test_mem[syms["W1"]] = 1
        test_mem[syms["BIAS"]] = 0
        test_mem[syms["X0"]] = x0
        test_mem[syms["X1"]] = x1
        test_mem[syms["ACC"]] = 0
        test_mem[syms["CTR"]] = 0
        test_mem[syms["T1"]] = 0
        test_mem[syms["T2"]] = 0
        test_mem[syms["OUTPUT"]] = 0
        test_mem[syms["Z"]] = 0
        test_mem[syms["ONE"]] = 1
        
        result_mem, steps = subleq_run(test_mem, max_steps=10000)
        output = result_mem[syms["OUTPUT"]]
        acc = result_mem[syms["ACC"]]
        
        status = "PASS" if output == expected else "FAIL"
        if output == expected:
            passed += 1
        print(f"  x0={x0}, x1={x1}: ACC={acc}, output={output}, expected={expected} [{status}] ({steps} steps)")
    
    print(f"\nTotal: {passed}/8 passed")
    return passed == 8


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("SUBLEQ 10-Digit Addition")
    print("=" * 60)
    test_addition()
    
    print("\n" + "=" * 60)
    print("SUBLEQ Perceptron Forward Pass")
    print("=" * 60)
    test_perceptron()
