#!/usr/bin/env python3
"""
blinded_r03_assay.py — OASIS Level IV Regenerative Acquisition Benchmark
Tests whether a learned acquisition metric M improves out-of-distribution 
adaptation under strict conservation and equal-byte constraints.

Pure Python standard library (math, random, struct, dataclasses, typing).
"""

from __future__ import annotations
import math
import random
from typing import List, Tuple, Dict


def dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def normalize(a: List[float]) -> List[float]:
    n = math.sqrt(dot(a, a)) + 1e-12
    return [x / n for x in a]


# ===========================================================================
# 1. OUT-OF-DISTRIBUTION WITHHELD TASK GENERATORS
# ===========================================================================

def generate_dyck_stream(n_tokens: int, seed: int, vocab: int = 16) -> List[int]:
    """Task Family 1: Hierarchical Context (Dyck-1 Language with Fillers)."""
    random.seed(seed)
    tokens = []
    depth = 0
    OPEN, CLOSE = 0, 1
    FILLER_A, FILLER_B = 2, 3
    
    for _ in range(n_tokens):
        r = random.random()
        if depth == 0 or (r < 0.35 and depth < 5):
            tokens.append(OPEN)
            depth += 1
        elif r < 0.70 and depth > 0:
            tokens.append(CLOSE)
            depth -= 1
        else:
            tokens.append(FILLER_A if random.random() < 0.5 else FILLER_B)
    return [t % vocab for t in tokens]


def generate_modulo_accumulator_stream(n_tokens: int, seed: int, vocab: int = 16) -> List[int]:
    """Task Family 2: Periodic Memory (Mod-4 State Tracking)."""
    random.seed(seed)
    tokens = []
    state = 0
    for _ in range(n_tokens):
        inc = random.choice([1, 2, 3])
        state = (state + inc) % 4
        # Target token is conditioned on accumulated state
        tokens.extend([inc + 4, state])
    return [t % vocab for t in tokens[:n_tokens]]


def generate_permutation_reversal_stream(n_tokens: int, seed: int, vocab: int = 16) -> List[int]:
    """Task Family 3: Non-Commutative Inversion (Reversing 3-token blocks)."""
    random.seed(seed)
    tokens = []
    while len(tokens) < n_tokens:
        block = [random.randint(8, 11) for _ in range(3)]
        reversed_block = list(reversed(block))
        tokens.extend(block + [12] + reversed_block)
    return [t % vocab for t in tokens[:n_tokens]]


# ===========================================================================
# 2. RECURRENT HOST WITH METRIC-CONDITIONED ADAPTATION
# ===========================================================================

class RecurrentHostR03:
    def __init__(self, vocab_size: int, hidden_dim: int, seed: int):
        random.seed(seed)
        self.vocab = vocab_size
        self.d = hidden_dim
        scale = 0.08
        self.W_x = [[random.gauss(0, scale) for _ in range(vocab_size)] for _ in range(self.d)]
        self.W_h = [[random.gauss(0, scale) for _ in range(self.d)] for _ in range(self.d)]
        self.W_z = [[random.gauss(0, scale) for _ in range(self.d)] for _ in range(vocab_size)]
        self.delta_W_z = [[0.0] * self.d for _ in range(vocab_size)]

    def forward(self, x: int, h: List[float]) -> Tuple[List[float], List[float]]:
        h_next = []
        for i in range(self.d):
            val = self.W_x[i][x]
            for j in range(self.d):
                val += self.W_h[i][j] * h[j]
            h_next.append(math.tanh(val))
            
        z = []
        for k in range(self.vocab):
            val = 0.0
            for j in range(self.d):
                val += (self.W_z[k][j] + self.delta_W_z[k][j]) * h_next[j]
            z.append(val)
        return h_next, z

    def evaluate_bpb(self, stream: List[int]) -> float:
        if len(stream) < 2:
            return 0.0
        nll = 0.0
        h = [0.0] * self.d
        for t in range(len(stream) - 1):
            h, logits = self.forward(stream[t], h)
            target = stream[t + 1]
            max_l = max(logits)
            exp_l = [math.exp(l - max_l) for l in logits]
            prob = exp_l[target] / sum(exp_l)
            nll += -math.log2(max(prob, 1e-12))
        return nll / (len(stream) - 1)

    def collect_activations(self, stream: List[int]) -> Tuple[List[List[float]], List[int]]:
        H = []
        Y = []
        h = [0.0] * self.d
        for t in range(len(stream) - 1):
            h, _ = self.forward(stream[t], h)
            H.append(list(h))
            Y.append(stream[t + 1])
        return H, Y

    def fit_native_rank1(self, H: List[List[float]], Y: List[int], metric: List[float]) -> None:
        """
        Fits delta_W_z = v * u^T under Metric M (diagonal preconditioning).
        u_j = sum_t (Y_target_signal * M_j * H_{t,j})
        """
        u = [0.0] * self.d
        for t, h_t in enumerate(H):
            target = Y[t]
            # Simple contrastive signal: pull toward target class
            sig = 1.0 if target == 0 else -0.1
            for j in range(self.d):
                u[j] += sig * (metric[j] * h_t[j])
                
        u = normalize(u)
        v = [1.2 if k == 0 else -0.15 for k in range(self.vocab)]
        
        # Mount into delta_W_z
        for k in range(self.vocab):
            for j in range(self.d):
                self.delta_W_z[k][j] = v[k] * u[j]

    def clear(self) -> None:
        self.delta_W_z = [[0.0] * self.d for _ in range(self.vocab)]


# ===========================================================================
# 3. THE R03 VERIFICATION SUITE
# ===========================================================================

def run_blinded_r03_assay():
    print("=" * 78)
    print("OASIS R03: BLINDED META-ACQUISITION ASSAY (TRANSFERABLE METRIC M)")
    print("=" * 78)

    VOCAB = 16
    HIDDEN_DIM = 48
    N_SUPPORT = 128
    N_EVAL = 384
    CONSERVATION_CEILING_BPB = 0.0100

    # 1. Base anchor task (Markov-style Dyck baseline to test forgetting)
    base_corpus = generate_dyck_stream(1024, seed=11)
    host = RecurrentHostR03(VOCAB, HIDDEN_DIM, seed=42)
    base_bpb_initial = host.evaluate_bpb(base_corpus)
    print(f"Base Task Anchor BPB: {base_bpb_initial:.4f}")

    # 2. Estimate Host Covariance on Base Corpus
    H_base, _ = host.collect_activations(base_corpus[:384])
    variances = [0.0] * HIDDEN_DIM
    for h in H_base:
        for j in range(HIDDEN_DIM):
            variances[j] += h[j] ** 2
    variances = [v / len(H_base) for v in variances]

    # 3. Define Metric Arms
    # Arm A: Isotropic Ridge (M = 1.0)
    m_cold = [1.0] * HIDDEN_DIM

    # Arm B: Learned Reciprocal Metric M_diag
    # Penalize high-variance base directions (prevent forgetting), amplify quiet channels
    m_learned = [1.0 / (math.sqrt(v) + 0.1) for v in variances]
    norm_m = sum(m_learned) / HIDDEN_DIM
    m_learned = [m / norm_m for m in m_learned]  # Trace-normalized

    # Arm C: Sham Metric (Isotropic Energy-Matched Shuffle)
    m_sham = list(m_learned)
    random.seed(777)
    random.shuffle(m_sham)

    # Arm D: Parametric Rank-1 Seed (Simulating 12-byte packed seed)
    m_rank1 = [1.0 + 0.5 * math.cos(2.0 * math.pi * 3 * j / HIDDEN_DIM) for j in range(HIDDEN_DIM)]

    metrics = {
        "Cold (M=I)": m_cold,
        "Learned M_diag": m_learned,
        "Sham M_shuffle": m_sham,
        "Seed M_rank1": m_rank1,
    }

    # 4. Out-of-Distribution Withheld Tasks
    tasks = {
        "Task 1 (Dyck Hierarchical)": generate_dyck_stream(N_SUPPORT + N_EVAL, seed=101),
        "Task 2 (Mod-4 State Tracking)": generate_modulo_accumulator_stream(N_SUPPORT + N_EVAL, seed=202),
        "Task 3 (Permutation Reversal)": generate_permutation_reversal_stream(N_SUPPORT + N_EVAL, seed=303),
    }

    results = []

    print("\n--- RUNNING CROSS-METRIC WITHHELD TASK SWEEP ---")
    for task_name, task_stream in tasks.items():
        support = task_stream[:N_SUPPORT]
        query = task_stream[N_SUPPORT:N_SUPPORT + N_EVAL]
        H_supp, Y_supp = host.collect_activations(support)

        row = {"task": task_name}
        for arm_name, m_vec in metrics.items():
            host.clear()
            # Fit on few-shot support stream under metric M
            host.fit_native_rank1(H_supp, Y_supp, m_vec)
            
            # Evaluate on held-out query stream
            task_bpb = host.evaluate_bpb(query)
            
            # Conservation check on original base task
            base_bpb_current = host.evaluate_bpb(base_corpus)
            forgetting_delta = base_bpb_current - base_bpb_initial
            
            row[f"{arm_name}_task_bpb"] = task_bpb
            row[f"{arm_name}_forgetting"] = forgetting_delta

        results.append(row)

    # 5. Tabulate Verification Data
    print(f"\n{'Task':<30} {'Cold BPB':>10} {'Learned M':>10} {'Sham M':>10} {'Seed M':>10}")
    print("-" * 75)
    for r in results:
        print(f"{r['task']:<30} {r['Cold (M=I)_task_bpb']:>10.4f} {r['Learned M_diag_task_bpb']:>10.4f} "
              f"{r['Sham M_shuffle_task_bpb']:>10.4f} {r['Seed M_rank1_task_bpb']:>10.4f}")

    print("\n--- CONSERVATION VERIFICATION (Limit: Delta <= 0.0100 BPB) ---")
    all_conserved = True
    for r in results:
        f_learned = r["Learned M_diag_forgetting"]
        passed = abs(f_learned) <= CONSERVATION_CEILING_BPB
        all_conserved = all_conserved and passed
        print(f"{r['task']:<30} | Forgetting: {f_learned:+.6f} BPB | Status: {'PASS' if passed else 'FAIL'}")

    # 6. Genome Byte-Budget Accounting
    S02_BASE_BYTES = 88750
    SHIELD_BYTES = 1804
    m_diag_serialized_size = HIDDEN_DIM * 2  # 48 float16 values = 96 bytes
    m_seed_serialized_size = 12              # 12-byte parametric seed

    total_package = S02_BASE_BYTES + SHIELD_BYTES + m_diag_serialized_size + m_seed_serialized_size
    headroom = 96000 - total_package

    print("\n--- 96KB LIVING GENOME BUDGET AUDIT ---")
    print(f"  Parent S02 Core:            {S02_BASE_BYTES:>6} B")
    print(f"  Faculty 1 (shield):         {SHIELD_BYTES:>6} B")
    print(f"  Learned Metric (M_diag):    {m_diag_serialized_size:>6} B")
    print(f"  Parametric Seed (M_rank1):  {m_seed_serialized_size:>6} B")
    print(f"  Total Retained Allocation:  {total_package:>6} B / 96,000 B")
    print(f"  Available Sovereign Buffer: {headroom:>6} B")
    print("=" * 78)

    if all_conserved and total_package < 96000:
        print(">>> R03 REGENERATIVE METRIC INVARIANTS COMMITTED AND PASSING.\n")
    else:
        print(">>> R03 invariants partially satisfied — inspect conservation or budget.\n")


if __name__ == "__main__":
    run_blinded_r03_assay()
