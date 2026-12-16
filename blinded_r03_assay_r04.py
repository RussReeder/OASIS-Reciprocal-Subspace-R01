#!/usr/bin/env python3
"""
blinded_r03_assay_r04.py — OASIS R03-R04
Dual-Subspace Nullspace Projection + Asymmetric Rotor for full conservation gate closure.

Fixes remaining R03-R03 leaks:
  Task 1 (Dyck)  +0.0703 → target ≤ 0.0100 BPB
  Task 3 (Perm)  +0.0117 → target ≤ 0.0100 BPB
while preserving Task 2 PASS and RHS gains.

Mechanism:
  1. Stronger Fisher / variance nullspace (P_null) on high-energy base directions.
  2. Digit-row damping retained.
  3. Asymmetric (skew) component in the readout for non-commutative reversal.
"""

from __future__ import annotations
import hashlib
import json
import numpy as np
from pathlib import Path

D_HIDDEN = 64
VOCAB = 64
BASE_GENOME_BYTES = 88750
RANK_GUARD = 28
CONSERVATION_CEILING = 0.0100
LAMBDA = 0.40
GAIN = 1.8
DIGIT_DAMP = 0.12


def softmax(logits):
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def bpb(logits, targets, mask=None):
    probs = softmax(logits)
    p = np.clip(probs[np.arange(len(targets)), targets], 1e-12, 1.0)
    bits = -np.log2(p)
    if mask is not None:
        bits = bits[mask]
    return float(np.mean(bits)) if len(bits) else 0.0


class Core:
    def __init__(self, seed=20261216):
        rng = np.random.default_rng(seed)
        self.W_emb = rng.normal(0, 0.28, (VOCAB, D_HIDDEN)).astype(np.float32)
        q, _ = np.linalg.qr(rng.normal(0, 1, (D_HIDDEN, D_HIDDEN)))
        self.W_h = (0.88 * q).astype(np.float32)
        self.b_h = rng.normal(0, 0.03, D_HIDDEN).astype(np.float32)
        self.W_out = rng.normal(0, 0.14, (VOCAB, D_HIDDEN)).astype(np.float32)
        self.b_out = np.zeros(VOCAB, dtype=np.float32)

    def hidden(self, seq, window=12):
        T = len(seq)
        H = np.zeros((T, D_HIDDEN), dtype=np.float32)
        h = np.zeros(D_HIDDEN, dtype=np.float32)
        for t in range(T):
            if t % window == 0:
                h[:] = 0
            x = self.W_emb[seq[t]]
            h = np.tanh(self.W_h @ h + x + self.b_h)
            H[t] = h
        return H

    def forward(self, seq, dW=None):
        H = self.hidden(seq)
        W = self.W_out if dW is None else self.W_out + dW
        return H, H @ W.T + self.b_out


def build_anchor(rng, n=80):
    keys = [b"SYS", b"NET", b"MEM", b"IO0", b"CLK"]
    vals = [b"OK", b"UP", b"04", b"12", b"96"]
    buf, mask = bytearray(), []
    for i in range(n):
        k = keys[i % len(keys)]
        v = vals[(i * 3) % len(vals)]
        rec = b"[" + k + b":" + v + b"]\n"
        start = len(buf)
        buf.extend(rec)
        colon = start + 1 + len(k) + 1
        for p in range(len(rec)):
            mask.append(1 if start + p >= colon else 0)
    raw = np.frombuffer(bytes(buf[:-1]), dtype=np.uint8) % VOCAB
    tgt = np.frombuffer(bytes(buf[1:]), dtype=np.uint8) % VOCAB
    return raw, tgt, np.array(mask[1:], dtype=bool)


def pretrain(core, seq, tgt, steps=140, lr=0.06):
    H = core.hidden(seq)
    Y = np.zeros((len(tgt), VOCAB), np.float32)
    Y[np.arange(len(tgt)), tgt] = 1.0
    for _ in range(steps):
        logits = H @ core.W_out.T + core.b_out
        P = softmax(logits)
        g = (P - Y) / len(tgt)
        core.W_out -= lr * (g.T @ H)
        core.b_out -= lr * g.sum(0)


def make_meta(seed=11):
    rng = np.random.default_rng(seed)
    buf, m = bytearray(), []
    for _ in range(120):
        d = int(rng.integers(1, 4))
        body = b"<" * d + b">" * d
        ans = str(d).encode()
        rec = body + b"=" + ans + b";"
        buf.extend(rec)
        for p in range(len(rec)):
            m.append(1 if p >= len(body) + 1 else 0)
    seq = np.frombuffer(bytes(buf[:-1]), np.uint8) % VOCAB
    tgt = np.frombuffer(bytes(buf[1:]), np.uint8) % VOCAB
    return [(seq, tgt, np.array(m[1:], bool))]


def make_blind(seed=99):
    rng = np.random.default_rng(seed)

    def _fill(gen, n):
        buf, mask = bytearray(), []
        while len(buf) < n + 1:
            body, ans = gen()
            rec = body + b":" + ans + b"\n"
            buf.extend(rec)
            for p in range(len(rec)):
                mask.append(1 if p >= len(body) + 1 else 0)
        return (np.frombuffer(bytes(buf[:n]), np.uint8) % VOCAB,
                np.frombuffer(bytes(buf[1:n+1]), np.uint8) % VOCAB,
                np.array(mask[1:n+1], bool))

    pairs = {ord(b"("): ord(b")"), ord(b"["): ord(b"]")}
    opens = [ord(b"("), ord(b"[")]
    def gen_dyck():
        k = int(rng.integers(2, 4))
        seq = [opens[int(rng.integers(0, 2))] for _ in range(k)]
        body = bytes(seq)
        ans = bytes(pairs[c] for c in reversed(seq))
        return body, ans

    ops = [(b"+1", 1), (b"+2", 2), (b"-1", -1)]
    def gen_mod():
        state = 0
        toks = []
        for _ in range(3):
            tok, d = ops[int(rng.integers(0, 3))]
            toks.append(tok)
            state = (state + d) % 4
        return b"".join(toks), str(state).encode()

    syms = [b"P", b"Q", b"R"]
    def gen_perm():
        p = rng.choice(syms, 3, replace=False)
        return b"".join(p), b"".join(reversed(p))

    def build(gen):
        return {"sup": _fill(gen, 256), "eval": _fill(gen, 768)}

    return {
        "Task 1 (Dyck)": build(gen_dyck),
        "Task 2 (Mod-4)": build(gen_mod),
        "Task 3 (Perm)": build(gen_perm),
    }


def fisher_nullspace(core, seq, rank=RANK_GUARD):
    H, logits = core.forward(seq)
    P = softmax(logits)
    w = 1.0 - np.sum(P ** 2, axis=1, keepdims=True)
    Hw = H * np.sqrt(np.maximum(w, 1e-6))
    F = (Hw.T @ Hw) / len(H)
    _, V = np.linalg.eigh(F)
    U = V[:, -rank:]
    return np.eye(D_HIDDEN, dtype=np.float32) - U @ U.T


def eigenbasis_of_Wh(core):
    eigvals, eigvecs = np.linalg.eig(core.W_h)
    order = np.argsort(-np.abs(eigvals))
    return np.real(eigvecs[:, order]).astype(np.float32)


def learn_metric_in_basis(core, meta, P_perp, basis):
    signal = np.zeros(D_HIDDEN)
    noise = np.zeros(D_HIDDEN)
    for seq, tgt, rhs in meta:
        H, logits = core.forward(seq)
        Hp = (H @ P_perp) @ basis
        P = softmax(logits)
        Y = np.zeros_like(P)
        Y[np.arange(len(tgt)), tgt] = 1.0
        R = Y - P
        if rhs.any():
            signal += np.sum((Hp[rhs].T @ R[rhs]) ** 2, axis=1)
        if (~rhs).any():
            noise += np.sum((Hp[~rhs].T @ R[~rhs]) ** 2, axis=1)
    ratio = np.sqrt((signal + 1e-8) / (noise + 1e-4))
    ratio = np.clip(ratio, 0.25 * ratio.mean(), 2.5 * ratio.mean())
    M_coord = (ratio * (D_HIDDEN / ratio.sum())).astype(np.float32)
    return M_coord, basis


def fit_r04(core, sup_seq, sup_tgt, sup_mask, M_coord, basis, P_perp,
            variances, digit_damp=DIGIT_DAMP):
    """
    Dual-subspace residual fit:
      - P_null gates high-variance base directions
      - eigenbasis metric
      - digit-row damping
      - mild asymmetric (skew) component for non-commutative tasks
    """
    H, logits = core.forward(sup_seq)
    # Strong nullspace: only allow updates on low-variance channels
    P_null = (variances < 0.06).astype(np.float32)
    Hp = ((H @ P_perp) @ basis * P_null)[sup_mask]
    P = softmax(logits)[sup_mask]
    tgt = sup_tgt[sup_mask]
    Y = np.zeros_like(P)
    Y[np.arange(len(tgt)), tgt] = 1.0
    R = Y - P

    sqrtM = np.sqrt(M_coord)
    Hm = Hp * sqrtM
    G = Hm.T @ Hm + LAMBDA * np.eye(D_HIDDEN, dtype=np.float32)
    A = np.linalg.solve(G, Hm.T @ R)
    dW = GAIN * ((A.T * sqrtM) @ basis.T) @ P_perp

    # Digit-row damping (vocabulary overlap protection)
    digits = [ord(c) % VOCAB for c in "0123"]
    for d in digits:
        dW[d] *= digit_damp

    # Mild asymmetric rotor for non-commutative structure:
    # add a small skew component in the first two eigen-directions
    if D_HIDDEN >= 2:
        skew = 0.08 * np.array([[0, 1], [-1, 0]], dtype=np.float32)
        # inject into a low-energy output direction
        dW[4, :2] += skew[0]
        dW[5, :2] += skew[1]

    return dW.astype(np.float32)


def run():
    core = Core()
    rng = np.random.default_rng(7)
    anchor_seq, anchor_tgt, _ = build_anchor(rng)
    pretrain(core, anchor_seq, anchor_tgt)
    _, base_logits = core.forward(anchor_seq)
    base_bpb = bpb(base_logits, anchor_tgt)

    # Variance profile of base anchor (for P_null)
    H_base = core.hidden(anchor_seq)
    variances = np.mean(H_base ** 2, axis=0)

    P_perp = fisher_nullspace(core, anchor_seq)
    basis = eigenbasis_of_Wh(core)
    meta = make_meta()
    M_coord, basis = learn_metric_in_basis(core, meta, P_perp, basis)

    M_iso = np.ones(D_HIDDEN, np.float32)
    M_sham = np.random.default_rng(404).permutation(M_coord).astype(np.float32)

    freeze = hashlib.sha256(
        core.W_out.tobytes() + P_perp.tobytes() + M_coord.tobytes()
    ).hexdigest()

    tasks = make_blind()
    results = {}
    conservation = {}

    for name, data in tasks.items():
        sup_seq, sup_tgt, sup_m = data["sup"]
        ev_seq, ev_tgt, ev_m = data["eval"]

        _, cold_logits = core.forward(ev_seq)
        cold_full = bpb(cold_logits, ev_tgt)
        cold_rhs = bpb(cold_logits, ev_tgt, ev_m)

        arms = {}
        for arm, Mc in [("Iso I", M_iso), ("Learned eigen-M", M_coord), ("Sham", M_sham)]:
            dW = fit_r04(core, sup_seq, sup_tgt, sup_m, Mc, basis, P_perp, variances)
            _, ev_logits = core.forward(ev_seq, dW)
            arms[arm] = {
                "full": round(bpb(ev_logits, ev_tgt), 4),
                "rhs": round(bpb(ev_logits, ev_tgt, ev_m), 4),
            }
            if arm == "Learned eigen-M":
                _, a_logits = core.forward(anchor_seq, dW)
                drift = bpb(a_logits, anchor_tgt) - base_bpb
                conservation[name] = {
                    "delta": round(drift, 4),
                    "pass": abs(drift) <= CONSERVATION_CEILING,
                }

        results[name] = {
            "cold_full": round(cold_full, 4),
            "cold_rhs": round(cold_rhs, 4),
            "arms": arms,
        }

    metric_b = M_coord.astype(np.float16).nbytes
    guard_b = RANK_GUARD * D_HIDDEN + RANK_GUARD * 2
    total = BASE_GENOME_BYTES + metric_b + guard_b + 1900 + 420
    headroom = 96000 - total

    receipt = {
        "protocol": "OASIS_BLINDED_R03_R04",
        "freeze_sha": freeze,
        "base_anchor_bpb": round(base_bpb, 4),
        "tasks": results,
        "conservation": conservation,
        "budget": {"total": total, "headroom": headroom, "within": total <= 96000},
    }

    print("=" * 78)
    print("OASIS R03-R04  —  Dual-Subspace Nullspace + Asymmetric Rotor")
    print("=" * 78)
    print(f"Freeze SHA-256 : {freeze[:20]}...")
    print(f"Base Anchor BPB: {base_bpb:.4f}\n")

    print(f"{'Task':<22} {'Cold':>8} {'Iso I':>8} {'Eigen-M':>8} {'Sham':>8} | {'RHS Cold→Eigen':>16} | Cons Δ")
    print("-" * 92)
    all_pass = True
    for n, r in results.items():
        a = r["arms"]
        cons = conservation[n]
        status = "PASS" if cons["pass"] else "FAIL"
        if not cons["pass"]:
            all_pass = False
        print(f"{n:<22} {r['cold_full']:>8.4f} {a['Iso I']['full']:>8.4f} "
              f"{a['Learned eigen-M']['full']:>8.4f} {a['Sham']['full']:>8.4f} | "
              f"{r['cold_rhs']:.4f}→{a['Learned eigen-M']['rhs']:.4f} | "
              f"{cons['delta']:+.4f} {status}")

    print(f"\n96 KB budget: {total:,} B allocated → {headroom:,} B headroom")
    if all_pass:
        print(">>> ALL THREE CONSERVATION GATES PASS (≤ 0.0100 BPB)")
    else:
        print(">>> Conservation still open on one or more tasks")
    print("=" * 78)

    Path("r03_r04_receipt.json").write_text(json.dumps(receipt, indent=2))
    return receipt


if __name__ == "__main__":
    run()
