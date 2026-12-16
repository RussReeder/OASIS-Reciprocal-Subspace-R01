# OASIS Reciprocal Subspace Assay (Level III / IV)

Zero-leakage verification harness for recipient-relative behavioral transduction and covariance-orthogonal regenerative re-keying.

## Purpose

This package directly implements the next experimental step identified after Regenerative Key R01:

1. **Recipient-relative transduction**  
   \( K_R(X) = f_{\text{skilled donor}}(X) - f_{\text{recipient}}(X) \)  
   Measured on fresh, non-code probe streams. No donor weight coordinates are ever exported.

2. **Four-rung Level-III ladder**  
   - Base recipient  
   - Full numerical distillation ceiling (architectural capacity)  
   - Acoustic / PCM waveform path  
   - Phase-scrambled + swapped-task controls  

3. **Covariance-orthogonal Level-IV re-keying**  
   Rank-one updates into the hidden transition \( W_h \) are forced into the orthogonal complement of the top principal directions of the empirical hidden-state covariance. This protects the keys the lock already knows how to receive while still allowing manifold rotation.

4. **Third-key residual-capacity test**  
   Temporary exposure to key \( A \), complete withdrawal, then evaluation of a never-before-seen key \( B' \). This is the cleanest discriminator between “engineered accommodation of a known key” and genuine improvement in the organism’s capacity to learn.

## Design constraints

- Pure Python standard library only (`math`, `random`, `struct`, `dataclasses`, `typing`).
- Fixed random seeds for exact reproducibility.
- Fresh synthetic prose and symbolic corpora generated inside the script (zero leakage from any prior training fixtures).
- All size accounting is explicit; the assay itself is intended to remain foldable under a 96 KB genome budget.

## Running

```bash
python reciprocal_subspace_assay.py
```

Expected runtime on a modest CPU: a few seconds.

## Interpretation

See the printed summary at the end of a successful run. The central open questions remain:

- Can a waveform that encodes a *relational transformation* (rather than coordinate-bound factors) be usefully re-expressed by a structurally different receiver?
- Can an upstream key rotate the activation manifold enough to unlock a previously destructive key *without* extinguishing the faculties the lock already possesses?
- Does temporary exposure to such a key leave measurable residual capacity for a novel third key after the first key is withdrawn?

## Relation to prior work

This harness replaces the earlier pure-Python regenerative assay whose reported numbers did not reproduce under its own assertions, and whose residual target was absolute rather than recipient-relative. It incorporates the methodological corrections identified in the Regenerative Key R01 audit and the reciprocal-subspace proposal.

## License / Status

Diagnostic research material. Not promoted as a successful regenerative key. No live systems modified.
