# LSOS-MP2

Laplace-transform density-fitted opposite-spin MP2 (SOS-MP2, c_os = 1.3)
with quartic formal scaling, plus a κ-regularization analysis.

Author: 寝東 海月 (Netou Kurage)

## Method

The opposite-spin MP2 correlation energy
E_os = −Σ_ijab (ia|jb)² / (ε_a+ε_b−ε_i−ε_j) is evaluated through the
Laplace-transform representation of the energy denominator combined with
density fitting:

E_os = −Σ_w w_w Σ_PQ M_PQ(t_w)²,
M_PQ(t) = Σ_ia B^P_ia B^Q_ia exp(−(ε_a−ε_i)t)

Forming M_PQ costs N_aux² · N_occ · N_vir operations per quadrature
point, so the formal scaling is O(N⁴), versus O(N⁵) for conventional
SOS-MP2. The physical model is unchanged (c_os = 1.3).

κ-regularization of the denominator, 1/Δ → (1−exp(−κΔ))²/Δ, is obtained
within the same machinery by shifting the quadrature time points
(t, t+κ, t+2κ), damping the strong-correlation divergence of MP2-type
methods with no structural change to the algorithm.

Implementation highlights:

- `laplace_sos_mp2.py` — core implementation on top of PySCF.
  - `get_B_ia_fast`: B[P,i,a] via the Cholesky metric of the auxiliary
    Coulomb matrix, transforming only the occupied–virtual block.
  - `laplace_quadrature`: minimax-style quadrature points for 1/Δ on
    [Δ_min, Δ_max] (n_q = 8 is sufficient; generation takes ~1 s and
    points scale as 1/Δ_min, so they can be cached by
    R = Δ_max/Δ_min).
  - `conventional_sos_energy`: reference energies from conventional
    integrals, for validation.
- `measure_submission.py` — regenerates the validation and timing
  tables reported in the accompanying NibCue paper.
- `bench_timing.py` / `bench_timing2.py` — timing proxies
  (hydrogen chains STO-3G, water clusters cc-pVDZ), single thread.

## Validation (measured 2026-12-12, single thread)

Laplace-DF SOS-MP2 (Weigend auxiliary basis, n_q = 8) versus conventional
SOS-MP2 correlation energies, hydrogen chains H2–H8, STO-3G, RHF
reference: differences of +1.3×10⁻⁵ to +5.8×10⁻⁵ Eh at equilibrium
geometries and +1.1×10⁻⁴ Eh for stretched geometries (H6 r = 2.0 Å,
H8 r = 1.8 Å). The deviation is density-fitting-error dominated; the
Laplace quadrature contribution is negligible at n_q = 8.

Wall times (total = RHF + correlation, single thread): water clusters
cc-pVDZ at 24/48/72 orbitals took 0.071/0.210/0.655 s; hydrogen chains
STO-3G at 24/48/80 orbitals took 0.124/0.470/1.725 s. At 72 orbitals
((H2O)3, cc-pVDZ) the correlation step takes 0.067 s versus 0.138 s
for conventional MP2. For minimal-basis hydrogen chains the
auxiliary-to-orbital ratio is unfavorable and LSOS-MP2 is not faster in
absolute wall time; its advantage there is the formal O(N⁴) scaling,
which governs the projected cost at larger sizes.

## Reproduction

Requirements: Python 3.12, PySCF 2.15.1, scipy. Single-thread execution
(OMP/OpenBLAS threads = 1) to match the reported timings.

```sh
python3 measure_submission.py
```

This regenerates the validation table (correlation energies agreeing
with conventional SOS-MP2 to ~10⁻⁴ Eh) and the timing table (wall
times of the same order as above on comparable hardware).

## AI use disclosure

AI (Muse Spark 1.3, Meta) was used for candidate-method design,
implementation assistance, measurement scripting, and drafting of the
accompanying manuscript and this README. All numerical results were
produced by executing this reference implementation locally and were
checked against conventional SOS-MP2 energies and repeated timing runs.
No numerical value was taken from AI-generated text.

## License

Apache-2.0. See `LICENSE`.

## RC-Krylov-SOS (QBench)
`adapter_v11.py` implements RC-Krylov-SOS: a pair-amplitude-selected
CASCI(3+3) wavefunction embedded in a 4+4 space, augmented with three
residual-contracted Krylov directions (denominator clip 0.05 Eh) and
diagonalized as a non-diagonal effective Hamiltonian, plus a scaled
opposite-spin MP2 complement (c_os = 1.3) with internal subtraction.
Paper: https://nibcue.com/nc.2612.00007
`result.json` is the submitted QBench operator-benchmark-v2 measurement
(first complete low-load run, single thread, PySCF 2.15.1).
Reproduce with the official kit:
`python benchmark.py --adapter adapter_v11.py --method rc-krylov-sos --output small.json`
`python scale.py --adapter adapter_v11.py --method rc-krylov-sos --input small.json --output result.json`
`node report.mjs result.json`

### v16 update (2026-12-17)
`adapter_v16_submission.py` is the current submitted configuration:
adaptive 4-point Laplace quadrature for the OS kernel, Krylov residual
stop 3e-3 (at most 3 directions), and the numerical thresholds stated in
the adapter header and the updated paper. `result_v16.json` is its
QBench operator-benchmark-v2 measurement (complete re-measurement after
a time-unstable HF reference in the first run; single thread, PySCF
2.15.1; local kit score 88.79, upper 98.79, coverage 0.9, projection
unassessed locally). Reproduce with the official kit using
`--adapter adapter_v16_submission.py --method u-rc-krylov-sos-f6f4f184`.

### v18 update (2026-12-18)
`adapter_v18_submission.py` is the current submitted configuration:
linear Cholesky rank budget (rank <= max(24, n)), adaptive 3-point
Laplace quadrature for the OS kernel, Krylov residual stop 1.3e-2
(at most 3 directions), symmetrized correction vectors with a
singlet-sector exact-pspace fallback, and the numerical thresholds
stated in the updated paper. `result_v18.json` is its QBench
operator-benchmark-v2 measurement (complete run, single thread,
PySCF 2.15.1; accuracy axis 99.5539, scale times 48 orbitals
0.015 s / 80 orbitals 0.038 s, projection unassessed locally).
Reproduce with the official kit using
`--adapter adapter_v18_submission.py --method u-rc-krylov-sos-f6f4f184`.
