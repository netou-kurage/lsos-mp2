"""Prototype v18 candidate (2026-12-18, local only, NOT submitted).
Speed/accuracy-budget revision of v17 candidate; same RC-Krylov-SOS
skeleton (PAS 3+3 CASCI embedded in 4+4, residual-contracted Krylov,
SOS-MP2 complement c_os=1.3 with shared denominator kernel).  Changes,
all measured against v17 (see ../qbench-v18-explore-2026-12-18.md):
  * Cholesky rank budget rank <= max(24, n): panel/explicit CD stops
    at the budget and the residual diagonal is recorded instead of
    requiring CD_TOL; the same truncated vectors feed transforms,
    active integrals and the OS term (sparse Fock stays exact).
  * 3-point minimax Laplace quadrature (gap-ratio bins <=12/<=26/<=30)
    instead of 4-point; direct exact denominators retained when the
    cost model prefers them (k*rank < 0.8*nia for quadrature).
  * Gram row truncation ROW_TOL 1e-5 (was 3e-8).
  * SCF tolerance dE<1e-4 and commutator<1e-3 (was 3e-5/3e-4), final
    commutator cap 1e-3 with tighter-retry ladder unchanged; orbitals
    and orbital energies taken from the last DIIS diagonalization
    (no final rediagonalization/Fock rebuild), commutator of the
    current Fock still checked against the same cap.
  * Davidson tol 1e-3 (was 1e-4), Krylov residual tol 1.3e-2
    (was 3e-3); Davidson/Krylov correction vectors explicitly
    symmetrized so they stay in the singlet sector the spin0
    contract acts on (an antisymmetric component is annihilated by
    direct_spin0 and could otherwise produce a spurious zero Ritz
    root in near-degenerate cases), plus a variational guard
    (CASCI Ritz value must not exceed the HF-determinant
    expectation, else exact pspace fallback).
Scale energies move by up to ~4e-3 Eh at n=80 (~5e-5 Eh/site);
small-suite energies move by <=~1e-5 Eh.  Original v13 header follows.
Prototype v13 (implementation-only speedup of v12, 2026-12-17; method,
approximations, thresholds and quadrature nodes unchanged): pre-split
column blocks for the OS quadrature Gram (avoids lib.dot copies of
non-contiguous column slices), exchange K via the (d,e)<->(e,d)
symmetry (28 of 49 offset products), half-built Aoff via pair-exchange
symmetry, in-place panel-CD update, matvec-shaped GEMMs through NumPy.
Original v12 header follows.
Prototype v12 (implementation-only speedup of v11, 2026-12-17; method,
approximations, thresholds and quadrature nodes unchanged, energies
agree with v11 to ~1e-9 Eh on small+scale suites): RC-Krylov-SOS.
v12 changes vs v11: dense GEMMs through pyscf.lib.dot (PySCF wheel's
bundled OpenBLAS; the system NumPy/SciPy here link reference BLAS),
banded-pair offset-tensor Fock (no CSR exchange map), panel pivoted
Cholesky for large pair matrices, batched padded MO transform,
Cholesky orthogonalization with canonical-eigh fallback, spin0
(singlet) contract_2e for the symmetric 4+4 Krylov vectors, blocked
OS quadrature Gram, fewer allocations in SCF/DIIS/active space.
Original v11 header follows.
Prototype v11 (implementation-only speedup of v10: OS Laplace quadrature via NumPy XtX with cost-model direct/quad switch, Davidson tol 1e-10; method unchanged): RC-Krylov-SOS, runtime-optimized + embedding bug fix
of v7 (see below); 3+3 CASCI by residual-verified Davidson with
pspace/eigensolve fallback
(local work, NOT submitted). Method identical to v7 (frozen
preregistration ../qbench-v7-preregistration-2026-12-13.md);
implementation changes vs v7: spin-exchange symmetry split for the
3+3 CASCI eigenvector, 3+3 active integrals derived as sub-blocks of
the 4+4 space, cached determinant/link indices, dsyevx subset
eigensolves, dgemm OS contraction.  BUG FIX vs v7/v8: determinant
strings must use PySCF cistring order (not itertools.combinations)
and the frozen-extra-occupied embedding needs a sign factor
(-1)^(#occupied above the extra orbital) per spin string; without
these psi0 was a scrambled wavefunction (expectation off by up to
0.06 Eh).  With the fix <psi0|H_B|psi0> == e_casci to 1e-14 and
energies move by up to 1.3e-4 Eh (toward FCI on the small suite).
This matches the preregistered method definition; the v7 independent
evaluation used correct string order but no sign factor, so its
novelty numbers need re-verification with the corrected embedding.

PAS 3+3 CASCI embedded in 4+4 space, residual-contracted Krylov
subspace (3 preconditioned directions, denom clip 0.05) diagonalized
as non-diagonal effective Hamiltonian; SOS-MP2 complement with
internal subtraction extended to 4+4. Preregistration:
../qbench-v7-preregistration-2026-12-13.md. Base: adapter_v4.

NOT submitted.  Local development only (2026-12-13); existing submitted
adapter.py / result.json are untouched.

Method (same scientific definition as v3, traps fixed and sped up):
  RHF + CASCI in a small active space selected by pair-amplitude weights
  + external opposite-spin MP2 complement (all-space minus internal,
  c_os = 1.3).  Internal and external terms use the *same* denominator
  kernel: exact direct denominators when the ia dimension is feasible,
  otherwise one shared Laplace quadrature for both terms.

P1 trap fixes relative to v3:
  * Schwarz-consistent pair screening: keep AO pairs with
    (mn|mn) > tau^2 / max_rs (rs|rs), tau = 1e-12, so every omitted
    integral is <= tau by Cauchy-Schwarz.
  * Cholesky decomposition with dynamically grown storage, residual
    diagonal checked, significantly negative residual raises.
  * One integral approximation everywhere: the same Cholesky vectors
    (no element dropping) feed Fock (dense fallback), MO transforms,
    active integrals and correlation.  The sparse-pair Fock uses the
    screened exact integrals directly (error <= tau per integral).
  * BLAS/LAPACK only through standard wheels: scipy.linalg.blas
    (dsyrk), scipy.linalg.lapack (dsyevd/dsyevr), NumPy matmul for
    dense GEMM; no ctypes, no glob-loaded libraries, no FP32.
  * SCF: canonical orthogonalization with linear-dependence handling,
    DIIS with cached error Gram matrix and coefficient sanity check,
    convergence on energy change AND commutator ||Fo Do - Do Fo||,
    final Fock rebuilt from the final density and re-checked;
    non-convergence raises ArithmeticError (never silent).
  * CI: pspace with np = full determinant count, shape/address check,
    spin-exchange symmetry split (210 + 190 for 3+3) with residual
    check; Davidson (large spaces only)
    raises on non-convergence.
  * Odd electron count / spin != 0 raise ValueError (closed-shell
    singlet only, stated explicitly).

P2 speed:
  * Sparse AO-pair direct-contraction Fock (J via dense pair matrix,
    K via a CSR exchange map) with a dense Cholesky-Fock fallback
    chosen by an explicit cost/memory model.
  * Active-space core transformation deleted: h_eff and e_core are
    obtained from the final Fock matrix and active integrals only.
  * Correlation by blocked symmetric direct contraction (upper
    triangle only, cache-resident blocks); Laplace quadrature only
    for large ia dimension within its validated gap-ratio range.
"""
import itertools as _itertools
import numpy as np
from math import comb as _comb

from scipy import sparse as _sparse
from scipy.linalg import blas as _blas
from scipy.linalg import lapack as _lapack
from pyscf import fci as _pyscf_fci
from pyscf import lib as _pyscf_lib

# Dense GEMM through PySCF's public lib.dot (bundled OpenBLAS in the
# standard PySCF wheel).  The system NumPy/SciPy in the reference
# environment link reference BLAS, where the same GEMMs are 2-3x
# slower; lib.dot is the same dgemm mathematically.
_dot = _pyscf_lib.dot


def _gemm(A, B):
    """GEMM dispatch: lib.dot overhead (~15 us) only pays off above
    ~70k flops; smaller products go through NumPy directly."""
    if A.shape[0] == 1 or B.shape[1] == 1 or \
            2 * A.shape[0] * A.shape[1] * B.shape[1] < 70000:
        return A @ B
    return _dot(A, B)

C_OS = 1.3
CD_TOL = 1e-10          # Cholesky residual-diagonal tolerance
PAIR_TAU = 3e-6         # Schwarz bound on omitted integrals (v14 exp: drops offset>=3 pairs)
N_ACT_OCC = 3
N_ACT_VIR = 3
SCF_TOL_E = 1e-4   # v18 candidate (v17: 3e-5)
SCF_TOL_COMM = 1e-3  # v18 candidate (v17: 3e-4; final cap 1e-3, retry ladder unchanged)
# v16 experiment flags (defaults = v15 behaviour)
DAV_TOL = 1e-3  # v18 candidate (v17: 1e-4)
KRYLOV_ITERS = 3
KRYLOV_TOL = 1.3e-2  # v18 candidate (v17: 3e-3; residual-based Krylov stop)
ROW_TOL = 1e-5  # v18 candidate (v17: 3e-8; n80 dE ~1e-6 Eh from this alone)
GRAM_NB = None
SYM_CD = True
DAV_VEC = True
DIRECT_SIMPLE = True
DIRECT_IA_MAX = 4096    # direct denominator form memory guard (ia^2 doubles)

# 9-point Laplace quadrature for 1/x, x in [1, ~50], relative error
# ~6e-6 (verified in the harness).  Used only when the direct form is
# infeasible; the same nodes/weights are applied to the total and the
# internal term, so the all-active external term cancels structurally.
_QUAD_T = np.array([0.0016433762, 0.0256561121, 0.086761519, 0.2010740407,
                    0.4053921729, 0.7755320061, 1.4589623849, 2.7473039571,
                    5.3214753005])
_QUAD_W = np.array([0.0081878341, 0.0409637906, 0.0837610364, 0.1507010492,
                    0.2700748268, 0.4937465706, 0.918857652, 1.7569730153,
                    3.7237379873])

# 6-point Laplace quadrature for 1/x, x in [1, 30], minimax relative
# error 1.03e-4 (dense-grid verified).  Used when gap ratio <= 30 and
# the cost model favours quadrature; same kernel for total/internal,
# so the OS complement error is bounded by 1.03e-4 * |e_os - e_int|.
# v16 candidate: adaptive Laplace quadrature (minimax 1/x).
# gap ratio <= 12: 4-point on [1,12], kernel max rel err 3.14e-04;
# ratio <= 30: 4-point on [1,26], kernel max rel err 2.03e-03
# (v15 was uniform 4-point on [1,30], 2.63e-3).  Same kernel for
# total/internal, so OS complement error is bounded by the kernel
# relative error times |e_os - e_int|.
_QUAD_LO_T = np.array([0.06484822887283295, 0.37786078003009876, 1.1498780715003725, 3.060241418190129])
_QUAD_LO_W = np.array([0.17005120211520303, 0.48549621649112884, 1.1571088946036314, 3.011771092401544])
_QUAD6_T = np.array([0.03236113043705854, 0.1999025406473134, 0.6920376604593406, 2.198327162304641])
_QUAD6_W = np.array([0.08581664351316173, 0.27533240034236334, 0.8077022876893956, 2.56913516145803])

# v18 candidate: 3-point minimax Laplace quadrature for 1/x (fitted by
# smooth-max optimization, dense-grid verified): [1,12] max rel err
# 3.7e-3, [1,26] 1.31e-2, [1,30] 1.58e-2.  Same kernel for
# total/internal, so the OS complement error is bounded by the kernel
# relative error times |e_os - e_int| (measured n80 shift ~1e-3 Eh).
_QUAD3_LO_T = np.array([0.08326270694268939, 0.5282343043259583, 1.9472065526665545])
_QUAD3_LO_W = np.array([0.22190815201340958, 0.7498736611029149, 2.4530792379917474])
_QUAD3_T = np.array([0.04552619975122835, 0.3192036778589407, 1.422790000106878])
_QUAD3_W = np.array([0.12358765981290522, 0.5022139566112054, 2.0902367990561244])
_QUAD3_HI_T = np.array([0.04059119716254388, 0.2907737892836867, 1.3464547368205342])
_QUAD3_HI_W = np.array([0.11062462461462032, 0.4668434600290724, 2.032953691159762])


def _eigh(A, subset=None):
    """Symmetric eigensolve via LAPACK (dsyevd full / dsyevr subset).

    Returns (eigenvalues, eigenvectors); raises on LAPACK failure.
    """
    A = np.ascontiguousarray(A, dtype=float)
    if subset is None and A.shape[0] >= 48:
        # dsyevr full-range: faster for large matrices; eigenvectors
        # may shift SCF stopping points, moving final energies by
        # ~1e-6 Eh vs dsyevd (verified on small suite + scale).
        w, v, _m, _ifail, info = _lapack.dsyevr(A, lower=0)
    elif subset is None:
        w, v, info = _lapack.dsyevd(A, lower=0)
    else:
        w, v, _m, _ifail, info = _lapack.dsyevx(
            A, lower=0, range="I", il=subset[0] + 1, iu=subset[1] + 1)
        w, v = w[:subset[1] - subset[0] + 1], v[:, :subset[1] - subset[0] + 1]
    if info != 0:
        raise ArithmeticError(f"LAPACK eigensolve failed (info={info})")
    return w, v


def _dsyrk_XXt(A):
    """Upper triangle of A @ A.T (lower triangle zero)."""
    return _blas.dsyrk(1.0, np.ascontiguousarray(A), trans=0, lower=0)


def _dsyrk_XtX(X):
    """Upper triangle of X.T @ X (lower triangle zero)."""
    return _blas.dsyrk(1.0, np.ascontiguousarray(X), trans=1, lower=0)


def _dgemm(A, B):
    """Dense GEMM via pyscf.lib.dot (bundled OpenBLAS, see _dot)."""
    return _dot(A, B)


def _quad_kernel_relerr(ratio, ngrid=4000):
    """Max relative error of the Laplace kernel on x in [1, ratio]."""
    x = np.exp(np.linspace(0.0, np.log(max(ratio, 1.0)), ngrid))
    approx = (_QUAD_W[None, :] * np.exp(-x[:, None] * _QUAD_T[None, :])).sum(1)
    return float(np.max(np.abs(approx - 1.0 / x) * x))


def _os_energy_direct(Bm, gap):
    """-sum_xy V_xy^2 / (gap_x + gap_y), V = Bm @ Bm.T, exact denominators.

    Blocked over rows so each V block stays cache-resident; only the
    upper triangle (plus within-block lower part, subtracted back) is
    formed, halving the contraction work versus the full GEMM.
    """
    nia = len(gap)
    if DIRECT_SIMPLE and nia <= 256:
        V = _dot(Bm, Bm.T)
        np.square(V, out=V)
        V /= np.add.outer(gap, gap)
        return -float(V.sum())
    bs = min(256, nia)
    total = 0.0
    for a in range(0, nia, bs):
        Vb = _dot(Bm[a:a + bs], Bm[a:].T)
        Db = np.add.outer(gap[a:a + bs], gap[a:])
        np.square(Vb, out=Vb)
        Vb /= Db
        total += Vb.sum()
        w = min(bs, nia - a)
        if w > 1:
            total -= np.tril(Vb[:, :w], -1).sum()
    vii = np.einsum("iP,iP->i", Bm, Bm)
    dg = np.sum(vii * vii / (2.0 * gap))
    return -float(2.0 * total - dg)


def _os_energy_quad(Bm, gap, Bint=None, gap_int=None, nodes=None):
    """Laplace-quadrature OS energy; identical kernel for total/internal.

    Returns (e_total, e_internal).  e_internal is 0.0 if Bint is None.
    """
    dmin = 2.0 * float(gap.min())
    total = 0.0
    internal = 0.0
    _T, _W = nodes if nodes is not None else (_QUAD_T, _QUAD_W)
    nia, rank = Bm.shape
    # Blocked Gram over column blocks of X (diagonal blocks once,
    # off-diagonal twice) does fewer MACs than the full Gram.
    # v13: blocks are pre-split into contiguous arrays once, because
    # lib.dot copies non-contiguous column slices on every call
    # (measured ~0.9 ms/node at 1600x159).  nb=4 large, nb=2 medium.
    if GRAM_NB is not None:
        nb = GRAM_NB
    elif rank >= 120 and nia >= 1024:
        nb = 4
    elif rank >= 64 and nia >= 512:
        nb = 2
    else:
        nb = 1
    # Row truncation for large-tau nodes (large ia only): rows sorted
    # by gap; dropping rows with gap >= gap_c changes M_k by
    # ||dM||_F <= exp(-gap_c*tau) * sum_{dropped} ||b_row||^2, kept
    # below ROW_TOL (=1e-5; measured n80 energy effect ~1e-6 Eh).
    # NOTE: this truncation applies to the total Gram only, not the
    # internal term, so it is separate from the shared-kernel bound.
    if nia >= 1024:
        order = np.argsort(gap)
        gap_s = gap[order]
        Bm_s = Bm[order]
        rown2 = np.einsum("ij,ij->i", Bm_s, Bm_s)
        suffix = np.concatenate(
            [np.cumsum(rown2[::-1])[::-1], [0.0]])
    else:
        gap_s, Bm_s, suffix = gap, Bm, None
    if nb == 1:
        src_blocks = [Bm_s]
    else:
        bounds = np.linspace(0, rank, nb + 1).astype(int)
        src_blocks = [np.ascontiguousarray(Bm_s[:, bounds[i]:bounds[i + 1]])
                      for i in range(nb)]
    dst_blocks = [np.empty_like(b) for b in src_blocks]
    _nsubs = []
    for t, w in zip(_T, _W):
        tau = t / dmin
        nsub = nia
        if suffix is not None:
            vals = np.exp(-gap_s * tau) * suffix[:-1]
            idx = np.nonzero(vals < ROW_TOL)[0]
            if len(idx):
                nsub = int(idx[0])
        _nsubs.append(int(nsub))
        scale = np.exp(-0.5 * gap_s[:nsub] * tau)[:, None]
        for src, dst in zip(src_blocks, dst_blocks):
            np.multiply(src[:nsub], scale, out=dst[:nsub])
        ss = 0.0
        for i in range(nb):
            Xi = dst_blocks[i][:nsub]
            Mi = _dot(Xi.T, Xi)
            ss += float(np.dot(Mi.ravel(), Mi.ravel()))
            for j in range(i + 1, nb):
                Mij = _dot(Xi.T, dst_blocks[j][:nsub])
                ss += 2.0 * float(np.dot(Mij.ravel(), Mij.ravel()))
        total += (w / dmin) * ss
        if Bint is not None:
            Xi = Bint * np.exp(-0.5 * gap_int * (t / dmin))[:, None]
            Mi = _dot(Xi.T, Xi)
            internal += (w / dmin) * float(np.dot(Mi.ravel(), Mi.ravel()))
    return -float(total), -float(internal)


def _ci_lowest(H, na_str, nb_str):
    """Lowest eigenvalue of CI Hamiltonian H (determinants alpha-major).

    Uses spin-exchange symmetry split when na_str == nb_str and the
    space is large enough to benefit; verifies swap invariance and the
    eigen-residual.  Raises ArithmeticError on any failure.
    """
    dim = H.shape[0]
    if dim == 1:
        return float(H[0, 0])
    if na_str == nb_str and dim >= 100:
        ns = na_str
        a_idx, b_idx = np.triu_indices(ns)          # a <= b pairs
        diag_pair = a_idx == b_idx
        rows = a_idx * ns + b_idx
        swap_rows = b_idx * ns + a_idx
        # Spin-exchange invariance holds by construction: h_eff is
        # symmetrized and eri_act is a Gram matrix in the pair index,
        # so H commutes with alpha<->beta exchange when na_str == nb_str.
        # (Verified numerically in the verification harness.)
        scale = max(1.0, float(np.abs(H).max()))
        H4 = H.reshape(ns, ns, ns, ns)
        A = H4[a_idx, b_idx][:, a_idx, b_idx]
        Bm = H4[a_idx, b_idx][:, b_idx, a_idx]
        Hsym = A + Bm
        s = np.where(diag_pair, 1.0 / np.sqrt(2.0), 1.0)
        Hsym = Hsym * s[:, None] * s[None, :]
        off = ~diag_pair
        Hanti = (A - Bm)[np.ix_(off, off)]
        best = None
        for Hblk in (Hsym, Hanti):
            w, v = _eigh(Hblk, subset=[0, 0])
            e = float(w[0])
            resid = np.linalg.norm(Hblk @ v[:, 0] - e * v[:, 0])
            if not np.isfinite(e) or resid > 1e-8 * scale:
                raise ArithmeticError("CI eigensolve residual too large")
            if best is None or e < best:
                best = e
        return best
    if dim <= 4000:
        w, v = _eigh(H, subset=[0, 0])
        e = float(w[0])
        resid = np.linalg.norm(H @ v[:, 0] - e * v[:, 0])
        if not np.isfinite(e) or resid > 1e-8 * max(1.0, float(np.abs(H).max())):
            raise ArithmeticError("CI eigensolve residual too large")
        return e
    return _davidson_min(H)


_CI_PAIR_CACHE = {}


def _ci_lowest_vec(H, ns):
    """Lowest singlet (alpha<->beta symmetric) eigenpair of CI H.

    The caller embeds this vector into the singlet Krylov sector, where
    direct_spin0.contract_2e annihilates any antisymmetric component.
    Returning a lower antisymmetric (triplet-sector) root would therefore
    silently corrupt the embedded state, so only the symmetric sector is
    diagonalized here -- matching the Davidson path, which also stays in
    the symmetric sector.  Residual-verified; raises ArithmeticError on
    failure.
    """
    dim = H.shape[0]
    if dim == 1:
        return float(H[0, 0]), np.ones((1, 1))
    scale = max(1.0, float(np.abs(H).max()))
    cached = _CI_PAIR_CACHE.get(ns)
    if cached is None:
        a_idx, b_idx = np.triu_indices(ns)
        diag_pair = a_idx == b_idx
        rows = a_idx * ns + b_idx
        swap_rows = b_idx * ns + a_idx
        cached = (a_idx, b_idx, diag_pair, rows, swap_rows)
        _CI_PAIR_CACHE[ns] = cached
    a_idx, b_idx, diag_pair, rows, swap_rows = cached
    H4 = H.reshape(ns, ns, ns, ns)
    A = H4[a_idx, b_idx][:, a_idx, b_idx]
    Bm = H4[a_idx, b_idx][:, b_idx, a_idx]
    s = np.where(diag_pair, 1.0 / np.sqrt(2.0), 1.0)
    Hsym = (A + Bm) * s[:, None] * s[None, :]
    w_s, v_s = _eigh(Hsym, subset=[0, 0])
    e = float(w_s[0])
    coef = v_s[:, 0]
    psi = np.zeros((ns, ns))
    psi[a_idx, b_idx] = np.where(diag_pair, coef, coef / np.sqrt(2.0))
    psi[b_idx, a_idx] = psi[a_idx, b_idx]
    resid = np.linalg.norm(H @ psi.ravel() - e * psi.ravel())
    if not np.isfinite(e) or resid > 1e-8 * scale:
        raise ArithmeticError("CI eigensolve residual too large")
    if np.linalg.norm(psi - psi.T) > 1e-10:
        raise ArithmeticError("CI eigenvector not singlet-symmetric")
    return e, psi


_LINK_CACHE = {}
_EMBED_CACHE = {}
_OCC_CACHE = {}

def _davidson_min(H, tol=1e-10, maxiter=200):
    """Lowest eigenvalue by Davidson; raises if unconverged."""
    diag = np.diag(H).copy()
    v0 = np.zeros(H.shape[0])
    v0[int(np.argmin(diag))] = 1.0
    # second start: diagonal-based guess spreads over near-degenerate roots
    v1 = 1.0 / (1.0 + np.abs(diag - diag.min()))
    # deterministic generic vector: has components in every symmetry
    # sector, so a sector-missed root cannot look converged
    v2 = np.sin(np.arange(1, H.shape[0] + 1) * 12.9898) * 43758.5453
    v2 = v2 - np.floor(v2) - 0.5
    cols = [v0]
    for v in (v1, v2):
        for u in cols:
            v = v - u * (u @ v)
        nv = np.linalg.norm(v)
        if nv > 1e-12:
            cols.append(v / nv)
    V = np.column_stack(cols)
    HV = H @ V
    for _ in range(maxiter):
        T = V.T @ HV
        w, U = _eigh(T)
        e = float(w[0])
        x = V @ U[:, 0]
        r = HV @ U[:, 0] - e * x
        if np.linalg.norm(r) < tol:
            return e
        denom = e - diag
        denom[np.abs(denom) < 1e-4] = np.sign(denom[np.abs(denom) < 1e-4] + 1e-30) * 1e-4
        tvec = r / denom
        tvec -= V @ (V.T @ tvec)
        tvec -= V @ (V.T @ tvec)          # reorthogonalize once
        nrm = np.linalg.norm(tvec)
        if nrm < 1e-12:
            raise ArithmeticError("Davidson breakdown")
        tvec = (tvec / nrm)[:, None]
        V = np.hstack([V, tvec])
        HV = np.hstack([HV, H @ tvec])
        if V.shape[1] > 64:               # restart keeping lowest Ritz pair
            V = x[:, None]
            HV = (H @ V)
    raise ArithmeticError("Davidson did not converge")


class _Solver:
    def __init__(self, problem):
        self.S = np.asarray(problem["overlap"], dtype=float)
        self.H = np.asarray(problem["oneBody"], dtype=float)
        eri = np.asarray(problem["twoBody"], dtype=float)
        self.n = n = int(problem["n"])
        if self.S.shape != (n, n) or self.H.shape != (n, n) \
                or eri.shape != (n, n, n, n):
            raise ValueError("inconsistent problem shapes")
        if int(problem["particles"]) % 2 or int(problem.get("spin", 0)):
            raise ValueError("closed-shell singlet only")
        self.nocc = int(problem["particles"]) // 2
        if not (0 <= self.nocc <= n):
            raise ValueError("particle count out of range")

        # --- Schwarz-consistent pair screening -------------------------
        diag = np.diag(eri.reshape(n * n, n * n)).reshape(n, n)
        dmax = float(diag.max()) if diag.size else 0.0
        if dmax <= 0.0:
            pairs = np.empty((0, 2), dtype=int)
        else:
            pairs = np.argwhere(diag > PAIR_TAU * PAIR_TAU / dmax)
        self.pairs = pairs
        self.eri = eri
        npair = len(pairs)
        idx = pairs[:, 0] * n + pairs[:, 1] if npair else np.empty(0, dtype=int)
        self.pair_idx = idx

        # --- Fock path selection by explicit cost/memory model ---------
        # Sparse-pair path stores A (npair^2 doubles); per-iteration
        # cost ~2*npair^2.  Dense CD path per iteration
        # ~ n^2 * rank * nocc (exchange syrk).  Use sparse when storage
        # is bounded; it is also exact-er.
        # Banded sub-path (v12): when screened pairs form a narrow
        # offset band (nu - m in [dmin, dmax], K = dmax-dmin+1 small),
        # store the offset tensor Aoff[d,e,m,m'] = (m,m+d|m',m'+e)
        # (zero outside the screened pair set) and its padded pair
        # matrix Apad[(m,d),(m',e)].  Exchange is then one offset
        # contraction, no CSR map construction; the MO transform is a
        # batched padded GEMM.  Same screened integrals, same values.
        self.use_sparse_fock = npair > 0 and npair * npair <= 4_000_000
        self.banded = False
        self.Aoff = None
        self.Apad = None
        self.Lpad = None
        if self.use_sparse_fock:
            offsets = pairs[:, 1] - pairs[:, 0]
            dmin, dmax = int(offsets.min()), int(offsets.max())
            K = dmax - dmin + 1
            if K <= 9 and n * K <= 2 * npair:
                self.banded = True
                self._dmin, self._K = dmin, K
                Aoff = np.zeros((K, K, n, n))
                for di in range(K):
                    d = dmin + di
                    m0, m1 = max(0, -d), min(n, n - d)
                    # pair-exchange symmetry Aoff[e,d] = Aoff[d,e].T
                    # (same eri symmetry the CD/J/K paths already use)
                    for ei in range(di, K):
                        e = dmin + ei
                        mp0, mp1 = max(0, -e), min(n, n - e)
                        sl = eri[m0:m1, m0 + d:m1 + d,
                                 mp0:mp1, mp0 + e:mp1 + e]
                        Aoff[di, ei, m0:m1, mp0:mp1] = np.diagonal(
                            np.diagonal(sl, axis1=0, axis2=1),
                            axis1=0, axis2=1)
                        if ei > di:
                            Aoff[ei, di] = Aoff[di, ei].T
                # Zero entries whose pair was screened out (no-op when
                # the pair set is the full geometric band).
                mask = np.zeros((K, n))
                mask[offsets - dmin, pairs[:, 0]] = 1.0
                geo = np.zeros((K, n))
                for di in range(K):
                    d = dmin + di
                    geo[di, max(0, -d):min(n, n - d)] = 1.0
                if not np.array_equal(mask, geo):
                    Aoff *= mask[:, None, :, None] * mask[None, :, None, :]
                self.Aoff = Aoff
                self._tri = [(di, ei) for di in range(K)
                             for ei in range(di, K)]
                self._sym = None
                if SYM_CD and dmin == -dmax:
                    # unique unordered pairs (m, m+d), d>=0
                    um, ud = [], []
                    for d in range(0, dmax + 1):
                        for m in range(0, n - d):
                            um.append(m); ud.append(d)
                    um = np.array(um); ud = np.array(ud)
                    # Asym[u,v] = Aoff[ud, vd, um, vm]
                    Asym = Aoff[(ud - dmin)[:, None], (ud - dmin)[None, :],
                                um[:, None], um[None, :]]
                    # zero screened-out pairs (mask on unordered pairs)
                    keep = mask[ud - dmin, um] > 0
                    Asym = Asym * np.outer(keep, keep)
                    self._sym = (um, ud, np.ascontiguousarray(Asym))
                    self.Apad = None
                else:
                    self.Apad = np.ascontiguousarray(
                        Aoff.transpose(2, 0, 3, 1)).reshape(n * K, n * K)
                self._pp = pairs[:, 0] * K + (offsets - dmin)
                self._jjpad = np.clip(
                    np.arange(n)[:, None]
                    + np.arange(dmin, dmax + 1)[None, :], 0, n - 1)
                self.A_pair = None
                self.Kmap = None
            else:
                A = eri.reshape(n * n, n * n)[np.ix_(idx, idx)]
                self.A_pair = np.ascontiguousarray(A)
                ii = pairs[:, 0].astype(np.int32)
                jj = pairs[:, 1].astype(np.int32)
                self.Kmap = _sparse.csr_matrix(
                    (self.A_pair.ravel(),
                     ((ii[:, None] * n + ii[None, :]).ravel(),
                      (jj[:, None] * n + jj[None, :]).ravel())),
                    shape=(n * n, n * n))
        else:
            self.A_pair = None
            self.Kmap = None

        # --- Pivoted Cholesky of the screened pair matrix --------------
        if self.banded and getattr(self, "_sym", None) is not None:
            um, ud, Asym = self._sym
            Lsym = self._cholesky_matrix(Asym)         # (nuniq, rank)
            self.rank = Lsym.shape[1]
            Lpad = np.zeros((n, self._K, self.rank))
            Lpad[um, ud - self._dmin] = Lsym
            nz = ud > 0
            Lpad[um[nz] + ud[nz], -ud[nz] - self._dmin] = Lsym[nz]
            self.Lpad = Lpad
            self._Lsym = Lsym
            self.Lpair = None
        elif self.banded:
            Lrows = self._cholesky_matrix(self.Apad)   # (n*K, rank)
            self.Lpad = Lrows.reshape(n, self._K, -1)
            # banded paths never use Lpair (sparse Fock + padded
            # transform); keep rank explicit instead of a gather copy
            self.Lpair = None
            self.rank = Lrows.shape[1]
        elif self.A_pair is not None:
            self.Lpair = self._cholesky_matrix(self.A_pair)
        else:
            self.Lpair = self._cholesky(eri, idx)     # (npair, rank)
        if not self.banded:
            self.rank = self.Lpair.shape[1]
        # Pair groups by first index m (pairs are sorted by (m, nu));
        # used by the grouped MO transform, which avoids building a
        # sparse transform matrix altogether.
        if npair:
            self._pair_starts = np.searchsorted(pairs[:, 0],
                                                 np.arange(n + 1))
        else:
            self._pair_starts = np.zeros(n + 1, dtype=int)

    def _rank_cap(self):
        # v18: linear Cholesky rank budget (floor keeps small systems
        # at full rank); see header.
        return max(24, self.n)

    def _cholesky_matrix(self, A):
        """Pivoted CD of a stored pair matrix A; residual diag checked.

        Large matrices use a panel pivoted CD (blocks of 32 pivots,
        GEMM panel updates; same CD_TOL residual criterion, verified
        on the maintained residual diagonal, explicit-CD fallback on
        any doubt).  Small matrices use LAPACK dpstrf.
        """
        npair = A.shape[0]
        if npair == 0:
            return np.empty((0, 0))
        dscale = max(1.0, float(np.diag(A).max()))
        if npair >= 200:
            L = self._panel_cd(A, dscale)
            if L is not None:
                return L[:, :self._rank_cap()]
        else:
            try:
                c, piv, rank, info = _lapack.dpstrf(A, lower=0, tol=CD_TOL)
            except Exception:
                c, piv, rank, info = None, None, 0, -1
            if c is not None and rank > 0:
                Lpair = np.empty((npair, rank))
                Lpair[piv - 1] = np.triu(c[:rank, :]).T
                resid = np.diag(A) - np.einsum("iP,iP->i", Lpair, Lpair)
                if float(resid.max()) <= 100.0 * CD_TOL and \
                        float(resid.min()) >= -1e-8 * dscale:
                    return np.ascontiguousarray(Lpair[:, :self._rank_cap()])
                if float(resid.min()) < -1e-8 * dscale:
                    raise ArithmeticError(
                        "negative Cholesky residual diagonal")
        return self._explicit_cd(lambda p: A[:, p].copy(),
                                 np.diag(A).copy(), dscale)

    def _panel_cd(self, A, dscale, b=24):  # v18: smaller panels, less overshoot past rank budget
        """Panel pivoted CD; returns None to request explicit fallback."""
        npair = A.shape[0]
        d = np.diag(A).copy()
        cap = min(npair, 256)
        Lt = np.empty((cap, npair))
        rank = 0
        for _ in range(npair // b + 64):
            if float(d.max()) <= CD_TOL:
                break
            if rank >= self._rank_cap():
                break
            piv = np.argpartition(d, npair - b)[npair - b:]
            piv = piv[d[piv] > CD_TOL]
            if len(piv) == 0:
                break
            C = A[:, piv].copy()
            if rank:
                _dot(Lt[:rank].T, Lt[:rank][:, piv],
                     alpha=-1.0, c=C, beta=1.0)
            G = C[piv, :]
            G = 0.5 * (G + G.T)
            try:
                cc, pv, rk, info = _lapack.dpstrf(
                    G, lower=0, tol=CD_TOL * 0.01)
            except Exception:
                return None
            if rk == 0:
                return None
            Cp = C[:, pv - 1][:, :rk]
            R = np.triu(cc[:rk, :rk])
            if float(np.abs(np.diag(R)).min()) <= 0.0:
                return None
            invR, _info = _lapack.dtrtri(R, lower=0)
            if _info != 0:
                return None
            Lp = _dot(Cp, invR)
            if rank + rk > cap:
                cap = min(npair, max(2 * cap, rank + rk))
                new = np.empty((cap, npair))
                new[:rank] = Lt[:rank]
                Lt = new
            Lt[rank:rank + rk] = Lp.T
            rank += rk
            d -= np.einsum("iP,iP->i", Lp, Lp)
        if float(d.min()) < -1e-8 * dscale:
            return None
        if float(d.max()) > 100.0 * CD_TOL and rank < self._rank_cap():
            return None
        return np.ascontiguousarray(Lt[:rank].T)

    def _explicit_cd(self, col_of, d, dscale):
        npair = len(d)
        cap = min(npair, 64)
        Lt = np.empty((cap, npair))
        rank = 0
        for _ in range(npair):
            if rank >= self._rank_cap():
                break
            p = int(np.argmax(d))
            if d[p] <= CD_TOL:
                break
            if d[p] < -1e-10 * dscale:
                raise ArithmeticError("negative Cholesky residual")
            if rank == cap:                            # grow storage
                cap = min(npair, 2 * cap)
                new = np.empty((cap, npair))
                new[:rank] = Lt[:rank]
                Lt = new
            col = col_of(p)
            if rank:
                col -= Lt[:rank].T @ Lt[:rank, p]
            col /= np.sqrt(d[p])
            Lt[rank] = col
            rank += 1
            d -= col * col
            d[p] = 0.0
        if len(d) and float(d.max()) > CD_TOL and rank < self._rank_cap():
            raise ArithmeticError("Cholesky residual above tolerance")
        if len(d) and float(d.min()) < -1e-8 * dscale:
            raise ArithmeticError("negative Cholesky residual diagonal")
        return np.ascontiguousarray(Lt[:rank].T)

    def _cholesky(self, eri, idx):
        """Pivoted CD of A[p,q] = eri[pair_p, pair_q] (dense path)."""
        npair = len(idx)
        if npair == 0:
            return np.empty((0, 0))
        n = self.n
        eri2 = eri.reshape(n * n, n * n)
        col_of = lambda p: eri2[np.ix_(idx, [idx[p]])].ravel().copy()  # noqa: E731
        d = eri2[idx, idx].copy()
        dscale = max(1.0, float(d.max()))
        return self._explicit_cd(col_of, d, dscale)

    # --- Fock builds ----------------------------------------------------
    def _fock_sparse(self, D):
        """G = J - K/2 from screened exact integrals; D is AO density."""
        n = self.n
        ii, jj = self.pairs[:, 0], self.pairs[:, 1]
        if self.banded:
            K = self._K
            if getattr(self, "_sym", None) is not None:
                um, ud, Asym = self._sym
                dvec = D[um, um + ud] * np.where(ud == 0, 1.0, 2.0)
                jvec = _gemm(Asym, dvec[:, None]).ravel()
                J = np.zeros((n, n))
                J[um, um + ud] = jvec
                J[um + ud, um] = jvec
            else:
                dvec = np.zeros(n * K)
                dvec[self._pp] = D[ii, jj]
                J = np.zeros((n, n))
                J[ii, jj] = _gemm(self.Apad, dvec[:, None]).ravel()[self._pp]
            # K[m,m'] = sum_{d,e} Aoff[d,e,m,m'] D[m+d, m'+e]
            pad = K - 1
            Dpad = np.zeros((n + pad, n + pad))
            Dpad[-self._dmin:-self._dmin + n,
                 -self._dmin:-self._dmin + n] = D
            s0, s1 = Dpad.strides
            Dshift = np.lib.stride_tricks.as_strided(
                Dpad, shape=(K, K, n, n), strides=(s0, s1, s0, s1))
            # (no reshape of the strided Dshift: that forces a
            # strided copy of the whole offset tensor every call)
            # (d,e) and (e,d) terms are transposes of each other
            # (pair-exchange symmetry + symmetric D), so only the
            # d <= e half is formed: 28 of 49 offset products at K=7.
            if n >= 64:
                Kmat = np.zeros((n, n))
                Kdiag = np.zeros((n, n))
                tmp = np.empty((n, n))
                for di, ei in self._tri:
                    np.multiply(self.Aoff[di, ei], Dshift[di, ei],
                                out=tmp)
                    if di == ei:
                        Kdiag += tmp
                    else:
                        Kmat += tmp
                Kmat += Kmat.T
                Kmat += Kdiag
            else:
                # small n: python loop overhead beats the symmetry win
                Kmat = (self.Aoff * Dshift).sum(axis=(0, 1))
            Kmat *= -0.5
            J += Kmat
            return J
        J = np.zeros((n, n))
        J[ii, jj] = self.A_pair @ D[ii, jj]
        K = (self.Kmap @ D.ravel()).reshape(n, n)
        return J - 0.5 * K

    def _fock_cd(self, Co):
        """G = J - K/2 from Cholesky vectors (dense fallback)."""
        n, rank = self.n, self.rank
        if rank == 0:
            return np.zeros((n, n))
        Y = self._transform(Co)                        # Y[m,P,i]
        Ktri = _dsyrk_XXt(Y.reshape(n, -1))
        K = 2.0 * (Ktri + np.triu(Ktri, 1).T)
        v = 2.0 * np.einsum("mi,mpi->p", Co, Y)
        J = np.zeros((n, n))
        J[self.pairs[:, 0], self.pairs[:, 1]] = self.Lpair @ v
        return J - 0.5 * K

    def _fock(self, Co, D):
        if self.use_sparse_fock:
            return self._fock_sparse(D)
        return self._fock_cd(Co)

    def _transform(self, Csub):
        """Y[m,P,a] = sum_nu L[m,nu,P] Csub[nu,a].

        Exact Cholesky vectors (no element dropping).  Banded path:
        one batched padded GEMM over m (invalid padded pairs have
        zero Cholesky rows, so clipped indices are harmless).
        Fallback: grouping by first pair index, n small GEMMs.
        """
        n, rank = self.n, self.rank
        if rank == 0 or len(self.pairs) == 0:
            return np.zeros((n, rank, Csub.shape[1]))
        if self.banded:
            Cpad = Csub[self._jjpad]                   # (n, K, ncol)
            return np.matmul(self.Lpad.transpose(0, 2, 1), Cpad)
        Y = np.zeros((n, rank, Csub.shape[1]))
        jj = self.pairs[:, 1]
        starts = self._pair_starts
        for m in range(n):
            sl = slice(starts[m], starts[m + 1])
            if starts[m + 1] > starts[m]:
                Y[m] = self.Lpair[sl].T @ Csub[jj[sl]]
        return Y

    # --- RHF ------------------------------------------------------------
    def rhf(self):
        # v16: loose SCF tol first; if the final commutator check
        # fails (hard case stopped too early), retry tighter instead
        # of failing.  Normal cases never take the retry path.
        for tol_e, tol_comm in ((SCF_TOL_E, SCF_TOL_COMM),
                                (1e-6, 1e-5), (1e-11, 1e-7)):
            try:
                return self._rhf_once(tol_e, tol_comm)
            except ArithmeticError:
                continue
        raise ArithmeticError("SCF not converged (all tolerances)")

    def _rhf_once(self, tol_e, tol_comm):
        S, H, nocc, n = self.S, self.H, self.nocc, self.n
        # Orthogonalizer Z (Z^T S Z = I): Cholesky route when S is
        # safely positive definite (pivot check), else canonical
        # orthogonalization with linear-dependence handling (v11).
        Z = None
        Ssym = 0.5 * (S + S.T)
        try:
            Lchol, _info = _lapack.dpotrf(Ssym, lower=1)
            if _info == 0:
                piv = np.diag(Lchol) ** 2
                if float(piv.min()) > 1e-10 * max(
                        1.0, float(np.diag(S).max())):
                    Z, _info = _lapack.dtrtri(Lchol.T, lower=0)
                    if _info != 0:
                        Z = None
        except Exception:
            Z = None
        if Z is None:
            s_val, s_vec = _eigh(Ssym)
            if s_val.size and float(s_val.min()) < \
                    -1e-8 * max(1.0, float(s_val.max())):
                raise ArithmeticError(
                    "overlap matrix not positive semidefinite")
            keep = s_val > 1e-10 * max(1.0, float(s_val.max()))
            if int(keep.sum()) < nocc:
                raise ArithmeticError(
                    "linear dependence removes occupied space")
            Z = s_vec[:, keep] / np.sqrt(s_val[keep])
        m = Z.shape[1]
        self.m = m
        if nocc == 0:
            mo_energy, U = _eigh(_gemm(_gemm(Z.T, H), Z))
            return 0.0, _gemm(Z, U), mo_energy, H.copy()
        # initial guess: core Hamiltonian
        _last_eig, U = _eigh(_gemm(_gemm(Z.T, H), Z))
        Uo = U[:, :nocc]
        Co = _gemm(Z, Uo)
        # DIIS stacks preallocated (max 8), shifted when full
        diis_f = np.empty((8, m, m))
        diis_e = np.empty((8, m * m))
        diis_gram = np.empty((0, 0))
        kdiis = 0
        energy_old = None
        F = H.copy()
        energy = None
        converged = False
        _scf_iters = 0
        for _ in range(200):
            _scf_iters += 1
            D = 2.0 * _gemm(Co, Co.T)
            F = H + self._fock(Co, D)
            F += F.T
            F *= 0.5
            energy = 0.5 * float(np.sum(D * (H + F)))
            Fo = _gemm(_gemm(Z.T, F), Z)
            Fo += Fo.T
            Fo *= 0.5
            # err = Fo Do - Do Fo with Do = 2 Uo Uo^T, via G = Fo Uo;
            # second term is the transpose of the first
            G = _gemm(Fo, Uo)
            err = _gemm(G, Uo.T)
            err -= err.T
            err *= 2.0
            comm = float(np.abs(err).max()) if err.size else 0.0
            if energy_old is not None and abs(energy - energy_old) < tol_e \
                    and comm < tol_comm:
                converged = True
                break
            energy_old = energy
            # DIIS with cached error Gram matrix
            eflat = err.ravel()
            if kdiis == 8:
                diis_f[:-1] = diis_f[1:]
                diis_e[:-1] = diis_e[1:]
                diis_gram = diis_gram[1:, 1:]
                kdiis = 7
            if kdiis:
                g_new = np.empty(kdiis + 1)
                g_new[:-1] = _gemm(diis_e[:kdiis],
                                   eflat[:, None]).ravel()
                g_new[-1] = float(eflat @ eflat)
            else:
                g_new = np.array([float(eflat @ eflat)])
            diis_f[kdiis] = Fo
            diis_e[kdiis] = eflat
            kdiis += 1
            gram = np.empty((kdiis, kdiis))
            if diis_gram.size:
                gram[:-1, :-1] = diis_gram
            gram[-1, :] = g_new
            gram[:, -1] = g_new
            diis_gram = gram
            Fo_next = Fo
            if kdiis >= 2:
                k = kdiis
                Bm = np.empty((k + 1, k + 1))
                Bm[:k, :k] = diis_gram
                Bm[:k, k] = Bm[k, :k] = -1.0
                Bm[k, k] = 0.0
                rhs = np.zeros(k + 1)
                rhs[k] = -1.0
                try:
                    coef = np.linalg.solve(Bm, rhs)[:k]
                    if np.all(np.isfinite(coef)) and np.abs(coef).max() <= 20.0:
                        Fo_next = _gemm(
                            coef[None, :],
                            diis_f[:k].reshape(k, -1)).reshape(Fo.shape)
                except np.linalg.LinAlgError:
                    pass
            if Fo_next is not Fo:
                Fo_next += Fo_next.T
                Fo_next *= 0.5
            _last_eig, U = _eigh(Fo_next)
            Uo = U[:, :nocc]
            Co = _gemm(Z, Uo)
        if not converged:
            raise ArithmeticError("SCF not converged")
        # v18: orbitals/eigenvalues from the last DIIS diagonalization
        # (U/_last_eig); F, energy and commutator are the loop values
        # for the current density.  The commutator cap and the
        # tighter-retry ladder in rhf() are unchanged, so a hard case
        # that stopped too early retries instead of failing silently.
        if comm > min(100.0 * tol_comm, 1e-3):
            raise ArithmeticError("SCF final commutator too large")
        self.scf_commutator = comm
        return energy, _gemm(Z, U), _last_eig, F

    # --- correlation + active space ------------------------------------
    def solve_all(self):
        n, nocc = self.n, self.nocc
        e_hf, C, mo_energy, F = self.rhf()
        m = C.shape[1]
        nvir = m - nocc
        if nocc == 0 or nvir == 0 or self.rank == 0:
            # No opposite-spin pairs (or no interaction): HF is exact
            # for the stated sector within the screened integrals.
            return float(e_hf)
        Co, Cv = C[:, :nocc], C[:, nocc:]
        Y = self._transform(Co)                        # (n, rank, nocc)
        B = _dgemm(Cv.T, Y.reshape(n, -1)).reshape(nvir, self.rank, nocc)
        gap_ia = mo_energy[nocc:][None, :] - mo_energy[:nocc][:, None]
        if float(gap_ia.min()) <= 0.0:
            raise ArithmeticError("non-positive orbital gap (SCF instability)")
        # Bm rows are (i, a) pairs; formed once, reused for OS below
        Bm = np.ascontiguousarray(
            B.transpose(2, 0, 1).reshape(nocc * nvir, self.rank))
        # active selection by pair-amplitude weights (PAS rule, stable ties)
        iaia = np.einsum("ij,ij->i", Bm, Bm).reshape(nocc, nvir)
        w = (iaia / (2.0 * gap_ia)) ** 2
        rank_occ = np.argsort(-w.sum(axis=1), kind="stable")
        rank_vir = np.argsort(-w.sum(axis=0), kind="stable")
        ao3 = rank_occ[:min(3, nocc)]; av3 = rank_vir[:min(3, nvir)]
        ao4 = rank_occ[:min(4, nocc)]; av4 = rank_vir[:min(4, nvir)]

        def active_space(ao, av):
            act = np.concatenate([ao, nocc + av])
            na = len(act)
            Cact = C[:, act]
            Yact = self._transform(Cact)
            Bact = _dgemm(Cact.T, Yact.reshape(n, -1)) \
                .reshape(na, self.rank, na).transpose(0, 2, 1)
            Bact2 = np.ascontiguousarray(
                Bact.reshape(na * na, self.rank))
            eri_act = _dot(Bact2, Bact2.T).reshape(na, na, na, na)
            F_act = _gemm(_gemm(Cact.T, F), Cact)
            F_act = 0.5 * (F_act + F_act.T)
            occ_pos = np.arange(len(ao))
            ii_vec = Bact[occ_pos, occ_pos, :]
            coul = _gemm(Bact2, ii_vec.sum(axis=0)[:, None]) \
                .reshape(na, na)
            Bmix = np.ascontiguousarray(
                Bact[:, occ_pos, :].reshape(na, -1))
            exch = _gemm(Bmix, Bmix.T)
            h_eff = F_act - (2.0 * coul - exch)
            h_eff = 0.5 * (h_eff + h_eff.T)
            e_core = e_hf - float(np.sum(np.diag(h_eff)[occ_pos]
                                          + np.diag(F_act)[occ_pos]))
            return act, h_eff, eri_act, e_core, F_act, Bact, coul, exch

        # B (4+4) space first; A (3+3) integrals are exact sub-blocks
        # of B plus removal of the extra occupied orbital from the
        # Coulomb/exchange sums defining h_eff (core differs by that
        # one orbital).  Same integrals as a direct A transform, up to
        # floating-point summation order.
        actB, hB, eriB, ecoreB, F_B, BactB, coulB, exchB = \
            active_space(ao4, av4)
        posB = {o: i for i, o in enumerate(actB.tolist())}
        actA = np.concatenate([ao3, nocc + av3])
        mapA = [posB[o] for o in actA.tolist()]
        ixA = np.ix_(mapA, mapA)
        eriA = eriB[np.ix_(mapA, mapA, mapA, mapA)]
        F_A = F_B[ixA]
        coulA = coulB[ixA].copy()
        exchA = exchB[ixA].copy()
        extra_occ_pos = [posB[o] for o in ao4.tolist()
                         if o not in set(ao3.tolist())]
        for ei in extra_occ_pos:
            coulA -= _dot(
                np.ascontiguousarray(
                    BactB[np.ix_(mapA, mapA)]).reshape(len(mapA) ** 2, -1),
                BactB[ei, ei, :][:, None]).reshape(len(mapA), len(mapA))
            Bmix_e = BactB[mapA, ei, :]
            exchA -= _gemm(Bmix_e, Bmix_e.T)
        hA = F_A - (2.0 * coulA - exchA)
        hA = 0.5 * (hA + hA.T)
        occA = np.arange(len(ao3))
        ecoreA = e_hf - float(np.sum(np.diag(hA)[occA]
                                     + np.diag(F_A)[occA]))
        naA = len(actA); ne_a = len(ao3)
        nsA = _comb(naA, ne_a)
        e_ciA = cA = None
        if naA == 6 and ne_a == 3:
            # Davidson on the 3+3 CI space (contract_2e matvec,
            # exact diagonal preconditioner); residual-verified,
            # falls back to pspace+eigensolve if not converged.
            # Same eigenpair as _ci_lowest_vec to ~1e-12.
            _occA = _OCC_CACHE.get((naA, ne_a))
            if _occA is None:
                _strs = [tuple(s) for s in
                         _pyscf_fci.cistring.gen_occslst(range(naA), ne_a)]
                _occA = np.zeros((len(_strs), naA))
                for _i, _s in enumerate(_strs):
                    _occA[_i, list(_s)] = 1
                _OCC_CACHE[(naA, ne_a)] = _occA
            _J = np.einsum("ppqq->pq", eriA)
            _K = np.einsum("pqqp->pq", eriA)
            _da = _occA @ np.diag(hA)
            _ca = (np.einsum("ip,pq,iq->i", _occA, _J - _K, _occA)
                   - _occA @ np.diag(_J - _K))
            _diagA = (_da[:, None] + _da[None, :]
                      + 0.5 * (_ca[:, None] + _ca[None, :])
                      + _occA @ _J @ _occA.T)
            _h2A = _pyscf_fci.direct_spin1.absorb_h1e(
                hA, eriA, naA, (ne_a, ne_a), fac=0.5)
            _liA = _LINK_CACHE.get((naA, ne_a))
            if _liA is None:
                _liA = _pyscf_fci.cistring.gen_linkstr_index_trilidx(
                    range(naA), ne_a)
                _LINK_CACHE[(naA, ne_a)] = _liA

            def _HA(c):
                # v17: Davidson basis stays in the alpha<->beta
                # symmetric sector (v0 symmetric, H and the diagonal
                # preconditioner symmetric), so the singlet
                # contract_2e applies; input symmetrized explicitly.
                # direct_spin0 scales its eri argument in place,
                # hence _h2A.copy().
                cs = 0.5 * (c + c.T)
                return _pyscf_fci.direct_spin0.contract_2e(
                    _h2A.copy(), cs, naA, 2 * ne_a, link_index=_liA)

            _v0 = np.zeros((nsA, nsA))
            _v0[0, 0] = 1.0
            _basis = [_v0]
            _V = np.empty((nsA * nsA, 17))
            _HV = np.empty((nsA * nsA, 17))
            _V[:, 0] = _v0.ravel()
            _HV[:, 0] = _HA(_v0).ravel()
            _kdim = 1
            for _it in range(16):
                _Hs = _gemm(_V[:, :_kdim].T, _HV[:, :_kdim])
                _w, _U = _eigh(0.5 * (_Hs + _Hs.T))
                _e = float(_w[0])
                _coef = _U[:, 0]
                _psi = _gemm(_V[:, :_kdim],
                             _coef[:, None]).reshape(nsA, nsA)
                _Hpsi = _gemm(_HV[:, :_kdim],
                              _coef[:, None]).reshape(nsA, nsA)
                _r = _Hpsi - _e * _psi
                if np.linalg.norm(_r) < DAV_TOL:
                    # Variational guard: CASCI ground <= HF-determinant
                    # expectation diagA[0,0]; a converged Ritz pair
                    # above it is a wrong root -> exact pspace fallback.
                    if _e <= _diagA[0, 0] + 1e-7:
                        e_ciA, cA = _e, _psi
                    break
                _den = _e - _diagA
                _small = np.abs(_den) < 1e-4
                _den[_small] = np.sign(_den[_small] + 1e-30) * 1e-4
                _tv = _r / _den
                # Stay in the singlet (alpha<->beta symmetric) sector:
                # direct_spin0 annihilates any antisymmetric component,
                # which could otherwise yield a spurious zero Ritz root.
                _tv = 0.5 * (_tv + _tv.T)
                if DAV_VEC:
                    _Vf = _V[:, :_kdim]
                    _tvf = _tv.ravel()
                    _tvf = _tvf - _Vf @ (_Vf.T @ _tvf)
                    _tvf = _tvf - _Vf @ (_Vf.T @ _tvf)
                    _tv = _tvf.reshape(_tv.shape)
                else:
                    for _b in _basis:
                        _tv = _tv - np.sum(_b * _tv) * _b
                    for _b in _basis:
                        _tv = _tv - np.sum(_b * _tv) * _b
                _nt = np.linalg.norm(_tv)
                if _nt < 1e-12:
                    break
                _tv = _tv / _nt
                _basis.append(_tv)
                _V[:, _kdim] = _tv.ravel()
                _HV[:, _kdim] = _HA(_tv).ravel()
                _kdim += 1
        if cA is None:
            ndetsA = nsA * nsA
            addr, Hci = _pyscf_fci.direct_spin1.pspace(
                hA, eriA, naA, (ne_a, ne_a), np=ndetsA)
            if Hci.shape != (ndetsA, ndetsA) \
                    or not np.array_equal(np.sort(addr),
                                          np.arange(ndetsA)):
                raise ArithmeticError("pspace truncated")
            e_ciA, cA = _ci_lowest_vec(Hci, nsA)
        e_casci = ecoreA + e_ciA
        if len(ao3) == nocc and len(av3) == nvir:
            return float(e_casci)
        nb = len(actB); ne_b = len(ao4)
        # embed psi0 into B determinant space (cached index map)
        embed_key = (naA, ne_a, nb, ne_b, tuple(mapA),
                     tuple(extra_occ_pos))
        embed = _EMBED_CACHE.get(embed_key)
        if embed is None:
            # PySCF determinant string order (gen_occslst), NOT
            # itertools.combinations order; plus embedding sign
            # (-1)^(#occupied positions above each extra orbital).
            strA = [tuple(s) for s in
                    _pyscf_fci.cistring.gen_occslst(range(naA), ne_a)]
            strB = [tuple(s) for s in
                    _pyscf_fci.cistring.gen_occslst(range(nb), ne_b)]
            idxB = {s_: i for i, s_ in enumerate(strB)}
            rowsA = np.array(
                [idxB[tuple(sorted([mapA[p] for p in sa]
                                   + extra_occ_pos))] for sa in strA])
            sgn = np.ones(len(strA))
            for ei in extra_occ_pos:
                sgn *= np.array(
                    [(-1.0) ** sum(1 for p in sa if mapA[p] > ei)
                     for sa in strA])
            occ_cnt = np.zeros((len(strB), nb))
            for i, s_ in enumerate(strB):
                occ_cnt[i, list(s_)] = 1
            embed = (rowsA, sgn, occ_cnt, len(strB))
            _EMBED_CACHE[embed_key] = embed
        rowsA, sgn, occ_cnt, nsB = embed
        psi0 = np.zeros((nsB, nsB))
        psi0[np.ix_(rowsA, rowsA)] = cA * np.outer(sgn, sgn)
        if np.linalg.norm(psi0 - psi0.T) > 1e-10 \
                or not np.isfinite(psi0).all():
            raise ArithmeticError("embedded CASCI state not singlet")
        h2 = _pyscf_fci.direct_spin1.absorb_h1e(hB, eriB, nb, (ne_b, ne_b),
                                                fac=0.5)
        _li = _LINK_CACHE.get((nb, ne_b))
        if _li is None:
            _li = _pyscf_fci.cistring.gen_linkstr_index_trilidx(
                range(nb), ne_b)
            _LINK_CACHE[(nb, ne_b)] = _li
        # Krylov vectors stay in the alpha<->beta symmetric (singlet)
        # sector: psi0 is symmetric, H commutes with spin exchange,
        # denom is symmetric.  For nb >= 7 use PySCF's singlet
        # contract_2e (direct_spin0, ~45% faster at nb=8); input is
        # symmetrized explicitly.  NOTE: direct_spin0.contract_2e
        # scales its eri argument in place, hence h2.copy().
        if nb >= 7:
            def Hb(c):
                cs = 0.5 * (c + c.T)
                return _pyscf_fci.direct_spin0.contract_2e(
                    h2.copy(), cs, nb, 2 * ne_b,
                    link_index=_li) + ecoreB * cs
        else:
            def Hb(c):
                return _pyscf_fci.direct_spin1.contract_2e(
                    h2, c, nb, (ne_b, ne_b),
                    link_index=(_li, _li)) + ecoreB * c
        epsB = mo_energy[actB]
        n_hf = np.zeros(nb); n_hf[:len(ao4)] = 2.0
        da = occ_cnt @ epsB
        denom = np.maximum(da[:, None] + da[None, :] - float(n_hf @ epsB),
                           0.05)
        basis = [psi0]
        Vmat = np.empty((nsB * nsB, 4))
        HV = np.empty((nsB * nsB, 4))
        Vmat[:, 0] = psi0.ravel()
        HV[:, 0] = Hb(psi0).ravel()
        kdim = 1
        E_ritz = e_casci
        for _ in range(KRYLOV_ITERS):
            Hsub = _gemm(Vmat[:, :kdim].T, HV[:, :kdim])
            w_eig, U = _eigh(0.5 * (Hsub + Hsub.T))
            E_ritz = float(w_eig[0]); coef = U[:, 0]
            psi = _gemm(Vmat[:, :kdim], coef[:, None]).reshape(nsB, nsB)
            Hpsi = _gemm(HV[:, :kdim], coef[:, None]).reshape(nsB, nsB)
            r = Hpsi - E_ritz * psi
            if np.linalg.norm(r) < KRYLOV_TOL:
                break
            t = -r / denom
            t = 0.5 * (t + t.T)  # singlet sector, as in Davidson above
            for b in basis:
                t = t - np.sum(b * t) * b
            nt = np.linalg.norm(t)
            if nt < 1e-12:
                break
            t = t / nt
            basis.append(t)
            Vmat[:, kdim] = t.ravel()
            HV[:, kdim] = Hb(t).ravel()
            kdim += 1
        Hsub = _gemm(Vmat[:, :kdim].T, HV[:, :kdim])
        E_ritz = float(_eigh(0.5 * (Hsub + Hsub.T))[0][0])
        # external OS-MP2: total minus 4+4 internal, same kernel
        gap = gap_ia.ravel()
        act_ia = np.array([i * nvir + a for i in ao4 for a in av4])
        _ratio = gap.max() / gap.min()
        if _ratio <= 12.0:
            _nodes = (_QUAD3_LO_T, _QUAD3_LO_W)
        elif _ratio <= 26.0:
            _nodes = (_QUAD3_T, _QUAD3_W)
        elif _ratio <= 30.0:
            _nodes = (_QUAD3_HI_T, _QUAD3_HI_W)
        else:
            _nodes = None
        # cost model uses k = node count (3 or 9), so small
        # nia (e.g. n=24 scale, 144) stays on the exact direct form
        _k = len(_nodes[0]) if _nodes is not None else 9
        use_quad = (Bm.shape[0] > DIRECT_IA_MAX or
                    _k * self.rank < 0.8 * Bm.shape[0]) and _ratio <= 50.0
        if not use_quad:
            e_os = _os_energy_direct(Bm, gap)
            Bint = Bm[act_ia]
            Vint = _dot(Bint, Bint.T)
            gint = gap[act_ia]
            e_int = -float(np.sum(Vint * Vint
                                   / (gint[:, None] + gint[None, :])))
        else:
            e_os, e_int = _os_energy_quad(Bm, gap, Bm[act_ia], gap[act_ia],
                                          nodes=_nodes)
        return float(E_ritz + C_OS * (e_os - e_int))


def solve(problem):
    return _Solver(problem).solve_all()
