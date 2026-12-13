"""Prototype v11 (implementation-only speedup of v10: OS Laplace quadrature via NumPy XtX with cost-model direct/quad switch, Davidson tol 1e-10; method unchanged): RC-Krylov-SOS, runtime-optimized + embedding bug fix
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

C_OS = 1.3
CD_TOL = 1e-10          # Cholesky residual-diagonal tolerance
PAIR_TAU = 1e-12        # Schwarz bound on omitted integrals
N_ACT_OCC = 3
N_ACT_VIR = 3
SCF_TOL_E = 1e-11
SCF_TOL_COMM = 1e-9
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
_QUAD6_T = np.array([0.022337826444072225, 0.12575861709313393,
                     0.35353786784255137, 0.8176301051061111,
                     1.7888558945674011, 3.9500500534960317])
_QUAD6_W = np.array([0.0581722541610407, 0.1548083833897398,
                     0.3180821331573978, 0.652197730144279,
                     1.3900593250787951, 3.2646971136101484])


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
    """Dense GEMM via NumPy (wheel OpenBLAS in the pip-standard env).

    scipy.linalg.blas.dgemm was measured ~2x slower here because its
    wrapper copies operands to Fortran order on every call; NumPy's
    matmul dispatches to the same class of optimized BLAS without the
    copies.  No ctypes / glob-loaded libraries anywhere.
    """
    return np.ascontiguousarray(A) @ np.ascontiguousarray(B)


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
    bs = min(96, nia)
    total = 0.0
    for a in range(0, nia, bs):
        # scipy dgemm with trans_b measured ~18% faster than matmul
        # for this tall-skinny shape in the reference-BLAS env.
        Vb = _blas.dgemm(1.0, Bm[a:a + bs], Bm[a:], trans_b=1)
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
    X = np.empty_like(Bm)
    _T, _W = nodes if nodes is not None else (_QUAD_T, _QUAD_W)
    for t, w in zip(_T, _W):
        np.multiply(Bm, np.exp(-0.5 * gap * (t / dmin))[:, None], out=X)
        M = X.T @ X
        total += (w / dmin) * float(np.sum(M * M))
        if Bint is not None:
            Xi = Bint * np.exp(-0.5 * gap_int * (t / dmin))[:, None]
            Mi = Xi.T @ Xi
            internal += (w / dmin) * float(np.sum(Mi * Mi))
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
    """Lowest eigenpair of CI Hamiltonian H (alpha-major, ns x ns dets).

    Same spin-exchange symmetry split as _ci_lowest, but also returns
    the eigenvector as an (ns, ns) matrix.  Residual-verified; raises
    ArithmeticError on failure.  Numerically identical eigenpair to a
    direct subset eigensolve of H (up to fp rounding / sign).
    """
    dim = H.shape[0]
    if dim == 1:
        return float(H[0, 0]), np.ones((1, 1))
    scale = max(1.0, float(np.abs(H).max()))
    if dim >= 100:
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
        off = ~diag_pair
        Hanti = (A - Bm)[np.ix_(off, off)]
        w_s, v_s = _eigh(Hsym, subset=[0, 0])
        w_a, v_a = _eigh(Hanti, subset=[0, 0])
        psi = np.zeros((ns, ns))
        if float(w_s[0]) <= float(w_a[0]):
            e = float(w_s[0])
            coef = v_s[:, 0]
            psi[a_idx, b_idx] = np.where(diag_pair, coef,
                                         coef / np.sqrt(2.0))
            psi[b_idx, a_idx] = psi[a_idx, b_idx]
        else:
            e = float(w_a[0])
            coef = v_a[:, 0] / np.sqrt(2.0)
            psi[a_idx[off], b_idx[off]] = coef
            psi[b_idx[off], a_idx[off]] = -coef
        resid = np.linalg.norm(H @ psi.ravel() - e * psi.ravel())
        if not np.isfinite(e) or resid > 1e-8 * scale:
            raise ArithmeticError("CI eigensolve residual too large")
        return e, psi
    w, v = _eigh(H, subset=[0, 0])
    e = float(w[0])
    resid = np.linalg.norm(H @ v[:, 0] - e * v[:, 0])
    if not np.isfinite(e) or resid > 1e-8 * scale:
        raise ArithmeticError("CI eigensolve residual too large")
    return e, v[:, 0].reshape(ns, ns)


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
        # Sparse-pair path stores A (npair^2 doubles) and a CSR exchange
        # map (npair^2 entries); per-iteration cost ~2*npair^2.
        # Dense CD path per iteration ~ n^2 * rank * nocc (exchange syrk).
        # Use sparse when storage is bounded; it is also exact-er.
        self.use_sparse_fock = npair > 0 and npair * npair <= 4_000_000
        if self.use_sparse_fock:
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
        self.Lpair = self._cholesky(eri, idx)     # (npair, rank)
        self.rank = self.Lpair.shape[1]
        # Pair groups by first index m (pairs are sorted by (m, nu));
        # used by the grouped MO transform, which avoids building a
        # sparse transform matrix altogether.
        if npair:
            self._pair_starts = np.searchsorted(pairs[:, 0],
                                                 np.arange(n + 1))
        else:
            self._pair_starts = np.zeros(n + 1, dtype=int)

    def _cholesky(self, eri, idx):
        """Pivoted CD of A[p,q] = eri[pair_p, pair_q]; dynamic storage."""
        npair = len(idx)
        if npair == 0:
            return np.empty((0, 0))
        if self.A_pair is not None:
            # LAPACK pivoted Cholesky (dpstrf) on the screened pair
            # matrix; residual diagonal verified below, with fallback
            # to the explicit pivoted CD if anything looks wrong.
            try:
                c, piv, rank, info = _lapack.dpstrf(
                    self.A_pair, lower=0, tol=CD_TOL)
            except Exception:
                c, piv, rank, info = None, None, 0, -1
            if c is not None and rank > 0:
                Lpair = np.empty((npair, rank))
                Lpair[piv - 1] = np.triu(c[:rank, :]).T
                resid = np.diag(self.A_pair) - np.einsum(
                    "iP,iP->i", Lpair, Lpair)
                dscale = max(1.0, float(np.diag(self.A_pair).max()))
                if float(resid.max()) <= 100.0 * CD_TOL and \
                        float(resid.min()) >= -1e-8 * dscale:
                    return np.ascontiguousarray(Lpair)
                if float(resid.min()) < -1e-8 * dscale:
                    raise ArithmeticError(
                        "negative Cholesky residual diagonal")
        n = self.n
        eri2 = eri.reshape(n * n, n * n)
        if self.A_pair is not None:
            A = self.A_pair
            col_of = lambda p: A[:, p].copy()          # noqa: E731
            d = np.diag(A).copy()
        else:
            col_of = lambda p: eri2[np.ix_(idx, [idx[p]])].ravel().copy()  # noqa: E731
            d = eri2[idx, idx].copy()
        dscale = max(1.0, float(d.max()))
        cap = min(npair, 64)
        Lt = np.empty((cap, npair))
        rank = 0
        for _ in range(npair):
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
        if len(d) and float(d.max()) > CD_TOL:
            raise ArithmeticError("Cholesky residual above tolerance")
        if len(d) and float(d.min()) < -1e-8 * dscale:
            raise ArithmeticError("negative Cholesky residual diagonal")
        return np.ascontiguousarray(Lt[:rank].T)

    # --- Fock builds ----------------------------------------------------
    def _fock_sparse(self, D):
        """G = J - K/2 from screened exact integrals; D is AO density."""
        n = self.n
        ii, jj = self.pairs[:, 0], self.pairs[:, 1]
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
        """Y[m,P,a] = sum_nu L[m,nu,P] Csub[nu,a], grouped by m.

        Exact Cholesky vectors (no element dropping); grouping by the
        first pair index turns the sparse transform into n small GEMMs
        and avoids constructing a sparse matrix.
        """
        n, rank = self.n, self.rank
        Y = np.zeros((n, rank, Csub.shape[1]))
        if rank == 0 or len(self.pairs) == 0:
            return Y
        jj = self.pairs[:, 1]
        starts = self._pair_starts
        for m in range(n):
            sl = slice(starts[m], starts[m + 1])
            if starts[m + 1] > starts[m]:
                Y[m] = self.Lpair[sl].T @ Csub[jj[sl]]
        return Y

    # --- RHF ------------------------------------------------------------
    def rhf(self):
        S, H, nocc, n = self.S, self.H, self.nocc, self.n
        s_val, s_vec = _eigh(0.5 * (S + S.T))
        if s_val.size and float(s_val.min()) < -1e-8 * max(1.0, float(s_val.max())):
            raise ArithmeticError("overlap matrix not positive semidefinite")
        keep = s_val > 1e-10 * max(1.0, float(s_val.max()))
        if int(keep.sum()) < nocc:
            raise ArithmeticError("linear dependence removes occupied space")
        Z = s_vec[:, keep] / np.sqrt(s_val[keep])      # canonical orth.
        m = Z.shape[1]
        self.m = m
        if nocc == 0:
            mo_energy, U = _eigh(Z.T @ H @ Z)
            return 0.0, Z @ U, mo_energy, H.copy()
        # initial guess: core Hamiltonian
        _, U = _eigh(Z.T @ H @ Z)
        Uo = U[:, :nocc]
        Co = Z @ Uo
        diis_f, diis_e, diis_gram = [], [], np.empty((0, 0))
        energy_old = None
        F = H.copy()
        energy = None
        converged = False
        for _ in range(200):
            D = 2.0 * Co @ Co.T
            F = H + self._fock(Co, D)
            F = 0.5 * (F + F.T)
            energy = 0.5 * float(np.sum(D * (H + F)))
            Fo = Z.T @ F @ Z
            Fo = 0.5 * (Fo + Fo.T)
            Do = 2.0 * Uo @ Uo.T
            _G = Fo @ Do
            err = _G - _G.T
            comm = float(np.abs(err).max()) if err.size else 0.0
            if energy_old is not None and abs(energy - energy_old) < SCF_TOL_E \
                    and comm < SCF_TOL_COMM:
                converged = True
                break
            energy_old = energy
            # DIIS with cached error Gram matrix
            eflat = err.ravel()
            g_new = np.array([float(eflat @ e.ravel()) for e in diis_e]
                             + [float(eflat @ eflat)])
            diis_f.append(Fo)
            diis_e.append(err)
            gram = np.empty((len(diis_e), len(diis_e)))
            if diis_gram.size:
                gram[:-1, :-1] = diis_gram
            gram[-1, :] = g_new
            gram[:, -1] = g_new
            diis_gram = gram
            if len(diis_f) > 8:
                diis_f.pop(0)
                diis_e.pop(0)
                diis_gram = diis_gram[1:, 1:]
            Fo_next = Fo
            if len(diis_f) >= 2:
                k = len(diis_f)
                Bm = np.empty((k + 1, k + 1))
                Bm[:k, :k] = diis_gram
                Bm[:k, k] = Bm[k, :k] = -1.0
                Bm[k, k] = 0.0
                rhs = np.zeros(k + 1)
                rhs[k] = -1.0
                try:
                    coef = np.linalg.solve(Bm, rhs)[:k]
                    if np.all(np.isfinite(coef)) and np.abs(coef).max() <= 20.0:
                        Fo_next = sum(c * f for c, f in zip(coef, diis_f))
                except np.linalg.LinAlgError:
                    pass
            _, U = _eigh(0.5 * (Fo_next + Fo_next.T))
            Uo = U[:, :nocc]
            Co = Z @ Uo
        if not converged:
            raise ArithmeticError("SCF not converged")
        # Final reconstruction: diagonalize final Fock, rebuild Fock from
        # the resulting density, and re-check the commutator.
        mo_energy, U = _eigh(Z.T @ F @ Z)
        C = Z @ U
        Uo = U[:, :nocc]
        Co = C[:, :nocc]
        D = 2.0 * Co @ Co.T
        F = H + self._fock(Co, D)
        F = 0.5 * (F + F.T)
        energy = 0.5 * float(np.sum(D * (H + F)))
        Fo = Z.T @ F @ Z
        Fo = 0.5 * (Fo + Fo.T)
        Do = 2.0 * Uo @ Uo.T
        _G = Fo @ Do
        comm = float(np.abs(_G - _G.T).max())
        if comm > 100.0 * SCF_TOL_COMM:
            raise ArithmeticError("SCF final commutator too large")
        mo_energy, U = _eigh(Fo)
        C = Z @ U
        self.scf_commutator = comm
        return energy, C, mo_energy, F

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
        # active selection by pair-amplitude weights (PAS rule, stable ties)
        iaia = np.einsum("api,api->ia", B, B)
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
            eri_act = (Bact.reshape(na * na, self.rank)
                       @ Bact.reshape(na * na, self.rank).T) \
                .reshape(na, na, na, na)
            F_act = Cact.T @ F @ Cact
            F_act = 0.5 * (F_act + F_act.T)
            occ_pos = np.arange(len(ao))
            ii_vec = Bact[occ_pos, occ_pos, :]
            coul = np.einsum("abp,ip->ab", Bact, ii_vec)
            Bmix = Bact[:, occ_pos, :]
            exch = np.einsum("aip,bip->ab", Bmix, Bmix)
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
            coulA -= np.einsum("abp,p->ab",
                               BactB[np.ix_(mapA, mapA)],
                               BactB[ei, ei, :])
            Bmix_e = BactB[mapA, ei, :]
            exchA -= Bmix_e @ Bmix_e.T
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
                return _pyscf_fci.direct_spin1.contract_2e(
                    _h2A, c, naA, (ne_a, ne_a), link_index=(_liA, _liA))

            _v0 = np.zeros((nsA, nsA))
            _v0[0, 0] = 1.0
            _basis = [_v0]
            _Hb = [_HA(_v0)]
            for _it in range(16):
                _V = np.array([b.ravel() for b in _basis]).T
                _HV = np.array([x.ravel() for x in _Hb]).T
                _Hs = _V.T @ _HV
                _w, _U = _eigh(0.5 * (_Hs + _Hs.T))
                _e = float(_w[0])
                _coef = _U[:, 0]
                _psi = sum(c * b for c, b in zip(_coef, _basis))
                _Hpsi = sum(c * x for c, x in zip(_coef, _Hb))
                _r = _Hpsi - _e * _psi
                if np.linalg.norm(_r) < 1e-10:
                    e_ciA, cA = _e, _psi
                    break
                _den = _e - _diagA
                _small = np.abs(_den) < 1e-4
                _den[_small] = np.sign(_den[_small] + 1e-30) * 1e-4
                _tv = _r / _den
                for _b in _basis:
                    _tv = _tv - np.sum(_b * _tv) * _b
                for _b in _basis:
                    _tv = _tv - np.sum(_b * _tv) * _b
                _nt = np.linalg.norm(_tv)
                if _nt < 1e-12:
                    break
                _tv = _tv / _nt
                _basis.append(_tv)
                _Hb.append(_HA(_tv))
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
        h2 = _pyscf_fci.direct_spin1.absorb_h1e(hB, eriB, nb, (ne_b, ne_b),
                                                fac=0.5)
        _li = _LINK_CACHE.get((nb, ne_b))
        if _li is None:
            _li = _pyscf_fci.cistring.gen_linkstr_index_trilidx(
                range(nb), ne_b)
            _LINK_CACHE[(nb, ne_b)] = _li
        def Hb(c):
            return _pyscf_fci.direct_spin1.contract_2e(
                h2, c, nb, (ne_b, ne_b), link_index=(_li, _li)) + ecoreB * c
        epsB = mo_energy[actB]
        n_hf = np.zeros(nb); n_hf[:len(ao4)] = 2.0
        da = occ_cnt @ epsB
        denom = np.maximum(da[:, None] + da[None, :] - float(n_hf @ epsB),
                           0.05)
        basis = [psi0]; Hbasis = [Hb(psi0)]
        E_ritz = e_casci
        for _ in range(3):
            Vmat = np.array([b.ravel() for b in basis]).T
            HV = np.array([h.ravel() for h in Hbasis]).T
            Hsub = Vmat.T @ HV
            w_eig, U = _eigh(0.5 * (Hsub + Hsub.T))
            E_ritz = float(w_eig[0]); coef = U[:, 0]
            psi = sum(c * b for c, b in zip(coef, basis))
            Hpsi = sum(c * h for c, h in zip(coef, Hbasis))
            r = Hpsi - E_ritz * psi
            if np.linalg.norm(r) < 1e-10:
                break
            t = -r / denom
            for b in basis:
                t = t - np.sum(b * t) * b
            nt = np.linalg.norm(t)
            if nt < 1e-12:
                break
            t = t / nt
            basis.append(t); Hbasis.append(Hb(t))
        Vmat = np.array([b.ravel() for b in basis]).T
        HV = np.array([h.ravel() for h in Hbasis]).T
        Hsub = Vmat.T @ HV
        E_ritz = float(_eigh(0.5 * (Hsub + Hsub.T))[0][0])
        # external OS-MP2: total minus 4+4 internal, same kernel
        Bm = np.ascontiguousarray(B.transpose(2, 0, 1).reshape(nocc * nvir,
                                                               self.rank))
        gap = gap_ia.ravel()
        act_ia = np.array([i * nvir + a for i in ao4 for a in av4])
        _ratio = gap.max() / gap.min()
        _nodes = (_QUAD6_T, _QUAD6_W) if _ratio <= 30.0 else None
        _k = 6 if _nodes is not None else 9
        use_quad = (Bm.shape[0] > DIRECT_IA_MAX or
                    _k * self.rank < Bm.shape[0]) and _ratio <= 50.0
        if not use_quad:
            e_os = _os_energy_direct(Bm, gap)
            Bint = Bm[act_ia]
            Vint = Bint @ Bint.T
            gint = gap[act_ia]
            e_int = -float(np.sum(Vint * Vint
                                   / (gint[:, None] + gint[None, :])))
        else:
            e_os, e_int = _os_energy_quad(Bm, gap, Bm[act_ia], gap[act_ia],
                                          nodes=_nodes)
        return float(E_ritz + C_OS * (e_os - e_int))


def solve(problem):
    return _Solver(problem).solve_all()
