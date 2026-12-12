"""Submission measurements for NIB-2026-009 (2026-12-12).

1) Validation: Laplace-DF SOS-MP2 vs conventional SOS-MP2 energies
   (H chains STO-3G, equilibrium + stretched; kappa variant too).
2) Wall times at 24/48/80 orbitals (H chains STO-3G; water clusters
   cc-pVDZ at 24/48/72), single thread: HF, correlation step, total.
3) Accuracy-axis identification probe: SCS/SOS/CCSD(T) total-energy
   errors vs FCI for H4/H6/H8/H10, to compare with QBench API
   baseline errors (SCS ~1e-4, SOS ~5-7e-4, CCSD(T) ~1e-6).
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import time
import numpy as np
from pyscf import gto, scf, mp, cc, fci
from laplace_sos_mp2 import (get_B_ia_fast, laplace_sos_energy,
                             laplace_quadrature, conventional_sos_energy)


def hchain(n, r=0.9):
    return gto.M(atom='; '.join(f'H 0 0 {i*r:.3f}' for i in range(n)),
                 basis='sto-3g', verbose=0)


def waters(n):
    atoms = []
    for k in range(n):
        x = k * 3.0
        atoms += [f'O {x} 0 0', f'H {x+0.757} 0.586 0', f'H {x-0.757} 0.586 0']
    return gto.M(atom='; '.join(atoms), basis='cc-pvdz', verbose=0)


def timed(fn, reps=3):
    ts = []
    for _ in range(reps):
        t0 = time.time(); out = fn(); ts.append(time.time() - t0)
    return out, float(np.median(ts))


print('=== 1) Validation: Laplace-DF SOS-MP2 vs conventional SOS-MP2 ===')
print('system        E_conv_SOS      E_LapDF_SOS     diff(Eh)     E_kappa1.45     diff_kappa')
for n, r in [(2, 0.9), (4, 0.9), (6, 0.9), (8, 0.9), (6, 2.0), (8, 1.8)]:
    mol = hchain(n, r); nocc = n // 2
    mf = scf.RHF(mol).run()
    e_conv = conventional_sos_energy(mf)
    e_conv_k = conventional_sos_energy(mf, kappa=1.45)
    B = get_B_ia_fast(mol, mf.mo_coeff, nocc, 'weigend')
    gap = mf.mo_energy[nocc:][None, :] - mf.mo_energy[:nocc][:, None]
    quad = laplace_quadrature(2 * gap.min(), 2 * gap.max(), 8)
    e_lap = laplace_sos_energy(B, mf.mo_energy, nocc, quad=quad)
    e_lap_k = laplace_sos_energy(B, mf.mo_energy, nocc, quad=quad, kappa=1.45)
    print(f'H{n} r={r:<4} {e_conv:14.8f} {e_lap:14.8f} {e_lap-e_conv:+.2e} '
          f'{e_lap_k:14.8f} {e_lap_k-e_conv_k:+.2e}   (kappa conv {e_conv_k:.8f})')

print()
print('=== 2) Wall times (1 thread, median of reps) ===')
for label, mol in [('H24 STO-3G', hchain(24)), ('H48 STO-3G', hchain(48)),
                   ('H80 STO-3G', hchain(80)),
                   ('(H2O)1 cc-pVDZ', waters(1)), ('(H2O)2 cc-pVDZ', waters(2)),
                   ('(H2O)3 cc-pVDZ', waters(3))]:
    nocc = mol.nelectron // 2
    mf, t_hf = timed(lambda: scf.RHF(mol).run(), reps=2)
    _, t_mp2 = timed(lambda: mp.MP2(mf).run(), reps=2)
    gap = mf.mo_energy[nocc:][None, :] - mf.mo_energy[:nocc][:, None]
    quad = laplace_quadrature(2 * gap.min(), 2 * gap.max(), 8)
    for aux in ('weigend', 'autoaux'):
        B, t_B = timed(lambda: get_B_ia_fast(mol, mf.mo_coeff, nocc, aux))
        e, t_lap = timed(lambda: laplace_sos_energy(B, mf.mo_energy, nocc, quad=quad))
        print(f'{label} nao={mol.nao} HF {t_hf:.3f}s convMP2corr {t_mp2:.3f}s | '
              f'{aux} naux={B.shape[0]} B {t_B:.3f}s lap {t_lap:.3f}s '
              f'corr={t_B+t_lap:.3f}s total={t_hf+t_B+t_lap:.3f}s E_sos={e:.6f}')

print()
print('=== 3) Baseline-axis probe: total-energy error vs FCI (H chains) ===')
print('API baseline errors: SCS 1.32e-4/1.05e-4/0.89e-4/0.78e-4 (sizes 4/6/8/10),')
print('SOS 6.88e-4/5.98e-4/5.44e-4/5.09e-4, CCSD(T) 4.5e-7/7.9e-7/1.04e-6/1.24e-6')
for n in (4, 6, 8, 10):
    mol = hchain(n, 0.9); nocc = n // 2
    mf = scf.RHF(mol).run()
    e_fci = fci.FCI(mf).kernel()[0]
    # SCS/SOS correlation from conventional integrals
    from pyscf import ao2mo
    eri = ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), n)
    eo, ev = mf.mo_energy[:nocc], mf.mo_energy[nocc:]
    D = (ev[None, :, None, None] + ev[None, None, None, :]
         - eo[:, None, None, None] - eo[None, None, :, None])
    os_blk = eri[:nocc, nocc:, :nocc, nocc:]
    ss_blk = os_blk - eri[:nocc, nocc:, nocc:, :nocc].transpose(0, 3, 2, 1) \
        if False else None
    e_os = -np.sum(os_blk**2 / D)
    # same-spin: (ia|jb) - (ib|ja)
    exch = eri[:nocc, nocc:, nocc:, :nocc]  # (i a | b j) -> need (i b | j a)
    ss = os_blk - np.einsum('iabj->iajb', exch)
    e_ss = -0.5 * np.sum(ss**2 / D)
    e_scs = mf.e_tot + 1.2 * e_os + (1/3) * e_ss
    e_sos = mf.e_tot + 1.3 * e_os
    mcc = cc.CCSD(mf).run()
    e_ccsdt = mcc.e_tot + mcc.ccsd_t()
    print(f'H{n}: err SCS {abs(e_scs-e_fci):.3e}  SOS {abs(e_sos-e_fci):.3e}  '
          f'CCSD(T) {abs(e_ccsdt-e_fci):.3e}   (per atom: SCS {abs(e_scs-e_fci)/n:.3e} '
          f'SOS {abs(e_sos-e_fci)/n:.3e} CCSD(T) {abs(e_ccsdt-e_fci)/n:.3e})')
