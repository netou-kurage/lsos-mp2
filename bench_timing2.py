import time
import numpy as np
from pyscf import gto, scf, mp
from laplace_sos_mp2 import (get_B_ia_fast, laplace_sos_energy,
                             laplace_quadrature)

def timed(fn, reps=3):
    ts = []
    for _ in range(reps):
        t0 = time.time(); out = fn(); ts.append(time.time() - t0)
    return out, float(np.median(ts))

def hchain(n, r=0.9):
    return gto.M(atom='; '.join(f'H 0 0 {i*r:.3f}' for i in range(n)),
                 basis='sto-3g', verbose=0)

def waters(n):
    # n water molecules, cc-pVDZ: 24 orbitals each
    atoms = []
    for k in range(n):
        x = k * 3.0
        atoms += [f'O {x} 0 0', f'H {x+0.757} 0.586 0', f'H {x-0.757} 0.586 0']
    return gto.M(atom='; '.join(atoms), basis='cc-pvdz', verbose=0)

for label, mol in [('H24', hchain(24)), ('H48', hchain(48)), ('H80', hchain(80)),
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
        ek, t_lapk = timed(lambda: laplace_sos_energy(B, mf.mo_energy, nocc,
                                                      quad=quad, kappa=1.45))
        print(f'{label} nao={mol.nao} nocc={nocc} HF {t_hf:.3f}s convMP2corr {t_mp2:.3f}s | '
              f'{aux} naux={B.shape[0]} B {t_B:.3f}s lap {t_lap:.3f}s lap-k {t_lapk:.3f}s '
              f'corr={t_B+t_lap:.3f}s corr-k={t_B+t_lapk:.3f}s E={e:.6f} Ek={ek:.6f}')
