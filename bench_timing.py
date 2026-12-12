import time, sys
import numpy as np
from pyscf import gto, scf, mp, df
from laplace_sos_mp2 import get_B_ia, laplace_sos_energy, laplace_quadrature

def hchain(n, r=0.9):
    return gto.M(atom='; '.join(f'H 0 0 {i*r:.3f}' for i in range(n)),
                 basis='sto-3g', verbose=0)

def timed(fn, reps=3):
    ts = []
    for _ in range(reps):
        t0 = time.time(); out = fn(); ts.append(time.time() - t0)
    return out, float(np.median(ts))

for n in (24, 48, 80):
    mol = hchain(n); nocc = n // 2
    mf, t_hf = timed(lambda: scf.RHF(mol).run(), reps=2)
    _, t_mp2 = timed(lambda: mp.MP2(mf).run(), reps=2)
    print(f'H{n}: plain HF {t_hf:.3f}s  conv MP2 corr step {t_mp2:.3f}s')
    for aux in ('weigend', 'autoaux'):
        ab = df.autoaux(mol) if aux == 'autoaux' else aux
        def build_df():
            mfd = scf.RHF(mol).density_fit(auxbasis=ab)
            mfd.mo_coeff, mfd.mo_energy = mf.mo_coeff, mf.mo_energy
            mfd.with_df.build()
            return mfd
        mfd, t_cderi = timed(build_df, reps=2)
        B, t_B = timed(lambda: get_B_ia(mfd, nocc))
        gap = mf.mo_energy[nocc:][None, :] - mf.mo_energy[:nocc][:, None]
        t0 = time.time()
        quad = laplace_quadrature(2 * gap.min(), 2 * gap.max(), 8)
        t_quad = time.time() - t0
        e, t_lap = timed(lambda: laplace_sos_energy(
            B, mf.mo_energy, nocc, quad=quad))
        ek, t_lapk = timed(lambda: laplace_sos_energy(
            B, mf.mo_energy, nocc, quad=quad, kappa=1.45))
        print(f'  {aux}: naux={mfd.with_df.auxmol.nao} cderi {t_cderi:.3f}s '
              f'B_ia {t_B:.3f}s laplace {t_lap:.3f}s (kappa {t_lapk:.3f}s) '
              f'quad-gen {t_quad:.2f}s E_sos={e:.6f} E_kappa={ek:.6f} '
              f'corr-total={t_cderi + t_B + t_lap:.3f}s')
