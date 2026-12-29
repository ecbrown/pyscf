#!/usr/bin/env python
# Copyright 2014-2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

r'''
Comprehensive integration & physics test suite for ``pyscf.aim`` (optional
``libaim`` C17 amalgamation):
  1. Lazy-load behavior when ``ENABLE_AIM=OFF`` (`has_direct_libaim()`);
  2. Keith ``1..84`` (`s..i`) primitive mapping, `<Primitive Exponents Lx Ly Lz>`,
     and `AIM-WFX-3.0` lossless interchange;
  3. Flagship `B2-` `SA-CASSCF(7e, 8o)` (`^2Pi_u` & `X ^4Sigma_g^-`) dissociation
     benchmark across `R in {2.60, 3.07, 4.50, 8.00, 12.00}` bohr: cylindrical
     symmetry, `N(Omega_B) = 5.500 +- 0.002`, `Q(Omega_B) = -0.500 +- 0.002`,
     exact in-memory vs `AIM-WFX-3.0` file parity, and quantitative proof that
     `aim_wfn_set_active_2rdm` cancels the spurious `+0.25/R` 1-RDM Coulomb repulsion;
  4. Direct in-memory adapters for `KRGASSCF` (`N_GAS <= 8`), `SCF` (`RHF`/`UHF`/
     `ROHF`/`RKS`/`UKS`), `FCI`, `X2C`, `4c-DHF`, ECP `<EDF>` core density
     restoration, and `geometry_aim` (`d = 0` spherical GTOs);
  5. Periodic auto-`k` (`aim_select_kgrid_auto`) and `geometry_aim` on a 2D slab
     (`N_z = 1`), insulating `Rock-Salt LiH`, and metallic `BCC Li` (`R_k: 30 -> 50`);
     crystal cell validation and refusals.
'''

import ctypes
import functools
import hashlib
import os
import re
import shutil
import subprocess
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
try:
    _rt_dll = ctypes.CDLL(None)
    if hasattr(_rt_dll, 'openblas_set_num_threads'):
        _rt_dll.openblas_set_num_threads(ctypes.c_int(1))
except Exception:
    pass
import tempfile
import unittest
import warnings
import numpy as np
import scipy.linalg

from pyscf import gto
from pyscf import lib
from pyscf import scf
from pyscf import dft
from pyscf import mcscf
from pyscf import fci
from pyscf import symm
from pyscf.fci import cistring, spin_op, direct_spin1_symm
from pyscf.pbc import gto as pbcgto
from pyscf.mcscf.krgasscf import KRGASSCF, make_2c_bp1e_scf
from pyscf.tools import wfx_format
from pyscf.aim import (
    AIM,
    AIMCP,
    AIMCellClosureError,
    AIMHeldNucleusError,
    AIMNonNuclearMaximumError,
    AIMNoShellError,
    AIMNotZeroFluxError,
    AIMSeparateShellError,
    AIMCrystal,
    AIM_FMT_H5,
    AIM_FMT_WFX_3_0,
    AIM_LINALG_SYSTEM,
    AIM_SYM_C1,
    AIM_SYM_MAXIMAL,
    geometry_aim,
    get_version,
    has_direct_libaim,
    has_openmp,
    keith_type_to_lxyz_c,
    linalg_tier,
    lxyz_to_keith_type_c,
    select_kgrid_auto,
)


_AIM_LIB_DIR = os.path.join(os.path.dirname(os.path.abspath(lib.__file__)), 'aim')


def bridge_atom_fields():
    from pyscf.aim.bridge import AIMAtomResult
    return list(AIMAtomResult._fields_)


def _bundle_header_version():
    '''``(major, minor, patch)`` of the vendored hosted header ``lib/aim/aim.h``.'''
    with open(os.path.join(_AIM_LIB_DIR, 'aim.h'), encoding='utf-8') as fh:
        text = fh.read()
    return tuple(int(re.search(rf'#define AIM_VERSION_{part}\s+(\d+)', text).group(1))
                 for part in ('MAJOR', 'MINOR', 'PATCH'))


def _read_bundle_stamp():
    stamp = {}
    with open(os.path.join(_AIM_LIB_DIR, 'AIM_BUNDLE.stamp'), encoding='utf-8') as fh:
        for line in fh:
            key, sep, value = line.partition(': ')
            if sep:
                stamp[key.strip()] = value.strip()
    return stamp


class _ExactSymmSpinPureFCI(direct_spin1_symm.FCISolver):
    '''Exact dense `D2h`-irrep + `S^2`-projected FCI solver for fast, spin-pure
    `CAS(7e, 8o)` state-averaged dissociation benchmarks (`490` dets per irrep).
    '''

    def __init__(self, mol, target_ss=0.75, wfnsym='B3u', shift=2.0):
        super().__init__(mol)
        self.target_ss = float(target_ss)
        self.wfnsym = wfnsym
        self.shift = float(shift)
        self._cache = {}

    def kernel(self, h1e, eri, norb, nelec, ci0=None, ecore=0, **kwargs):
        nroots = kwargs.get('nroots', self.nroots) or 1
        orbsym = kwargs.get('orbsym', self.orbsym)
        if orbsym is None:
            orbsym = getattr(self, 'orbsym', np.zeros(norb, dtype=int))
        orbsym = np.asarray(orbsym, dtype=int)
        nelec = fci.addons._unpack_nelec(nelec, self.spin)
        na = cistring.num_strings(norb, nelec[0])
        nb = cistring.num_strings(norb, nelec[1])
        target_irrep = (
            symm.irrep_name2id(self.mol.groupname, self.wfnsym)
            if isinstance(self.wfnsym, str)
            else int(self.wfnsym)
        )

        key = (tuple(orbsym.tolist()), nelec, target_irrep)
        if key not in self._cache:
            bits = np.arange(norb, dtype=np.int64)
            strs_a = np.asarray(cistring.gen_strings4orblist(range(norb), nelec[0]), dtype=np.int64)
            strs_b = np.asarray(cistring.gen_strings4orblist(range(norb), nelec[1]), dtype=np.int64)
            sa = np.bitwise_xor.reduce(
                np.where((strs_a[:, None] >> bits) & 1, orbsym[None, :], 0), axis=1
            )
            sb = np.bitwise_xor.reduce(
                np.where((strs_b[:, None] >> bits) & 1, orbsym[None, :], 0), axis=1
            )
            sym_ab = (sa[:, None] ^ sb[None, :]).ravel()
            idx = np.where(sym_ab == target_irrep)[0]
            ni = idx.size
            s2_blk = np.zeros((ni, ni), dtype=np.float64)
            v = np.zeros(na * nb, dtype=np.float64)
            with lib.with_omp_threads(1):
                for k, gidx in enumerate(idx):
                    v[:] = 0.0
                    v[gidx] = 1.0
                    s2_blk[:, k] = spin_op.contract_ss(v.reshape(na, nb), norb, nelec).ravel()[idx]
            sdiff = 0.5 * (s2_blk + s2_blk.T) - self.target_ss * np.eye(ni)
            self._cache[key] = (idx, self.shift * (sdiff @ sdiff))

        idx, pen = self._cache[key]
        h2e = fci.direct_spin1.absorb_h1e(h1e, eri, norb, nelec, 0.5)
        ni = idx.size
        H = np.zeros((ni, ni), dtype=np.float64)
        v = np.zeros(na * nb, dtype=np.float64)
        with lib.with_omp_threads(1):
            for k, gidx in enumerate(idx):
                v[:] = 0.0
                v[gidx] = 1.0
                H[:, k] = fci.direct_spin1.contract_2e(h2e, v.reshape(na, nb), norb, nelec).ravel()[idx]
        H = 0.5 * (H + H.T) + pen
        evals, evecs = scipy.linalg.eigh(H, subset_by_index=[0, nroots - 1])
        evals = evals + ecore
        cs = []
        for r in range(nroots):
            full_c = np.zeros(na * nb, dtype=np.float64)
            full_c[idx] = evecs[:, r]
            cs.append(full_c.reshape(na, nb))
        self.converged = np.ones(nroots, dtype=bool)
        return (float(evals[0]), cs[0]) if nroots == 1 else (evals, cs)


def _build_b2_anion_sacasscf_and_quartet(R_bohr, basis='cc-pvdz'):
    '''Solve spin-pure state-averaged `^2Pi_u` (`Pi_ux (+) Pi_uy`) and `X ^4Sigma_g^-`
    `CASSCF(7e, 8o)` for `B2-` (`cart=False`) at bond length `R_bohr`.
    '''
    half_r = 0.5 * float(R_bohr)
    atom_str = f'B 0 0 {-half_r:.10f}; B 0 0 {half_r:.10f}'

    mol_q = gto.M(
        atom=atom_str,
        unit='Bohr',
        basis=basis,
        charge=-1,
        spin=3,
        symmetry='D2h',
        cart=False,
        verbose=0,
    )
    mf_q = scf.ROHF(mol_q)
    mf_q.irrep_nelec = {'Ag': (3, 2), 'B1u': (2, 2), 'B3u': (1, 0), 'B2u': (1, 0)}
    mf_q.conv_tol = 1e-12
    mf_q.kernel()

    mol_d = gto.M(
        atom=atom_str,
        unit='Bohr',
        basis=basis,
        charge=-1,
        spin=1,
        symmetry='D2h',
        cart=False,
        verbose=0,
    )
    mc_pi = mcscf.CASSCF(mol_d, 8, (4, 3))
    sx = _ExactSymmSpinPureFCI(mol_d, target_ss=0.75, wfnsym='B3u')
    sy = _ExactSymmSpinPureFCI(mol_d, target_ss=0.75, wfnsym='B2u')
    mcscf.state_average_mix_(mc_pi, [sx, sy], [0.5, 0.5])
    mo_init = mc_pi.sort_mo_by_irrep(
        {'Ag': 2, 'B1u': 2, 'B2u': 1, 'B3u': 1, 'B2g': 1, 'B3g': 1},
        {'Ag': 1, 'B1u': 1},
        mf_q.mo_coeff,
    )
    mc_pi.conv_tol = 1e-9
    mc_pi.conv_tol_grad = 1e-5
    mc_pi.kernel(mo_init)

    mc_q = mcscf.CASSCF(mf_q, 8, (5, 2))
    mc_q.fcisolver = _ExactSymmSpinPureFCI(mol_q, target_ss=3.75, wfnsym='B1g')
    mc_q.conv_tol = 1e-9
    mc_q.conv_tol_grad = 1e-5
    mc_q.kernel(mo_init)

    return mc_pi, mc_q


def _build_interatomic_uncorrelated_2rdm(mol, mo_coeff, ncore, ncas, rdm1_act, rdm2_act):
    '''Localize the 8 active `(2s, 2p)` orbitals onto atom `B_1` (`z < 0`) and
    atom `B_2` (`z > 0`) via `<z>` eigen-localization, keeping exact intra-atomic
    2-RDM blocks while replacing interatomic `(A, B)` blocks with the 1-RDM
    fractional-charge product `gamma_AA (x) gamma_BB`.
    '''
    c_act = mo_coeff[:, ncore:ncore + ncas]
    with mol.with_common_origin((0.0, 0.0, 0.0)):
        z_ao = mol.intor_symmetric('int1e_r')[2]
    z_act = c_act.T @ z_ao @ c_act
    z_evals, U_loc = scipy.linalg.eigh(0.5 * (z_act + z_act.T))
    idx_A = np.where(z_evals < 0.0)[0]
    idx_B = np.where(z_evals > 0.0)[0]

    d1_loc = U_loc.T @ rdm1_act @ U_loc
    p2_loc = np.einsum(
        'ua,vb,xc,yd,uvxy->abcd', U_loc, U_loc, U_loc, U_loc, rdm2_act, optimize=True
    )

    n_AB_exact = float(np.einsum('aabb->', p2_loc[np.ix_(idx_A, idx_A, idx_B, idx_B)]))
    n_A = float(np.trace(d1_loc[np.ix_(idx_A, idx_A)]))
    n_B = float(np.trace(d1_loc[np.ix_(idx_B, idx_B)]))

    p2_uncorr_loc = p2_loc.copy()
    prod_AB = np.einsum('ab,cd->abcd', d1_loc[np.ix_(idx_A, idx_A)], d1_loc[np.ix_(idx_B, idx_B)])
    p2_uncorr_loc[np.ix_(idx_A, idx_A, idx_B, idx_B)] = prod_AB
    p2_uncorr_loc[np.ix_(idx_B, idx_B, idx_A, idx_A)] = prod_AB.transpose(2, 3, 0, 1)

    p2_uncorr_mo = np.einsum(
        'ua,vb,xc,yd,abcd->uvxy', U_loc, U_loc, U_loc, U_loc, p2_uncorr_loc, optimize=True
    )
    return p2_uncorr_mo, n_AB_exact, n_A * n_B


def _set_explicit_pair_density(aim_wfn, mc, rdm1_act, rdm2_act=None):
    '''Hand ``libaim`` a model pair density as explicit cumulant modes.'''
    ncore, ncas = mc.ncore, mc.ncas
    nocc = ncore + ncas
    act = slice(ncore, nocc)
    d1 = np.zeros((nocc, nocc))
    d1[:ncore, :ncore] = 2.0 * np.eye(ncore)
    d1[act, act] = rdm1_act
    coulomb = np.einsum('pq,rs->pqrs', d1, d1)
    p2 = coulomb - 0.5 * np.einsum('ps,rq->pqrs', d1, d1)
    if rdm2_act is not None:
        p2[act, act, act, act] = rdm2_act
    cum = p2 - coulomb
    cum = 0.5 * (cum + cum.transpose(1, 0, 2, 3))
    cum = 0.5 * (cum + cum.transpose(0, 1, 3, 2))
    mat = cum.reshape(nocc * nocc, nocc * nocc)
    lam, vec = np.linalg.eigh(0.5 * (mat + mat.T))
    keep = np.abs(lam) > 1e-13
    _, _, _, ext_mo_prim = wfx_format.unfold_mo_to_raw_primitives(mc.mol, mc.mo_coeff)
    c_occ = ext_mo_prim.T[:nocc]
    modes = np.array([c_occ.T @ v.reshape(nocc, nocc) @ c_occ for v in vec[:, keep].T])
    aim_wfn._set_cumulant_modes(lam[keep], np.ascontiguousarray(0.5 * (modes + modes.transpose(0, 2, 1))))


def _geometry_rocksalt_lih():
    '''geometry_aim of the primitive cell of rock-salt LiH at a = 7.716 bohr.'''
    h = 0.5 * 7.716
    return geometry_aim(
        [('Li', (0.0, 0.0, 0.0)), ('H', (h, h, h))],
        lattice=np.array([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]),
        unit='Bohr',
    )


@functools.lru_cache(maxsize=None)
def _rocksalt_lih_cell_outcome():
    '''One integration of that cell (about 40 minutes), for the two tests that need it:
    (geometry result, cell result or None, AIMCellClosureError or None).'''
    res = _geometry_rocksalt_lih()
    try:
        return res, res.integrate_cell(sym_mode=AIM_SYM_MAXIMAL), None
    except AIMCellClosureError as err:
        return res, None, err


class TestPySCFAIMBridge(unittest.TestCase):

    def test_lazy_import_and_optional_libaim_metadata(self):
        self.assertEqual(AIM_FMT_WFX_3_0, 5)
        self.assertEqual(AIM_FMT_H5, 6)
        field_names = [name for name, _ in AIMCP._fields_]
        self.assertIn('local_test_passed', field_names)
        if not has_direct_libaim():
            with self.assertRaisesRegex(RuntimeError, 'ENABLE_AIM=ON'):
                get_version()

    def test_vendored_bundle_matches_its_provenance_stamp(self):
        stamp = _read_bundle_stamp()
        for name in ('aim.c', 'aim.h'):
            with open(os.path.join(_AIM_LIB_DIR, name), 'rb') as fh:
                data = fh.read()
            self.assertEqual(hashlib.sha256(data).hexdigest(), stamp[f'{name}_sha256'], name)
            self.assertEqual(len(data), int(stamp[f'{name}_bytes']), name)
        self.assertEqual(
            '.'.join(str(v) for v in _bundle_header_version()), stamp['aim_version'])

    def test_fixed_grid_arguments_are_ignored_with_a_deprecation_warning(self):
        import warnings
        from pyscf.aim import bridge
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            bridge._warn_ignored_grid(None, None, None)
            self.assertEqual(len(caught), 0)
            bridge._warn_ignored_grid(24, None, 40)
        self.assertEqual(len(caught), 1)
        self.assertTrue(issubclass(caught[0].category, DeprecationWarning))
        self.assertIn('n_theta, n_rad', str(caught[0].message))
        self.assertIn('0.0.2', str(caught[0].message))

    @unittest.skipUnless(has_direct_libaim(), 'libaim C17 bridge is not built (ENABLE_AIM=OFF)')
    def test_bie_names_and_deprecated_iqa_alias(self):
        import warnings
        mol = gto.M(atom='H 0 0 0; H 0 0 1.4', unit='Bohr', basis='sto-3g', verbose=0)
        w = AIM(scf.RHF(mol).run())
        self.assertTrue(w.bie_available)
        self.assertEqual([n for n, _ in bridge_atom_fields() if n.endswith('BIE')], ['V_BIE', 'E_BIE'])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            self.assertTrue(w.iqa_available)
        self.assertTrue(any(issubclass(c.category, DeprecationWarning) for c in caught))

    @unittest.skipUnless(has_direct_libaim(), 'libaim C17 bridge is not built (ENABLE_AIM=OFF)')
    def test_correlated_objects_are_refused_not_analysed_as_their_reference(self):
        from pyscf import cc, mp
        mol = gto.M(atom='H 0 0 0; H 0 0 1.4', unit='Bohr', basis='sto-3g', verbose=0)
        mf = scf.RHF(mol).run()
        for obj in (mp.MP2(mf).run(), cc.CCSD(mf).run()):
            with self.assertRaisesRegex(NotImplementedError, 'natural-orbital'):
                AIM(obj)
        AIM(mf).close()  # the reference determinant itself is analysed

    @unittest.skipUnless(has_direct_libaim(), 'libaim C17 bridge is not built (ENABLE_AIM=OFF)')
    def test_kohn_sham_handle_has_no_pair_density_and_wfx_carries_the_record(self):
        mol = gto.M(atom='H 0 0 -0.7; H 0 0 0.7', unit='Bohr', basis='sto-3g', verbose=0)
        mf = scf.RHF(mol).run()
        ks = dft.RKS(mol, xc='pbe').run()
        with AIM(mf) as w_hf, AIM(ks) as w_ks:
            self.assertTrue(w_hf.bie_available)
            self.assertFalse(w_ks.bie_available)
            with self.assertWarns(RuntimeWarning):
                res = w_ks.integrate_basins(compute_bie=True)
            self.assertFalse(res['bie_available'])
            self.assertTrue(np.isnan(res['sum_E_BIE']))
            with tempfile.TemporaryDirectory() as td:
                path_hf = os.path.join(td, 'rhf.wfx')
                path_ks = os.path.join(td, 'rks.wfx')
                w_hf.export_wfx(path_hf)
                w_ks.export_wfx(path_ks)
                rec = wfx_format.read_wfx(path_hf)['operator_record']
                self.assertAlmostEqual(dict(rec['native_energy_terms']['terms'])['total'], mf.e_tot, places=12)
                data_ks = wfx_format.read_wfx(path_ks)
                self.assertTrue(data_ks['pair_density_unavailable'])
                self.assertEqual(data_ks['operator_record']['xc_functional'], 'pbe')

    @unittest.skipUnless(has_direct_libaim(), 'libaim C17 bridge is not built (ENABLE_AIM=OFF)')
    def test_four_component_export_is_a_spinor_file_and_handle_rows_round_trip(self):
        mol = gto.M(atom='He 0 0 0', unit='Bohr', basis='6-31g', verbose=0)
        mf = scf.DHF(mol).set(conv_tol=1e-10).run()
        with AIM(mf) as handle, tempfile.TemporaryDirectory() as td:
            spinor = os.path.join(td, 'he_spinor.wfx')
            handle.export_wfx(spinor)
            text = open(spinor, encoding='utf-8').read()
            self.assertIn('<Relativistic Hamiltonian>', text)
            self.assertIn('<AIM Two-Electron Integral Classes>', text)
            self.assertIn('<AIM Native Energy Terms>', text)
            # the scalar loader refuses a spinor file and says which reader takes it
            with self.assertRaisesRegex(RuntimeError, 'aim run --in-wfx'):
                AIM.from_file(spinor)
            # the channel rows of the in-memory handle remain reachable and load again
            rows = os.path.join(td, 'he_rows.wfx')
            handle.export_wfx(rows, handle_rows=True)
            self.assertNotIn('<Relativistic Hamiltonian>', open(rows, encoding='utf-8').read())
            again = AIM.from_file(rows).integrate_basins(compute_bie=False)
            self.assertAlmostEqual(again['sum_N'], 2.0, delta=0.02)

    @unittest.skipUnless(has_direct_libaim(), 'libaim C17 bridge is not built (ENABLE_AIM=OFF)')
    def test_libaim_abi_and_keith_1_to_84_wfx3(self):
        # the loaded library must be the one the vendored header declares
        self.assertEqual(get_version(), _bundle_header_version())
        self.assertTrue(has_openmp())
        self.assertEqual(linalg_tier(), AIM_LINALG_SYSTEM)
        self.assertEqual(len(wfx_format.AIMALL_TYPE_POWERS), 84)

        for ptype in range(1, 85):
            lxyz_py = wfx_format.AIMALL_TYPE_POWERS[ptype]
            lxyz_c = keith_type_to_lxyz_c(ptype)
            self.assertEqual(lxyz_py, lxyz_c)
            self.assertEqual(lxyz_to_keith_type_c(*lxyz_py), ptype)
            self.assertEqual(wfx_format.lxyz_to_keith_type(*lxyz_py), ptype)
            self.assertEqual(wfx_format.keith_type_to_lxyz(ptype), lxyz_c)

        custom_spdfghi = gto.basis.parse('''
B    S
      8.5000000              1.0000000
B    P
      2.2000000              1.0000000
B    D
      1.3000000              1.0000000
B    F
      0.9500000              1.0000000
B    G
      0.7500000              1.0000000
B    H
      0.6200000              1.0000000
B    I
      0.5200000              1.0000000
''')
        for cart in (False, True):
            mol = gto.M(
                atom='B 0 0 0; H 0 0 2.35',
                unit='Bohr',
                basis={'B': custom_spdfghi, 'H': 'sto-3g'},
                cart=cart,
                verbose=0,
            )
            mf = scf.RHF(mol)
            mf.conv_tol = 1e-13
            mf.kernel()
            s_ao = mol.intor('int1e_ovlp')
            s_mo = mf.mo_coeff.T @ s_ao @ mf.mo_coeff
            mf.mo_coeff = mf.mo_coeff @ (1.5 * np.eye(s_mo.shape[0]) - 0.5 * s_mo)

            aim_wfn = AIM(mf)
            self.assertLess(aim_wfn.orthonormality_error, 1e-12)

            with tempfile.TemporaryDirectory() as td:
                wfx_path = os.path.join(td, f'bh_spdfghi_cart_{int(cart)}.wfx')
                aim_wfn.export_wfx(wfx_path)
                parsed = wfx_format.read_wfx(wfx_path)
                self.assertEqual(parsed['aim_wfx_version'], 'AIM-WFX-3.0')
                self.assertIsNotNone(parsed['prim_lxyz'])
                present_types = set(int(t) for t in parsed['prim_types'])
                self.assertTrue({1, 2, 5, 11, 21, 36, 56, 57, 84}.issubset(present_types))
                ortho = wfx_format.verify_wfx_orthonormality(parsed, atol=1e-11, raise_on_error=True)
                self.assertTrue(ortho['passed'])

                aim_file = AIM.from_file(wfx_path)
                self.assertEqual(aim_file.file_format, AIM_FMT_WFX_3_0)
                self.assertLess(aim_file.orthonormality_error, 1e-12)

                probe_pts = np.array([
                    [0.35, -0.22, 0.61],
                    [-0.48, 0.51, 1.42],
                    [0.12, 0.19, -0.33],
                ])
                jet_mem = aim_wfn.eval_density(probe_pts, deriv=2, need_kin=True)
                jet_fil = aim_file.eval_density(probe_pts, deriv=2, need_kin=True)
                ao_val = dft.numint.eval_ao(mol, probe_pts, deriv=2)
                mgga_ref = dft.numint.eval_rho(
                    mol, ao_val, mf.make_rdm1(), xctype='MGGA', with_lapl=True
                )
                self.assertLess(np.max(np.abs(jet_mem['rho'] - mgga_ref[0])), 1e-12)
                self.assertLess(np.max(np.abs(jet_mem['rho'] - jet_fil['rho'])), 1e-14)
                self.assertLess(np.max(np.abs(jet_mem['laplacian'] - mgga_ref[4])), 1e-10)

    @unittest.skipUnless(has_direct_libaim(), 'libaim C17 bridge is not built (ENABLE_AIM=OFF)')
    def test_b2_anion_sacasscf_dissociation_benchmark(self):
        bond_lengths = (2.60, 3.07, 4.50, 8.00, 12.00)
        cyl_pts = np.array([[0.7, 0.0, 0.4], [0.0, 0.7, 0.4]], dtype=np.float64)
        grid_kw = dict(compute_bie=True)

        rows = {}
        with tempfile.TemporaryDirectory() as td:
            for R in bond_lengths:
                mc_pi, mc_q = _build_b2_anion_sacasscf_and_quartet(R, basis='cc-pvdz')
                self.assertLess(abs(mc_pi.e_states[0] - mc_pi.e_states[1]), 1e-9)

                aim_sa = AIM(mc_pi, use_2rdm=True)
                aim_ss0 = AIM(mc_pi, state=0, use_2rdm=True)
                rho_sa = aim_sa.eval_density(cyl_pts, deriv=0, need_kin=False)['rho']
                rho_ss = aim_ss0.eval_density(cyl_pts, deriv=0, need_kin=False)['rho']
                drho_sa = float(abs(rho_sa[0] - rho_sa[1]))
                drho_ss = float(abs(rho_ss[0] - rho_ss[1]))
                self.assertLess(drho_sa, 1e-12)
                self.assertGreater(drho_ss, 5e-7)

                if R < 3.0:
                    # At 2.60 bohr both states have a maximum at no nucleus between the atoms (the released aim
                    # finds 3 attractors and 2 bond critical points), which the atom-by-atom integration gives no
                    # basin of its own: the bridge refuses them, whichever handle they come from.
                    wfx_path = os.path.join(td, f'b2_anion_r_{R:.2f}.wfx')
                    aim_sa.export_wfx(wfx_path)
                    dm1_list, _ = mc_pi.fcisolver.states_make_rdm12(mc_pi.ci, mc_pi.ncas, mc_pi.nelecas)
                    rdm1_act = np.einsum('k,kpq->pq', np.asarray(mc_pi.weights, dtype=np.float64), dm1_list)
                    aim_1rdm = AIM(mc_pi, use_2rdm=False)
                    _set_explicit_pair_density(aim_1rdm, mc_pi, rdm1_act)
                    handles = (aim_sa, AIM(mc_q, use_2rdm=True), AIM.from_file(wfx_path), aim_1rdm)
                    for handle in handles:
                        with self.assertRaises(AIMNonNuclearMaximumError) as cm:
                            handle.integrate_basins(**grid_kw)
                        self.assertEqual(len(cm.exception.maxima), 1)
                        np.testing.assert_allclose(cm.exception.maxima[0][0], [0.0, 0.0, 0.0], atol=1e-3)
                    rows[R] = {
                        'e_2pi_u': float(mc_pi.e_tot),
                        'e_4sigma_g': float(mc_q.e_tot),
                        'N_B': None,
                        'q_B': None,
                        'N_B_q': None,
                        'e_bie_2rdm': None,
                        'e_bie_1rdm': None,
                        'e_bie_quartet': None,
                        'drho_sa': drho_sa,
                        'drho_ss': drho_ss,
                        'dn_wfx3': None,
                        'debie_wfx3': None,
                        'inter_repulsion_cancelled': None,
                    }
                    continue

                bas_sa = aim_sa.integrate_basins(**grid_kw)
                for atom_res in bas_sa['atoms']:
                    self.assertAlmostEqual(atom_res['N'], 5.500, delta=0.002)
                    self.assertAlmostEqual(atom_res['q'], -0.500, delta=0.002)

                aim_q = AIM(mc_q, use_2rdm=True)
                bas_q = aim_q.integrate_basins(**grid_kw)
                for atom_res in bas_q['atoms']:
                    self.assertAlmostEqual(atom_res['N'], 5.500, delta=0.002)
                    self.assertAlmostEqual(atom_res['q'], -0.500, delta=0.002)

                if abs(R - 3.07) < 1e-6:
                    bas_c1 = aim_sa.integrate_basins(**grid_kw, sym_mode=AIM_SYM_C1)
                    self.assertEqual(bas_sa['n_unique_computed'], 2)
                    self.assertEqual(bas_c1['n_unique_computed'], 2)
                    self.assertTrue(bas_c1['converged'])
                    self.assertLess(abs(bas_sa['atoms'][1]['N'] - bas_c1['atoms'][1]['N']), 1e-11)
                    self.assertLess(abs(bas_sa['sum_E_BIE'] - bas_c1['sum_E_BIE']), 1e-10)

                wfx_path = os.path.join(td, f'b2_anion_r_{R:.2f}.wfx')
                aim_sa.export_wfx(wfx_path)
                aim_wfx = AIM.from_file(wfx_path)
                self.assertEqual(aim_wfx.file_format, AIM_FMT_WFX_3_0)
                bas_wfx = aim_wfx.integrate_basins(**grid_kw)
                for a_mem, a_fil in zip(bas_sa['atoms'], bas_wfx['atoms']):
                    self.assertLess(abs(a_mem['N'] - a_fil['N']), 1e-12)
                    self.assertLess(abs(a_mem['E_BIE'] - a_fil['E_BIE']), 1e-12)
                self.assertLess(abs(bas_sa['sum_E_BIE'] - bas_wfx['sum_E_BIE']), 1e-12)

                dm1_list, dm2_list = mc_pi.fcisolver.states_make_rdm12(
                    mc_pi.ci, mc_pi.ncas, mc_pi.nelecas
                )
                w = np.asarray(mc_pi.weights, dtype=np.float64)
                rdm1_act = np.einsum('k,kpq->pq', w, dm1_list)
                rdm2_act = np.einsum('k,kpqrs->pqrs', w, dm2_list)
                aim_1rdm = AIM(mc_pi, use_2rdm=False)
                self.assertFalse(aim_1rdm.bie_available)
                _set_explicit_pair_density(aim_1rdm, mc_pi, rdm1_act)
                bas_1rdm = aim_1rdm.integrate_basins(**grid_kw)

                for bas in (bas_sa, bas_q, bas_wfx, bas_1rdm):
                    self.assertTrue(bas['converged'])

                inter_repulsion = None
                if R >= 8.0:
                    p2_uncorr_ab, n_ab_exact, n_ab_1rdm = _build_interatomic_uncorrelated_2rdm(
                        mc_pi.mol, mc_pi.mo_coeff, mc_pi.ncore, mc_pi.ncas, rdm1_act, rdm2_act
                    )
                    self.assertAlmostEqual(n_ab_exact, 12.0, delta=(1.5e-2 if R < 10.0 else 5.0e-4))
                    self.assertAlmostEqual(n_ab_1rdm, 12.25, delta=1e-4)

                    aim_uncorr_ab = AIM(mc_pi, use_2rdm=True)
                    _set_explicit_pair_density(aim_uncorr_ab, mc_pi, rdm1_act, p2_uncorr_ab)
                    bas_uncorr_ab = aim_uncorr_ab.integrate_basins(**grid_kw)
                    self.assertTrue(bas_uncorr_ab['converged'])
                    inter_repulsion = bas_uncorr_ab['sum_E_BIE'] - bas_sa['sum_E_BIE']
                    self.assertAlmostEqual(
                        inter_repulsion, 0.25 / R, delta=(7.0e-3 if R < 10.0 else 5.0e-4)
                    )

                rows[R] = {
                    'e_2pi_u': float(mc_pi.e_tot),
                    'e_4sigma_g': float(mc_q.e_tot),
                    'N_B': bas_sa['atoms'][0]['N'],
                    'q_B': bas_sa['atoms'][0]['q'],
                    'N_B_q': bas_q['atoms'][0]['N'],
                    'e_bie_2rdm': bas_sa['sum_E_BIE'],
                    'e_bie_1rdm': bas_1rdm['sum_E_BIE'],
                    'e_bie_quartet': bas_q['sum_E_BIE'],
                    'drho_sa': drho_sa,
                    'drho_ss': drho_ss,
                    'dn_wfx3': float(abs(bas_sa['atoms'][0]['N'] - bas_wfx['atoms'][0]['N'])),
                    'debie_wfx3': float(abs(bas_sa['sum_E_BIE'] - bas_wfx['sum_E_BIE'])),
                    'inter_repulsion_cancelled': inter_repulsion,
                }
        TestPySCFAIMBridge.last_b2_rows = rows
        print('\nB2- SA-CASSCF(7e, 8o) / cc-pVDZ Dissociation Benchmark:')
        for R in bond_lengths:
            rw = rows[R]
            if rw['N_B'] is None:
                print(
                    f"R={R:5.2f} | E(2Pi_u)={rw['e_2pi_u']:.8f} | E(4Sig_g-)={rw['e_4sigma_g']:.8f} | "
                    f"no atomic table (a maximum at no nucleus) | "
                    f"|drho_SA|={rw['drho_sa']:.2e} | |drho_SS|={rw['drho_ss']:.2e}"
                )
                continue
            ir_str = f"{rw['inter_repulsion_cancelled']:+.6f} (0.25/R={0.25/R:+.6f})" if rw['inter_repulsion_cancelled'] is not None else 'N/A'
            print(
                f"R={R:5.2f} | E(2Pi_u)={rw['e_2pi_u']:.8f} | E(4Sig_g-)={rw['e_4sigma_g']:.8f} | "
                f"N(B)={rw['N_B']:.6f} | Q(B)={rw['q_B']:+.6f} | E_BIE(2RDM)={rw['e_bie_2rdm']:.6f} | "
                f"E_BIE(1RDM)={rw['e_bie_1rdm']:.6f} | dE_inter={ir_str} | "
                f"|drho_SA|={rw['drho_sa']:.2e} | |drho_SS|={rw['drho_ss']:.2e} | "
                f"|dN_WFX3|={rw['dn_wfx3']:.2e} | |dEBIE_WFX3|={rw['debie_wfx3']:.2e}"
            )

        self.assertLess(rows[2.60]['e_2pi_u'], rows[2.60]['e_4sigma_g'])
        self.assertLess(rows[3.07]['e_4sigma_g'], rows[3.07]['e_2pi_u'])
        self.assertLess(abs(rows[12.00]['e_2pi_u'] - rows[12.00]['e_4sigma_g']), 4e-3)
        self.assertLess(abs(rows[12.00]['e_bie_2rdm'] - rows[12.00]['e_2pi_u']), 1.2e-2)
        self.assertGreater(rows[12.00]['e_bie_1rdm'] - rows[12.00]['e_bie_2rdm'], 0.40)

    @unittest.skipUnless(has_direct_libaim(), 'libaim C17 bridge is not built (ENABLE_AIM=OFF)')
    def test_unconverged_krgasscf_is_analysed_with_a_warning(self):
        mf = scf.X2C(gto.M(atom='Cl 0 0 0; H 0 0 2.4086', unit='Bohr', basis='sto-3g', verbose=0))
        mf.conv_tol = 1e-12
        mf.kernel()
        mc = KRGASSCF(mf, [3, 1, 1], [5, 7, 8], [6, 8, 8], ncore=5, nroots=3)
        mc.max_cycle_macro = 1
        mc.kernel()
        self.assertFalse(mc.converged)
        with self.assertWarnsRegex(RuntimeWarning, 'KRGASSCF calculation did not converge'):
            AIM(mc)

    @unittest.skipUnless(has_direct_libaim(), 'libaim C17 bridge is not built (ENABLE_AIM=OFF)')
    def test_krgasscf_scf_fci_relativistic_and_ecp_edf(self):
        mol_b2 = gto.M(
            atom='B 0 0 -1.535; B 0 0 1.535',
            unit='Bohr',
            basis='sto-3g',
            charge=-1,
            spin=1,
            cart=False,
            verbose=0,
        )
        mf_x2c = scf.X2C(mol_b2)
        h1_x2c, s1_x2c = mf_x2c.get_hcore(), mf_x2c.get_ovlp()
        mf_x2c.mo_energy, mf_x2c.mo_coeff = scipy.linalg.eigh(h1_x2c, s1_x2c)
        mf_x2c.mo_occ = np.array([1.0] * 8 + [0.0] * 12)
        mc_kr = KRGASSCF(mf_x2c, [2, 2], [3, 7], [4, 7], ncore=2, nroots=2)
        mc_kr.conv_tol = 1e-13
        mc_kr.conv_tol_grad = 1e-10
        mc_kr.kernel()
        self.assertTrue(mc_kr.converged)

        aim_kr = AIM(mc_kr, use_2rdm=True)
        cyl_pts = np.array([[0.7, 0.0, 0.4], [0.0, 0.7, 0.4]], dtype=np.float64)
        rho_kr = aim_kr.eval_density(cyl_pts, deriv=0, need_kin=False)['rho']
        self.assertLess(abs(rho_kr[0] - rho_kr[1]), 1e-12)

        bas_kr = aim_kr.integrate_basins(compute_bie=True)
        for atom_res in bas_kr['atoms']:
            self.assertAlmostEqual(atom_res['N'], 5.500, delta=0.002)
            self.assertAlmostEqual(atom_res['q'], -0.500, delta=0.002)

        with tempfile.TemporaryDirectory() as td:
            kr_wfx = os.path.join(td, 'b2_anion_x2c_krgasscf.wfx')
            aim_kr.export_wfx(kr_wfx)
            bas_kr_wfx = AIM.from_file(kr_wfx).integrate_basins(
                compute_bie=True
            )
            self.assertLess(abs(bas_kr['atoms'][0]['N'] - bas_kr_wfx['atoms'][0]['N']), 1e-12)
            self.assertLess(abs(bas_kr['sum_E_BIE'] - bas_kr_wfx['sum_E_BIE']), 1e-12)

        mf_sf = make_2c_bp1e_scf(mol_b2, so_scale=0.0)
        mc_sf = KRGASSCF(mf_sf, [4], [7], [7], ncore=2, nroots=4)
        mc_sf.kernel()
        aim_sf = AIM(mc_sf, use_2rdm=True)
        bas_sf = aim_sf.integrate_basins(compute_bie=True)
        self.assertAlmostEqual(bas_sf['atoms'][0]['N'], 5.500, delta=0.002)

        mol_lih = gto.M(atom='Li 0 0 0; H 0 0 3.015', unit='Bohr', basis='sto-3g', cart=False, verbose=0)
        mf_rhf = scf.RHF(mol_lih).set(conv_tol=1e-13).run()
        mf_uhf = scf.UHF(mol_lih).set(conv_tol=1e-13).run()
        mf_rks = dft.RKS(mol_lih, xc='pbe').set(conv_tol=1e-12).run()
        ci_fci = fci.FCI(mf_rhf).run()
        mf_dhf = scf.DHF(mol_lih).set(conv_tol=1e-12).run()

        b_rhf = AIM(mf_rhf).integrate_basins(compute_bie=True)
        b_uhf = AIM(mf_uhf).integrate_basins(compute_bie=True)
        b_rks = AIM(mf_rks).integrate_basins(compute_bie=False)
        b_fci = AIM(ci_fci).integrate_basins(compute_bie=True)
        b_dhf = AIM(mf_dhf).integrate_basins(compute_bie=False)

        self.assertLess(abs(b_rhf['sum_E_BIE'] - b_uhf['sum_E_BIE']), 1e-5)
        self.assertAlmostEqual(b_rks['sum_N'], 4.0, delta=0.01)
        self.assertAlmostEqual(b_fci['sum_N'], 4.0, delta=0.01)
        self.assertAlmostEqual(b_dhf['sum_N'], 4.0, delta=0.02)

        mol_lihp = gto.M(
            atom='Li 0 0 0; H 0 0 3.20', unit='Bohr', basis='sto-3g', charge=1, spin=1, cart=False, verbose=0
        )
        mf_rohf = scf.ROHF(mol_lihp).run()
        mf_uks = dft.UKS(mol_lihp, xc='pbe').run()
        self.assertAlmostEqual(
            AIM(mf_rohf).integrate_basins(compute_bie=False)['sum_N'],
            3.0,
            delta=0.01,
        )
        self.assertAlmostEqual(
            AIM(mf_uks).integrate_basins(compute_bie=False)['sum_N'],
            3.0,
            delta=0.01,
        )

        # NaH with the ECP core restored (EDF).  With LANL2DZ the valence density has no shell of Na toward H, so
        # its basins are not those of the molecule and no table is given; with CRENBL it has one.
        for ecp in ('lanl2dz', 'crenbl'):
            mol_nah = gto.M(
                atom='Na 0 0 0; H 0 0 3.566',
                unit='Bohr',
                basis={'Na': ecp, 'H': 'cc-pvdz'},
                ecp={'Na': ecp},
                cart=False,
                verbose=0,
            )
            mf_nah = scf.RHF(mol_nah).set(conv_tol=1e-12).run()
            aim_edf = AIM(mf_nah, restore_ecp_edf=True)
            cp_na = aim_edf.refine_cp([0.0, 0.0, 0.0])
            self.assertEqual(cp_na['signature'], -3)
            grids = dft.gen_grid.Grids(mol_nah).build()
            rho_na = aim_edf.eval_density(grids.coords, deriv=0, need_kin=False)['rho']
            self.assertAlmostEqual(float(np.dot(grids.weights, rho_na)), 12.0, delta=0.02)
            if ecp == 'lanl2dz':
                no_shell = r'Na \(centre 1\): no density maximum on the line to H'
                with self.assertRaisesRegex(AIMNoShellError, no_shell) as cm:
                    aim_edf.integrate_basins(compute_bie=False)
                self.assertEqual([a[:2] for a in cm.exception.atoms], [(0, 1)])
                continue
            bas_nah = aim_edf.integrate_basins(compute_bie=False)
            self.assertAlmostEqual(bas_nah['sum_N'], 12.0, delta=0.02)
            self.assertGreater(bas_nah['atoms'][0]['q'], 0.7)

        with tempfile.TemporaryDirectory() as td:
            edf_wfx = os.path.join(td, 'nah_ecp_edf.wfx')
            aim_edf.export_wfx(edf_wfx)
            bas_nah_wfx = AIM.from_file(edf_wfx).integrate_basins(
                compute_bie=False
            )
            self.assertLess(abs(bas_nah['atoms'][0]['N'] - bas_nah_wfx['atoms'][0]['N']), 1e-12)

        # libaim's own ROHF does not stop at the symmetric saddle (-45.815363923 Ha): it follows
        # the negative orbital-Hessian mode to a lower state, which is not inversion symmetric, and
        # says so
        with self.assertWarnsRegex(RuntimeWarning, 'symmetry-broken'):
            aim_geom = geometry_aim('B 0 0 -1.535; B 0 0 1.535', charge=-1, spin=1, unit='Bohr')
        self.assertFalse(aim_geom.cart)
        self.assertIn('symmetry-broken', aim_geom.scf_flag)
        self.assertAlmostEqual(aim_geom.scf_energy, -46.157225496, delta=1e-6)
        bas_geom = aim_geom.integrate_basins(compute_bie=False)
        self.assertTrue(bas_geom['converged'])
        pops = sorted(atom['N'] for atom in bas_geom['atoms'])
        self.assertAlmostEqual(pops[0], 5.4965, delta=0.002)
        self.assertAlmostEqual(pops[1], 5.5035, delta=0.002)
        self.assertAlmostEqual(pops[0] + pops[1], 11.0, delta=1e-6)

    @unittest.skipUnless(has_direct_libaim(), 'libaim C17 bridge is not built (ENABLE_AIM=OFF)')
    def test_asymmetric_density_on_symmetric_frame_is_not_copied(self):
        # H2+ with STO-3G on H1 and 6-31G on H2, 4 angstrom apart: both protons keep a density maximum and
        # the electron is mostly on H2, so a basin copied from the other proton would be wrong.  `aim run`
        # on the exported file and a quadrature of the PySCF integrals give the same populations.
        mol = gto.M(atom='H1 0 0 -2; H2 0 0 2', unit='Angstrom', basis={'H1': 'sto-3g', 'H2': '6-31g'},
                    charge=1, spin=1, verbose=0)
        res = AIM(scf.UHF(mol).run(conv_tol=1e-12)).integrate_basins(compute_bie=False)
        self.assertTrue(res['converged'])
        self.assertEqual(res['n_unique_computed'], 2)
        self.assertAlmostEqual(res['atoms'][0]['N'], 0.00236335, delta=1e-4)
        self.assertAlmostEqual(res['atoms'][1]['N'], 0.99763665, delta=1e-4)
        self.assertAlmostEqual(res['sum_N'], 1.0, delta=1e-4)

        # 20 bohr apart with the electron on H1: the density has no maximum at H2's nucleus, which lies in
        # the basin of H1, so there is no table (a row for H2 would be an empty basin of charge +1)
        mol = gto.M(atom='H 0 0 -10; H 0 0 10', unit='Bohr', basis='sto-3g',
                    charge=1, spin=1, verbose=0)
        mf = scf.ROHF(mol)
        s11 = mol.intor('int1e_ovlp')[0, 0]
        mf.mo_coeff = np.array([[1.0 / np.sqrt(s11), 0.0], [0.0, 1.0]])
        mf.mo_occ = np.array([1.0, 0.0])
        mf.mo_energy = np.zeros(2)
        mf.e_tot = 0.0
        with self.assertRaisesRegex(AIMHeldNucleusError, 'atom H2 .* has no density maximum of its own'):
            AIM(mf, use_2rdm=False).integrate_basins(compute_bie=False)

    @unittest.skipUnless(has_direct_libaim(), 'libaim C17 bridge is not built (ENABLE_AIM=OFF)')
    def test_a_nucleus_without_a_density_maximum_is_refused(self):
        def rhf(atom, basis, charge=0):
            mol = gto.M(atom=atom, basis=basis, charge=charge, unit='Bohr', verbose=0)
            return scf.RHF(mol).run(conv_tol=1e-11)

        # HeH+ at 1.5 bohr and HF in STO-3G: the proton has no density maximum of its own and lies in
        # the basin of the other atom, so no table is given, in either order of the atoms
        for atom, charge, name in (('He 0 0 0; H 0 0 1.5', 1, 'H2'), ('H 0 0 1.5; He 0 0 0', 1, 'H1'),
                                   ('H 0 0 1.7328; F 0 0 0', 0, 'H1'), ('F 0 0 0; H 0 0 1.7328', 0, 'H2')):
            w = AIM(rhf(atom, 'sto-3g', charge))
            for call in (w.integrate_basins, w.kernel):
                with self.subTest(atom=atom, call=call.__name__):
                    with self.assertRaises(AIMHeldNucleusError) as cm:
                        call(compute_bie=False)
                    self.assertEqual([a[1] for a in cm.exception.atoms], [name])
                    self.assertIn(f'atom {name} ', str(cm.exception))
                    self.assertIn('`aim run`', str(cm.exception))

        # a wavefunction loaded from its exported file is checked the same way
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'heh.wfx')
            AIM(rhf('He 0 0 0; H 0 0 1.5', 'sto-3g', 1)).export_wfx(path)
            with self.assertRaisesRegex(AIMHeldNucleusError, 'atom 2 '):
                AIM.from_file(path).integrate_basins(compute_bie=False)

        # HF in 6-31G has both maxima: each row is the basin of the nucleus of its own index
        for atom, order in (('H 0 0 1.7328; F 0 0 0', (0, 1)), ('F 0 0 0; H 0 0 1.7328', (1, 0))):
            with self.subTest(atom=atom):
                res = AIM(rhf(atom, '6-31g')).integrate_basins(compute_bie=False)
                self.assertTrue(res['converged'])
                for i, charge, n_el in zip(order, (1.0, 9.0), (0.363886, 9.636114)):
                    self.assertEqual(res['atoms'][i]['Z'], charge)
                    self.assertAlmostEqual(res['atoms'][i]['N'], n_el, delta=1e-4)

    @unittest.skipUnless(has_direct_libaim(), 'libaim C17 bridge is not built (ENABLE_AIM=OFF)')
    def test_a_density_maximum_at_no_nucleus_is_refused(self):
        # Li2 at 5.05 bohr has a maximum at the bond midpoint (0.013835 e/bohr^3): the atom-by-atom
        # integration would spread its electrons over the two atoms on no topological ground, so no
        # table is given
        mol = gto.M(atom='Li 0 0 0; Li 0 0 5.05', basis='cc-pvtz', unit='Bohr', verbose=0)
        w = AIM(scf.RHF(mol).run(conv_tol=1e-11))
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, 'li2.wfx')
            w.export_wfx(path)
            for call in (w.integrate_basins, w.kernel, AIM.from_file(path).integrate_basins):
                with self.subTest(call=call):
                    with self.assertRaises(AIMNonNuclearMaximumError) as cm:
                        call(compute_bie=False)
                    self.assertEqual(len(cm.exception.maxima), 1)
                    xyz, rho = cm.exception.maxima[0]
                    np.testing.assert_allclose(xyz, [0.0, 0.0, 2.525], atol=1e-3)
                    self.assertAlmostEqual(rho, 0.013835, delta=1e-5)
                    self.assertIn('maximum at no nucleus', str(cm.exception))
                    self.assertIn('`aim run`', str(cm.exception))

    @unittest.skipUnless(has_direct_libaim(), 'libaim C17 bridge is not built (ENABLE_AIM=OFF)')
    def test_next_to_a_replaced_core_a_table_needs_shells_and_zero_flux_surfaces(self):
        def rhf(atom, basis, ecp):
            mol = gto.M(atom=atom, basis=basis, ecp=ecp, unit='Bohr', verbose=0)
            return scf.RHF(mol).run(conv_tol=1e-11)

        # HCl with the LANL2DZ core of Cl put back (the default): the shell of Cl keeps a maximum of its own,
        # which libaim 1.2.0 cannot give to its atom
        mf = rhf('Cl 0 0 0; H 0 0 2.409', 'lanl2dz', 'lanl2dz')
        w = AIM(mf)
        for call in (w.integrate_basins, w.kernel):
            with self.subTest(call=call.__name__):
                with self.assertRaisesRegex(AIMSeparateShellError, r'the shell of Cl \(centre 1\) is separate') as cm:
                    call(compute_bie=False)
                self.assertEqual(cm.exception.atoms, [0])
        # the same without its core: the shells are there, but the basin surfaces are not zero-flux surfaces
        with self.assertRaisesRegex(AIMNotZeroFluxError, r'Cl \(centre 1\): L\(Omega\) = ') as cm:
            AIM(mf, restore_ecp_edf=False).integrate_basins(compute_bie=False)
        self.assertGreater(abs(cm.exception.atoms[0][1]), 1e-4)

        # HBr with the LANL2DZ core of Br put back: the valence density has no shell of Br toward H, and the maximum
        # of the core that is put back does not count as one
        mf = rhf('Br 0 0 0; H 0 0 2.673', 'lanl2dz', 'lanl2dz')
        with self.assertRaisesRegex(AIMNoShellError, r'Br \(centre 1\): no density maximum on the line to H') as cm:
            AIM(mf).integrate_basins(compute_bie=False)
        self.assertEqual([a[:2] for a in cm.exception.atoms], [(0, 1)])

        # NaH without the core of Na: no shell of Na toward H
        mf = rhf('Na 0 0 0; H 0 0 3.566', {'Na': 'lanl2dz', 'H': 'cc-pvdz'}, {'Na': 'lanl2dz'})
        with self.assertRaisesRegex(AIMNoShellError, r'Na \(centre 1\): no density maximum on the line to H') as cm:
            AIM(mf, restore_ecp_edf=False).integrate_basins(compute_bie=False)
        self.assertEqual([a[:2] for a in cm.exception.atoms], [(0, 1)])

        # HF with an ECP on F and STO-3G on H: the proton, whose potential replaces nothing, has no maximum
        mf = rhf('F 0 0 0; H 0 0 1.7328', {'F': 'stuttgart', 'H': 'sto-3g'}, {'F': 'stuttgart'})
        with self.assertRaisesRegex(AIMHeldNucleusError, 'atom H2 .* has no density maximum of its own'):
            AIM(mf, restore_ecp_edf=False).integrate_basins(compute_bie=False)

        # the Mg atom with its LANL2DZ core put back: the table is given and no basin interaction energy is
        mf = rhf('Mg 0 0 0', 'lanl2dz', 'lanl2dz')
        with self.assertWarnsRegex(RuntimeWarning, 'at least one atom has a pseudopotential'):
            res = AIM(mf).integrate_basins()
        self.assertEqual(res['bie_reason'], 'effective_core_potential')
        self.assertTrue(np.isnan(res['sum_E_BIE']) and np.isnan(res['atoms'][0]['E_BIE']))
        self.assertAlmostEqual(res['atoms'][0]['N'], 12.0, delta=1e-4)

        # H2 with ccECP, whose potential replaces no electron: both nuclei keep their maxima and the table is
        # given; the pseudopotential is part of the operator, so no basin interaction energy is
        mf = rhf('H 0 0 0; H 0 0 1.4', 'ccecp-ccpvdz', 'ccecp')
        w = AIM(mf)
        self.assertFalse(w.bie_available)
        with self.assertWarnsRegex(RuntimeWarning, 'No basin interaction energies'):
            res = w.integrate_basins()
        self.assertTrue(res['converged'])
        self.assertFalse(res['bie_available'])
        self.assertEqual(res['bie_reason'], 'effective_core_potential')
        self.assertTrue(np.isnan(res['sum_E_BIE']))
        for atom in res['atoms']:
            self.assertAlmostEqual(atom['N'], 1.0, delta=1e-4)
            self.assertTrue(np.isnan(atom['V_BIE']) and np.isnan(atom['E_BIE']))

        # an exported state says that a potential is in the operator: no reader computes an energy from it
        with tempfile.TemporaryDirectory() as td:
            exports = [os.path.join(td, name) for name in ('bridge.wfx', 'object.wfx', 'bridge.aimh5')]
            w.export_wfx(exports[0])
            wfx_format.write_wfx(exports[1], mf)
            w.export_h5(exports[2])
            for path in exports:
                with self.subTest(export=os.path.basename(path)):
                    if path.endswith('.wfx'):
                        with open(path, encoding='utf-8') as fh:
                            text = fh.read()
                        self.assertIn('<AIM Potential Family>', text)
                        self.assertIn('<AIM Pair Density Unavailable>', text)
                    loaded = AIM.from_file(path)
                    self.assertFalse(loaded.bie_available)
                    with self.assertWarnsRegex(RuntimeWarning, 'No basin interaction energies'):
                        res = loaded.integrate_basins()
                    self.assertEqual(res['bie_reason'], 'effective_core_potential')
                    self.assertTrue(np.isnan(res['sum_E_BIE']))
                    self.assertAlmostEqual(res['atoms'][0]['N'], 1.0, delta=1e-4)

    @unittest.skipUnless(has_direct_libaim(), 'libaim C17 bridge is not built (ENABLE_AIM=OFF)')
    def test_the_command_line_refuses_energies_of_an_exported_potential_state(self):
        aim_bin = os.environ.get('AIM_BIN') or shutil.which('aim')
        version = subprocess.run([aim_bin, '--version'], capture_output=True, text=True).stdout if aim_bin else ''
        found = re.match(r'aim (\d+)\.(\d+)', version)
        if not found or (int(found[1]), int(found[2])) < (1, 2):
            self.skipTest('no aim command line of release 1.2.0 or later (AIM_BIN, PATH)')
        mol = gto.M(atom='H 0 0 0; H 0 0 1.4', basis='ccecp-ccpvdz', ecp='ccecp', unit='Bohr', verbose=0)
        mf = scf.RHF(mol).run(conv_tol=1e-11)
        with tempfile.TemporaryDirectory() as td:
            wfx = os.path.join(td, 'from_wfx.wfx')
            h5 = os.path.join(td, 'from_h5.aimh5')
            AIM(mf).export_wfx(wfx)
            AIM(mf).export_h5(h5)
            for path in (wfx, h5):
                with self.subTest(export=os.path.basename(path)):
                    done = subprocess.run([aim_bin, 'run', path, '--bie', 'on', '--cpus', '1'], cwd=td,
                                          capture_output=True, text=True, timeout=900)
                    self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
                    self.assertIn('the pair density is unavailable (pseudopotential)', done.stdout + done.stderr)

    @unittest.skipUnless(has_direct_libaim(), 'libaim C17 bridge is not built (ENABLE_AIM=OFF)')
    def test_crystal_cells_refused_or_unclassified_by_libaim(self):
        with self.assertRaisesRegex(RuntimeError, 'cut short'):
            AIMCrystal.create_bcc_li(5.5)
        with self.assertRaisesRegex(RuntimeError, 'cut short'):
            AIMCrystal.create_rocksalt_lih(7.0)
        with self.assertRaisesRegex(RuntimeError, 'positive finite'):
            AIMCrystal.from_geometry([3.0], [[0.0, 0.0, 0.0]], np.diag([5.0, 5.0, 0.0]))

        cr = AIMCrystal.create_rocksalt_lih(7.716, nk_mp=4)
        with self.assertRaisesRegex(RuntimeError, 'status -8'):
            cr.torus_topology()
        # libaim 1.2.0: these basins hold 4.2977 electrons in a cell of 4, as with the finer mesh
        with self.assertRaisesRegex(AIMCellClosureError, 'no populations are returned'):
            cr.integrate_cell()
        cr.close()

        with self.assertWarnsRegex(RuntimeWarning, 'hydrogen images'):
            AIMCrystal.create_rocksalt_lih(13.0, nk_mp=3).close()

        fcc = 4.0 * (np.ones((3, 3)) - np.eye(3))
        with self.assertWarnsRegex(RuntimeWarning, 'atoms are not used'):
            AIMCrystal.from_geometry([6.0, 6.0], [[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]], fcc).close()

    @unittest.skipUnless(has_direct_libaim(), 'libaim C17 bridge is not built (ENABLE_AIM=OFF)')
    def test_periodic_auto_kgrid_and_geometry_solids_and_slab(self):
        slab_cell = pbcgto.Cell()
        slab_cell.atom = 'Li 0.0 0.0 0.0; H 3.0 3.0 0.8'
        slab_cell.a = np.diag([6.0, 6.0, 28.0])
        slab_cell.unit = 'Bohr'
        slab_cell.verbose = 0
        slab_cell.build()

        res_slab = geometry_aim(slab_cell)
        self.assertEqual(res_slab.dim_periodic, 2)
        self.assertEqual(res_slab.nk[2], 1)
        self.assertGreater(res_slab.nk[0], 1)
        self.assertEqual(res_slab.nk[0], res_slab.nk[1])
        self.assertEqual(res_slab.nk_metal[2], 1)
        self.assertGreater(res_slab.nk_metal[0], res_slab.nk_insulator[0])

        wire_info = select_kgrid_auto(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 2.5]],
            np.diag([26.0, 26.0, 5.0]),
            is_metallic=False,
        )
        self.assertEqual(wire_info['dim_periodic'], 1)
        self.assertEqual(wire_info['nk'][0], 1)
        self.assertEqual(wire_info['nk'][1], 1)
        self.assertGreater(wire_info['nk'][2], 1)

        res_lih = _geometry_rocksalt_lih()
        self.assertEqual(res_lih.dim_periodic, 3)
        self.assertFalse(res_lih.is_metallic)
        self.assertGreater(res_lih.band_gap_ha, 0.02)
        self.assertEqual(res_lih.nk, res_lih.nk_insulator)
        self.assertEqual(res_lih.nk[0] % 2, 1)

        flux_lih = res_lih.verify_ws_zero_flux()
        self.assertLess(flux_lih['max_flux_111'], 1e-14)
        self.assertLess(flux_lih['max_flux_100'], 1e-14)
        topo_lih = res_lih.torus_topology()
        self.assertEqual(topo_lih['euler'], 0)

        res_lih.close()

        a_li = 6.597
        h_li = 0.5 * a_li
        lat_li = np.array([
            [-h_li, h_li, h_li],
            [h_li, -h_li, h_li],
            [h_li, h_li, -h_li],
        ])
        res_li = geometry_aim([('Li', (0.0, 0.0, 0.0))], lattice=lat_li, unit='Bohr')
        self.assertEqual(res_li.dim_periodic, 3)
        self.assertTrue(res_li.is_metallic)
        self.assertLessEqual(res_li.band_gap_ha, 0.02)
        self.assertEqual(res_li.nk, res_li.nk_metal)
        self.assertGreater(res_li.nk[0], res_li.nk_insulator[0])
        self.assertEqual(res_li.nk[0] % 2, 1)

        flux_li = res_li.verify_ws_zero_flux()
        self.assertLess(flux_li['max_flux_111'], 1e-14)
        self.assertLess(flux_li['max_flux_100'], 1e-14)
        topo_li = res_li.torus_topology()
        self.assertEqual(topo_li['counts_nbrc'], (1, 7, 12, 6))
        self.assertEqual(topo_li['euler'], 0)

        cell_li = res_li.integrate_cell()
        self.assertAlmostEqual(cell_li['atoms'][0]['N'], 3.000, delta=3e-3)
        self.assertLess(abs(cell_li['atoms'][0]['L']), 2e-3)
        res_li.close()

    @unittest.skipUnless(has_direct_libaim(), 'libaim C17 bridge is not built (ENABLE_AIM=OFF)')
    def test_lih_cell_populations_that_do_not_add_up_are_refused(self):
        '''libaim 1.2.0: the basins of rock-salt LiH hold 4.2977 electrons in a cell of 4 (the
        Li basin takes a Li-Li mirror plane for its boundary).  The bridge must not return them.'''
        _, cell, err = _rocksalt_lih_cell_outcome()
        self.assertIsNone(cell)
        self.assertIsInstance(err, AIMCellClosureError)
        self.assertAlmostEqual(err.n_cell, 4.0, delta=1e-9)
        self.assertAlmostEqual(err.n_sum, 4.297677, delta=1e-3)
        self.assertIn(f'{err.n_sum:.6f}', str(err))
        self.assertIn('no populations are returned', str(err))

    @unittest.expectedFailure
    @unittest.skipUnless(has_direct_libaim(), 'libaim C17 bridge is not built (ENABLE_AIM=OFF)')
    def test_lih_cell_charge_and_symmetry(self):
        '''Expected to fail: a defect of libaim 1.2.0.  Its Li basin of rock-salt LiH is wrong
        (q = 0.693, as in 0.0.2), so the test above gets AIMCellClosureError instead of numbers.
        An integrator independent of libaim's (rays and gradient paths on its density) gives
        q(Li) = 0.990, the two basins holding 4.0000 electrons.  Once libaim is right this test
        passes, pytest reports an unexpected success, and the marker goes.'''
        res, cell_sym, err = _rocksalt_lih_cell_outcome()
        if err is not None:
            raise err
        self.assertGreater(cell_sym['atoms'][0]['q'], 0.70)
        cell_c1 = res.integrate_cell(sym_mode=AIM_SYM_C1)
        self.assertLess(abs(cell_sym['atoms'][0]['N'] - cell_c1['atoms'][0]['N']), 8e-3)


if __name__ == '__main__':
    unittest.main()
