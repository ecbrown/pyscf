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

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

import h5py
import numpy as np

from pyscf import dft, fci, gto, mcscf, mp, scf
from pyscf.mcscf.krgasscf import KRCASSCF
from pyscf.tools import aimh5_format, wfx_format


def _find_aim_cli():
    '''The ``aim`` command line of release 0.0.2 or later (``AIM_BIN``, then PATH), or None.

    The 0.0.2 command line renamed ``--iqa`` to ``--bie`` and refuses the old flag,
    so an older ``aim`` found by accident would test the wrong release.
    '''
    for path in (os.environ.get('AIM_BIN', ''), shutil.which('aim') or ''):
        if not (path and os.path.isfile(path) and os.access(path, os.X_OK)):
            continue
        try:
            text = subprocess.run([path, '--version'], check=True, capture_output=True,
                                  text=True, timeout=60).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        m = re.match(r'aim (\d+)\.(\d+)\.(\d+)', text)
        if m and tuple(int(g) for g in m.groups()) >= (0, 0, 2):
            return path
    return None


class KnownValues(unittest.TestCase):
    def test_rhf_integrals_and_wfx_roundtrip(self):
        mol = gto.M(atom='H 0 0 0; H 0 0 1.4', unit='Bohr', basis='sto-3g', verbose=0)
        mf = scf.RHF(mol).run()

        with tempfile.TemporaryDirectory() as tmp:
            h5_path = Path(tmp) / 'h2_rhf.aimh5'
            wfx_path = Path(tmp) / 'h2_rhf.wfx'
            h5_rt = Path(tmp) / 'h2_rt.h5'

            aimh5_format.write_aimh5(h5_path, mf, include_integrals=True, include_2e=True)
            with h5py.File(h5_path, 'r') as hf:
                self.assertEqual(hf.attrs['format'].decode(), 'aimh5')
                self.assertEqual(hf.attrs['format_name'].decode(), 'AIM HDF5')
                self.assertEqual(hf.attrs['format_version'].decode(), '1.0.0')
                self.assertEqual(hf.attrs['units'].decode(), 'hartree_atomic_units')
                self.assertEqual(int(hf.attrs['index_base']), 0)
                self.assertEqual(hf.attrs['hdf5_libver'].decode(), 'V110')
                for grp in aimh5_format.AIMH5_CANONICAL_GROUPS:
                    self.assertIn(grp, hf)

                g_int = hf['integrals']
                g1e = g_int['one_electron']
                self.assertEqual(g_int['basis_space'][()].decode().rstrip('\x00 '), 'contracted_ao')
                np.testing.assert_allclose(g1e['overlap'][:], mol.intor('int1e_ovlp'), atol=1e-12)
                np.testing.assert_allclose(g1e['kinetic'][:], mol.intor('int1e_kin'), atol=1e-12)
                np.testing.assert_allclose(g1e['nuclear_attraction'][:], mol.intor('int1e_nuc'), atol=1e-12)
                np.testing.assert_allclose(g1e['core_hamiltonian'][:], mf.get_hcore(), atol=1e-12)
                self.assertAlmostEqual(float(g_int['core_energy_hartree'][()]), mol.energy_nuc(), places=12)
                self.assertIn('two_electron', hf['integrals'])

            aimh5_format.aimh5_to_wfx(h5_path, wfx_path)
            parsed = wfx_format.read_wfx(wfx_path)
            self.assertEqual(parsed['n_nuclei'], 2)
            self.assertEqual(parsed['n_occ_mo'], 1)
            self.assertAlmostEqual(parsed['energy_tot'], mf.e_tot, places=8)

            aimh5_format.wfx_to_aimh5(wfx_path, h5_rt)
            res = aimh5_format.read_aimh5_results(h5_rt)
            self.assertEqual(res['format'], 'aimh5')
            self.assertEqual(res['index_base'], 0)

    def test_sa_casscf_selected_state_and_active_2rdm(self):
        mol = gto.M(atom='Li 0 0 0; H 0 0 3.015', unit='Bohr', basis='sto-3g', verbose=0)
        mf = scf.RHF(mol).run()
        mc = mcscf.CASSCF(mf, 2, 2).state_average_([0.5, 0.5]).run()

        with tempfile.TemporaryDirectory() as tmp:
            h5_path = Path(tmp) / 'lih_sacasscf.h5'
            wfx_path = Path(tmp) / 'lih_sacasscf.wfx'
            aimh5_format.write_aimh5(h5_path, mc, state=1)

            with h5py.File(h5_path, 'r') as hf:
                self.assertEqual(int(hf['system/is_four_component'][()]), 0)
                self.assertEqual(int(hf['system/pair_density_unavailable'][()]), 0)
                self.assertIn('state_ensemble', hf['rdm'])
                self.assertEqual(int(hf['rdm/state_ensemble/state_count'][()]), 2)
                np.testing.assert_allclose(hf['rdm/state_ensemble/weight'][:], [0.5, 0.5], atol=0.0)
                np.testing.assert_array_equal(hf['rdm/state_ensemble/selected'][:], [0, 1])
                self.assertIn('state_specific_1rdm', hf['rdm'])
                self.assertEqual(int(hf['rdm/state_specific_1rdm/block_count'][()]), 2)
                self.assertIn('active_2rdm', hf['rdm'])
                self.assertEqual(int(hf['rdm/active_2rdm/n_active'][()]), 2)
                self.assertEqual(int(hf['rdm/active_2rdm/block_count'][()]), 2)
                self.assertIn('state_catalog', hf['rdm'])
                self.assertEqual(int(hf['rdm/state_catalog'].attrs['record_count']), 2)
                self.assertEqual(int(hf['rdm/tensors'].attrs['record_count']), 4)
                gamma2 = hf['rdm/tensors/record_00000000000000000002']
                self.assertAlmostEqual(float(gamma2['trace_real'][()]), 2.0, places=10)
                self.assertAlmostEqual(float(gamma2['expected_trace_real'][()]), 2.0, places=10)
                self.assertEqual(int(gamma2['trace_verified'][()]), 1)
                kind = hf['rdm/state_specific_1rdm/kind'][0].decode().rstrip('\x00 ')
                self.assertEqual(kind, 'CI_UNRELAXED')

            aimh5_format.aimh5_to_wfx(h5_path, wfx_path)
            parsed = wfx_format.read_wfx(wfx_path)
            self.assertEqual(len(parsed['state_rdms']), 2)
            self.assertEqual(len(parsed['active_2rdms']['states']), 2)
            self.assertEqual(len(parsed['rdm_archive']['states']), 2)
            self.assertEqual([s['weight'] for s in parsed['rdm_archive']['states']], [0.5, 0.5])
            self.assertEqual([s['selected'] for s in parsed['rdm_archive']['states']], [False, True])
            self.assertIsNotNone(parsed['active_2rdms'])

    def test_4c_dhf_and_krcasscf_active_2rdm_roundtrip(self):
        mol_he = gto.M(atom='He 0 0 0', unit='Bohr', basis='cc-pvdz', verbose=0)
        mf_dhf = scf.DHF(mol_he).run()

        mol_lih = gto.M(atom='Li 0 0 0; H 0 0 3.015', unit='Bohr', basis='sto-3g', verbose=0)
        mf_lih = scf.DHF(mol_lih).run()
        mc4 = KRCASSCF(mf_lih, 2, 2, nroots=2, weights=[0.5, 0.5]).run()

        with tempfile.TemporaryDirectory() as tmp:
            h5_dhf = Path(tmp) / 'he_dhf.h5'
            wfx_dhf = Path(tmp) / 'he_dhf.wfx'
            aimh5_format.write_aimh5(h5_dhf, mf_dhf)
            with h5py.File(h5_dhf, 'r') as hf:
                self.assertEqual(int(hf['system/is_four_component'][()]), 1)
                self.assertIn('electronic_large', hf['basis'])
                self.assertIn('electronic_small', hf['basis'])
                self.assertIn('spinor_basis', hf['orbitals'])
                self.assertIn('kramers_1rdm', hf['rdm'])
            aimh5_format.aimh5_to_wfx(h5_dhf, wfx_dhf)
            p_dhf = wfx_format.read_wfx(wfx_dhf)
            self.assertTrue(p_dhf['is_four_component'])

            h5_kr = Path(tmp) / 'lih_krcasscf.h5'
            wfx_kr = Path(tmp) / 'lih_krcasscf.wfx'
            aimh5_format.write_aimh5(h5_kr, mc4, state=0)
            with h5py.File(h5_kr, 'r') as hf:
                self.assertEqual(int(hf['system/is_four_component'][()]), 1)
                self.assertIn('kramers_active_2rdm', hf['rdm'])
                self.assertEqual(int(hf['rdm/kramers_active_2rdm/n_active'][()]), 4)
                self.assertEqual(int(hf['rdm/kramers_active_2rdm/block_count'][()]), 2)
                self.assertEqual(int(hf['rdm/state_catalog'].attrs['record_count']), 2)
            aimh5_format.aimh5_to_wfx(h5_kr, wfx_kr)
            p_kr = wfx_format.read_wfx(wfx_kr)
            self.assertTrue(p_kr['is_four_component'])
            self.assertIsNotNone(p_kr['relativistic_spinor'].get('spinor_active_2rdms'))

    def test_4c_h2_zero_weight_root_survives_selected_state_roundtrip(self):
        mol = gto.M(atom='H 0 0 -0.7; H 0 0 0.7', unit='Bohr', basis='sto-3g', verbose=0)
        mf = scf.DHF(mol).run()
        mc = KRCASSCF(mf, 2, 2, nroots=2, weights=[1.0, 0.0]).run()

        with tempfile.TemporaryDirectory() as tmp:
            h5_path = Path(tmp) / 'h2_krcasscf.aimh5'
            wfx_path = Path(tmp) / 'h2_krcasscf.wfx'
            aimh5_format.write_aimh5(h5_path, mc, state=1)

            with h5py.File(h5_path, 'r') as hf:
                catalog = hf['rdm/state_catalog']
                self.assertEqual(int(catalog.attrs['record_count']), 2)
                state0 = catalog['state_00000000000000000000']
                state1 = catalog['state_00000000000000000001']
                self.assertEqual(int(state0['state_id'][()]), 0)
                self.assertEqual(int(state1['state_id'][()]), 1)
                self.assertEqual(float(state0['ensemble_weight'][()]), 1.0)
                self.assertEqual(float(state1['ensemble_weight'][()]), 0.0)
                self.assertEqual(int(state0['selected'][()]), 0)
                self.assertEqual(int(state1['selected'][()]), 1)
                self.assertEqual(int(hf['rdm/kramers_1rdm/block_count'][()]), 2)
                self.assertEqual(int(hf['rdm/kramers_active_2rdm/block_count'][()]), 2)
                gamma2 = hf['rdm/tensors/record_00000000000000000002']
                self.assertAlmostEqual(float(gamma2['trace_real'][()]), 2.0, places=10)
                self.assertAlmostEqual(float(gamma2['expected_trace_real'][()]), 2.0, places=10)
                self.assertEqual(int(gamma2['trace_verified'][()]), 1)

            aimh5_format.aimh5_to_wfx(h5_path, wfx_path)
            parsed = wfx_format.read_wfx(wfx_path)
            self.assertEqual(len(parsed['rdm_archive']['states']), 2)
            self.assertEqual([s['weight'] for s in parsed['rdm_archive']['states']], [1.0, 0.0])
            self.assertEqual([s['selected'] for s in parsed['rdm_archive']['states']], [False, True])
            pair_records = [r for r in parsed['rdm_archive']['tensors'] if r['rank'] == 2]
            self.assertEqual(len(pair_records), 2)
            self.assertAlmostEqual(pair_records[0]['trace'][0], 2.0, places=10)

    def test_multi_molecule_bundle_and_optional_aim_cli(self):
        mol_he = gto.M(atom='He 0 0 0', unit='Bohr', basis='sto-3g', verbose=0)
        mf_he = scf.RHF(mol_he).run()
        mol_h2 = gto.M(atom='H 0 0 0; H 0 0 1.4', unit='Bohr', basis='sto-3g', verbose=0)
        mf_h2 = scf.RHF(mol_h2).run()

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / 'project.aimh5'
            aimh5_format.write_aimh5(bundle, mf_he, mol_id='he', project_title='PySCF Bundle')
            aimh5_format.write_aimh5(bundle, mf_h2, mol_id='h2', project_title='PySCF Bundle')

            with h5py.File(bundle, 'r') as hf:
                self.assertIn('project', hf)
                self.assertIn('molecules', hf)
                self.assertIn('he', hf['molecules'])
                self.assertIn('h2', hf['molecules'])

            wfx_h2 = Path(tmp) / 'h2_from_bundle.wfx'
            aimh5_format.aimh5_to_wfx(f'{bundle}#h2', wfx_h2)
            p_h2 = wfx_format.read_wfx(wfx_h2)
            self.assertEqual(p_h2['n_nuclei'], 2)

            aim_bin = _find_aim_cli()
            if aim_bin is not None:
                # an exporter file has no /aim results yet: inspect it, verify the output of aim run
                subprocess.run([aim_bin, 'inspect', f'{bundle}#he'], check=True)
                subprocess.run([aim_bin, 'inspect', f'{bundle}#h2'], check=True)

                in_h5 = Path(tmp) / 'he_in.h5'
                out_h5 = Path(tmp) / 'he_out.h5'
                out_wfx = Path(tmp) / 'he_out.wfx'
                aimh5_format.write_aimh5(in_h5, mf_he)
                subprocess.run(
                    [
                        aim_bin, 'run',
                        '--in-h5', str(in_h5),
                        '--out-h5', str(out_h5),
                        '--out-wfx', str(out_wfx),
                        '--bie', 'auto',
                        '--ints', '1',
                        '--threads', '2',
                    ],
                    check=True,
                )
                subprocess.run([aim_bin, 'verify', str(out_h5)], check=True)
                subprocess.run([aim_bin, 'verify', str(out_wfx)], check=True)
                h5_res = aimh5_format.read_aimh5_results(out_h5)
                self.assertTrue(h5_res['has_topology'])
                self.assertTrue(h5_res['has_basins'])
                self.assertAlmostEqual(h5_res['basins']['sum_N'], 2.0, places=3)
                wfx_res = wfx_format.read_aim_results(out_wfx)
                self.assertIsNotNone(wfx_res['topology'])


    def test_virial_ratio_only_where_it_is_minus_v_over_t(self):
        mol = gto.M(atom='Li 0 0 0; H 0 0 3.015', unit='Bohr', basis='sto-3g', verbose=0)
        t_ao = mol.intor('int1e_kin')

        def expected(energy, dm):
            t = np.einsum('ij,ji', dm, t_ao)
            return (t - energy) / t

        def written(obj, tmp, name):
            h5_path = os.path.join(tmp, name + '.aimh5')
            aimh5_format.write_aimh5(h5_path, obj)
            with h5py.File(h5_path, 'r') as f:
                group = f if 'system' in f else next(iter(f.values()))
                h5_value = float(group['system']['virial_ratio'][()]) if 'virial_ratio' in group['system'] else None
            return h5_value

        mf = scf.RHF(mol).run(conv_tol=1e-12)
        ks = dft.RKS(mol, xc='pbe').run(conv_tol=1e-12)
        df = scf.RHF(mol).density_fit().run(conv_tol=1e-12)
        pt = mp.MP2(mf).run()
        solver = fci.FCI(mf)
        e_fci, ci = solver.kernel()
        dm_fci = mf.mo_coeff @ solver.make_rdm1(ci, mf.mo_coeff.shape[1], mol.nelectron) @ mf.mo_coeff.T
        x2c = scf.RHF(mol).x2c().run(conv_tol=1e-12)
        solver_x2c = fci.FCI(x2c)
        solver_x2c.kernel()
        field = scf.RHF(mol)
        h_field = field.get_hcore() + 0.01 * mol.intor('int1e_r')[2]
        field.get_hcore = lambda *args: h_field
        field.run(conv_tol=1e-12)
        with tempfile.TemporaryDirectory() as tmp:
            # the FCI solver keeps no orbitals: the writer takes them from an SCF of its own, so that case
            # is compared to the accuracy of two SCF convergences
            for name, obj, value in (
                ('rhf', mf, expected(mf.e_tot, mf.make_rdm1())),
                ('rks', ks, expected(ks.e_tot, ks.make_rdm1())),
                ('df', df, expected(df.e_tot, df.make_rdm1())),
                ('mp2', pt, expected(pt.e_tot, pt.make_rdm1(ao_repr=True))),
                ('fci', solver, expected(e_fci, dm_fci)),
                ('x2c', x2c, None),
                ('x2c_fci', solver_x2c, None),
                ('field', field, None),
            ):
                got = written(obj, tmp, name)
                if value is None:
                    self.assertIsNone(got, name)
                else:
                    self.assertAlmostEqual(got, value, delta=1e-5 if name == 'fci' else 1e-8, msg=name)

            # the WFX writer follows the same rule, and leaves no placeholder
            for name, obj, value in (('rhf', mf, expected(mf.e_tot, mf.make_rdm1())), ('x2c', x2c, None)):
                path = os.path.join(tmp, name + '_direct.wfx')
                wfx_format.write_wfx(path, obj)
                got = wfx_format.read_wfx(path)['virial_ratio']
                if value is None:
                    self.assertIsNone(got, name)
                    self.assertNotIn('<Virial Ratio', Path(path).read_text())
                else:
                    self.assertAlmostEqual(got, value, delta=1e-8, msg=name)

        iod = gto.M(atom='I 0 0 0; H 0 0 3.04', unit='Bohr', basis={'I': 'lanl2dz', 'H': 'sto-3g'},
                    ecp={'I': 'lanl2dz'}, verbose=0)
        ecp = scf.RHF(iod).run(conv_tol=1e-10)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'ecp.aimh5')
            aimh5_format.write_aimh5(path, ecp)
            with h5py.File(path, 'r') as f:
                group = f if 'system' in f else next(iter(f.values()))
                self.assertNotIn('virial_ratio', group['system'])


if __name__ == '__main__':
    unittest.main()
