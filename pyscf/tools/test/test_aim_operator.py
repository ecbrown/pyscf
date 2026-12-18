#!/usr/bin/env python
# Copyright (C) 2026 Eric C. Brown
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

'''
Native-operator record of the AIM exports (CONVENTIONS.md 4.4 item 5): integral
classes, small-small model, energy manifest, approximation and functional of an
SCF state, in the WFX and AIM-H5 writers and their readers.
'''

import os
import re
import shutil
import subprocess
import tempfile
import unittest
import warnings

import h5py
import numpy as np

from pyscf import gto, lib, scf, dft
from pyscf.mcscf.krgasscf import KRCASSCF
from pyscf.tools import aim_operator, aimh5_format, wfx_format

# Absent from every closed set of names the AIM audit evaluates itself
AUDITED = {'total', 'nuclear_repulsion', 'one_electron', 'two_electron', 'small_small_model'}


def _aim_cli():
    '''The aim command line of release 0.0.2 or later (AIM_BIN, then PATH), or None.'''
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


def _h2(basis='sto-3g', **kwargs):
    return gto.M(atom='H 0 0 -0.7; H 0 0 0.7', unit='Bohr', basis=basis, verbose=0, **kwargs)


def _dhf(mol, **flags):
    mf = scf.DHF(mol)
    mf.conv_tol = 1e-11
    for key, value in flags.items():
        setattr(mf, key, value)
    mf.kernel()
    assert mf.converged
    return mf


def _manifest(terms):
    return dict(terms['terms'])


def _read_h5_manifest(path):
    with h5py.File(path, 'r') as hf:
        sys_g = hf['system']
        rec = aim_operator.record_from_h5(sys_g, aimh5_format._decode_str)
        flags = dict(
            ham=(aimh5_format._decode_str(sys_g['relativistic_hamiltonian'][()])
                 if 'relativistic_hamiltonian' in sys_g else None),
            model=aimh5_format._decode_str(sys_g['model'][()]),
            pair_unavailable=int(sys_g['pair_density_unavailable'][()]),
            c_au=float(sys_g['c_au'][()]),
            energy=float(sys_g['energy_hartree'][()]),
        )
    return rec, flags


class KnownValues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mol = _h2()
        cls.dhf = _dhf(cls.mol)
        cls.tmp = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def path(self, name):
        return os.path.join(self.tmp.name, name)

    def _check_manifest_closes(self, mf, rec):
        terms = _manifest(rec['native_energy_terms'])
        self.assertEqual(rec['native_energy_terms']['state'], 'SCF')
        self.assertLessEqual(len(terms), aim_operator.MAX_NATIVE_TERMS)
        self.assertTrue(all(len(name) <= aim_operator.MAX_TERM_NAME_LEN for name in terms))
        self.assertAlmostEqual(terms['total'], mf.e_tot, places=12)
        parts = sum(v for k, v in terms.items() if k != 'total')
        self.assertAlmostEqual(parts, terms['total'], delta=1e-10)
        return terms

    def test_dhf_dirac_coulomb_record(self):
        mf = self.dhf
        rec = aim_operator.scf_operator_record(mf)
        self.assertEqual(rec['hamiltonian'], '4C-DC')
        self.assertEqual(rec['integral_classes'], (1, 1, 1, 0))
        self.assertEqual(rec['small_small_model'], 'NONE')
        self.assertIsNone(rec['small_small_model_energy'])
        self.assertIsNone(rec['small_component_charges'])
        self.assertIsNone(rec['two_electron_approximation'])
        terms = self._check_manifest_closes(mf, rec)
        self.assertEqual(set(terms), {'total', 'nuclear_repulsion', 'one_electron', 'two_electron'})
        self.assertAlmostEqual(terms['nuclear_repulsion'], mol_nuc(self.mol), places=12)

        h5_path = self.path('dc.aimh5')
        aimh5_format.write_aimh5(h5_path, mf)
        rec_h5, flags = _read_h5_manifest(h5_path)
        self.assertEqual(flags['ham'], '4C-DC')
        self.assertEqual(flags['pair_unavailable'], 0)  # a determinant: AIM derives its pair density
        self.assertEqual(rec_h5['integral_classes'], (1, 1, 1, 0))
        self.assertEqual(rec_h5['small_small_model'], 'NONE')
        self.assertEqual(_manifest(rec_h5['native_energy_terms']), terms)

        # state catalog: the SCF determinant is the selected, solved and converged state
        with h5py.File(h5_path, 'r') as hf:
            state = hf['rdm/state_catalog/state_00000000000000000000']
            self.assertEqual(int(state['selected'][()]), 1)
            self.assertEqual(int(state['solved'][()]), 1)
            self.assertEqual(int(state['converged'][()]), 1)
            self.assertAlmostEqual(float(state['energy_hartree'][()]), mf.e_tot, places=12)
            cover = hf['rdm/coverage']
            rank2 = [cover[k] for k in cover
                     if int(cover[k]['rank'][()]) == 2]
            self.assertEqual(len(rank2), 1)
            self.assertEqual(aimh5_format._decode_str(rank2[0]['status'][()]), 'NOT_EXPORTED')
            self.assertIn('determinant', aimh5_format._decode_str(rank2[0]['reason'][()]))

        # H5 -> WFX -> read: the same record, and the field block of a field-free state
        wfx_path = self.path('dc.wfx')
        aimh5_format.aimh5_to_wfx(h5_path, wfx_path)
        data = wfx_format.read_wfx(wfx_path)
        rec_wfx = data['operator_record']
        self.assertEqual(rec_wfx['integral_classes'], (1, 1, 1, 0))
        self.assertEqual(rec_wfx['small_small_model'], 'NONE')
        self.assertEqual(data['relativistic_spinor']['hamiltonian'], '4C-DC')
        self.assertEqual(_manifest(rec_wfx['native_energy_terms']), terms)
        with open(wfx_path, encoding='utf-8') as fh:
            text = fh.read()
        self.assertIn('<AIM Native Energy Terms>', text)
        block = text.split('<External Electromagnetic Fields>')[1].split('</External')[0]
        self.assertEqual(len(block.split()), 6)

        # WFX -> H5 keeps the record
        h5_back = self.path('dc_back.aimh5')
        aimh5_format.wfx_to_aimh5(wfx_path, h5_back)
        rec_back, _ = _read_h5_manifest(h5_back)
        self.assertEqual(rec_back['integral_classes'], (1, 1, 1, 0))
        self.assertEqual(_manifest(rec_back['native_energy_terms']), terms)

    def test_dhf_gaunt_and_breit(self):
        mf_g = _dhf(self.mol, with_gaunt=True)
        rec_g = aim_operator.scf_operator_record(mf_g)
        self.assertEqual(rec_g['hamiltonian'], '4C-DCG')
        self.assertEqual(rec_g['integral_classes'], (1, 1, 1, 1))
        self._check_manifest_closes(mf_g, rec_g)

        mf_b = _dhf(self.mol, with_breit=True)
        rec_b = aim_operator.scf_operator_record(mf_b)
        self.assertEqual(rec_b['hamiltonian'], '4C-DCB')
        # the record has no flag for the gauge term of Breit: nothing is claimed
        self.assertIsNone(rec_b['integral_classes'])
        self.assertEqual(rec_b['small_small_model'], 'NONE')  # a fact of the energy, kept for Breit too
        self.assertTrue(rec_b['notes'])
        self._check_manifest_closes(mf_b, rec_b)
        h5_path = self.path('dcb.aimh5')
        aimh5_format.write_aimh5(h5_path, mf_b)
        rec_h5, flags = _read_h5_manifest(h5_path)
        self.assertEqual(flags['ham'], '4C-DCB')
        self.assertIsNone(rec_h5['integral_classes'])
        # the Gaunt term changes the energy of Dirac-Coulomb (the gauge term of Breit vanishes for
        # two s functions: its energy equals the Gaunt one here)
        self.assertGreater(abs(mf_g.e_tot - self.dhf.e_tot), 1e-9)

    def test_dhf_without_ssss_visscher_and_none(self):
        mf = _dhf(self.mol, with_ssss=False)
        rec = aim_operator.scf_operator_record(mf)
        # not the Dirac-Coulomb operator: not labelled as such, still a 4C label
        self.assertEqual(rec['hamiltonian'], '4C-DC-NOSSSS')
        self.assertTrue(rec['hamiltonian'].startswith('4C'))
        self.assertEqual(rec['integral_classes'], (1, 1, 0, 0))
        self.assertEqual(rec['small_small_model'], 'LVCORR_MULLIKEN')
        q = rec['small_component_charges']
        self.assertEqual(q.shape, (2,))
        e_ss = gto.classical_coulomb_energy(self.mol, q)
        self.assertAlmostEqual(rec['small_small_model_energy'], e_ss, places=12)
        self.assertAlmostEqual(rec['small_small_model_energy'], mf.scf_summary['e_coul_ss'], places=12)
        self.assertGreater(e_ss, 0.0)
        terms = self._check_manifest_closes(mf, rec)
        self.assertAlmostEqual(terms['small_small_model'], mf.scf_summary['e_coul_ss'], places=12)
        # e2 holds the correction; the manifest splits it out of two_electron
        self.assertAlmostEqual(terms['two_electron'] + terms['small_small_model'],
                               mf.scf_summary['e2'], places=12)

        h5_path = self.path('nossss.aimh5')
        aimh5_format.write_aimh5(h5_path, mf)
        rec_h5, flags = _read_h5_manifest(h5_path)
        self.assertEqual(flags['ham'], '4C-DC-NOSSSS')
        self.assertEqual(rec_h5['small_small_model'], 'LVCORR_MULLIKEN')
        np.testing.assert_allclose(rec_h5['small_component_charges'], q, atol=0, rtol=0)
        wfx_path = self.path('nossss.wfx')
        aimh5_format.aimh5_to_wfx(h5_path, wfx_path)
        data = wfx_format.read_wfx(wfx_path)
        self.assertEqual(data['relativistic_spinor']['hamiltonian'], '4C-DC-NOSSSS')
        np.testing.assert_allclose(data['operator_record']['small_component_charges'], q, atol=1e-15)

        # no correction: PySCF adds nothing, the model is NONE
        mf_none = _dhf(self.mol, with_ssss=False, ssss_approx='None')
        rec_none = aim_operator.scf_operator_record(mf_none)
        self.assertEqual(rec_none['small_small_model'], 'NONE')
        self.assertEqual(rec_none['integral_classes'], (1, 1, 0, 0))
        self.assertNotIn('small_small_model', _manifest(rec_none['native_energy_terms']))
        self.assertAlmostEqual(mf_none.e_tot, mf.e_tot - mf.scf_summary['e_coul_ss'], delta=1e-8)

    def test_inconsistent_ssss_flag_is_refused(self):
        mf = _dhf(self.mol)
        mf.with_ssss = False  # changed after the SCF: the Fock matrix had (SS|SS)
        with self.assertRaisesRegex(aim_operator.OperatorRecordError, 'with_ssss'):
            aim_operator.scf_operator_record(mf)
        with self.assertRaises(aim_operator.OperatorRecordError):
            aimh5_format.write_aimh5(self.path('refused.aimh5'), mf)

    def test_dks_is_not_labelled_as_hartree_fock(self):
        mol = gto.M(atom='He 0 0 0', unit='Bohr', basis='6-31g', verbose=0)
        ks = dft.DKS(mol, xc='pbe')
        ks.conv_tol = 1e-10
        ks.kernel()
        self.assertTrue(ks.converged)
        rec = aim_operator.scf_operator_record(ks)
        self.assertEqual(rec['hamiltonian'], '4C-DC-KS')
        self.assertEqual(rec['xc_functional'], 'pbe')
        terms = self._check_manifest_closes(ks, rec)
        self.assertIn('exchange_correlation', terms)
        h5_path = self.path('dks.aimh5')
        aimh5_format.write_aimh5(h5_path, ks)
        rec_h5, flags = _read_h5_manifest(h5_path)
        self.assertTrue(flags['model'].endswith('DKS'))
        self.assertNotIn('DHF', flags['model'])
        self.assertEqual(flags['pair_unavailable'], 1)
        self.assertEqual(rec_h5['xc_functional'], 'pbe')
        wfx_path = self.path('dks.wfx')
        aimh5_format.aimh5_to_wfx(h5_path, wfx_path)
        with open(wfx_path, encoding='utf-8') as fh:
            text = fh.read()
        self.assertIn('<AIM Exchange-Correlation Functional>', text)
        self.assertIn('<AIM Pair Density Unavailable>', text)

    def test_light_speed_is_the_one_of_the_scf(self):
        with lib.light_speed(30.0):
            mf = _dhf(self.mol)
        self.assertNotAlmostEqual(lib.param.LIGHT_SPEED, 30.0)  # restored after the block
        rec = aim_operator.scf_operator_record(mf)
        self.assertEqual(rec['c_light'], 30.0)
        h5_path = self.path('c30.aimh5')
        aimh5_format.write_aimh5(h5_path, mf)
        _, flags = _read_h5_manifest(h5_path)
        self.assertEqual(flags['c_au'], 30.0)
        wfx_path = self.path('c30.wfx')
        aimh5_format.aimh5_to_wfx(h5_path, wfx_path)
        self.assertEqual(wfx_format.read_wfx(wfx_path)['relativistic_spinor']['c_light'], 30.0)

    def test_nuclear_model_is_written(self):
        mol = gto.M(atom='He 0 0 0', unit='Bohr', basis='6-31g', verbose=0, nucmod='G')
        mf = _dhf(mol)
        rec = aim_operator.scf_operator_record(mf)
        self.assertEqual(rec['nuclear_model'][0], 'GAUSSIAN')
        h5_path = self.path('gnuc.aimh5')
        aimh5_format.write_aimh5(h5_path, mf)
        wfx_path = self.path('gnuc.wfx')
        aimh5_format.aimh5_to_wfx(h5_path, wfx_path)
        with open(wfx_path, encoding='utf-8') as fh:
            text = fh.read()
        self.assertIn('GAUSSIAN', text.split('<Nuclear Charge Distribution>')[1].split('</Nuclear')[0])
        self.assertIn('<Nuclear Gaussian Exponents>', text)
        # a scalar WFX of a Gaussian nucleus says so, a point nucleus writes nothing
        mf_s = scf.RHF(mol).run()
        wfx_scalar = self.path('gnuc_scalar.wfx')
        wfx_format.write_wfx(wfx_scalar, mol, mf_s.mo_coeff, mo_occ=mf_s.mo_occ, energy_tot=mf_s.e_tot)
        with open(wfx_scalar, encoding='utf-8') as fh:
            self.assertIn('GAUSSIAN', fh.read())
        wfx_point = self.path('point_scalar.wfx')
        mol_p = gto.M(atom='He 0 0 0', unit='Bohr', basis='6-31g', verbose=0)
        mf_p = scf.RHF(mol_p).run()
        wfx_format.write_wfx(wfx_point, mol_p, mf_p.mo_coeff, mo_occ=mf_p.mo_occ, energy_tot=mf_p.e_tot)
        with open(wfx_point, encoding='utf-8') as fh:
            self.assertNotIn('Nuclear Charge Distribution', fh.read())

    def test_breit_without_ssss_keeps_the_small_small_model(self):
        mf = _dhf(self.mol, with_breit=True, with_ssss=False)
        rec = aim_operator.scf_operator_record(mf)
        self.assertEqual(rec['hamiltonian'], '4C-DCB-NOSSSS')
        self.assertIsNone(rec['integral_classes'])  # no flag for the gauge term
        self.assertEqual(rec['small_small_model'], 'LVCORR_MULLIKEN')
        self.assertAlmostEqual(rec['small_small_model_energy'], mf.scf_summary['e_coul_ss'], places=12)
        terms = self._check_manifest_closes(mf, rec)
        self.assertAlmostEqual(terms['small_small_model'], mf.scf_summary['e_coul_ss'], places=12)

    def test_smeared_scf_has_no_determinant_pair_density(self):
        mol = _h2(basis='6-31g')
        mf = scf.addons.smearing_(scf.RHF(mol), sigma=0.01, method='fermi')
        mf.kernel()
        rec = aim_operator.scf_operator_record(mf)
        self.assertTrue(rec['notes'])
        self._check_manifest_closes(mf, rec)
        h5_path = self.path('smeared.aimh5')
        aimh5_format.write_aimh5(h5_path, mf)
        with h5py.File(h5_path, 'r') as hf:
            self.assertEqual(int(hf['system/pair_density_unavailable'][()]), 1)

    def test_scalar_gaussian_nucleus_survives_the_object_route(self):
        mol = gto.M(atom='He 0 0 0', unit='Bohr', basis='6-31g', verbose=0, nucmod='G')
        mf = scf.RHF(mol).run()
        wfx_path = self.path('gnuc_object.wfx')
        wfx_format.write_wfx(wfx_path, mf)
        with open(wfx_path, encoding='utf-8') as fh:
            text = fh.read()
        self.assertIn('GAUSSIAN', text.split('<Nuclear Charge Distribution>')[1].split('</Nuclear')[0])
        self.assertIn('<Nuclear Gaussian Exponents>', text)
        # and back to AIM-H5
        h5_path = self.path('gnuc_object_back.aimh5')
        aimh5_format.wfx_to_aimh5(wfx_path, h5_path)
        with h5py.File(h5_path, 'r') as hf:
            self.assertEqual(aimh5_format._decode_str(hf['geometry/nuclear_charge_model'][()]), 'GAUSSIAN')

    def test_scalar_manifest_df_dispersion_and_ecp(self):
        mol = _h2(basis='6-31g')
        mf = scf.RHF(mol).run()
        rec = aim_operator.scf_operator_record(mf)
        terms = self._check_manifest_closes(mf, rec)
        self.assertEqual(set(terms), {'total', 'nuclear_repulsion', 'one_electron', 'two_electron'})
        self.assertIsNone(rec['two_electron_approximation'])

        mf_df = scf.RHF(mol).density_fit(auxbasis='def2-universal-jkfit').run()
        rec_df = aim_operator.scf_operator_record(mf_df)
        self.assertEqual(rec_df['two_electron_approximation'],
                         {'method': 'DF', 'aux_basis': 'def2-universal-jkfit', 'robust': 0})
        self._check_manifest_closes(mf_df, rec_df)
        h5_path = self.path('df.aimh5')
        aimh5_format.write_aimh5(h5_path, mf_df)
        rec_h5, _ = _read_h5_manifest(h5_path)
        self.assertEqual(rec_h5['two_electron_approximation']['method'], 'DF')
        self.assertEqual(rec_h5['two_electron_approximation']['aux_basis'], 'def2-universal-jkfit')
        wfx_path = self.path('df.wfx')
        wfx_format.write_wfx(wfx_path, mol, mf_df.mo_coeff, mo_occ=mf_df.mo_occ, energy_tot=mf_df.e_tot,
                             operator_record=rec_df)
        data = wfx_format.read_wfx(wfx_path)
        self.assertEqual(data['operator_record']['two_electron_approximation']['aux_basis'],
                         'def2-universal-jkfit')

        # automatic auxiliary basis: a digest label, not a name
        mf_auto = scf.RHF(mol).density_fit().run()
        label = aim_operator.scf_operator_record(mf_auto)['two_electron_approximation']['aux_basis']
        self.assertNotIn(' ', label)
        self.assertTrue(label)

        # ECP energy is split out of the one-electron term
        mol_ecp = gto.M(atom='Na 0 0 0; H 0 0 3.6', unit='Bohr', basis={'Na': 'lanl2dz', 'H': 'sto-3g'},
                        ecp={'Na': 'lanl2dz'}, verbose=0)
        mf_ecp = scf.RHF(mol_ecp).run()
        terms_ecp = self._check_manifest_closes(mf_ecp, aim_operator.scf_operator_record(mf_ecp))
        self.assertIn('ecp', terms_ecp)
        self.assertLess(abs(terms_ecp['ecp']), abs(terms_ecp['total']))

    def test_scalar_dispersion_and_solvent_terms_are_named(self):
        mol = gto.M(atom='O 0 0 0; H 0.757 0.586 0; H -0.757 0.586 0', basis='sto-3g', verbose=0)
        mf_sol = scf.RHF(mol).DDCOSMO().run()
        rec = aim_operator.scf_operator_record(mf_sol)
        terms = self._check_manifest_closes(mf_sol, rec)
        self.assertIn('solvent', terms)
        self.assertNotEqual(terms['solvent'], 0.0)
        try:
            mf_d3 = scf.RHF(mol)
            mf_d3.disp = 'd3bj'
            mf_d3.run()
        except Exception:  # the dispersion library is optional
            return
        terms_d3 = self._check_manifest_closes(mf_d3, aim_operator.scf_operator_record(mf_d3))
        self.assertIn('dispersion', terms_d3)

    def test_ks_functional_and_hybrid_terms(self):
        mol = _h2(basis='6-31g')
        mf = dft.RKS(mol, xc='b3lyp').run()
        rec = aim_operator.scf_operator_record(mf)
        self.assertEqual(rec['xc_functional'], 'b3lyp')
        terms = self._check_manifest_closes(mf, rec)
        self.assertIn('exchange_correlation', terms)
        h5_path = self.path('rks.aimh5')
        aimh5_format.write_aimh5(h5_path, mf)
        with h5py.File(h5_path, 'r') as hf:
            self.assertEqual(int(hf['system/pair_density_unavailable'][()]), 1)
            self.assertEqual(aimh5_format._decode_str(hf['system/xc_functional'][()]), 'b3lyp')

    def test_rohf_state_identity_is_selected_and_converged(self):
        mol = gto.M(atom='Li 0 0 0; H 0 0 3.0', unit='Bohr', basis='sto-3g', charge=1, spin=1, verbose=0)
        mf = scf.ROHF(mol).run()
        h5_path = self.path('rohf.aimh5')
        aimh5_format.write_aimh5(h5_path, mf)
        with h5py.File(h5_path, 'r') as hf:
            state = hf['rdm/state_catalog/state_00000000000000000000']
            self.assertEqual(int(state['selected'][()]), 1)
            self.assertEqual(int(state['solved'][()]), 1)
            self.assertEqual(int(state['converged'][()]), 1)
            self.assertAlmostEqual(float(state['energy_hartree'][()]), mf.e_tot, places=12)
        rec_h5, _ = _read_h5_manifest(h5_path)
        terms = self._check_manifest_closes(mf, {'native_energy_terms': rec_h5['native_energy_terms']})
        self.assertEqual(set(terms), {'total', 'nuclear_repulsion', 'one_electron', 'two_electron'})

    def test_single_root_fci_state_is_selected(self):
        from pyscf import fci
        mol = _h2(basis='6-31g')
        mf = scf.RHF(mol).run()
        cisolver = fci.FCI(mf)
        cisolver.kernel()
        h5_path = self.path('fci.aimh5')
        aimh5_format.write_aimh5(h5_path, cisolver)
        with h5py.File(h5_path, 'r') as hf:
            state = hf['rdm/state_catalog/state_00000000000000000000']
            self.assertEqual(int(state['selected'][()]), 1)
            self.assertEqual(int(state['converged'][()]), 1)

    def _catalog_links(self, h5_path):
        links = []
        with h5py.File(h5_path, 'r') as hf:
            cat = hf['rdm/state_catalog']
            for name in sorted(cat):
                state = cat[name]
                sid = int(state['state_id'][()])
                selected = int(state['selected'][()])
                glinks = state['links']
                for lname in sorted(glinks):
                    link = glinks[lname]
                    links.append((sid, selected, int(link['rank'][()]),
                                  aimh5_format._decode_str(link['storage'][()]),
                                  aimh5_format._decode_str(link['density_kind'][()])))
        return links

    def test_selected_state_has_one_source_of_its_one_particle_density(self):
        from pyscf import fci, mcscf
        mol = _h2(basis='6-31g')
        mf = scf.RHF(mol).run()
        solver = fci.FCI(mf)
        solver.kernel()
        h5_path = self.path('fci_links.aimh5')
        aimh5_format.write_aimh5(h5_path, (solver, mf), state=0)
        rank1 = [lk for lk in self._catalog_links(h5_path) if lk[1] == 1 and lk[2] == 1]
        self.assertEqual([lk[3] for lk in rank1], ['RDM_BLOCK'])
        # a determinant has no 1-RDM block: its primary orbitals are the source
        h5_dhf = self.path('dhf_links.aimh5')
        aimh5_format.write_aimh5(h5_dhf, self.dhf)
        rank1 = [lk for lk in self._catalog_links(h5_dhf) if lk[1] == 1 and lk[2] == 1]
        self.assertEqual(len([lk for lk in rank1 if lk[3] == 'RDM_BLOCK']), 1)
        # native roots are resolved only with a symmetry sector (C1: A)
        mc = mcscf.CASSCF(mf, 2, 2).state_average_([0.5, 0.5]).run()
        h5_sa = self.path('sa_roots.aimh5')
        aimh5_format.write_aimh5(h5_sa, mc, state=1)
        with h5py.File(h5_sa, 'r') as hf:
            for name in hf['rdm/state_catalog']:
                state = hf['rdm/state_catalog'][name]
                self.assertEqual(int(state['root_resolved'][()]), 1)
                self.assertEqual(aimh5_format._decode_str(state['symmetry'][()]), 'A')
            self.assertEqual([int(hf['rdm/state_catalog'][n]['selected'][()])
                              for n in sorted(hf['rdm/state_catalog'])], [0, 1])
            np.testing.assert_allclose(hf['rdm/state_ensemble/weight'][:], [0.5, 0.5], atol=0.0)

    def test_exports_load_in_aim(self):
        '''Every export of a state kind is read by the aim of release 0.0.2 (state catalog, tensors
        and links are validated there, and a defect of them is a refusal to load).'''
        aim_bin = _aim_cli()
        if aim_bin is None:
            self.skipTest('no aim of release 0.0.2 or later (AIM_BIN, PATH)')
        from pyscf import fci, mcscf
        mol = _h2(basis='6-31g')
        mf = scf.RHF(mol).run()
        solver = fci.FCI(mf)
        solver.kernel()
        mol_r = gto.M(atom='H 0 0 -1.8; H 0 0 0; H 0 0 1.8', unit='Bohr', basis='sto-3g', spin=1, verbose=0)
        kr = KRCASSCF(self.dhf, 2, 2, nroots=2, weights=[1.0, 0.0])
        kr.kernel()
        mc = mcscf.CASSCF(mf, 2, 2).state_average_([0.5, 0.5]).run()
        cases = {
            'rhf': (mf, {}), 'rohf': (scf.ROHF(mol_r).run(), {}), 'uhf': (scf.UHF(mol_r).run(), {}),
            'fci': ((solver, mf), {'state': 0}), 'sa_root1': (mc, {'state': 1}), 'sa_avg': (mc, {}),
            'dhf': (self.dhf, {}), 'kr_root1': (kr, {'state': 1}),
        }
        for name, (obj, kwargs) in cases.items():
            h5_path = self.path(f'load_{name}.aimh5')
            wfx_path = self.path(f'load_{name}.wfx')
            aimh5_format.write_aimh5(h5_path, obj, **kwargs)
            aimh5_format.aimh5_to_wfx(h5_path, wfx_path)
            for path in (h5_path, wfx_path):
                done = subprocess.run([aim_bin, 'inspect', path], capture_output=True, text=True, timeout=300)
                self.assertEqual(done.returncode, 0, f'{name} {os.path.basename(path)}: {done.stdout}{done.stderr}')
                self.assertNotIn('ERROR', done.stdout + done.stderr)
        # the direct KRGASSCF WFX writer too (transition tensors with verified traces)
        direct = self.path('kr_direct.wfx')
        wfx_format.export_krgasscf_wfx(direct, kr, state=1)
        done = subprocess.run([aim_bin, 'inspect', direct], capture_output=True, text=True, timeout=300)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        data = wfx_format.read_wfx(direct)
        for tensor in data['rdm_archive']['tensors']:
            self.assertNotIn('<', str(tensor['label']))
            if tensor['density_kind'] == 'TRANSITION':
                self.assertTrue(tensor['trace_verified'])

    def test_write_wfx_accepts_state_and_title_of_an_object(self):
        mol = _h2(basis='6-31g')
        mf = scf.RHF(mol).run()
        wfx_path = self.path('object.wfx')
        wfx_format.write_wfx(wfx_path, mf, state=None, title='an object title')
        data = wfx_format.read_wfx(wfx_path)
        self.assertEqual(data['title'], 'an object title')
        self.assertAlmostEqual(data['energy_tot'], mf.e_tot, places=10)
        self.assertEqual(_manifest(data['operator_record']['native_energy_terms'])['total'], mf.e_tot)
        with self.assertRaises(TypeError):
            wfx_format.write_wfx(wfx_path, mf, mo_coeff=mf.mo_coeff)
        with self.assertRaises(TypeError):
            wfx_format.write_wfx(wfx_path, mol)  # a molecule needs its orbitals

    def test_field_gradient_has_no_place_in_the_field_block(self):
        mol = _h2()
        mf = scf.RHF(mol).run()
        with self.assertRaisesRegex(ValueError, 'field gradient'):
            wfx_format.write_wfx(self.path('efg.wfx'), mol, mf.mo_coeff, mo_occ=mf.mo_occ,
                                 energy_tot=mf.e_tot, ext_fields={'EFG': [0.1, 0, 0, 0, 0, 0]})

    def test_krcasscf_record_follows_its_reference(self):
        mf = self.dhf
        mc = KRCASSCF(mf, 2, 2, nroots=2, weights=[1.0, 0.0])
        mc.kernel()
        rec = aim_operator.krgasscf_operator_record(mc)
        self.assertEqual(rec['hamiltonian'], '4C-DC')
        self.assertEqual(rec['integral_classes'], (1, 1, 1, 0))
        self.assertEqual(rec['small_small_model'], 'NONE')
        self.assertIsNone(rec['native_energy_terms'])
        self.assertEqual(mc.hamiltonian_label, '4C-DC')
        h5_path = self.path('kr.aimh5')
        aimh5_format.write_aimh5(h5_path, mc, state=1)
        rec_h5, flags = _read_h5_manifest(h5_path)
        self.assertEqual(rec_h5['integral_classes'], (1, 1, 1, 0))
        self.assertEqual(flags['pair_unavailable'], 0)  # every spinor is active
        with h5py.File(h5_path, 'r') as hf:
            cat = hf['rdm/state_catalog']
            selected = [int(cat[k]['selected'][()]) for k in sorted(cat)]
        self.assertEqual(selected, [0, 1])
        # no state: the ensemble average, nothing selected, and no NameError
        h5_avg = self.path('kr_avg.aimh5')
        aimh5_format.write_aimh5(h5_avg, mc)
        with h5py.File(h5_avg, 'r') as hf:
            cat = hf['rdm/state_catalog']
            self.assertEqual([int(cat[k]['selected'][()]) for k in sorted(cat)], [0, 0])

        # the WFX exporter selects the requested root, not always the first
        wfx_path = self.path('kr.wfx')
        wfx_format.export_krgasscf_wfx(wfx_path, mc, state=1)
        data = wfx_format.read_wfx(wfx_path)
        sel = [s['selected'] for s in data['rdm_archive']['states']]
        self.assertEqual(sel, [False, True])
        self.assertAlmostEqual(data['energy_tot'], float(mc.e_states[1]), places=10)
        self.assertEqual(data['operator_record']['integral_classes'], (1, 1, 1, 0))
        with self.assertRaises(IndexError):
            wfx_format.export_krgasscf_wfx(None, mc, state=2)

    def test_krcasscf_without_ssss_is_not_labelled_dirac_coulomb(self):
        mf = _dhf(self.mol, with_ssss=False)
        mc = KRCASSCF(mf, 2, 2)
        mc.kernel()
        rec = aim_operator.krgasscf_operator_record(mc)
        self.assertEqual(rec['hamiltonian'], '4C-DC-NOSSSS')
        self.assertEqual(rec['integral_classes'], (1, 1, 0, 0))
        # its CI energy has no (SS|SS) and no Visscher term
        self.assertEqual(rec['small_small_model'], 'NONE')


def mol_nuc(mol):
    return float(mol.energy_nuc())


if __name__ == '__main__':
    print('Full Tests for the AIM native-operator record')
    unittest.main()
