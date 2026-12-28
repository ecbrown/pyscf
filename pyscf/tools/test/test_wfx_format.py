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
import tempfile
import numpy as np
import pytest

from pyscf import gto, scf, dft
from pyscf.tools import wfx_format


LIH_ATOM_BOHR = [
    ['Li', (0.000000000000, 0.000000000000, 0.000000000000)],
    ['H',  (0.000000000000, 0.000000000000, 3.015000000000)],
]

H2CO_ATOM_BOHR = [
    ['C', (0.000000000000,  0.000000000000,  0.000000000000)],
    ['O', (0.000000000000,  0.000000000000,  2.273000000000)],
    ['H', (0.000000000000,  1.774000000000, -1.112000000000)],
    ['H', (0.000000000000, -1.774000000000, -1.112000000000)],
]

H2O_ATOM_BOHR = [
    ['O', (0.000000000000,  0.000000000000,  0.000000000000)],
    ['H', (0.000000000000,  1.430428000000,  1.107157000000)],
    ['H', (0.000000000000, -1.430428000000,  1.107157000000)],
]


def _extract_si(si_list, bra, ket, op_name):
    for item in si_list:
        if item['bra'] == bra and item['ket'] == ket and item['operator'] == op_name:
            return item
    raise KeyError(f'Missing SI element ({bra}, {ket}, {op_name})')


@pytest.mark.parametrize('cart', [False, True])
def test_spherical_and_cartesian_spdfg_unfolding_and_density_jet(cart, tmp_path):
    # cc-pVQZ on O + cc-pVTZ on H exercises S, P, D, F, and G shells plus general contractions!
    mol = gto.M(
        atom=H2O_ATOM_BOHR,
        unit='Bohr',
        basis={'O': 'cc-pvqz', 'H': 'cc-pvtz'},
        cart=cart,
        verbose=0,
    )
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-13
    e_rhf = mf.kernel()
    # Polish virtual MO S-orthonormality on un-normalized Cartesian G-shell basis to < 1e-15
    s_ao = mol.intor('int1e_ovlp')
    s_mo = mf.mo_coeff.T @ s_ao @ mf.mo_coeff
    mf.mo_coeff = mf.mo_coeff @ (1.5 * np.eye(s_mo.shape[0]) - 0.5 * s_mo)

    wfx_path = str(tmp_path / f'h2o_spdfg_cart_{int(cart)}.wfx')
    wfx_format.write_wfx(
        wfx_path,
        mol,
        mf.mo_coeff,
        mo_occ=mf.mo_occ,
        mo_energy=mf.mo_energy,
        energy_tot=e_rhf,
        title=f'H2O SPDFG cart={cart}',
        model='RHF',
    )

    data = wfx_format.read_wfx(wfx_path)
    assert wfx_format.AIM_WFX_VERSION == 'AIM-WFX-3.0'
    assert data['aim_wfx_version'] == 'AIM-WFX-3.0'
    assert data['pair_density_unavailable'] is False
    assert data['aim_results'] is None
    ortho = wfx_format.verify_wfx_orthonormality(data, atol=1e-12, raise_on_error=True)
    assert ortho['passed']
    assert ortho['max_abs_err_ext'] < 1e-12
    assert ortho['max_abs_err_core'] < 1e-12

    # Confirm S(1), P(2..4), D(5..10), F(11..20), and G(21..35) primitive codes are present
    present_types = set(int(t) for t in data['prim_types'])
    assert {1, 2, 5, 11, 21}.issubset(present_types)

    # Compare rho(r), grad_rho(r), and lap_rho(r) against dft.numint.eval_ao / eval_rho to < 1e-12
    rng = np.random.default_rng(42)
    coords = rng.uniform(-1.8, 1.8, size=(25, 3))
    coords = np.vstack([coords, mol.atom_coords()])

    rho_wfx, grad_wfx, lap_wfx = wfx_format.evaluate_wfx_density_jet(data, coords)
    ao_val = dft.numint.eval_ao(mol, coords, deriv=2)
    dm_ao = mf.make_rdm1()
    # xctype='MGGA' returns [rho, dx, dy, dz, lapl, tau] (6, N_pts) in PySCF when with_lapl=True
    mgga_ref = dft.numint.eval_rho(mol, ao_val, dm_ao, xctype='MGGA', with_lapl=True)
    rho_ref = mgga_ref[0]
    grad_ref = mgga_ref[1:4].T
    lap_ref = mgga_ref[4]

    assert np.max(np.abs(rho_wfx - rho_ref)) < 1e-12
    assert np.max(np.abs(grad_wfx - grad_ref)) < 1e-11
    assert np.max(np.abs(lap_wfx[:25] - lap_ref[:25])) < 1e-12
    assert np.allclose(lap_wfx, lap_ref, rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize('basis', ['sto-3g', 'cc-pvdz'])
def test_lih_r3015_multispin_sacasscf_zvec_soc_and_stark(basis, tmp_path):
    mol = gto.M(atom=LIH_ATOM_BOHR, unit='Bohr', basis=basis, verbose=0)
    wfx_zero = str(tmp_path / f'lih_{basis}_ez0.wfx')
    res0 = wfx_format.run_multispin_sacasscf_and_export_wfx(
        wfx_zero,
        mol,
        ncas=5,
        nelecas=2,
        n_singlets=5,
        n_triplets=3,
        weight_mode='per_root',
        ext_fields={'E': [0.0, 0.0, 0.0]},
    )

    assert res0['orthonormality']['passed']
    assert res0['orthonormality']['max_abs_err_ext'] < 1e-12

    # Finite-difference check on external electric field Ez:
    # H(Ez) = H(0) + Ez * (sum_i z_i - sum_A Z_A Z_A_z) = H(0) - Ez * mu_z
    # => mu_z^{relaxed}(I) == -dE(I) / dEz!
    h_fd = 1.0e-4
    mo0 = res0['mc'].mo_coeff
    e_fd = {}
    for step in (-2, -1, 1, 2):
        mol_s = gto.M(atom=LIH_ATOM_BOHR, unit='Bohr', basis=basis, verbose=0)
        rs = wfx_format.run_multispin_sacasscf_and_export_wfx(
            None,
            mol_s,
            ncas=5,
            nelecas=2,
            n_singlets=5,
            n_triplets=3,
            weight_mode='per_root',
            ext_fields={'E': [0.0, 0.0, step * h_fd]},
            mo_init=mo0,
            compute_zvec=False,
            compute_soc=False,
        )
        e_fd[step] = rs['e_states']

    # 4-point central difference -dE/dEz
    mu_z_fd = -(
        -e_fd[2] + 8.0 * e_fd[1] - 8.0 * e_fd[-1] + e_fd[-2]
    ) / (12.0 * h_fd)

    parsed0 = wfx_format.read_wfx(wfx_zero)
    assert parsed0['pga_wfx_version'] == 'PGA-WFX-2.0'
    assert parsed0['generator'] == 'PYSCF'
    assert len(parsed0['state_ensemble']) == 8
    assert len(parsed0['active_2rdms']['states']) == 8

    # Check S1 Z-vector relaxed dipole (and all 8 roots!) against FD to < 1e-7
    dip_s1_zvec = _extract_si(parsed0['si_matrix_elements'], 1, 1, 'DIPLEN_ZVEC')['xyz'][2]
    assert abs(dip_s1_zvec - mu_z_fd[0]) < 1e-7
    for ist in range(8):
        dip_i_zvec = _extract_si(parsed0['si_matrix_elements'], ist + 1, ist + 1, 'DIPLEN_ZVEC')['xyz'][2]
        assert abs(dip_i_zvec - mu_z_fd[ist]) < 2e-7

    # Check nonzero <S1 | mu | S2> transition dipole
    dip_s1_s2 = _extract_si(parsed0['si_matrix_elements'], 1, 2, 'DIPLEN')
    assert dip_s1_s2['frobenius_norm'] > 0.5

    # Check nonzero <S_i | H_SO | T_j> spin-orbit Frobenius norms (both 1e and SOMF)
    so_1e_norms = [
        it['frobenius_norm']
        for it in parsed0['si_matrix_elements']
        if it['operator'] == 'SPNORB_1E' and it['bra'] <= 5 and it['ket'] >= 6
    ]
    so_eff_norms = [
        it['frobenius_norm']
        for it in parsed0['si_matrix_elements']
        if it['operator'] == 'SPNORB_EFF' and it['bra'] <= 5 and it['ket'] >= 6
    ]
    assert max(so_1e_norms) > 5e-7
    assert max(so_eff_norms) > 1e-7
    # 2e screening reduces Li 1s^2 nuclear SOC relative to bare Z=3 1e SOC
    assert max(so_eff_norms) < max(so_1e_norms)

    # Check 14-state Spin-Orbit Hamiltonian dimensions & Hermiticity
    H_so = res0['si_results']['H_so_eff']
    assert H_so.shape == (14, 14)
    assert np.max(np.abs(H_so - H_so.conj().T)) < 1e-15

    # Run Stark field Ez = 0.005 au and verify round-trip + perturbations count
    wfx_ez = str(tmp_path / f'lih_{basis}_ez0005.wfx')
    mol_ez = gto.M(atom=LIH_ATOM_BOHR, unit='Bohr', basis=basis, verbose=0)
    res_ez = wfx_format.run_multispin_sacasscf_and_export_wfx(
        wfx_ez,
        mol_ez,
        ncas=5,
        nelecas=2,
        n_singlets=5,
        n_triplets=3,
        weight_mode='per_root',
        ext_fields={'E': [0.0, 0.0, 0.005]},
        mo_init=mo0,
    )
    parsed_ez = wfx_format.read_wfx(wfx_ez)
    assert parsed_ez['n_perturbations'] == 3
    assert np.allclose(parsed_ez['ext_fields']['E'], [0.0, 0.0, 0.005], atol=1e-14)
    # Verify Z-vector relaxed dipole at finite Stark field Ez = 0.005 au against 4-pt FD!
    dip_ez_zvec = _extract_si(parsed_ez['si_matrix_elements'], 1, 1, 'DIPLEN_ZVEC')['xyz'][2]
    h_ez = 2.0e-5
    e_ez_fd = {}
    for step in (-2, -1, 1, 2):
        e_ez_fd[step] = wfx_format.run_multispin_sacasscf_and_export_wfx(
            None, gto.M(atom=LIH_ATOM_BOHR, unit='Bohr', basis=basis, verbose=0),
            ncas=5, nelecas=2, n_singlets=5, n_triplets=3, weight_mode='per_root',
            ext_fields={'E': [0.0, 0.0, 0.005 + step * h_ez]}, mo_init=res_ez['mc'].mo_coeff,
            compute_zvec=False, compute_soc=False,
        )['e_states']
    mu_ez_fd = -(
        -e_ez_fd[2][0] + 8.0 * e_ez_fd[1][0] - 8.0 * e_ez_fd[-1][0] + e_ez_fd[-2][0]
    ) / (12.0 * h_ez)
    assert abs(dip_ez_zvec - mu_ez_fd) < 1e-7


def test_lih_degeneracy_2s_plus_1_weights_zvec(tmp_path):
    mol = gto.M(atom=LIH_ATOM_BOHR, unit='Bohr', basis='sto-3g', verbose=0)
    wfx_deg = str(tmp_path / 'lih_sto3g_degen.wfx')
    res0 = wfx_format.run_multispin_sacasscf_and_export_wfx(
        wfx_deg,
        mol,
        ncas=5,
        nelecas=2,
        n_singlets=5,
        n_triplets=3,
        weight_mode='degeneracy',
    )
    assert np.allclose(res0['weights'], np.array([1]*5 + [3]*3) / 14.0)

    h_fd = 1.0e-4
    e_p = wfx_format.run_multispin_sacasscf_and_export_wfx(
        None, gto.M(atom=LIH_ATOM_BOHR, unit='Bohr', basis='sto-3g', verbose=0),
        ncas=5, nelecas=2, weight_mode='degeneracy',
        ext_fields={'E': [0.0, 0.0, +h_fd]}, mo_init=res0['mc'].mo_coeff,
        compute_zvec=False, compute_soc=False,
    )['e_states']
    e_m = wfx_format.run_multispin_sacasscf_and_export_wfx(
        None, gto.M(atom=LIH_ATOM_BOHR, unit='Bohr', basis='sto-3g', verbose=0),
        ncas=5, nelecas=2, weight_mode='degeneracy',
        ext_fields={'E': [0.0, 0.0, -h_fd]}, mo_init=res0['mc'].mo_coeff,
        compute_zvec=False, compute_soc=False,
    )['e_states']
    mu_z_fd = -(e_p - e_m) / (2.0 * h_fd)
    dip_s1_zvec = _extract_si(res0['si_results']['si_matrix_elements'], 1, 1, 'DIPLEN_ZVEC')['xyz'][2]
    assert abs(dip_s1_zvec - mu_z_fd[0]) < 1e-6


def test_h2co_c2v_sto3g_multispin_sacasscf(tmp_path):
    mol = gto.M(atom=H2CO_ATOM_BOHR, unit='Bohr', basis='sto-3g', verbose=0)
    wfx_path = str(tmp_path / 'h2co_sto3g_5s3t.wfx')
    res = wfx_format.run_multispin_sacasscf_and_export_wfx(
        wfx_path,
        mol,
        ncas=4,
        nelecas=4,
        n_singlets=5,
        n_triplets=3,
        weight_mode='per_root',
    )
    parsed = wfx_format.read_wfx(wfx_path)
    assert res['orthonormality']['passed']
    assert len(parsed['state_ensemble']) == 8
    assert parsed['active_2rdms']['act_idx'] == [7, 8, 9, 10]

    # Verify Z-vector relaxed <S1 | mu_z | S1> against finite difference
    h_fd = 1.0e-4
    mo0 = res['mc'].mo_coeff
    e_fd = {}
    for step in (-2, -1, 1, 2):
        mol_s = gto.M(atom=H2CO_ATOM_BOHR, unit='Bohr', basis='sto-3g', verbose=0)
        e_fd[step] = wfx_format.run_multispin_sacasscf_and_export_wfx(
            None, mol_s, ncas=4, nelecas=4, n_singlets=5, n_triplets=3,
            ext_fields={'E': [0.0, 0.0, step * h_fd]}, mo_init=mo0,
            compute_zvec=False, compute_soc=False,
        )['e_states']
    mu_z_fd = -(-e_fd[2] + 8.0 * e_fd[1] - 8.0 * e_fd[-1] + e_fd[-2]) / (12.0 * h_fd)
    dip_s1_zvec = _extract_si(parsed['si_matrix_elements'], 1, 1, 'DIPLEN_ZVEC')['xyz'][2]
    assert abs(dip_s1_zvec - mu_z_fd[0]) < 1e-7

    # Check nonzero <S1 | O | S1>, <S_i | O | S_j>, and El-Sayed <S_i | H_SO | T_j> (> 1e-4 au ~ 20+ cm^-1)
    dip_s1 = _extract_si(parsed['si_matrix_elements'], 1, 1, 'DIPLEN')
    assert dip_s1['frobenius_norm'] > 0.1

    s1_tdm_norms = [
        it['frobenius_norm']
        for it in parsed['si_matrix_elements']
        if it['bra'] == 1 and 2 <= it['ket'] <= 5 and it['operator'] in ('DIPLEN', 'DIPVEL', 'ANGMOM')
    ]
    assert max(s1_tdm_norms) > 0.1

    so_eff_norms = [
        it['frobenius_norm']
        for it in parsed['si_matrix_elements']
        if it['operator'] == 'SPNORB_EFF' and it['bra'] <= 5 and it['ket'] >= 6
    ]
    assert max(so_eff_norms) > 1e-4

    # Verify density jet evaluated from state-specific RDM matches trace / AO evaluation
    pts = np.array([[0.0, 0.0, 1.1], [0.1, 0.5, -0.3]])
    rho_s1, _, _ = wfx_format.evaluate_wfx_density_jet(parsed, pts, rdm_mo=(1, 'CI_UNRELAXED'))
    rho_core, _, _ = wfx_format.evaluate_wfx_density_jet(parsed, pts, rdm_mo=None)
    assert np.allclose(rho_s1, rho_core, atol=1e-12)


@pytest.mark.parametrize('basis', ['sto-3g', 'cc-pvdz'])
def test_h2o_c2v_rhf_tdhf_rpa_and_wfx_roundtrip(basis, tmp_path):
    mol = gto.M(atom=H2O_ATOM_BOHR, unit='Bohr', basis=basis, verbose=0)
    wfx_path = str(tmp_path / f'h2o_{basis}_tdhf.wfx')
    res = wfx_format.run_rhf_tdhf_and_export_wfx(
        wfx_path,
        mol,
        omegas=(0.0, 0.1),
        damping_gamma=0.0,
    )
    parsed = wfx_format.read_wfx(wfx_path)
    assert res['orthonormality']['passed']
    assert parsed['lr_rdms'] is not None
    assert len(parsed['lr_rdms']) == 6  # (EX, EY, EZ) x (omega=0.0, 0.1) REAL blocks

    alpha0 = np.real(res['lr_results']['polarizabilities'][(0.0, 0.0)])
    alpha_dyn = np.real(res['lr_results']['polarizabilities'][(0.1, 0.0)])
    # Normal dispersion below first excitation pole: alpha_ii(0.1) > alpha_ii(0.0) > 0
    for axis in range(3):
        assert alpha0[axis, axis] > 0.0
        assert alpha_dyn[axis, axis] > alpha0[axis, axis]

    # Cross-check static polarizability diagonal against finite-difference electric field
    h_fd = 1.0e-4
    r_ao = mol.intor('int1e_r')
    nuc_dip = np.einsum('a,ax->x', mol.atom_charges(), mol.atom_coords())
    for axis in range(3):
        dips = {}
        for sgn in (-1.0, +1.0):
            mf_f = scf.RHF(mol)
            mf_f.conv_tol = 1e-14
            mf_f.conv_tol_grad = 1e-12
            h0 = mf_f.get_hcore()
            mf_f.get_hcore = lambda *a, _h0=h0, _s=sgn, _ax=axis, **kw: _h0 + (_s * h_fd) * r_ao[_ax]
            mf_f.kernel()
            dips[sgn] = -np.einsum('xpq,qp->x', r_ao, mf_f.make_rdm1()) + nuc_dip
        fd_col = (dips[+1.0] - dips[-1.0]) / (2.0 * h_fd)
        assert np.allclose(alpha0[:, axis], fd_col, atol=1e-7)

    # Also test complex damped response (gamma > 0 -> IMAG blocks present & Im(alpha_zz) > 0)
    damped = wfx_format.compute_rhf_tdhf_lr_rdms(res['mf'], omegas=(0.1,), damping_gamma=0.02)
    assert any(b['part'] == 'IMAG' for b in damped['lr_blocks'])
    alpha_damped = damped['polarizabilities'][(0.1, 0.02)]
    assert np.all(np.diag(np.imag(alpha_damped)) > 0.0)


def test_read_aim_results_augmented_wfx_blocks():
    sample = """<AIM Results Summary>
status completed
engine_version 0.0.2
wall_time_sec 1.25000000000000000e-01
has_topology 1
has_basins 1
has_bie 1
is_four_component 0
has_approx_density 1
has_traced_paths 1
</AIM Results Summary>
<AIM Critical Points>
 1 1 0 0 0 1 1 0 1 1 0 0 1 0 0 4 0 0 0
 1 3 -3 1 1 0.0 0.0 0.0 3.5 0.0 -10.0 -10.0 -10.0 -30.0 1.0e-8
</AIM Critical Points>
<AIM Atomic Basins>
 1 1 1 2
 1 2.0 0.0 0.0 0.0 2.0 0.0 0.0 0.0 0.0 10.0 2.86 2.86 0.0 -2.86 -2.86 0.0 1.0 1.0e-7 1.0e-7 500 0
</AIM Atomic Basins>
<AIM BIE>
 1 0
<AIM BIE e_intra>
 -2.86000000000000000e+00
</AIM BIE e_intra>
<AIM BIE e_inter_matrix>
 0.0
</AIM BIE e_inter_matrix>
</AIM BIE>
<AIM Traced Paths>
 1 2
<AIM Traced Path Meta>
 1 3 0 0 1 1 2 0 1 0.4 1.0 3.5
</AIM Traced Path Meta>
<AIM Traced Path Points>
 0.4 0.0 0.0 1.0 2.0
 0.0 0.0 0.0 3.5 0.0
</AIM Traced Path Points>
</AIM Traced Paths>
"""
    parsed = wfx_format.read_aim_results(sample)
    assert parsed['summary']['status'] == 'completed'
    assert parsed['summary']['engine_version'] == '0.0.2'
    assert parsed['topology']['counts_nbrc'] == (1, 0, 0, 0)
    assert parsed['topology']['cps'][0]['local_test_passed'] is True
    assert np.isclose(parsed['basins']['sum_N'], 2.0)
    assert np.allclose(parsed['bie']['e_intra'], [-2.86])
    assert parsed['basins']['has_bie'] is True
    # layout 2 has no reserved energy column: V, E, dV, lambda, radial errors, counts
    atom = parsed['basins']['atoms'][0]
    assert np.isclose(atom['V_BIE'], -2.86) and np.isclose(atom['E_BIE'], -2.86)
    assert np.isclose(atom['dV_surf'], 0.0) and np.isclose(atom['lambda_loc'], 1.0)
    assert np.isclose(atom['radial_error_N'], 1.0e-7) and atom['n_points'] == 500
    assert atom['n_unconverged_panels'] == 0
    assert parsed['traced_paths']['n_paths'] == 1
    assert parsed['traced_paths']['points_xyz'].shape == (2, 3)


def test_read_aim_results_legacy_iqa_wfx_blocks():
    sample = """<AIM Results Summary>
status completed
engine_version 0.0.1
wall_time_sec 1.25000000000000000e-01
has_topology 1
has_basins 1
has_iqa 1
is_four_component 0
has_approx_density 1
has_traced_paths 1
</AIM Results Summary>
<AIM Critical Points>
 1 1 0 0 0 1 1 0 1 1 0 0 1 0 0 4 0 0 0
 1 3 -3 1 1 0.0 0.0 0.0 3.5 0.0 -10.0 -10.0 -10.0 -30.0 1.0e-8
</AIM Critical Points>
<AIM Atomic Basins>
 1 1 1
 1 2.0 0.0 0.0 0.0 2.0 0.0 0.0 0.0 0.0 10.0 2.86 2.86 0.0 -2.86 -2.86 -2.86 0.0 1.0 1.0e-7 1.0e-7 500 0
</AIM Atomic Basins>
<AIM IQA>
 1 0
<AIM IQA e_intra>
 -2.86000000000000000e+00
</AIM IQA e_intra>
<AIM IQA e_inter_matrix>
 0.0
</AIM IQA e_inter_matrix>
</AIM IQA>
<AIM Traced Paths>
 1 2
<AIM Traced Path Meta>
 1 3 0 0 1 1 2 0 1 0.4 1.0 3.5
</AIM Traced Path Meta>
<AIM Traced Path Points>
 0.4 0.0 0.0 1.0 2.0
 0.0 0.0 0.0 3.5 0.0
</AIM Traced Path Points>
</AIM Traced Paths>
"""
    # AIM 0.0.1 spelling: <AIM IQA ...>, three-number basin header, E_virial column
    parsed = wfx_format.read_aim_results(sample)
    assert parsed['summary']['status'] == 'completed'
    assert parsed['summary']['engine_version'] == '0.0.1'
    assert parsed['topology']['counts_nbrc'] == (1, 0, 0, 0)
    assert parsed['topology']['cps'][0]['local_test_passed'] is True
    assert np.isclose(parsed['basins']['sum_N'], 2.0)
    assert np.allclose(parsed['bie']['e_intra'], [-2.86])
    assert parsed['basins']['has_bie'] is True
    assert np.isclose(parsed['basins']['atoms'][0]['V_BIE'], -2.86)
    assert np.isclose(parsed['basins']['atoms'][0]['E_BIE'], -2.86)
    assert np.isclose(parsed['basins']['atoms'][0]['dV_surf'], 0.0)
    assert parsed['basins']['atoms'][0]['n_points'] == 500
    assert parsed['traced_paths']['n_paths'] == 1
    assert parsed['traced_paths']['points_xyz'].shape == (2, 3)


def test_read_aim_results_held_nucleus_rows(tmp_path):
    # AIM 1.2.0, row layout 3: a proton at 1.5 bohr from He2+ has no density maximum of its own.
    # The rows are those the released AIM wrote for it: the He basin holds the H nucleus.
    block = """<AIM Atomic Basins>
 2 1 1 3
 1 3.00000000000000000e+00 0.00000000000000000e+00 0.00000000000000000e+00 0.00000000000000000e+00 1.99999996640186195e+00 1.00000003359813805e+00 -1.09191895824828417e-20 6.40940737423254106e-20 -1.29717855010984939e+00 NaN 3.12125349121430373e+00 3.12125307662968554e+00 -4.14584618191327081e-07 -5.45104224770687917e+00 -2.32978875649257589e+00 0.00000000000000000e+00 NaN 1.90866312843042188e-09 1.10949084843142767e-08 102544 0 0
 2 0.00000000000000000e+00 0.00000000000000000e+00 0.00000000000000000e+00 1.50000000000000000e+00 0.00000000000000000e+00 0.00000000000000000e+00 0.00000000000000000e+00 0.00000000000000000e+00 0.00000000000000000e+00 NaN 0.00000000000000000e+00 0.00000000000000000e+00 0.00000000000000000e+00 0.00000000000000000e+00 0.00000000000000000e+00 0.00000000000000000e+00 NaN 0.00000000000000000e+00 0.00000000000000000e+00 0 0 1
</AIM Atomic Basins>
"""
    atoms = wfx_format.read_aim_results(block)['basins']['atoms']
    assert [a['host_basin'] for a in atoms] == [0, 1]
    assert [a['nuclear_charge'] for a in atoms] == [3.0, 0.0]
    assert [a['n_points'] for a in atoms] == [102544, 0]
    assert np.isclose(atoms[0]['N'], 2.0, atol=1e-6) and atoms[1]['N'] == 0.0
    assert np.isclose(atoms[0]['E_BIE'], -2.329788756, atol=1e-8)

    # the column survives the copy of the results into AIM-H5
    from pyscf.tools import aimh5_format
    mol = gto.M(atom='He 0 0 0; H 0 0 1.5', unit='Bohr', basis='sto-3g', charge=1, verbose=0)
    wfx_path = tmp_path / 'heh.wfx'
    wfx_format.write_wfx(str(wfx_path), scf.RHF(mol).run())
    wfx_path.write_text(wfx_path.read_text() + block)
    aimh5_format.wfx_to_aimh5(str(wfx_path), str(tmp_path / 'heh.aimh5'))
    atoms = aimh5_format.read_aimh5_results(str(tmp_path / 'heh.aimh5'))['basins']['atoms']
    assert [a['host_basin'] for a in atoms] == [0, 1]
