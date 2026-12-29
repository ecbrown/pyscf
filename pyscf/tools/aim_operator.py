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

r'''
Native-operator record of a PySCF SCF state for AIM (``AIM-WFX-3.0`` tags of
CONVENTIONS.md 4.4 item 5 and their AIM-H5 ``/system`` equivalents).

An energy compared with a native total is only meaningful when AIM evaluates
the operator the host solved.  This module reads that operator from the SCF
object, never from its class name or a user override:

- ``<AIM Two-Electron Integral Classes>``: four 0/1 flags ``LL SL SS GT`` of the
  final SCF iteration (``GT`` is the Gaunt term alone);
- ``<AIM Small-Small Model>`` (``NONE`` or ``LVCORR_MULLIKEN``), its energy
  ``<AIM Small-Small Model Energy Hartree>`` and the per-atom Mulliken
  small-component populations ``<AIM Small Component Atomic Charges>`` that
  :func:`pyscf.scf.dhf._visscher_ssss_correction` used;
- ``<AIM Native Energy Terms>``: every term of ``mf.e_tot``, by name;
- ``<AIM Two-Electron Approximation>``: density fitting or another
  approximation of the two-electron integrals (``METHOD``, ``AUX_BASIS``,
  ``ROBUST``);
- ``<AIM Exchange-Correlation Functional>`` for Kohn-Sham states.

What the format cannot say is left out rather than approximated: a Breit SCF
is labelled ``4C-DCB`` but has no integral-class record (the ``GT`` flag is the
Gaunt term alone, the gauge term has no flag).
'''

import hashlib
import math
import re
import warnings

import numpy as np

from pyscf import gto
from pyscf import lib

SS_MODEL_NONE = 'NONE'
SS_MODEL_MULLIKEN = 'LVCORR_MULLIKEN'
SS_MODELS = ('NONE', 'LVCORR_TABULATED', 'LVCORR_MULLIKEN', 'ONECAP')
MAX_NATIVE_TERMS = 32
MAX_TERM_NAME_LEN = 31

# closure of the manifest, as the AIM consumer expects it (CONVENTIONS.md 4.4 item 5)
CLOSURE_TOL = 1e-10
SS_ENERGY_TOL = 1e-9

# tags written inside <Relativistic 4c and X2C Spinor Blocks>
RELATIVISTIC_TAGS = (
    'AIM Two-Electron Integral Classes',
    'AIM Small-Small Model',
    'AIM Small-Small Model Energy Hartree',
    'AIM Small Component Atomic Charges',
)
# top-level tags
TOP_LEVEL_TAGS = (
    'AIM Native Energy Terms',
    'AIM Two-Electron Approximation',
    'AIM Exchange-Correlation Functional',
)


class OperatorRecordError(ValueError):
    '''The SCF object does not determine the operator it used, or the data
    contradict each other; nothing is written rather than a wrong record.'''


def _is_ks(mf):
    from pyscf.dft import rks
    return isinstance(mf, rks.KohnShamDFT)


def _is_dhf(mf):
    from pyscf.scf import dhf
    return isinstance(mf, dhf.DHF)


def is_smeared(mf):
    '''True for an SCF with fractional occupations from smearing (``scf.addons.smearing_``): its
    density is a mixture, not a determinant, so it determines no pair density.  The manifest is
    unaffected (``e_tot`` is the energy of that density; the entropy term is in ``e_free``).'''
    return bool(getattr(mf, 'sigma', 0.0)) and bool(getattr(mf, 'smearing_method', None))


# ---------------------------------------------------------------------------
# Constants fixed at SCF time
# ---------------------------------------------------------------------------

def scf_light_speed(mf):
    '''The speed of light the SCF used (recorded when ``dhf.kernel`` started), else
    the current ``lib.param.LIGHT_SPEED``.  ``lib.light_speed`` changes the module
    global, so an SCF run inside it and exported outside would otherwise record
    137.036 for a Hamiltonian built with another c.'''
    c = getattr(mf, '_pga_c_light', None)
    return float(c) if c is not None else float(lib.param.LIGHT_SPEED)


def nuclear_model(mol):
    '''``('POINT'|'GAUSSIAN', exponents)`` of the nuclei the integrals used
    (``mol.nucmod``; the Gaussian exponents are in bohr^-2, zero for a point nucleus).'''
    zetas = np.array([float(mol._env[mol._atm[ia, gto.mole.PTR_ZETA]]) for ia in range(mol.natm)],
                     dtype=np.float64)
    return ('GAUSSIAN' if np.any(zetas > 0.0) else 'POINT'), zetas


# ---------------------------------------------------------------------------
# Four-component operator
# ---------------------------------------------------------------------------

def dhf_integral_classes(mf):
    '''Integral classes of the final SCF iteration of a ``scf.dhf.DHF`` object.

    Returns ``dict(ll, sl, ss, gaunt, breit, level)``.  The classes are those of
    ``_coulomb_level`` (set by ``dhf.kernel``: ``SSSS`` or, without (SS|SS),
    ``SSLL``), cross-checked against ``with_ssss``: an object whose flag was
    changed after the SCF, or one that never ran, is refused.
    '''
    level = str(getattr(mf, '_coulomb_level', 'SSSS')).upper()
    with_ssss = bool(getattr(mf, 'with_ssss', True))
    if level == 'SSSS':
        ll, sl, ss = 1, 1, 1
    elif level in ('SSLL', 'LLSS'):
        ll, sl, ss = 1, 1, 0
    else:
        raise OperatorRecordError(
            f"the SCF ended at Coulomb level {level!r}; only (LL|LL)+(SS|LL)(+(SS|SS)) states are described")
    if bool(ss) != with_ssss:
        raise OperatorRecordError(
            f"with_ssss={with_ssss} contradicts the Coulomb level {level!r} of the last SCF iteration; "
            "run the SCF again after changing with_ssss")
    breit = bool(getattr(mf, 'with_breit', False))
    gaunt = bool(getattr(mf, 'with_gaunt', False)) and not breit
    return {'ll': ll, 'sl': sl, 'ss': ss, 'gaunt': gaunt, 'breit': breit, 'level': level}


def dhf_hamiltonian_label(mf, ks_suffix=True):
    '''Label of the operator: ``4C-DC``, ``4C-DCG`` or ``4C-DCB`` only when the
    (LL|LL), (SS|LL) and (SS|SS) classes were all present; without (SS|SS) the
    label carries the suffix ``-NOSSSS`` (still a ``4C`` label for AIM, but not
    the full Dirac-Coulomb operator, and not read as ``4C-DC``).  The energy of
    a Kohn-Sham state is not that of the Dirac-Coulomb operator either: its
    label ends in ``-KS`` (``ks_suffix=False`` gives the label of the
    two-electron operator alone, for a CI built on Kohn-Sham orbitals).'''
    cls = dhf_integral_classes(mf)
    base = '4C-DCB' if cls['breit'] else ('4C-DCG' if cls['gaunt'] else '4C-DC')
    label = base if cls['ss'] else base + '-NOSSSS'
    if ks_suffix and _is_ks(mf):
        label += '-KS'
    return label


def small_component_mulliken_charges(mf, dm=None):
    '''Per-atom Mulliken populations of the small component, with the slicing of
    ``dhf._visscher_ssss_correction`` (the model charges of the classical
    small-small repulsion added to the energy when (SS|SS) is dropped).'''
    mol = mf.mol
    if dm is None:
        dm = mf.make_rdm1()
    dm = np.asarray(dm)
    aoslice = mol.aoslice_2c_by_atom()
    n2c = dm[0].shape[0] // 2
    s = mf.get_ovlp()
    charges = []
    for p0, p1 in aoslice[:, 2:] + n2c:
        charges.append(np.einsum('ij,ji->', s[n2c:, p0:p1], dm[p0:p1, n2c:]).real)
    return np.asarray(charges, dtype=np.float64)


def dhf_small_small_model(mf):
    '''``(model, energy, charges)`` of the small-small treatment of a DHF state.

    With (SS|SS) present, or dropped without a correction (``ssss_approx`` other
    than ``'Visscher'``: PySCF then adds nothing), the model is ``NONE``.  With
    (SS|SS) dropped and ``ssss_approx == 'Visscher'`` PySCF adds the classical
    repulsion of the Mulliken small-component populations to ``e_tot``; that is
    ``LVCORR_MULLIKEN``, with the energy ``scf_summary['e_coul_ss']`` and the
    populations of the final density, which must reproduce that energy.'''
    cls = dhf_integral_classes(mf)
    if cls['ss'] or str(getattr(mf, 'ssss_approx', 'Visscher')) != 'Visscher':
        return SS_MODEL_NONE, None, None
    if 'e_coul_ss' not in mf.scf_summary:
        raise OperatorRecordError(
            'ssss_approx is Visscher but scf_summary has no e_coul_ss: the SCF energy was not evaluated '
            'with the correction')
    charges = small_component_mulliken_charges(mf)
    energy = float(gto.classical_coulomb_energy(mf.mol, charges))
    host = float(mf.scf_summary['e_coul_ss'])
    if abs(energy - host) > SS_ENERGY_TOL * max(1.0, abs(host)):
        raise OperatorRecordError(
            f'the Mulliken small-component charges of the final density give {energy:.15g} Ha for the '
            f'small-small model, the SCF energy holds {host:.15g} Ha; the density is not the one the '
            'last energy used (run the SCF with conv_check)')
    return SS_MODEL_MULLIKEN, host, charges


# ---------------------------------------------------------------------------
# Energy manifest
# ---------------------------------------------------------------------------

def _total_density(mf):
    dm = mf.make_rdm1()
    dm = np.asarray(dm)
    if dm.ndim == 3:  # UHF, ROHF with spin blocks
        dm = dm[0] + dm[1]
    return dm


def _scalar_hcore_vacuum(mol):
    from pyscf.scf import hf
    return hf.get_hcore(mol)


def has_coulomb_hcore(obj):
    '''False when a calculation object, or the SCF object under it, says that its orbitals solve a
    core Hamiltonian other than the nonrelativistic kinetic energy and the attraction of the nuclei:
    Dirac or X2C, a solvent model, or another ``get_hcore`` (another scalar-relativistic operator, an
    applied field, point charges).'''
    while obj is not None:
        if _is_dhf(obj) or hasattr(obj, 'with_x2c') or getattr(obj, 'with_solvent', None) is not None:
            return False
        mol = getattr(obj, 'mol', None)
        if mol is not None and hasattr(obj, 'get_hcore'):
            h = np.asarray(obj.get_hcore())
            h0 = _scalar_hcore_vacuum(mol)
            if h.shape != h0.shape or np.iscomplexobj(h) or not np.allclose(h, h0, rtol=0, atol=1e-10):
                return False
        obj = getattr(obj, '_scf', None)
    return True


def fci_h1_matches(fci_obj, mf, mo_coeff):
    '''Whether an FCI solver is known to have solved the core Hamiltonian of ``mf``.

    A solver keeps no reference object. ``fci.FCI(mf)`` binds its one-electron
    matrix as a default argument of ``kernel``; its eigenvalues must be those of
    the core Hamiltonian of ``mf`` in ``mo_coeff``, whatever the orbital signs or
    rotations. False when there is no reference or no such matrix to compare.
    '''
    if mf is None:
        return False
    defaults = getattr(getattr(fci_obj, 'kernel', None), '__defaults__', None)
    h1 = defaults[0] if defaults else None
    if not (isinstance(h1, np.ndarray) and h1.shape == (mo_coeff.shape[-1],) * 2):
        return False
    h1_ref = mo_coeff.conj().T @ mf.get_hcore() @ mo_coeff
    return bool(np.allclose(np.linalg.eigvalsh(h1), np.linalg.eigvalsh(h1_ref), rtol=0, atol=1e-6))


def _potential_name(spec, kind, default):
    '''The library name of a potential in ``mol.ecp`` or ``mol.pseudo``, where it is one word.'''
    if isinstance(spec, dict):
        spec = spec.get(kind, spec.get('default'))
    if isinstance(spec, str) and len(spec.split()) == 1 and len(spec) <= 32 and '<' not in spec:
        return spec.strip()
    return default


def potential_families(mol):
    '''``[(kind, family, potential)]`` per atom, the lines of ``<AIM Potential Family>``, where the
    one-electron operator of ``mol`` holds an effective core potential or a pseudopotential, with or
    without core electrons; None where it holds none.  Such an operator is not partitioned between
    atoms: a file of the state declares its pair density unavailable and carries these lines, so no
    basin interaction energy is computed from it.'''
    ecpbas = getattr(mol, '_ecpbas', None)
    ecp_atoms = set(int(a) for a in ecpbas[:, gto.mole.ATOM_OF]) if ecpbas is not None and len(ecpbas) else set()
    pseudo = getattr(mol, '_pseudo', None) or {}
    if not ecp_atoms and not pseudo:
        return None
    rows = []
    for i in range(mol.natm):
        kind = mol.atom_symbol(i)
        if i in ecp_atoms:
            rows.append((kind, 'SGP-ECP', _potential_name(getattr(mol, 'ecp', None), kind, 'ECP')))
        elif kind in pseudo or mol.atom_pure_symbol(i) in pseudo:
            rows.append((kind, 'GTH', _potential_name(getattr(mol, 'pseudo', None), kind, 'GTH')))
        elif mol.atom_charge(i) == 0:
            rows.append((kind, 'GHOST', 'none'))
        else:
            rows.append((kind, 'ALL', 'ALLELECTRON'))
    return rows


def virial_ratio(mol, energy, dm, ext_fields=None, edf_primitives=None, calculation=None):
    r'''``-V/T = (T - E)/T`` of a state of ``mol`` with total energy ``E`` and spin-summed AO density
    ``dm``, ``T`` being the kinetic energy of ``-1/2 nabla^2``; ``None`` where the state has none: an
    unknown energy, an external field, a periodic cell, an effective core potential, pseudopotential
    or core density, a density that does not hold all the electrons, or a ``calculation`` with another
    core Hamiltonian (:func:`has_coulomb_hcore`).  Spinor and four-component states have no ratio
    here: their writers do not ask.'''
    if energy is None or not math.isfinite(energy) or energy == 0.0:
        return None
    if mol.has_ecp() or getattr(mol, '_pseudo', None) or getattr(mol, 'a', None) is not None:
        return None
    if edf_primitives and len(edf_primitives.get('exponents', ())) > 0:
        return None
    if any(v is not None and np.any(np.asarray(v) != 0) for v in (ext_fields or {}).values()):
        return None
    if calculation is not None and not has_coulomb_hcore(calculation):
        return None
    dm = np.asarray(dm)
    n_elec = np.einsum('ij,ji->', dm, mol.intor_symmetric('int1e_ovlp')).real
    t_kin = np.einsum('ij,ji->', dm, mol.intor_symmetric('int1e_kin')).real
    if abs(n_elec - mol.nelectron) > 1e-6 or not t_kin > 1e-10:
        return None
    return float((t_kin - energy) / t_kin)


def _named_extras(mf, dm):
    '''Energies that ``mf.e_tot`` holds besides ``nuc + e1 + e2``, by name.

    ``(terms, one_electron_shift, nuclear_shift)``: ``one_electron_shift`` is
    to be removed from ``scf_summary['e1']`` and ``nuclear_shift`` from the
    nuclear repulsion (they are returned as named terms).
    '''
    terms = []
    summary = mf.scf_summary
    e1_shift = 0.0
    nuc_shift = 0.0
    mol = mf.mol
    # dispersion, gCP, solvent
    if 'dispersion' in summary and mf.do_disp():
        terms.append(('dispersion', float(summary['dispersion'])))
    if 'gcp' in summary and mf.do_gcp():
        terms.append(('gcp', float(summary['gcp'])))
    if 'e_solvent' in summary and getattr(mf, 'with_solvent', None) is not None:
        terms.append(('solvent', float(summary['e_solvent'])))
        if 'e_cds' in summary:
            terms.append(('solvent_cds', float(summary['e_cds'])))
    # ECP: Tr[D V_ecp], part of the one-electron energy
    if len(mol._ecpbas) > 0 and not _is_dhf(mf):
        v_ecp = mol.intor_symmetric('ECPscalar')
        e_ecp = float(np.einsum('ij,ji->', v_ecp, dm).real)
        terms.append(('ecp', e_ecp))
        e1_shift += e_ecp
    # core-Hamiltonian and nuclear-repulsion changes by the embedding or an applied field
    if not _is_dhf(mf):
        try:
            h_mf = np.asarray(mf.get_hcore())
            h_vac = _scalar_hcore_vacuum(mol)
        except Exception:  # pragma: no cover - exotic objects
            h_mf = h_vac = None
        if h_mf is not None and h_mf.shape == h_vac.shape and not np.iscomplexobj(h_mf):
            e_mod = float(np.einsum('ij,ji->', h_mf - h_vac, dm).real)
            nuc_mod = float(mf.energy_nuc()) - float(mol.energy_nuc())
            if abs(e_mod) > 1e-14 or abs(nuc_mod) > 1e-14:
                name = 'qmmm' if getattr(mf, 'mm_mol', None) is not None else 'hcore_modification'
                terms.append((name, e_mod + nuc_mod))
                e1_shift += e_mod
                nuc_shift += nuc_mod
    return terms, e1_shift, nuc_shift


def native_energy_terms(mf):
    '''The complete decomposition of ``mf.e_tot`` as ``dict(state, identity,
    terms)`` (``terms`` a list of ``(name, value)``), or ``None``.

    Names: ``total``, ``nuclear_repulsion``, ``one_electron``,
    ``two_electron`` (the Coulomb energy alone for a Kohn-Sham state),
    ``exchange_correlation`` (Kohn-Sham: the exchange-correlation functional,
    exact-exchange fraction included), ``small_small_model``, ``dispersion``,
    ``gcp``, ``solvent``, ``ecp``, ``qmmm`` and ``hcore_modification`` (an
    applied field or other change of the core Hamiltonian).  The terms
    reproduce ``e_tot`` to 1e-10 Ha; otherwise the manifest is withheld with a
    warning that names the unaccounted energy.
    '''
    summary = mf.scf_summary
    for key in ('e1', 'e2'):
        if key not in summary:
            return None
    if 'nuc' not in summary:
        # a smeared SCF keeps no 'nuc' in its summary: its nuclear repulsion is the one of the
        # molecule (the closure check below still decides whether the manifest is written)
        if not is_smeared(mf):
            return None
        summary = dict(summary, nuc=float(mf.energy_nuc()))
    if getattr(mf, 'e_tot', None) is None or not getattr(mf, 'converged', False):
        return None
    e_tot = float(mf.e_tot)
    dm = _total_density(mf)
    extras, e1_shift, nuc_shift = _named_extras(mf, dm)

    e1 = float(summary['e1']) - e1_shift
    e2 = float(summary['e2'])
    nuc = float(summary['nuc']) - nuc_shift
    terms = [('total', e_tot), ('nuclear_repulsion', nuc), ('one_electron', e1)]
    if _is_dhf(mf):
        model, ss_energy, _ = dhf_small_small_model(mf)
        if ss_energy is not None:
            e2 -= ss_energy
    else:
        model, ss_energy = None, None
    if _is_ks(mf):
        if 'coul' not in summary or 'exc' not in summary:
            return None
        terms.append(('two_electron', float(summary['coul'])))
        terms.append(('exchange_correlation', float(summary['exc'])))
    else:
        terms.append(('two_electron', e2))
    if ss_energy is not None:
        terms.append(('small_small_model', ss_energy))
    terms.extend(extras)

    names = [n for n, _ in terms]
    if len(names) > MAX_NATIVE_TERMS or any(len(n) > MAX_TERM_NAME_LEN for n in names) or \
            len(set(names)) != len(names):
        raise OperatorRecordError('the energy manifest does not fit the format (names)')
    residual = e_tot - sum(v for n, v in terms if n != 'total')
    if not math.isfinite(residual) or abs(residual) > CLOSURE_TOL:
        warnings.warn(
            f'AIM export: the named energy terms differ from e_tot by {residual:+.3e} Ha; '
            '<AIM Native Energy Terms> is not written', RuntimeWarning, stacklevel=3)
        return None
    parts = ' + '.join(n for n in names if n != 'total')
    return {'state': 'SCF', 'identity': f'total = {parts}', 'terms': terms}


# ---------------------------------------------------------------------------
# Approximated two-electron integrals
# ---------------------------------------------------------------------------

def _aux_basis_label(mf):
    '''A name for the auxiliary basis of ``mf.with_df``, without spaces, or a
    digest label when it has no name (per-atom dictionaries, automatic choice).'''
    df_obj = mf.with_df
    aux = getattr(df_obj, 'auxbasis', None)
    if isinstance(aux, str):
        return re.sub(r'\s+', '_', aux.strip())
    mol = mf.mol
    if aux is None:
        from pyscf.df import addons
        aux = addons.make_auxbasis(mol, mp2fit=False)
    if isinstance(aux, str):
        return re.sub(r'\s+', '_', aux.strip())
    if isinstance(aux, dict):
        names = {v for v in aux.values() if isinstance(v, str)}
        if len(names) == 1 and all(isinstance(v, str) for v in aux.values()):
            return re.sub(r'\s+', '_', names.pop().strip())
    auxmol = getattr(df_obj, 'auxmol', None)
    if auxmol is None:
        from pyscf.df import addons
        auxmol = addons.make_auxmol(mol, df_obj.auxbasis)
    text = repr(sorted((k, repr(v)) for k, v in auxmol._basis.items()))
    return 'SHA256:' + hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]


def two_electron_approximation(mf):
    '''``dict(method, aux_basis, robust)`` when the two-electron integrals of the SCF
    are approximated (density fitting: RI-J, RI-JK; semi-numerical exchange),
    ``None`` when they are exact.  ``robust`` is 0: PySCF does not apply a
    robust-fitting correction.'''
    df_obj = getattr(mf, 'with_df', None)
    if df_obj is None:
        return None
    cls_name = type(df_obj).__name__
    if cls_name.upper().startswith('SGX'):
        level = getattr(df_obj, 'grids_level_f', None)
        label = f'SGX_GRID_LEVEL_{level}' if level is not None else 'SGX_GRID'
        return {'method': 'SGX', 'aux_basis': label, 'robust': 0}
    return {'method': 'DF', 'aux_basis': _aux_basis_label(mf), 'robust': 0}


# ---------------------------------------------------------------------------
# The record of an SCF object
# ---------------------------------------------------------------------------

def scf_operator_record(mf):
    '''All native-operator data of a converged SCF object (``dict``, see the
    module docstring); the keys are ``None`` where the format has no entry.

    Keys: ``hamiltonian`` (4c label or ``None``), ``integral_classes`` (tuple of 4
    or ``None``), ``small_small_model``, ``small_small_model_energy``,
    ``small_component_charges``, ``native_energy_terms``,
    ``two_electron_approximation``, ``xc_functional``, ``c_light``,
    ``nuclear_model`` and ``notes`` (why a record was left out).
    '''
    rec = {
        'hamiltonian': None, 'integral_classes': None, 'small_small_model': None,
        'small_small_model_energy': None, 'small_component_charges': None,
        'native_energy_terms': None, 'two_electron_approximation': None,
        'xc_functional': None, 'c_light': None, 'nuclear_model': nuclear_model(mf.mol), 'notes': [],
    }
    if _is_ks(mf):
        xc = str(getattr(mf, 'xc', '')).strip()
        nlc = getattr(mf, 'nlc', '')
        if nlc and isinstance(nlc, str) and nlc.strip() and nlc.strip().lower() not in ('0', 'false'):
            xc = f'{xc} + nlc {nlc.strip()}'
        rec['xc_functional'] = xc or 'unspecified'
    if _is_dhf(mf):
        rec['c_light'] = scf_light_speed(mf)
        rec['hamiltonian'] = dhf_hamiltonian_label(mf)
        cls = dhf_integral_classes(mf)
        # the small-small model is a property of the energy, whatever the class flags can express
        model, energy, charges = dhf_small_small_model(mf)
        rec['small_small_model'] = model
        rec['small_small_model_energy'] = energy
        rec['small_component_charges'] = charges
        if cls['breit']:
            rec['notes'].append(
                'Breit SCF: the integral-class record has no flag for the gauge term (GT is the Gaunt term '
                'alone), so no class record is written; 4C-DCB labels the operator')
        else:
            rec['integral_classes'] = (cls['ll'], cls['sl'], cls['ss'], 1 if cls['gaunt'] else 0)
    rec['two_electron_approximation'] = two_electron_approximation(mf)
    rec['native_energy_terms'] = native_energy_terms(mf)
    if is_smeared(mf):
        rec['notes'].append(
            'smearing: fractional occupations, a mixture without a determinant pair density; '
            'e_tot is the energy of that density, e_free and e_zero are not exported')
    return rec


def krgasscf_operator_record(mc):
    '''Operator record of the state of a Kramers-restricted GAS/CAS object on a
    four-component reference: the integral classes of the reference SCF (the
    eri of ``KRGASSCF`` follow ``_coulomb_level``, ``with_ssss``, Gaunt and
    Breit).  No manifest: it describes an SCF state, not a CI root.'''
    mf = mc._scf
    rec = {
        'hamiltonian': None, 'integral_classes': None, 'small_small_model': None,
        'small_small_model_energy': None, 'small_component_charges': None,
        'native_energy_terms': None, 'two_electron_approximation': None,
        'xc_functional': None, 'c_light': float(mc.c_light), 'nuclear_model': nuclear_model(mc.mol),
        'notes': [],
    }
    if getattr(mc, 'basis_kind', None) != '4c' or not _is_dhf(mf):
        return rec
    cls = dhf_integral_classes(mf)
    rec['hamiltonian'] = dhf_hamiltonian_label(mf, ks_suffix=False)
    if cls['breit']:
        rec['notes'].append('Breit reference: no integral-class record (see scf_operator_record)')
        return rec
    rec['integral_classes'] = (cls['ll'], cls['sl'], cls['ss'], 1 if cls['gaunt'] else 0)
    # KRGASSCF has no small-small correction: its energy is that of the integrals above
    rec['small_small_model'] = SS_MODEL_NONE
    return rec


# ---------------------------------------------------------------------------
# WFX text
# ---------------------------------------------------------------------------

def _fmt_reals(values, per_line=5, width=24):
    lines = []
    vals = [float(v) for v in values]
    for i in range(0, len(vals), per_line):
        lines.append(' ' + ' '.join(f'{v:{width}.16E}' for v in vals[i:i + per_line]))
    return lines


def relativistic_block_lines(rec):
    '''Lines of the operator record that go inside ``<Relativistic 4c and X2C Spinor Blocks>``.'''
    out = []
    if rec.get('integral_classes') is not None:
        flags = ' '.join(str(int(v)) for v in rec['integral_classes'])
        out += ['<AIM Two-Electron Integral Classes>', f' {flags}', '</AIM Two-Electron Integral Classes>']
    if rec.get('small_small_model') is not None:
        out += ['<AIM Small-Small Model>', f" {rec['small_small_model']}", '</AIM Small-Small Model>']
    if rec.get('small_small_model_energy') is not None:
        out += ['<AIM Small-Small Model Energy Hartree>', f" {float(rec['small_small_model_energy']):24.16E}",
                '</AIM Small-Small Model Energy Hartree>']
    if rec.get('small_component_charges') is not None:
        out += ['<AIM Small Component Atomic Charges>']
        out += _fmt_reals(rec['small_component_charges'])
        out += ['</AIM Small Component Atomic Charges>']
    return out


def top_level_lines(rec):
    '''Lines of the top-level records (manifest, approximation, functional).'''
    out = []
    man = rec.get('native_energy_terms')
    if man is not None:
        out += ['<AIM Native Energy Terms>', f" STATE {man['state']}", f" IDENTITY {man['identity']}"]
        out += [f' {name} {float(value):24.16E}' for name, value in man['terms']]
        out += ['</AIM Native Energy Terms>']
    app = rec.get('two_electron_approximation')
    if app is not None:
        out += ['<AIM Two-Electron Approximation>', f" METHOD {app['method']}",
                f" AUX_BASIS {app['aux_basis']}", f" ROBUST {int(app['robust'])}",
                '</AIM Two-Electron Approximation>']
    if rec.get('xc_functional'):
        out += ['<AIM Exchange-Correlation Functional>', f" {rec['xc_functional']}",
                '</AIM Exchange-Correlation Functional>']
    return out


def _span(text, tag):
    m = re.search(rf'<{re.escape(tag)}>(.*?)</{re.escape(tag)}>', text, re.DOTALL)
    return m.group(1) if m else None


def record_from_wfx_text(text):
    '''Parse the operator records of a WFX text into the dictionary of
    :func:`scf_operator_record` (keys absent from the file are ``None``).'''
    rec = {'integral_classes': None, 'small_small_model': None, 'small_small_model_energy': None,
           'small_component_charges': None, 'native_energy_terms': None,
           'two_electron_approximation': None, 'xc_functional': None}
    body = _span(text, 'AIM Two-Electron Integral Classes')
    if body is not None:
        vals = [int(x) for x in body.split()]
        if len(vals) != 4 or any(v not in (0, 1) for v in vals):
            raise ValueError('invalid <AIM Two-Electron Integral Classes>')
        rec['integral_classes'] = tuple(vals)
    body = _span(text, 'AIM Small-Small Model')
    if body is not None:
        toks = body.split()
        if len(toks) != 1 or toks[0] not in SS_MODELS:
            raise ValueError('invalid <AIM Small-Small Model>')
        rec['small_small_model'] = toks[0]
    body = _span(text, 'AIM Small-Small Model Energy Hartree')
    if body is not None:
        rec['small_small_model_energy'] = float(body.split()[0].replace('D', 'E'))
    body = _span(text, 'AIM Small Component Atomic Charges')
    if body is not None:
        rec['small_component_charges'] = np.asarray([float(x.replace('D', 'E')) for x in body.split()])
    body = _span(text, 'AIM Native Energy Terms')
    if body is not None:
        state, identity, terms = '', '', []
        for line in body.splitlines():
            toks = line.split(None, 1)
            if not toks:
                continue
            if toks[0] == 'STATE':
                state = toks[1].strip() if len(toks) > 1 else ''
            elif toks[0] == 'IDENTITY':
                identity = toks[1].strip() if len(toks) > 1 else ''
            else:
                terms.append((toks[0], float(toks[1].split()[0].replace('D', 'E'))))
        rec['native_energy_terms'] = {'state': state, 'identity': identity, 'terms': terms}
    body = _span(text, 'AIM Two-Electron Approximation')
    if body is not None:
        fields = {}
        for line in body.splitlines():
            toks = line.split(None, 1)
            if len(toks) == 2:
                fields[toks[0]] = toks[1].strip()
        rec['two_electron_approximation'] = {
            'method': fields.get('METHOD', ''), 'aux_basis': fields.get('AUX_BASIS', ''),
            'robust': int(fields.get('ROBUST', '0')),
        }
    body = _span(text, 'AIM Exchange-Correlation Functional')
    if body is not None:
        rec['xc_functional'] = body.strip()
    return rec


# ---------------------------------------------------------------------------
# AIM-H5 /system
# ---------------------------------------------------------------------------

def record_to_h5(g_sys, rec, put_str_scalar, put_str_array):
    '''Write the operator record under ``/system`` (the ``put_*`` helpers are those of
    :mod:`pyscf.tools.aimh5_format`).'''
    if rec.get('integral_classes') is not None:
        g_sys.create_dataset('two_electron_integral_classes',
                             data=np.asarray(rec['integral_classes'], dtype=np.int32))
    if rec.get('small_small_model') is not None:
        put_str_scalar(g_sys, 'small_small_model', rec['small_small_model'])
    if rec.get('small_small_model_energy') is not None:
        g_sys.create_dataset('small_small_model_energy_hartree',
                             data=np.float64(rec['small_small_model_energy']))
    if rec.get('small_component_charges') is not None:
        g_sys.create_dataset('small_component_atomic_charges',
                             data=np.asarray(rec['small_component_charges'], dtype=np.float64))
    man = rec.get('native_energy_terms')
    if man is not None:
        g_man = g_sys.create_group('native_energy_terms')
        put_str_scalar(g_man, 'state', man['state'])
        put_str_scalar(g_man, 'identity', man['identity'])
        put_str_array(g_man, 'names', [n for n, _ in man['terms']], min_len=32)
        g_man.create_dataset('values_hartree', data=np.asarray([v for _, v in man['terms']], dtype=np.float64))
    app = rec.get('two_electron_approximation')
    if app is not None:
        g_app = g_sys.create_group('two_electron_approximation')
        put_str_scalar(g_app, 'method', app['method'])
        put_str_scalar(g_app, 'aux_basis', app['aux_basis'])
        g_app.create_dataset('robust', data=np.int32(int(app['robust'])))
    if rec.get('xc_functional'):
        put_str_scalar(g_sys, 'xc_functional', rec['xc_functional'])


def record_from_h5(g_sys, decode_str):
    '''Read the operator record of ``/system`` (``decode_str`` as in aimh5_format).'''
    rec = {'integral_classes': None, 'small_small_model': None, 'small_small_model_energy': None,
           'small_component_charges': None, 'native_energy_terms': None,
           'two_electron_approximation': None, 'xc_functional': None}
    if 'two_electron_integral_classes' in g_sys:
        rec['integral_classes'] = tuple(int(x) for x in np.asarray(g_sys['two_electron_integral_classes'][:]))
    if 'small_small_model' in g_sys:
        rec['small_small_model'] = decode_str(g_sys['small_small_model'][()])
    if 'small_small_model_energy_hartree' in g_sys:
        rec['small_small_model_energy'] = float(g_sys['small_small_model_energy_hartree'][()])
    if 'small_component_atomic_charges' in g_sys:
        rec['small_component_charges'] = np.asarray(g_sys['small_component_atomic_charges'][:], dtype=np.float64)
    if 'native_energy_terms' in g_sys:
        g_man = g_sys['native_energy_terms']
        names = [decode_str(x) for x in np.asarray(g_man['names'][:]).tolist()]
        values = np.asarray(g_man['values_hartree'][:], dtype=np.float64)
        rec['native_energy_terms'] = {
            'state': decode_str(g_man['state'][()]) if 'state' in g_man else '',
            'identity': decode_str(g_man['identity'][()]) if 'identity' in g_man else '',
            'terms': list(zip(names, [float(v) for v in values])),
        }
    if 'two_electron_approximation' in g_sys:
        g_app = g_sys['two_electron_approximation']
        rec['two_electron_approximation'] = {
            'method': decode_str(g_app['method'][()]), 'aux_basis': decode_str(g_app['aux_basis'][()]),
            'robust': int(g_app['robust'][()]),
        }
    if 'xc_functional' in g_sys:
        rec['xc_functional'] = decode_str(g_sys['xc_functional'][()])
    return rec
