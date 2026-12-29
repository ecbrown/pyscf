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

'''
Direct in-memory ``ctypes`` bridge between PySCF wavefunctions (`SCF`, `FCI`,
`CASSCF` / `SA-CASSCF`, `KRGASSCF` / `KRCASSCF` / `KRRASSCF` / `KUGASSCF`,
`X2C` / `4c-DHF`, and ECP `<EDF>` core restoration) and the optional ISO C17
``libaim`` library (`pyscf/lib/aim/aim.{h,c}`).
'''

import ctypes
from ctypes import c_char_p, c_double, c_int32, c_int64, c_void_p, POINTER
import os
import sys
import tempfile
import threading
import warnings
import numpy as np
import scipy.linalg

from pyscf import gto
from pyscf import lib
from pyscf import scf
from pyscf import mcscf
from pyscf import fci
from pyscf.data.elements import ELEMENTS
from pyscf.tools import aim_operator
from pyscf.tools import aimh5_format
from pyscf.tools import wfx_format

# ---------------------------------------------------------------------------
# Public aim.h Constants
# ---------------------------------------------------------------------------

AIM_KGRID_AUTO = 0

AIM_EXEC_SERIAL = 0
AIM_EXEC_OPENMP = 1
AIM_EXEC_OSTHREAD = 2
AIM_EXEC_CUSTOM = 3

AIM_SYM_C1 = 0
AIM_SYM_MAXIMAL = 1

AIM_LINALG_INTERNAL = 0
AIM_LINALG_FETCH = 1
AIM_LINALG_SYSTEM = 2

AIM_FMT_UNKNOWN = 0
AIM_FMT_WFN_CLASSIC = 1
AIM_FMT_WIDE_WFN = 2
AIM_FMT_WFX_1_0 = 3
AIM_FMT_PGA_WFX_2_0 = 4
AIM_FMT_WFX_3_0 = 5
AIM_FMT_H5 = 6

AIM_OK = 0
AIM_ERR_ARG = -1
AIM_ERR_NOMEM = -2
AIM_ERR_RANGE = -3
AIM_ERR_IO = -4
AIM_ERR_PARSE = -5
AIM_ERR_CONVERGE = -6
AIM_ERR_UNSUPPORTED = -8

AIM_XC_UNAVAILABLE = 5

_BCC_LI_REFUSED_A = 5.728312
_ROCKSALT_LIH_REFUSED_A = 7.137742
_ROCKSALT_LIH_MAX_A = 22.0 / 3.0**0.5

_STATUS_TEXT = {
    AIM_ERR_ARG: 'invalid argument or input value',
    AIM_ERR_NOMEM: 'out of memory',
    AIM_ERR_RANGE: 'out of range',
    AIM_ERR_IO: 'input/output error',
    AIM_ERR_PARSE: 'incomplete or inconsistent data',
    AIM_ERR_CONVERGE: 'not converged',
    AIM_ERR_UNSUPPORTED: ('unsupported: the data cannot be represented, or do not '
                          'determine the requested quantity'),
}


def _status_text(rc):
    return f'status {rc}: {_STATUS_TEXT.get(rc, "unknown status")}'


_IGNORED_GRID_NOTE = (
    'libaim 0.0.2 integrates basins adaptively; {names} is ignored (the fixed '
    'quadrature grids of libaim 0.0.1 no longer exist)'
)


def _warn_ignored_grid(n_theta, n_phi, n_rad):
    '''DeprecationWarning for fixed-grid arguments that libaim 0.0.2 ignores.'''
    given = [name for name, value in
             (('n_theta', n_theta), ('n_phi', n_phi), ('n_rad', n_rad)) if value is not None]
    if given:
        warnings.warn(_IGNORED_GRID_NOTE.format(names=', '.join(given)),
                      DeprecationWarning, stacklevel=3)


AIM_CELL_CLOSURE_LIMIT = 0.01  # electrons


class AIMCellClosureError(RuntimeError):
    '''The atomic basins of a cell do not add up to the electrons of the cell, so no
    populations are returned.  ``n_sum`` is what the basins hold, ``n_cell`` what
    the cell has.
    '''

    def __init__(self, n_sum, n_cell):
        super().__init__(
            f'AIM: the basins of the cell hold {n_sum:.6f} electrons and the cell has {n_cell:.6f} '
            f'(difference {n_sum - n_cell:+.6f}, limit {AIM_CELL_CLOSURE_LIMIT}): the basin boundaries '
            'of the crystal integration of libaim are wrong for this cell, so no populations are '
            'returned.  libaim 1.2.0 can take a mirror plane between two equal atoms as the boundary '
            'of a basin that does not reach it (rock-salt LiH, for one).')
        self.n_sum = n_sum
        self.n_cell = n_cell


def _non_nuclear_text(maxima):
    return '; '.join(
        f'the density has a maximum at no nucleus, at ({p[0]:.6f}, {p[1]:.6f}, {p[2]:.6f}) bohr, '
        f'density {rho:.6e} e/bohr^3' for p, rho in maxima)


# What `aim run` does with such a maximum.  AIM 1.2.0 drops some real, weak ones; 1.3.0 keeps them all.
_AIM_RUN_MAXIMA = (
    "AIM 1.2.0's `aim run` on an exported file (export_wfx or export_h5) gives each maximum a basin "
    'of its own except for some very weak ones; AIM 1.3.0 will keep these maxima too.')

# With a pseudopotential no basin interaction energy is given, and what is given is of the valence density.
_NO_BIE_PSEUDOPOTENTIAL = (
    'No basin interaction energies: at least one atom has a pseudopotential, whose one-electron operator is not '
    'partitioned.')
_VALENCE_KINETIC = 'Kinetic integrals and L(Omega) are those of the valence density.'
_RESTORED_KINETIC = (
    'Kinetic integrals are those of the valence density; L(Omega) is that of the density with the restored core.')
_UNVERIFIED_CORE = (
    'The library could not verify the region around a replaced core; compare the sum of N with the number of '
    'electrons.')


class AIMNonNuclearMaximumError(RuntimeError):
    '''The density has a maximum at no nucleus (Li2 has one at the bond midpoint).  The
    atom-by-atom integration would spread its electrons over the atoms on no topological
    ground, so no atomic table and no basin interaction energies are given.  ``maxima``
    lists ``(position, density)`` for each such maximum.
    '''

    def __init__(self, maxima, aim_run=True):
        super().__init__(
            'AIM: no atomic basins for this wavefunction: ' + _non_nuclear_text(maxima) +
            '. The atom-by-atom integration would spread its electrons over the atoms on no '
            'topological ground. No atomic table and no basin interaction energies are given.' +
            (' ' + _AIM_RUN_MAXIMA if aim_run else ''))
        self.maxima = maxima


class AIMHeldNucleusError(RuntimeError):
    '''An all-electron nucleus has no density maximum of its own within 0.3 bohr (AIM CONVENTIONS.md, K3):
    it lies in the basin of another maximum, so no atomic table and no basin interaction
    energies are given.  ``atoms`` lists ``(index, name, position, nearest maximum, distance)``
    for each such nucleus, the last two None when no maximum is listed, and ``maxima`` the
    density maxima at no nucleus as :class:`AIMNonNuclearMaximumError` does.
    '''

    def __init__(self, atoms, radius, maxima=(), aim_run=True):
        lines = []
        for _, name, xyz, peak, distance in atoms:
            line = (f'atom {name} at ({xyz[0]:.6f}, {xyz[1]:.6f}, {xyz[2]:.6f}) bohr has no density '
                    'maximum of its own')
            if peak is None:
                line += ' (no maximum is listed)'
            else:
                line += (f'; the nearest maximum is at ({peak[0]:.6f}, {peak[1]:.6f}, {peak[2]:.6f}) bohr, '
                         f'{distance:.6f} bohr away')
            lines.append(line)
        if maxima:
            lines.append(_non_nuclear_text(maxima))
        super().__init__(
            'AIM: no atomic basins for this wavefunction: ' + '; '.join(lines) +
            f'. Each all-electron nucleus needs a maximum of its own within {radius:g} bohr. No atomic table and no '
            'basin interaction energies are given.' +
            ('' if not aim_run else ' ' + (_AIM_RUN_MAXIMA if maxima else
             '`aim run` on an exported file (export_wfx or export_h5) reports the multinuclear basin.')))
        self.atoms = atoms
        self.maxima = list(maxima)


class AIMNoShellError(RuntimeError):
    '''A core replaced by a pseudopotential or ECP has no shell toward another nucleus: the valence density (without
    the core densities that are put back) has no maximum on the line to it within min(2.2, 0.48 d) bohr of the
    core, d the distance.  ``atoms`` lists ``(index, index of the other nucleus, reach in bohr)``.
    '''

    def __init__(self, atoms, symbols):
        super().__init__('\n'.join(
            ["AIM: No atomic table: the valence density alone does not have the molecule's basins; use an "
             'all-electron calculation.'] +
            [f'{symbols[a]} (centre {a + 1}): no density maximum on the line to {symbols[b]} (centre {b + 1}) within '
             f'{reach:.3f} bohr.' for a, b, reach in atoms]))
        self.atoms = list(atoms)


class AIMSeparateShellError(RuntimeError):
    '''The shell of a replaced core that is put back as a core density has a density maximum of its own.  libaim
    1.2.0 knows one maximum per nucleus and cannot give that shell to its atom.  ``atoms`` lists their indices.
    '''

    def __init__(self, atoms, symbols):
        super().__init__('\n'.join(
            f'AIM: No atomic table: the shell of {symbols[a]} (centre {a + 1}) is separate from its restored core; '
            'AIM 1.2.0 cannot assign it; use an all-electron calculation.' for a in atoms))
        self.atoms = list(atoms)


class AIMNotZeroFluxError(RuntimeError):
    '''Next to a replaced core the basin surfaces are not zero-flux surfaces of the density: |L(Omega)| of some
    basin exceeds 1e-4 hartree.  ``atoms`` lists ``(index, L)`` of those basins.
    '''

    def __init__(self, atoms, symbols):
        super().__init__('\n'.join(
            ['AIM: No atomic table: the basin surfaces are not zero-flux surfaces of the density: |L(Omega)| exceeds '
             '1e-4 hartree.'] +
            [f'{symbols[a]} (centre {a + 1}): L(Omega) = {value:.2E} hartree.' for a, value in atoms] +
            ['A core is replaced by a pseudopotential, and the surfaces around it cannot be placed reliably.',
             'Use an all-electron calculation (AIM-III).']))
        self.atoms = list(atoms)


AIM_HOST_REFUSED = -101  # lib/aim/aim_host_basins.c
AIM_HOST_NO_SHELL = -102
AIM_HOST_NOT_ZERO_FLUX = -103
AIM_HOST_SEPARATE_SHELL = -104
AIM_HOST_FLUX_LIMIT = 1e-4  # hartree, HOST_FLUX_LIMIT there

AIM_CP_DEGENERATE = 0
AIM_CP_ATTRACTOR = 1
AIM_CP_BOND = 2
AIM_CP_RING = 3
AIM_CP_CAGE = 4

_CP_TYPE_NAMES = {
    AIM_CP_DEGENERATE: 'degenerate',
    AIM_CP_ATTRACTOR: 'attractor',
    AIM_CP_BOND: 'bond',
    AIM_CP_RING: 'ring',
    AIM_CP_CAGE: 'cage',
}


# ---------------------------------------------------------------------------
# C17 Struct Layouts Matching aim.h
# ---------------------------------------------------------------------------

class AIMCP(ctypes.Structure):
    _fields_ = [
        ('xyz', c_double * 3),
        ('rho', c_double),
        ('grad_norm', c_double),
        ('hess_eig', c_double * 3),
        ('laplacian', c_double),
        ('krawczyk_radius', c_double),
        ('rank', c_int32),
        ('signature', c_int32),
        ('type', c_int32),
        ('local_test_passed', c_int32),
    ]


class AIMAtomResult(ctypes.Structure):
    _fields_ = [
        ('atom_index', c_int32),
        ('nuclear_charge', c_double),
        ('center', c_double * 3),
        ('N', c_double),
        ('q', c_double),
        ('dipole', c_double * 3),
        ('volume', c_double),
        ('G', c_double),
        ('K', c_double),
        ('L', c_double),
        ('reserved_energy', c_double),
        ('V_BIE', c_double),
        ('E_BIE', c_double),
        ('dV_surf', c_double),
        ('lambda_loc', c_double),
        ('host_basin', c_int32),
    ]


# ---------------------------------------------------------------------------
# Lazy Load & Bind libaim.so (optional build via -DENABLE_AIM=ON)
# ---------------------------------------------------------------------------

_p_i32 = POINTER(c_int32)
_p_f64 = POINTER(c_double)

_libaim = None
_libaim_lock = threading.Lock()

# The oldest release of libaim whose interface the structures above mirror.
_AIM_MIN_VERSION = (1, 2, 0)


def _check_libaim_version(dll):
    version = (int(dll.aim_version_major()), int(dll.aim_version_minor()), int(dll.aim_version_patch()))
    if version < _AIM_MIN_VERSION:
        raise RuntimeError(
            f'libaim {".".join(map(str, version))} ({dll._name}) is older than '
            f'{".".join(map(str, _AIM_MIN_VERSION))}; rebuild pyscf/lib with -DENABLE_AIM=ON')


def _check_libaim_layout(dll):
    '''Refuse a ``libaim`` whose structures differ from their ctypes mirrors in size or field
    offsets: it would write an array of them with another stride than the one read here.'''
    for which, struct in enumerate((AIMCP, AIMAtomResult)):
        mirror = [ctypes.sizeof(struct)] + [getattr(struct, name).offset for name, _ in struct._fields_]
        built = (c_int64 * (len(mirror) + 1))()
        n = max(int(dll.aim_host_struct_layout(which, built, len(built))), 0)
        if list(built[:n]) != mirror:
            raise RuntimeError(
                f'{struct.__name__} does not mirror the structure of {dll._name} (size and offsets '
                f'{mirror} here, {list(built[:n])} in the library); rebuild pyscf/lib')


AIM_HOST_ADAPTER_VERSION = 5  # aim_host_adapter_version of lib/aim/aim_host_basins.c


def _check_libaim_adapter(dll):
    '''Refuse a ``libaim`` built before the last change of the host adapter's arguments: it
    would ignore the new ones and give an atomic table where none exists.'''
    version = None
    if hasattr(dll, 'aim_host_adapter_version'):
        dll.aim_host_adapter_version.argtypes = []
        dll.aim_host_adapter_version.restype = c_int32
        version = int(dll.aim_host_adapter_version())
    if version != AIM_HOST_ADAPTER_VERSION:
        raise RuntimeError(
            f'{dll._name} was built before the maxima checks of the host adapter; rebuild '
            'pyscf/lib with -DENABLE_AIM=ON')


def _bind_libaim(dll):
    # 1. Version & metadata
    dll.aim_version_major.argtypes = []
    dll.aim_version_major.restype = c_int32
    dll.aim_version_minor.argtypes = []
    dll.aim_version_minor.restype = c_int32
    dll.aim_version_patch.argtypes = []
    dll.aim_version_patch.restype = c_int32
    dll.aim_has_openmp.argtypes = []
    dll.aim_has_openmp.restype = c_int32
    dll.aim_linalg_tier.argtypes = []
    dll.aim_linalg_tier.restype = c_int32
    dll.aim_shell_ncomp.argtypes = [c_int32, c_int32]
    dll.aim_shell_ncomp.restype = c_int32

    dll.aim_keith_type_to_lxyz.argtypes = [c_int32, _p_i32]
    dll.aim_keith_type_to_lxyz.restype = c_int32
    dll.aim_lxyz_to_keith_type.argtypes = [c_int32, c_int32, c_int32]
    dll.aim_lxyz_to_keith_type.restype = c_int32

    # Context
    dll.aim_ctx_create.argtypes = [c_int32, c_int32]
    dll.aim_ctx_create.restype = c_void_p
    dll.aim_ctx_backend.argtypes = [c_void_p]
    dll.aim_ctx_backend.restype = c_int32
    dll.aim_ctx_num_threads.argtypes = [c_void_p]
    dll.aim_ctx_num_threads.restype = c_int32
    dll.aim_ctx_destroy.argtypes = [c_void_p]
    dll.aim_ctx_destroy.restype = None

    # 3. Wavefunctions, AIM-WFX-3.0 & AIM HDF5
    dll.aim_wfn_create_gto.argtypes = [
        c_int32, _p_f64, _p_f64,
        c_int32, _p_i32, _p_i32, _p_i32, _p_f64, _p_f64,
        c_int32, c_int32, c_int32, _p_f64, _p_f64,
    ]
    dll.aim_wfn_create_gto.restype = c_void_p

    dll.aim_wfn_create_raw_prims.argtypes = [
        c_int32, _p_f64, _p_f64,
        c_int32, _p_i32, _p_i32, _p_i32, _p_f64,
        c_int32, _p_f64, _p_f64, _p_f64,
        c_int32, _p_f64, _p_i32, _p_i32,
    ]
    dll.aim_wfn_create_raw_prims.restype = c_void_p

    dll.aim_wfn_from_geometry.argtypes = [
        c_void_p, c_int32, _p_f64, _p_f64, c_int32, c_int32, _p_f64,
    ]
    dll.aim_wfn_from_geometry.restype = c_void_p

    dll.aim_wfn_scf_flag.argtypes = [c_void_p]
    dll.aim_wfn_scf_flag.restype = ctypes.c_char_p

    dll.aim_wfn_set_edf_primitives.argtypes = [
        c_void_p, c_int32, _p_i32, _p_i32, _p_f64, _p_f64,
    ]
    dll.aim_wfn_set_edf_primitives.restype = c_int32

    dll.aim_wfn_set_cumulant_modes.argtypes = [c_void_p, c_int32, _p_f64, _p_f64]
    dll.aim_wfn_set_cumulant_modes.restype = c_int32
    dll.aim_wfn_set_1e_exact_cumulant.argtypes = [c_void_p]
    dll.aim_wfn_set_1e_exact_cumulant.restype = c_int32
    dll.aim_wfn_set_rhf_exchange_cumulant.argtypes = [c_void_p]
    dll.aim_wfn_set_rhf_exchange_cumulant.restype = c_int32

    dll.aim_wfn_set_active_2rdm.argtypes = [
        c_void_p, c_int32, _p_i32, c_int32, _p_i32, _p_f64, _p_f64, _p_f64,
    ]
    dll.aim_wfn_set_active_2rdm.restype = c_int32

    dll.aim_wfn_load_file.argtypes = [c_char_p, _p_i32, _p_f64, _p_i32, _p_i32]
    dll.aim_wfn_load_file.restype = c_void_p
    dll.aim_wfn_load_wfx.argtypes = [c_char_p, _p_i32]
    dll.aim_wfn_load_wfx.restype = c_void_p

    dll.aim_wfn_write_wide_wfn.argtypes = [c_void_p, c_char_p]
    dll.aim_wfn_write_wide_wfn.restype = c_int32
    dll.aim_wfn_write_wfx3.argtypes = [c_void_p, c_char_p]
    dll.aim_wfn_write_wfx3.restype = c_int32

    dll.aim_has_hdf5.argtypes = []
    dll.aim_has_hdf5.restype = c_int32
    dll.aim_wfx_to_h5.argtypes = [c_char_p, c_char_p]
    dll.aim_wfx_to_h5.restype = c_int32
    dll.aim_h5_to_wfx.argtypes = [c_char_p, c_char_p]
    dll.aim_h5_to_wfx.restype = c_int32

    dll.aim_wfn_nao.argtypes = [c_void_p]
    dll.aim_wfn_nao.restype = c_int32
    dll.aim_wfn_natoms.argtypes = [c_void_p]
    dll.aim_wfn_natoms.restype = c_int32
    dll.aim_wfn_nelec.argtypes = [c_void_p]
    dll.aim_wfn_nelec.restype = c_double
    dll.aim_wfn_destroy.argtypes = [c_void_p]
    dll.aim_wfn_destroy.restype = None

    # 4 & 5. Integrals & Density Jets
    dll.aim_md_int1e.argtypes = [c_void_p, _p_f64, _p_f64, _p_f64]
    dll.aim_md_int1e.restype = c_int32
    dll.aim_md_int2e_full.argtypes = [c_void_p, c_void_p, _p_f64]
    dll.aim_md_int2e_full.restype = c_int32

    dll.aim_eval_ao_jet.argtypes = [c_void_p, _p_f64, c_int32, _p_f64]
    dll.aim_eval_ao_jet.restype = c_int32

    dll.aim_eval_density_batch.argtypes = [
        c_void_p, c_void_p, c_int64, _p_f64, c_int32, c_int32,
        _p_f64, _p_f64, _p_f64, _p_f64, _p_f64, _p_f64,
    ]
    dll.aim_eval_density_batch.restype = c_int32

    # 6. Critical points & bond paths
    dll.aim_refine_and_certify_cp.argtypes = [
        c_void_p, _p_f64, c_double, POINTER(AIMCP),
    ]
    dll.aim_refine_and_certify_cp.restype = c_int32

    dll.aim_certify_cp_flat.argtypes = [c_void_p, _p_f64, c_double, _p_f64]
    dll.aim_certify_cp_flat.restype = c_int32

    dll.aim_find_critical_points.argtypes = [
        c_void_p, c_void_p, c_int32, POINTER(AIMCP), _p_i32, _p_i32,
    ]
    dll.aim_find_critical_points.restype = c_int32

    dll.aim_trace_bond_path.argtypes = [
        c_void_p, _p_f64, c_int32, c_double, c_int32, _p_f64, _p_i32,
    ]
    dll.aim_trace_bond_path.restype = c_int32

    dll.aim_spacetime_sylvester_4d.argtypes = [_p_f64, c_double, _p_i32]
    dll.aim_spacetime_sylvester_4d.restype = c_int32

    # 7. Maxwell fields
    dll.aim_eval_maxwell_fields_batch.argtypes = [
        c_void_p, c_void_p, c_int64, _p_f64, c_int32,
        _p_f64, _p_f64, _p_f64, _p_f64, _p_f64,
    ]
    dll.aim_eval_maxwell_fields_batch.restype = c_int32

    # 8. Basin + BIE integration
    dll.aim_wfn_pair_density_unavailable.argtypes = [c_void_p, ctypes.c_char_p, ctypes.c_size_t]
    dll.aim_wfn_pair_density_unavailable.restype = c_int32
    dll.aim_wfn_xc_info.argtypes = [c_void_p, _p_i32, _p_f64, _p_f64]
    dll.aim_wfn_xc_info.restype = c_int32
    dll.aim_wfn_set_xc_metadata.argtypes = [c_void_p, c_int32, c_double, c_double]
    dll.aim_wfn_set_xc_metadata.restype = c_int32

    # host adapter (lib/aim/aim_host_basins.c): every atom integrated by itself
    # with tol_E = 3e-4, keeping each basin's convergence report, after every
    # nucleus has been matched to a maximum of the critical-point list.  Arguments:
    # ctx, wfn, Z[natom], xyz[3*natom], compute_bie, sym_mode, unfold_full_orbit,
    # atoms_out, n_unique_out, delta_pair_out, summary_out4, report_out9[9*natom],
    # n_unconverged_out, atomic_number[natom], core_replaced[natom], n_edf, edf_atom[n_edf], edf_type[n_edf],
    # edf_exp[n_edf], edf_coeff[n_edf], n_cps, cps, nucleus_gap_out[4*natom], max_extra, extra_out[4*max_extra],
    # n_extra_out, shell_toward_out[natom], shell_depth_out[natom],
    # shell_apart_out[natom], checks_only.
    dll.aim_host_integrate_basins.argtypes = [
        c_void_p, c_void_p, _p_f64, _p_f64, c_int32, c_int32, c_int32,
        POINTER(AIMAtomResult), _p_i32, _p_f64, _p_f64, _p_f64, _p_i32,
        _p_i32, _p_i32, c_int32, _p_i32, _p_i32, _p_f64, _p_f64, c_int32, POINTER(AIMCP), _p_f64,
        c_int32, _p_f64, _p_i32, _p_i32, _p_f64, _p_i32, c_int32,
    ]
    dll.aim_host_integrate_basins.restype = c_int32
    dll.aim_host_nucleus_radius.argtypes = []
    dll.aim_host_nucleus_radius.restype = c_double
    dll.aim_host_struct_layout.argtypes = [c_int32, POINTER(c_int64), c_int32]
    dll.aim_host_struct_layout.restype = c_int32

    # 9. Periodic solids & Auto-k
    dll.aim_select_kgrid_auto.argtypes = [
        c_int32, _p_f64, _p_f64, c_int32, _p_i32, _p_i32,
    ]
    dll.aim_select_kgrid_auto.restype = c_int32

    dll.aim_crystal_create_bcc_li.argtypes = [c_double, c_int32]
    dll.aim_crystal_create_bcc_li.restype = c_void_p
    dll.aim_crystal_create_rocksalt_lih.argtypes = [c_double, c_int32]
    dll.aim_crystal_create_rocksalt_lih.restype = c_void_p
    dll.aim_crystal_model_from_geometry.argtypes = [c_int32, _p_f64, _p_f64, _p_f64]
    dll.aim_crystal_model_from_geometry.restype = c_void_p

    dll.aim_crystal_kgrid_info.argtypes = [
        c_void_p, _p_i32, _p_i32, _p_i32, _p_f64, _p_i32,
    ]
    dll.aim_crystal_kgrid_info.restype = c_int32
    dll.aim_crystal_destroy.argtypes = [c_void_p]
    dll.aim_crystal_destroy.restype = None

    dll.aim_crystal_eval_density_batch.argtypes = [
        c_void_p, c_void_p, c_int64, _p_f64, c_int32,
        _p_f64, _p_f64, _p_f64, _p_f64,
    ]
    dll.aim_crystal_eval_density_batch.restype = c_int32

    dll.aim_crystal_verify_ws_zero_flux.argtypes = [c_void_p, _p_f64]
    dll.aim_crystal_verify_ws_zero_flux.restype = c_int32

    dll.aim_crystal_torus_topology.argtypes = [c_void_p, _p_i32, _p_i32]
    dll.aim_crystal_torus_topology.restype = c_int32

    dll.aim_crystal_integrate_cell_flat.argtypes = [
        c_void_p, c_void_p, c_int32, _p_f64, _p_f64,
    ]
    dll.aim_crystal_integrate_cell_flat.restype = c_int32


def _ensure_libaim():
    global _libaim
    if _libaim is not None:
        return _libaim
    with _libaim_lock:
        if _libaim is not None:
            return _libaim
        try:
            dll = lib.load_library('libaim')
        except OSError:
            return None
        _check_libaim_version(dll)
        _check_libaim_adapter(dll)
        _bind_libaim(dll)
        _check_libaim_layout(dll)
        _libaim = dll
        return _libaim


def has_direct_libaim():
    '''Return True if the optional compiled ``libaim`` C17 shared library is available.'''
    return _ensure_libaim() is not None


def _require_libaim():
    dll = _ensure_libaim()
    if dll is None:
        raise RuntimeError(
            'Direct libaim C17 bridge is not built; reconfigure pyscf/lib with '
            '-DENABLE_AIM=ON or use pyscf.tools.wfx_format / pyscf.tools.aimh5_format'
        )
    return dll


# ---------------------------------------------------------------------------
# Low-Level Utility Wrappers
# ---------------------------------------------------------------------------

def _as_f64_ptr(arr):
    if arr is None:
        return None
    a = np.ascontiguousarray(arr, dtype=np.float64)
    return a, a.ctypes.data_as(_p_f64)


def _as_i32_ptr(arr):
    if arr is None:
        return None
    a = np.ascontiguousarray(arr, dtype=np.int32)
    return a, a.ctypes.data_as(_p_i32)


def get_version():
    '''Return ``(major, minor, patch)`` version tuple of ``libaim``.'''
    dll = _require_libaim()
    return (
        int(dll.aim_version_major()),
        int(dll.aim_version_minor()),
        int(dll.aim_version_patch()),
    )


def has_openmp():
    '''Return True if ``libaim`` was compiled with OpenMP support.'''
    return bool(_require_libaim().aim_has_openmp())


def linalg_tier():
    '''Return active linear-algebra tier (`0`: C17 internal, `1`: Fetch LAPACK, `2`: System BLAS/LAPACK).'''
    return int(_require_libaim().aim_linalg_tier())


def keith_type_to_lxyz_c(ptype):
    '''Query ``aim_keith_type_to_lxyz`` in ``libaim.so`` for ``ptype`` in ``1..84``.'''
    dll = _require_libaim()
    out = np.zeros(3, dtype=np.int32)
    rc = int(dll.aim_keith_type_to_lxyz(int(ptype), out.ctypes.data_as(_p_i32)))
    if rc != AIM_OK:
        raise ValueError(f'aim_keith_type_to_lxyz({ptype}) failed with code {rc}')
    return (int(out[0]), int(out[1]), int(out[2]))


def lxyz_to_keith_type_c(lx, ly, lz):
    '''Query ``aim_lxyz_to_keith_type`` in ``libaim.so``.'''
    dll = _require_libaim()
    rc = int(dll.aim_lxyz_to_keith_type(int(lx), int(ly), int(lz)))
    if rc < 1:
        raise ValueError(f'aim_lxyz_to_keith_type({lx}, {ly}, {lz}) failed with code {rc}')
    return rc


def select_kgrid_auto(atom_xyz_bohr, lattice_bohr, is_metallic=False):
    r'''Invoke ``aim_select_kgrid_auto`` to infer periodicity
    :math:`d \in \{0, 1, 2, 3\}` (assigning :math:`N_j = 1` along zero or
    vacuum axes with gap :math:`> 12\;\mathrm{bohr}`) and symmetry-preserving
    :math:`\Gamma`-centered :math:`k`-counts (`R_k = 30` bohr for insulators,
    `R_k = 50` bohr for metals).

    Returns:
        dict with ``{'dim_periodic': int, 'nk': (nx, ny, nz), 'n_kpts': int}``.
    '''
    dll = _require_libaim()
    xyz = np.atleast_2d(np.asarray(atom_xyz_bohr, dtype=np.float64))
    if xyz.size == 0:
        n_atoms = 0
        xyz_p = None
    else:
        xyz = np.ascontiguousarray(xyz.reshape(-1, 3), dtype=np.float64)
        n_atoms = int(xyz.shape[0])
        xyz_p = xyz.ctypes.data_as(_p_f64)

    if lattice_bohr is None:
        lat_p = None
        lat_keep = None
    else:
        lat_keep = np.ascontiguousarray(np.asarray(lattice_bohr, dtype=np.float64).reshape(3, 3))
        lat_p = lat_keep.ctypes.data_as(_p_f64)

    dim_out = c_int32(0)
    nk_out = np.ones(3, dtype=np.int32)
    rc = int(dll.aim_select_kgrid_auto(
        n_atoms,
        xyz_p,
        lat_p,
        1 if is_metallic else 0,
        ctypes.byref(dim_out),
        nk_out.ctypes.data_as(_p_i32),
    ))
    _ = lat_keep
    if rc != AIM_OK:
        raise RuntimeError(f'aim_select_kgrid_auto failed with status {rc}')
    nk_tuple = (int(nk_out[0]), int(nk_out[1]), int(nk_out[2]))
    return {
        'dim_periodic': int(dim_out.value),
        'nk': nk_tuple,
        'n_kpts': int(nk_tuple[0] * nk_tuple[1] * nk_tuple[2]),
    }


def _cp_struct_to_dict(cp):
    return {
        'xyz': np.array([cp.xyz[0], cp.xyz[1], cp.xyz[2]], dtype=np.float64),
        'rho': float(cp.rho),
        'grad_norm': float(cp.grad_norm),
        'hess_eig': np.array([cp.hess_eig[0], cp.hess_eig[1], cp.hess_eig[2]], dtype=np.float64),
        'laplacian': float(cp.laplacian),
        'krawczyk_radius': float(cp.krawczyk_radius),
        'rank': int(cp.rank),
        'signature': int(cp.signature),
        'type': int(cp.type),
        'type_name': _CP_TYPE_NAMES.get(int(cp.type), 'unknown'),
        'local_test_passed': bool(cp.local_test_passed),
    }


def _atom_struct_to_dict(ar):
    return {
        'atom_index': int(ar.atom_index),
        'Z': float(ar.nuclear_charge),
        'center': np.array([ar.center[0], ar.center[1], ar.center[2]], dtype=np.float64),
        'N': float(ar.N),
        'q': float(ar.q),
        'dipole': np.array([ar.dipole[0], ar.dipole[1], ar.dipole[2]], dtype=np.float64),
        'volume': float(ar.volume),
        'G': float(ar.G),
        'K': float(ar.K),
        'L': float(ar.L),
        'V_BIE': float(ar.V_BIE),
        'E_BIE': float(ar.E_BIE),
        'dV_surf': float(ar.dV_surf),
        'lambda_loc': float(ar.lambda_loc),
        'host_basin': int(ar.host_basin),
    }


# ---------------------------------------------------------------------------
# Reentrant Execution Context Wrapper
# ---------------------------------------------------------------------------

class AIMContext:
    '''RAII wrapper around ``aim_ctx *``.'''

    def __init__(self, backend=AIM_EXEC_OPENMP, n_threads=0):
        dll = _require_libaim()
        if backend == AIM_EXEC_OPENMP and not has_openmp():
            backend = AIM_EXEC_OSTHREAD
        if n_threads <= 0:
            n_threads = int(lib.num_threads())
        self._ptr = dll.aim_ctx_create(int(backend), int(n_threads))
        if not self._ptr:
            raise MemoryError('aim_ctx_create returned NULL')

    @property
    def ptr(self):
        return self._ptr

    @property
    def backend(self):
        return int(_require_libaim().aim_ctx_backend(self._ptr)) if self._ptr else -1

    @property
    def num_threads(self):
        return int(_require_libaim().aim_ctx_num_threads(self._ptr)) if self._ptr else 0

    def close(self):
        if getattr(self, '_ptr', None):
            dll = _ensure_libaim()
            if dll is not None:
                dll.aim_ctx_destroy(self._ptr)
            self._ptr = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()


# ---------------------------------------------------------------------------
# Periodic Crystal Wrapper (aim_crystal *)
# ---------------------------------------------------------------------------

def _crystal_refusal(call, a_bohr, refused_a):
    if not (np.isfinite(a_bohr) and a_bohr > 0.0):
        why = ('the lattice constant is not a positive finite number (a lattice of zero '
               'volume, such as a slab or a wire, gives zero)')
    elif a_bohr <= refused_a:
        why = (f'the lattice sums of the model would be cut short for a <= {refused_a} bohr; '
               'libaim refuses such cells and builds no default cell in their place')
    else:
        why = 'the model could not be built'
    return f'{call} returned NULL for a = {a_bohr:.6f} bohr: {why}'


def _warn_large_rocksalt(a_bohr):
    if a_bohr > _ROCKSALT_LIH_MAX_A:
        warnings.warn(
            f'AIM rock-salt LiH at a = {a_bohr:.4f} bohr: above 22/sqrt(3) = 12.70 bohr the '
            'lattice sums drop hydrogen images and the basin populations are wrong',
            RuntimeWarning, stacklevel=3)


class AIMCrystal:
    '''Wrapper around ``aim_crystal *`` for periodic Bloch solids, Wigner-Seitz
    zero-flux verification, 3-torus topology, and cell basin integration.
    '''

    def __init__(self, ptr, ctx=None, n_basis_atoms=1):
        if not ptr:
            raise RuntimeError('Failed to construct aim_crystal handle (NULL)')
        self._ptr = ptr
        self._ctx = ctx if ctx is not None else AIMContext()
        self.n_basis_atoms = int(n_basis_atoms)

    @classmethod
    def create_bcc_li(cls, a_bohr=6.597, nk_mp=AIM_KGRID_AUTO, ctx=None):
        '''Built-in BCC lithium model with conventional lattice constant ``a_bohr``.
        Raises RuntimeError where ``libaim`` refuses the cell: ``a_bohr`` not a
        positive finite number, or ``a_bohr <= 5.728312``.
        '''
        dll = _require_libaim()
        ptr = dll.aim_crystal_create_bcc_li(float(a_bohr), int(nk_mp))
        if not ptr:
            raise RuntimeError(_crystal_refusal(
                'aim_crystal_create_bcc_li', float(a_bohr), _BCC_LI_REFUSED_A))
        return cls(ptr, ctx=ctx, n_basis_atoms=1)

    @classmethod
    def create_rocksalt_lih(cls, a_bohr=7.716, nk_mp=AIM_KGRID_AUTO, ctx=None):
        '''Built-in rock-salt LiH model with conventional lattice constant ``a_bohr``.
        Raises RuntimeError where ``libaim`` refuses the cell: ``a_bohr`` not a
        positive finite number, or ``a_bohr <= 7.137742``.  Above 12.70 bohr the
        populations are wrong and a RuntimeWarning is issued.
        '''
        dll = _require_libaim()
        ptr = dll.aim_crystal_create_rocksalt_lih(float(a_bohr), int(nk_mp))
        if not ptr:
            raise RuntimeError(_crystal_refusal(
                'aim_crystal_create_rocksalt_lih', float(a_bohr), _ROCKSALT_LIH_REFUSED_A))
        _warn_large_rocksalt(float(a_bohr))
        return cls(ptr, ctx=ctx, n_basis_atoms=2)

    @classmethod
    def from_geometry(cls, atomic_Z, atom_xyz_bohr, lattice_bohr, ctx=None):
        '''One of the two built-in crystal models: BCC Li for one atom, rock-salt LiH
        otherwise, with the lattice constant ``(2V)^(1/3)`` or ``(4V)^(1/3)`` from
        the cell volume ``V``.  The atoms and the cell shape are not used (a
        RuntimeWarning is issued when they are not those of the model).  Raises
        RuntimeError where ``libaim`` refuses the cell: a cell too small for the
        model, or a lattice of zero volume (a slab or a wire).
        '''
        dll = _require_libaim()
        z_arr, z_p = _as_f64_ptr(atomic_Z)
        xyz_arr, xyz_p = _as_f64_ptr(np.asarray(atom_xyz_bohr, dtype=np.float64).reshape(-1, 3))
        lat_arr, lat_p = _as_f64_ptr(np.asarray(lattice_bohr, dtype=np.float64).reshape(3, 3))
        n_at = int(z_arr.size)
        ptr = dll.aim_crystal_model_from_geometry(n_at, z_p, xyz_p, lat_p)
        _ = (z_arr, xyz_arr, lat_arr)
        n_bas = 1 if n_at == 1 else 2
        volume = abs(float(np.linalg.det(lat_arr.reshape(3, 3))))
        a_model = float(np.cbrt((2.0 if n_at == 1 else 4.0) * volume))
        if not ptr:
            raise RuntimeError(_crystal_refusal(
                'aim_crystal_model_from_geometry', a_model,
                _BCC_LI_REFUSED_A if n_at == 1 else _ROCKSALT_LIH_REFUSED_A))
        z_model = [3] if n_at == 1 else [1, 3]
        if sorted(int(round(z)) for z in z_arr.ravel()) != z_model:
            warnings.warn(
                'AIM: the crystal handle is libaim\'s built-in '
                f'{"BCC Li" if n_at == 1 else "rock-salt LiH"} model at a = {a_model:.4f} bohr '
                'from the cell volume; the given atoms are not used', RuntimeWarning, stacklevel=2)
        if n_at > 1:
            _warn_large_rocksalt(a_model)
        return cls(ptr, ctx=ctx, n_basis_atoms=n_bas)

    def kgrid_info(self):
        dll = _require_libaim()
        dim_p = c_int32(0)
        nk_xyz = np.zeros(3, dtype=np.int32)
        nk_tot = c_int32(0)
        gap_ha = c_double(0.0)
        is_met = c_int32(0)
        rc = int(dll.aim_crystal_kgrid_info(
            self._ptr,
            ctypes.byref(dim_p),
            nk_xyz.ctypes.data_as(_p_i32),
            ctypes.byref(nk_tot),
            ctypes.byref(gap_ha),
            ctypes.byref(is_met),
        ))
        if rc != AIM_OK:
            raise RuntimeError(f'aim_crystal_kgrid_info failed ({rc})')
        return {
            'dim_periodic': int(dim_p.value),
            'nk': (int(nk_xyz[0]), int(nk_xyz[1]), int(nk_xyz[2])),
            'n_kpts': int(nk_tot.value),
            'band_gap_ha': float(gap_ha.value),
            'is_metallic': bool(is_met.value),
        }

    def eval_density(self, coords_bohr, deriv=2):
        dll = _require_libaim()
        pts = np.ascontiguousarray(np.atleast_2d(coords_bohr), dtype=np.float64)
        n_pts = int(pts.shape[0])
        rho = np.zeros(n_pts, dtype=np.float64)
        grad = np.zeros((n_pts, 3), dtype=np.float64) if deriv >= 1 else None
        hess = np.zeros((n_pts, 3, 3), dtype=np.float64) if deriv >= 2 else None
        lap = np.zeros(n_pts, dtype=np.float64) if deriv >= 2 else None

        rc = int(dll.aim_crystal_eval_density_batch(
            self._ctx.ptr,
            self._ptr,
            n_pts,
            pts.ctypes.data_as(_p_f64),
            int(deriv),
            rho.ctypes.data_as(_p_f64),
            grad.ctypes.data_as(_p_f64) if grad is not None else None,
            hess.ctypes.data_as(_p_f64) if hess is not None else None,
            lap.ctypes.data_as(_p_f64) if lap is not None else None,
        ))
        if rc != AIM_OK:
            raise RuntimeError(f'aim_crystal_eval_density_batch failed ({rc})')
        return {'rho': rho, 'grad': grad, 'hess': hess, 'laplacian': lap}

    def verify_ws_zero_flux(self, n_grid_per_face=None):
        '''Largest ``|grad rho . n|`` on the {111} and {100} faces.  libaim 0.0.2
        quadratures the faces adaptively, so ``n_grid_per_face`` is ignored (kept
        only so that existing calls still run).
        '''
        if n_grid_per_face is not None:
            warnings.warn(_IGNORED_GRID_NOTE.format(names='n_grid_per_face'),
                          DeprecationWarning, stacklevel=2)
        dll = _require_libaim()
        flux2 = np.zeros(2, dtype=np.float64)
        rc = int(dll.aim_crystal_verify_ws_zero_flux(
            self._ptr, flux2.ctypes.data_as(_p_f64)
        ))
        if rc != AIM_OK:
            raise RuntimeError(f'aim_crystal_verify_ws_zero_flux failed ({rc})')
        return {'max_flux_111': float(flux2[0]), 'max_flux_100': float(flux2[1])}

    def torus_topology(self):
        '''Critical points per primitive cell, ``chi = n - b + r - c``.  Raises
        RuntimeError (status -8, nothing computed) where the cubic group does not
        map the lattice, the atoms and the k set, with its weights and band
        occupations, onto themselves (a rock-salt cell with an even number of k
        points per axis, for instance).  A RuntimeWarning is issued when ``chi`` is
        not 0, which happens for large cells: the counts are then wrong.
        '''
        dll = _require_libaim()
        nbrc = np.zeros(4, dtype=np.int32)
        euler = c_int32(0)
        rc = int(dll.aim_crystal_torus_topology(
            self._ptr, nbrc.ctypes.data_as(_p_i32), ctypes.byref(euler)
        ))
        if rc != AIM_OK:
            raise RuntimeError(f'aim_crystal_torus_topology failed, {_status_text(rc)}')
        if int(euler.value) != 0:
            warnings.warn(
                f'AIM crystal torus topology: chi = {int(euler.value)}, not 0; '
                'these critical points are wrong', RuntimeWarning, stacklevel=2)
        return {
            'counts_nbrc': (int(nbrc[0]), int(nbrc[1]), int(nbrc[2]), int(nbrc[3])),
            'n': int(nbrc[0]),
            'b': int(nbrc[1]),
            'r': int(nbrc[2]),
            'c': int(nbrc[3]),
            'euler': int(euler.value),
        }

    def integrate_cell(self, n_theta=None, n_phi=None, n_rad=None, sym_mode=AIM_SYM_MAXIMAL):
        '''Basins of the atoms of the primitive cell.  ``AIM_SYM_MAXIMAL`` uses
        one octant times eight only where the cubic group passes the tests of
        :meth:`torus_topology`; otherwise both modes integrate the full sphere and
        ``r_bcp`` is NaN.  libaim 0.0.2 integrates adaptively, so ``n_theta``,
        ``n_phi`` and ``n_rad`` are ignored (kept only so that existing calls
        still run).

        Raises :class:`AIMCellClosureError` when the basins do not hold the electrons
        of the cell to within 0.01: their populations are then not returned.
        '''
        _warn_ignored_grid(n_theta, n_phi, n_rad)
        dll = _require_libaim()
        atoms_flat = np.zeros((self.n_basis_atoms, 8), dtype=np.float64)
        summary = np.zeros(3, dtype=np.float64)
        rc = int(dll.aim_crystal_integrate_cell_flat(
            self._ctx.ptr,
            self._ptr,
            int(sym_mode),
            atoms_flat.ctypes.data_as(_p_f64),
            summary.ctypes.data_as(_p_f64),
        ))
        if rc != AIM_OK:
            raise RuntimeError(f'aim_crystal_integrate_cell_flat failed, {_status_text(rc)}')
        n_sum = float(atoms_flat[:, 1].sum())
        closure = float(summary[0])
        if not abs(closure) <= AIM_CELL_CLOSURE_LIMIT:
            raise AIMCellClosureError(n_sum, n_sum - closure)
        atoms = []
        for ia in range(self.n_basis_atoms):
            row = atoms_flat[ia]
            atoms.append({
                'atom_index': ia,
                'Z': float(row[0]),
                'N': float(row[1]),
                'q': float(row[2]),
                'volume': float(row[3]),
                'G': float(row[4]),
                'K': float(row[5]),
                'L': float(row[6]),
                'r_bcp': float(row[7]),
            })
        return {
            'atoms': atoms,
            'N_closure_error': float(summary[0]),
            'sum_L': float(summary[1]),
            'max_abs_L': float(summary[2]),
        }

    def close(self):
        if getattr(self, '_ptr', None):
            dll = _ensure_libaim()
            if dll is not None:
                dll.aim_crystal_destroy(self._ptr)
            self._ptr = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()


# ---------------------------------------------------------------------------
# Internal Wavefunction Extraction Helpers
# ---------------------------------------------------------------------------

def _merge_large_and_small_primitives(
    prim_c_L, prim_t_L, prim_e_L, quat_L,
    prim_c_S, prim_t_S, prim_e_S, quat_S,
):
    '''Embed Large- and Small-component primitives into a single deduplicated
    primitive table without mixing Large and Small spinor subspaces (`C^2_L (+) C^2_S`).
    '''
    key_map = {}
    all_c, all_t, all_e = [], [], []

    def _reg(c_arr, t_arr, e_arr):
        idx_out = np.empty(c_arr.size, dtype=np.intp)
        for k in range(c_arr.size):
            key = (int(c_arr[k]), int(t_arr[k]), f'{float(e_arr[k]):.14e}')
            pos = key_map.get(key)
            if pos is None:
                pos = len(all_c)
                key_map[key] = pos
                all_c.append(int(c_arr[k]))
                all_t.append(int(t_arr[k]))
                all_e.append(float(e_arr[k]))
            idx_out[k] = pos
        return idx_out

    idx_L = _reg(prim_c_L, prim_t_L, prim_e_L)
    has_S = (quat_S is not None and prim_e_S.size > 0)
    idx_S = _reg(prim_c_S, prim_t_S, prim_e_S) if has_S else None

    n_tot = len(all_c)
    n_sp = quat_L.shape[1]
    qL_emb = np.zeros((n_tot, n_sp, 4), dtype=np.float64)
    qL_emb[idx_L] = quat_L
    qS_emb = None
    if has_S:
        qS_emb = np.zeros((n_tot, n_sp, 4), dtype=np.float64)
        qS_emb[idx_S] = quat_S

    return (
        np.asarray(all_c, dtype=np.int64),
        np.asarray(all_t, dtype=np.int64),
        np.asarray(all_e, dtype=np.float64),
        qL_emb,
        qS_emb,
        idx_L,
    )


def _split_spinors_to_normalized_channels(nuc_coords, prim_c, prim_t, prim_e, quat_L, quat_S, occ_sp):
    '''Convert natural spinors `(quat_L, quat_S)` with occupations `occ_sp` into
    unit-normalized real channel rows `(C_rows, occ_rows)` so both `sum(occ_rows) == N_e`
    and `sum_row occ_row * |phi_row(r)|^2 == psi^+(r) psi(r)` hold to machine precision.
    '''
    S_prim = wfx_format.compute_raw_primitive_overlap(nuc_coords, prim_c, prim_t, prim_e)
    rows = []
    occs = []
    for k in range(occ_sp.size):
        nk = float(occ_sp[k])
        if nk <= 1e-15:
            continue
        blocks = [quat_L[:, k, c] for c in range(4)]
        if quat_S is not None:
            blocks.extend([quat_S[:, k, c] for c in range(4)])
        for vec in blocks:
            w_c = float(vec @ (S_prim @ vec))
            if w_c > 1e-16:
                rows.append(vec / np.sqrt(w_c))
                occs.append(nk * w_c)
    if not rows:
        rows.append(np.zeros(prim_e.size, dtype=np.float64))
        occs.append(0.0)
    return np.vstack(rows), np.asarray(occs, dtype=np.float64)


def _build_full_spinor_1rdm_2rdm_from_krgasscf(mc, g1_act, g2_act):
    '''Assemble the full occupied `(2*(ncore+nact))` spinor 1-RDM and chemist 2-RDM.'''
    nc_sp = 2 * int(mc.ncore_pairs)
    na_sp = 2 * int(mc.nact_pairs)
    nocc_sp = nc_sp + na_sp

    D1 = np.zeros((nocc_sp, nocc_sp), dtype=np.complex128)
    G2 = np.zeros((nocc_sp, nocc_sp, nocc_sp, nocc_sp), dtype=np.complex128)

    if nc_sp > 0:
        eye_c = np.eye(nc_sp, dtype=np.complex128)
        D1[:nc_sp, :nc_sp] = eye_c
        G2[:nc_sp, :nc_sp, :nc_sp, :nc_sp] = (
            np.einsum('ij,kl->ijkl', eye_c, eye_c) - np.einsum('il,kj->ijkl', eye_c, eye_c)
        )
    if na_sp > 0:
        c_sl = slice(0, nc_sp)
        a_sl = slice(nc_sp, nocc_sp)
        D1[a_sl, a_sl] = g1_act
        G2[a_sl, a_sl, a_sl, a_sl] = g2_act
        if nc_sp > 0:
            eye_c = np.eye(nc_sp, dtype=np.complex128)
            cc_aa = np.einsum('ij,tu->ijtu', eye_c, g1_act)
            ca_ac = -np.einsum('ij,tu->ituj', eye_c, g1_act)
            G2[c_sl, c_sl, a_sl, a_sl] = cc_aa
            G2[a_sl, a_sl, c_sl, c_sl] = cc_aa.transpose(2, 3, 0, 1)
            G2[c_sl, a_sl, a_sl, c_sl] = ca_ac
            G2[a_sl, c_sl, c_sl, a_sl] = ca_ac.transpose(2, 3, 0, 1)
    return D1, G2


def _build_slater_uhf_exchange_modes(mo_a_prim_rows, occ_a, mo_b_prim_rows, occ_b):
    '''Exact alpha-alpha + beta-beta Slater exchange cumulant modes (`lambda = -n_i n_j`)
    for unrestricted / open-shell single-determinant wavefunctions.
    '''
    lams = []
    mats = []
    for rows, occs in ((mo_a_prim_rows, occ_a), (mo_b_prim_rows, occ_b)):
        n_sp = rows.shape[0]
        for i in range(n_sp):
            ni = float(occs[i])
            if ni <= 1e-12:
                continue
            ci = rows[i]
            for j in range(i, n_sp):
                nj = float(occs[j])
                if nj <= 1e-12:
                    continue
                cj = rows[j]
                fac = 1.0 if i == j else np.sqrt(2.0)
                lams.append(-ni * nj)
                mats.append(0.5 * fac * (np.outer(ci, cj) + np.outer(cj, ci)))
    if not lams:
        return np.zeros(0, dtype=np.float64), np.zeros((0, 0, 0), dtype=np.float64)
    return np.asarray(lams, dtype=np.float64), np.stack(mats, axis=0)


# ---------------------------------------------------------------------------
# Main AIM Class
# ---------------------------------------------------------------------------

class AIM:
    r'''Direct in-memory ``libaim`` wavefunction & AIM / 3D Punctured-Maxwell
    basin interaction energy (BIE) analyzer for PySCF objects and wavefunction files.

    Supported ``mf_or_mc`` inputs:
      - ``scf.hf.RHF``, ``scf.rohf.ROHF``, ``scf.uhf.UHF``, ``dft.rks.RKS``, ``dft.uks.UKS``
      - ``scf.ghf.GHF``, ``x2c.SCF`` (`scf.X2C`), ``scf.dhf.DHF`` / ``scf.dhf.RDHF`` (`4c`)
      - ``fci`` solvers (`fci.FCI(mf).run()` or `(fcisolver, mf_or_mo)`)
      - ``mcscf.CASSCF`` / ``CASCI`` (single-root, ``state_average_``, and ``state_average_mix_``)
      - ``pyscf.mcscf.krgasscf.KRGASSCF`` / ``KRCASSCF`` / ``KRRASSCF`` / ``KUGASSCF``
      - Paths (`str` or `os.PathLike`) to `.wfn`, `.wwfn`, `.wfx`, `AIM-WFX-3.0`, or `.h5`/`.aimh5` files
    '''

    def __init__(
        self,
        mf_or_mc,
        state=None,
        use_2rdm=True,
        restore_ecp_edf=True,
        edf_primitives=None,
        mo_coeff=None,
        backend=AIM_EXEC_OPENMP,
        n_threads=0,
        _raw_ptr=None,
        _ctx=None,
    ):
        _require_libaim()
        self._ctx = _ctx if _ctx is not None else AIMContext(backend=backend, n_threads=n_threads)
        self._ptr = None
        self.mol = None
        self.source = mf_or_mc
        self.state = state
        self.use_2rdm = bool(use_2rdm)
        self.restore_ecp_edf = bool(restore_ecp_edf)
        self.edf_primitives = edf_primitives
        self.file_format = AIM_FMT_UNKNOWN
        self.orthonormality_error = 0.0
        self.permutation_repaired = False
        self.edf_info = None
        self._wfx_export_bundle = None
        self._pyscf_source = None
        self._nuclei = None
        self._virial_known = True

        if _raw_ptr is not None:
            self._ptr = _raw_ptr
            return

        if isinstance(mf_or_mc, (str, os.PathLike)):
            self._init_from_file(os.fspath(mf_or_mc))
            return

        if mo_coeff is not None and not isinstance(mf_or_mc, tuple):
            mf_or_mc = (mf_or_mc, mo_coeff)

        self._pyscf_source = mf_or_mc
        self._init_from_pyscf(
            mf_or_mc,
            state=state,
            use_2rdm=self.use_2rdm,
            restore_ecp_edf=restore_ecp_edf,
            edf_primitives=edf_primitives,
        )

    @classmethod
    def from_file(cls, path, backend=AIM_EXEC_OPENMP, n_threads=0):
        '''Load a `.wfn`, `Wide-WFN`, `.wfx`, `AIM-WFX-3.0`, or `AIM HDF5` file via `libaim`.'''
        return cls(path, backend=backend, n_threads=n_threads)

    def _init_from_file(self, path):
        dll = _require_libaim()
        fmt_c = c_int32(0)
        oerr_c = c_double(0.0)
        rep_c = c_int32(0)
        stat_c = c_int32(0)
        ptr = dll.aim_wfn_load_file(
            path.encode('utf-8'),
            ctypes.byref(fmt_c),
            ctypes.byref(oerr_c),
            ctypes.byref(rep_c),
            ctypes.byref(stat_c),
        )
        if not ptr or int(stat_c.value) != AIM_OK:
            hint = ''
            if int(stat_c.value) == AIM_ERR_UNSUPPORTED:
                hint = ('; a four-component (spinor) file is read by the aim command line '
                        '(aim run --in-wfx or --in-h5), not by this scalar loader')
            raise RuntimeError(
                f'aim_wfn_load_file({path!r}) failed, {_status_text(int(stat_c.value))}{hint}'
            )
        self._ptr = ptr
        self.file_format = int(fmt_c.value)
        self.orthonormality_error = float(oerr_c.value)
        self.permutation_repaired = bool(rep_c.value)

    def _resolve_nuclear_charges_and_edf(self, mol, restore_ecp_edf, edf_primitives):
        if edf_primitives is not None:
            edf = dict(edf_primitives)
            if 'true_nuclear_charges' in edf and edf['true_nuclear_charges'] is not None:
                z_arr = np.asarray(edf['true_nuclear_charges'], dtype=np.float64)
            else:
                z_arr = np.array([
                    float(mol.atom_charge(ia) + (mol.atom_nelec_core(ia) if hasattr(mol, 'atom_nelec_core') else 0))
                    for ia in range(mol.natm)
                ], dtype=np.float64)
            return z_arr, edf

        has_ecp = bool(getattr(mol, 'has_ecp', lambda: False)())
        if restore_ecp_edf and has_ecp:
            edf = wfx_format.build_default_ecp_edf_primitives(mol)
            if edf is not None:
                return edf['true_nuclear_charges'], edf

        z_arr = np.asarray(mol.atom_charges(), dtype=np.float64)
        return z_arr, None

    def _attach_edf_if_present(self, edf):
        if edf is None or len(edf.get('exponents', [])) == 0:
            return
        dll = _require_libaim()
        c0_arr, c0_p = _as_i32_ptr(np.asarray(edf['centers'], dtype=np.int32) - 1)
        t_arr, t_p = _as_i32_ptr(edf['types'])
        e_arr, e_p = _as_f64_ptr(edf['exponents'])
        w_arr, w_p = _as_f64_ptr(edf['coefficients'])
        rc = int(dll.aim_wfn_set_edf_primitives(
            self._ptr, int(e_arr.size), c0_p, t_p, e_p, w_p
        ))
        _ = (c0_arr, t_arr, e_arr, w_arr)
        if rc != AIM_OK:
            raise RuntimeError(f'aim_wfn_set_edf_primitives failed ({rc})')
        self.edf_info = edf

    def _create_raw_prims_handle(
        self,
        atomic_Z,
        atom_xyz,
        prim_centers_1based,
        prim_types,
        prim_exps,
        mo_occ,
        mo_C_rowmajor,
        rdm1_mo_optional=None,
        check_unit_mos=1,
    ):
        dll = _require_libaim()
        z_arr, z_p = _as_f64_ptr(atomic_Z)
        xyz_arr, xyz_p = _as_f64_ptr(np.asarray(atom_xyz, dtype=np.float64).reshape(-1, 3))
        ctr0_arr, ctr0_p = _as_i32_ptr(np.asarray(prim_centers_1based, dtype=np.int32) - 1)
        typ_arr, typ_p = _as_i32_ptr(prim_types)
        lxyz_mat = np.array(
            [wfx_format.keith_type_to_lxyz(int(t)) for t in prim_types], dtype=np.int32
        )
        lxyz_arr, lxyz_p = _as_i32_ptr(lxyz_mat)
        exp_arr, exp_p = _as_f64_ptr(prim_exps)
        occ_arr, occ_p = _as_f64_ptr(mo_occ)
        C_arr, C_p = _as_f64_ptr(mo_C_rowmajor)
        if rdm1_mo_optional is not None:
            rdm_arr, rdm_p = _as_f64_ptr(rdm1_mo_optional)
        else:
            rdm_arr, rdm_p = None, None

        oerr_c = c_double(0.0)
        rep_c = c_int32(0)
        stat_c = c_int32(0)
        ptr = dll.aim_wfn_create_raw_prims(
            int(z_arr.size), z_p, xyz_p,
            int(exp_arr.size), ctr0_p, typ_p, lxyz_p, exp_p,
            int(occ_arr.size), occ_p, C_p, rdm_p,
            int(check_unit_mos),
            ctypes.byref(oerr_c),
            ctypes.byref(rep_c),
            ctypes.byref(stat_c),
        )
        _ = (z_arr, xyz_arr, ctr0_arr, typ_arr, lxyz_arr, exp_arr, occ_arr, C_arr, rdm_arr)
        if not ptr or int(stat_c.value) != AIM_OK:
            raise RuntimeError(
                f'aim_wfn_create_raw_prims failed, {_status_text(int(stat_c.value))}'
            )
        self._ptr = ptr
        self._nuclei = (z_arr.copy(), np.array(xyz_arr, dtype=np.float64).reshape(-1, 3))
        self.orthonormality_error = float(oerr_c.value)
        self.permutation_repaired = bool(rep_c.value)

    def _set_active_2rdm(
        self,
        n_inact,
        inact_idx,
        n_act,
        act_idx,
        ref_mo_C_rowmajor,
        rdm1_act,
        rdm2_act_chem,
    ):
        dll = _require_libaim()
        in_keep, in_p = (_as_i32_ptr(inact_idx) if inact_idx is not None else (None, None))
        ac_keep, ac_p = (_as_i32_ptr(act_idx) if act_idx is not None else (None, None))
        C_keep, C_p = (_as_f64_ptr(ref_mo_C_rowmajor) if ref_mo_C_rowmajor is not None else (None, None))
        d1_keep, d1_p = _as_f64_ptr(rdm1_act)
        p2_keep, p2_p = _as_f64_ptr(rdm2_act_chem)
        rc = int(dll.aim_wfn_set_active_2rdm(
            self._ptr,
            int(n_inact),
            in_p,
            int(n_act),
            ac_p,
            C_p,
            d1_p,
            p2_p,
        ))
        _ = (in_keep, ac_keep, C_keep, d1_keep, p2_keep)
        if rc != AIM_OK:
            raise RuntimeError(f'aim_wfn_set_active_2rdm failed, {_status_text(rc)}')

    def _set_cumulant_modes(self, lambdas, ao_mats):
        dll = _require_libaim()
        l_keep, l_p = _as_f64_ptr(lambdas)
        m_keep, m_p = _as_f64_ptr(ao_mats)
        rc = int(dll.aim_wfn_set_cumulant_modes(
            self._ptr, int(l_keep.size), l_p, m_p
        ))
        _ = (l_keep, m_keep)
        if rc != AIM_OK:
            raise RuntimeError(f'aim_wfn_set_cumulant_modes failed, {_status_text(rc)}')

    def _init_from_pyscf(self, obj, state, use_2rdm, restore_ecp_edf, edf_primitives):
        from pyscf.mcscf.krgasscf import KRGASSCF

        if isinstance(obj, tuple) and len(obj) == 2:
            fci_obj, ref_obj = obj
            self._init_from_fci(fci_obj, ref_obj, state, use_2rdm, restore_ecp_edf, edf_primitives)
            return

        if aimh5_format._is_ccsd_like(obj) or aimh5_format._is_mp2_like(obj):
            # Such an object has mo_coeff of its reference: building the handle from them would
            # analyse the SCF determinant under the name of the correlated method.
            raise NotImplementedError(
                f'AIM({type(obj).__name__}): the in-process bridge has no correlated natural-orbital '
                'handle for MP2 or CCSD, and refuses to analyse their reference determinant under their '
                'name. Export with write_aimh5(obj) (natural orbitals of the correlated 1-RDM, pair '
                'density marked unavailable), or pass the reference SCF object for a determinant analysis.')

        if isinstance(obj, KRGASSCF):
            self._init_from_krgasscf(obj, state, use_2rdm, restore_ecp_edf, edf_primitives)
            return

        if isinstance(obj, mcscf.casci.CASBase):
            self._init_from_casscf(obj, state, use_2rdm, restore_ecp_edf, edf_primitives)
            return

        if isinstance(obj, fci.direct_spin1.FCISolver) or (
            hasattr(obj, 'ci') and hasattr(obj, 'make_rdm12') and not isinstance(obj, scf.hf.SCF)
        ):
            self._init_from_fci(obj, None, state, use_2rdm, restore_ecp_edf, edf_primitives)
            return

        if isinstance(obj, scf.hf.SCF) or hasattr(obj, 'mo_coeff'):
            self._init_from_scf(obj, use_2rdm, restore_ecp_edf, edf_primitives)
            return

        raise TypeError(f'Unsupported wavefunction object for AIM: {type(obj)!r}')

    def _init_from_casscf(self, mc, state, use_2rdm, restore_ecp_edf, edf_primitives):
        mol = mc.mol
        self.mol = mol
        atomic_Z, edf = self._resolve_nuclear_charges_and_edf(mol, restore_ecp_edf, edf_primitives)
        coords = mol.atom_coords()

        mo_coeff = np.asarray(mc.mo_coeff, dtype=np.float64)
        nao, nmo = mo_coeff.shape
        ncore = int(mc.ncore)
        ncas = int(mc.ncas)

        is_sa = isinstance(mc.ci, (list, tuple)) and hasattr(mc, 'weights')
        if is_sa:
            if hasattr(mc.fcisolver, 'states_make_rdm12'):
                dm1_list, dm2_list = mc.fcisolver.states_make_rdm12(mc.ci, ncas, mc.nelecas)
            else:
                pairs = [mc.fcisolver.make_rdm12(c, ncas, mc.nelecas) for c in mc.ci]
                dm1_list = [p[0] for p in pairs]
                dm2_list = [p[1] for p in pairs]

            if state is None:
                weights = np.asarray(mc.weights, dtype=np.float64)
                weights = weights / np.sum(weights)
                rdm1_act = np.einsum('k,kpq->pq', weights, dm1_list)
                rdm2_act = np.einsum('k,kpqrs->pqrs', weights, dm2_list)
                e_tot = float(np.dot(weights, mc.e_states)) if hasattr(mc, 'e_states') else float(mc.e_tot)
            else:
                rdm1_act = np.asarray(dm1_list[int(state)], dtype=np.float64)
                rdm2_act = np.asarray(dm2_list[int(state)], dtype=np.float64)
                e_tot = float(mc.e_states[int(state)]) if hasattr(mc, 'e_states') else float(mc.e_tot)
        else:
            ci_use = mc.ci[int(state)] if (state is not None and isinstance(mc.ci, (list, tuple))) else mc.ci
            rdm1_act, rdm2_act = mc.fcisolver.make_rdm12(ci_use, ncas, mc.nelecas)
            e_tot = float(mc.e_tot)

        rdm1_act = 0.5 * (np.asarray(rdm1_act, dtype=np.float64) + np.asarray(rdm1_act, dtype=np.float64).T)
        rdm2_act = np.asarray(rdm2_act, dtype=np.float64)

        D_mo = np.zeros((nmo, nmo), dtype=np.float64)
        if ncore > 0:
            D_mo[:ncore, :ncore] = 2.0 * np.eye(ncore)
        if ncas > 0:
            D_mo[ncore:ncore + ncas, ncore:ncore + ncas] = rdm1_act

        prim_c, prim_t, prim_e, ext_mo_prim = wfx_format.unfold_mo_to_raw_primitives(mol, mo_coeff)
        mo_C_orig = np.ascontiguousarray(ext_mo_prim.T, dtype=np.float64)
        dummy_occ = np.diag(D_mo).copy()

        self._create_raw_prims_handle(
            atomic_Z, coords, prim_c, prim_t, prim_e, dummy_occ, mo_C_orig,
            rdm1_mo_optional=D_mo, check_unit_mos=1,
        )
        if use_2rdm and (ncore + ncas > 0):
            self._set_active_2rdm(ncore, None, ncas, None, mo_C_orig, rdm1_act, rdm2_act)
        self._attach_edf_if_present(edf)

        nat_occ, nat_u = np.linalg.eigh(D_mo)
        order = np.argsort(-nat_occ)
        nat_occ = np.maximum(nat_occ[order], 0.0)
        nat_mo = mo_coeff @ nat_u[:, order]

        act_idx_1based = list(range(ncore + 1, ncore + ncas + 1))
        self._wfx_export_bundle = {
            'mol': mol,
            'mo_coeff': mo_coeff,
            'core_mo_coeff': nat_mo,
            'core_mo_occ': nat_occ,
            'energy_tot': e_tot,
            'mult': int(mol.spin) + 1,
            'model': f'SA-CASSCF({ncas}o)' if is_sa else f'CASSCF({ncas}o)',
            'state_rdms': [{'state_idx': 1, 'kind': 'CI_UNRELAXED', 'rdm': D_mo}],
            'active_2rdms': (
                {'act_idx': act_idx_1based, 'states': [{'state_idx': 1, 'rdm2': rdm2_act}]}
                if (use_2rdm and ncas > 0) else None
            ),
            'edf_primitives': edf,
            'nuclear_charges_override': atomic_Z,
        }

    def _init_from_fci(self, fci_obj, ref_obj, state, use_2rdm, restore_ecp_edf, edf_primitives):
        mol = fci_obj.mol
        if ref_obj is not None:
            if isinstance(ref_obj, scf.hf.SCF):
                mol = ref_obj.mol
                mo_coeff = np.asarray(ref_obj.mo_coeff, dtype=np.float64)
            else:
                mo_coeff = np.asarray(ref_obj, dtype=np.float64)
        elif getattr(fci_obj, 'mo_coeff', None) is not None:
            mo_coeff = np.asarray(fci_obj.mo_coeff, dtype=np.float64)
        elif getattr(fci_obj, '_scf', None) is not None:
            mo_coeff = np.asarray(fci_obj._scf.mo_coeff, dtype=np.float64)
        else:
            mf_tmp = scf.RHF(mol) if mol.spin == 0 else scf.ROHF(mol)
            mf_tmp.conv_tol = 1e-13
            mf_tmp.kernel()
            mo_coeff = np.asarray(mf_tmp.mo_coeff, dtype=np.float64).copy()
            defaults = getattr(fci_obj.kernel, '__defaults__', None)
            if defaults and isinstance(defaults[0], np.ndarray) and defaults[0].ndim == 2:
                h1_ref = defaults[0]
                h1_cur = mo_coeff.T @ mf_tmp.get_hcore() @ mo_coeff
                if h1_ref.shape == h1_cur.shape:
                    signs = np.ones(mo_coeff.shape[1], dtype=np.float64)
                    for q in range(1, mo_coeff.shape[1]):
                        p_best = int(np.argmax(np.abs(h1_ref[:q, q])))
                        if abs(h1_ref[p_best, q]) > 1e-10 and abs(h1_cur[p_best, q]) > 1e-10:
                            if (h1_cur[p_best, q] * signs[p_best]) * h1_ref[p_best, q] < 0.0:
                                signs[q] = -1.0
                    mo_coeff = mo_coeff * signs[None, :]

        self.mol = mol
        # a solver keeps no reference object: a virial ratio is written only when its one-electron matrix is
        # that of the reference whose orbitals are used here
        if isinstance(ref_obj, scf.hf.SCF):
            mf_ref = ref_obj
        elif ref_obj is not None:
            mf_ref = None
        elif getattr(fci_obj, 'mo_coeff', None) is not None:
            mf_ref = getattr(fci_obj, '_scf', None)
        else:
            mf_ref = getattr(fci_obj, '_scf', None)
            if mf_ref is None:
                mf_ref = mf_tmp  # the branch above that ran a fresh SCF
        self._virial_known = aim_operator.fci_h1_matches(fci_obj, mf_ref, mo_coeff)
        atomic_Z, edf = self._resolve_nuclear_charges_and_edf(mol, restore_ecp_edf, edf_primitives)
        coords = mol.atom_coords()
        nmo = mo_coeff.shape[1]

        e_raw = getattr(fci_obj, 'e_tot', getattr(fci_obj, 'eci', 0.0))
        ci_all = fci_obj.ci
        if isinstance(ci_all, (list, tuple)):
            if state is None:
                n_r = len(ci_all)
                w = np.ones(n_r, dtype=np.float64) / float(n_r)
                pairs = [fci_obj.make_rdm12(c, nmo, mol.nelec) for c in ci_all]
                rdm1_act = sum(wk * p[0] for wk, p in zip(w, pairs))
                rdm2_act = sum(wk * p[1] for wk, p in zip(w, pairs))
                e_tot = float(np.mean(e_raw))
            else:
                rdm1_act, rdm2_act = fci_obj.make_rdm12(ci_all[int(state)], nmo, mol.nelec)
                e_tot = float(e_raw[int(state)]) if np.ndim(e_raw) > 0 else float(e_raw)
        else:
            rdm1_act, rdm2_act = fci_obj.make_rdm12(ci_all, nmo, mol.nelec)
            e_tot = float(e_raw)

        rdm1_act = 0.5 * (np.asarray(rdm1_act, dtype=np.float64) + np.asarray(rdm1_act, dtype=np.float64).T)
        rdm2_act = np.asarray(rdm2_act, dtype=np.float64)

        prim_c, prim_t, prim_e, ext_mo_prim = wfx_format.unfold_mo_to_raw_primitives(mol, mo_coeff)
        mo_C_orig = np.ascontiguousarray(ext_mo_prim.T, dtype=np.float64)
        dummy_occ = np.diag(rdm1_act).copy()

        self._create_raw_prims_handle(
            atomic_Z, coords, prim_c, prim_t, prim_e, dummy_occ, mo_C_orig,
            rdm1_mo_optional=rdm1_act, check_unit_mos=1,
        )
        if use_2rdm:
            self._set_active_2rdm(0, None, nmo, None, mo_C_orig, rdm1_act, rdm2_act)
        self._attach_edf_if_present(edf)

        nat_occ, nat_u = np.linalg.eigh(rdm1_act)
        order = np.argsort(-nat_occ)
        nat_occ = np.maximum(nat_occ[order], 0.0)
        nat_mo = mo_coeff @ nat_u[:, order]

        self._wfx_export_bundle = {
            'mol': mol,
            'mo_coeff': mo_coeff,
            'core_mo_coeff': nat_mo,
            'core_mo_occ': nat_occ,
            'energy_tot': e_tot,
            'mult': int(mol.spin) + 1,
            'model': 'FCI',
            'state_rdms': [{'state_idx': 1, 'kind': 'CI_UNRELAXED', 'rdm': rdm1_act}],
            'active_2rdms': (
                {'act_idx': list(range(1, nmo + 1)), 'states': [{'state_idx': 1, 'rdm2': rdm2_act}]}
                if use_2rdm else None
            ),
            'edf_primitives': edf,
            'nuclear_charges_override': atomic_Z,
        }

    def _init_from_krgasscf(self, mc, state, use_2rdm, restore_ecp_edf, edf_primitives):
        mol = mc.mol
        self.mol = mol
        if not mc.converged:
            warnings.warn(f'AIM: this {type(mc).__name__} calculation did not converge; its orbitals and CI '
                          'vectors are analysed as they are', RuntimeWarning, stacklevel=3)
        atomic_Z, edf = self._resolve_nuclear_charges_and_edf(mol, restore_ecp_edf, edf_primitives)
        coords = mol.atom_coords()

        if state is None:
            if mc._last_state_data is not None:
                g1_sp = mc._last_state_data['g1_sa']
                g2_sp = mc._last_state_data['g2_sa']
            else:
                pairs = [mc.fcisolver.make_rdm12(c) for c in mc.ci]
                g1_sp = sum(w * p[0] for w, p in zip(mc.weights, pairs))
                g2_sp = sum(w * p[1] for w, p in zip(mc.weights, pairs))
            e_tot = float(mc.e_tot)
        else:
            g1_sp, g2_sp = mc.fcisolver.make_rdm12(mc.ci[int(state)])
            e_tot = float(mc.e_states[int(state)])

        unf = wfx_format.unfold_spinors_to_quaternion_primitives(
            mol, mc._scf, mc.mo_coeff, c_light=mc.c_light
        )
        ua_L, ub_L = unf['ua_L'], unf['ub_L']

        if mc.basis_kind == '4c':
            D_occ_sp, _ = _build_full_spinor_1rdm_2rdm_from_krgasscf(mc, g1_sp, g2_sp)
            nocc_sp = D_occ_sp.shape[0]
            D_full_sp = np.zeros((mc.n_spinors, mc.n_spinors), dtype=np.complex128)
            D_full_sp[:nocc_sp, :nocc_sp] = D_occ_sp
            occ_sp, U_sp = scipy.linalg.eigh(0.5 * (D_full_sp + D_full_sp.conj().T))
            ord_sp = np.argsort(-occ_sp)
            occ_sp = np.maximum(occ_sp[ord_sp], 0.0)
            U_sp = U_sp[:, ord_sp]

            unf_nat = wfx_format.unfold_spinors_to_quaternion_primitives(
                mol, mc._scf, mc.mo_coeff @ U_sp, c_light=mc.c_light
            )
            p_c, p_t, p_e, qL_emb, qS_emb, _ = _merge_large_and_small_primitives(
                unf_nat['prim_centers_L'], unf_nat['prim_types_L'], unf_nat['prim_exps_L'], unf_nat['quat_L'],
                unf_nat['prim_centers_S'], unf_nat['prim_types_S'], unf_nat['prim_exps_S'], unf_nat['quat_S'],
            )
            C_rows, occ_rows = _split_spinors_to_normalized_channels(
                coords, p_c, p_t, p_e, qL_emb, qS_emb, occ_sp
            )
            self._create_raw_prims_handle(
                atomic_Z, coords, p_c, p_t, p_e, occ_rows, C_rows,
                rdm1_mo_optional=None, check_unit_mos=0,
            )
            self._attach_edf_if_present(edf)
            return

        is_collinear_real = (
            np.max(np.abs(np.imag(ua_L))) < 1e-11
            and np.max(np.abs(np.imag(ub_L))) < 1e-11
            and np.max(np.abs(ua_L[:, 1::2])) < 1e-11
            and np.max(np.abs(ub_L[:, 0::2])) < 1e-11
            and np.max(np.abs(ua_L[:, 0::2] - ub_L[:, 1::2])) < 1e-11
        )
        if is_collinear_real:
            C_spatial = np.ascontiguousarray(np.real(ua_L[:, 0::2]), dtype=np.float64)
            nmo = C_spatial.shape[1]
            ncore = int(mc.ncore_pairs)
            ncas = int(mc.nact_pairs)
            rdm1_act = np.real(g1_sp[0::2, 0::2] + g1_sp[1::2, 1::2])
            rdm1_act = 0.5 * (rdm1_act + rdm1_act.T)
            rdm2_act = np.real(
                g2_sp[0::2, 0::2, 0::2, 0::2]
                + g2_sp[0::2, 0::2, 1::2, 1::2]
                + g2_sp[1::2, 1::2, 0::2, 0::2]
                + g2_sp[1::2, 1::2, 1::2, 1::2]
            )
            D_mo = np.zeros((nmo, nmo), dtype=np.float64)
            if ncore > 0:
                D_mo[:ncore, :ncore] = 2.0 * np.eye(ncore)
            if ncas > 0:
                D_mo[ncore:ncore + ncas, ncore:ncore + ncas] = rdm1_act

            prim_c, prim_t, prim_e, ext_mo_prim = wfx_format.unfold_mo_to_raw_primitives(mol, C_spatial)
            mo_C_orig = np.ascontiguousarray(ext_mo_prim.T, dtype=np.float64)
            self._create_raw_prims_handle(
                atomic_Z, coords, prim_c, prim_t, prim_e, np.diag(D_mo).copy(), mo_C_orig,
                rdm1_mo_optional=D_mo, check_unit_mos=1,
            )
            if use_2rdm and (ncore + ncas > 0):
                self._set_active_2rdm(ncore, None, ncas, None, mo_C_orig, rdm1_act, rdm2_act)
            self._attach_edf_if_present(edf)

            nat_occ, nat_u = np.linalg.eigh(D_mo)
            order = np.argsort(-nat_occ)
            self._wfx_export_bundle = {
                'mol': mol,
                'mo_coeff': C_spatial,
                'core_mo_coeff': C_spatial @ nat_u[:, order],
                'core_mo_occ': np.maximum(nat_occ[order], 0.0),
                'energy_tot': e_tot,
                'mult': max(1, (mol.nelectron % 2) + 1),
                'model': f'{mc.hamiltonian_label}-{mc.__class__.__name__}',
                'state_rdms': [{'state_idx': 1, 'kind': 'CI_UNRELAXED', 'rdm': D_mo}],
                'active_2rdms': (
                    {
                        'act_idx': list(range(ncore + 1, ncore + ncas + 1)),
                        'states': [{'state_idx': 1, 'rdm2': rdm2_act}],
                    }
                    if (use_2rdm and ncas > 0) else None
                ),
                'edf_primitives': edf,
                'nuclear_charges_override': atomic_Z,
            }
            return

        D_occ_sp, G2_occ_sp = _build_full_spinor_1rdm_2rdm_from_krgasscf(mc, g1_sp, g2_sp)
        nocc_sp = D_occ_sp.shape[0]
        D_full_sp = np.zeros((mc.n_spinors, mc.n_spinors), dtype=np.complex128)
        D_full_sp[:nocc_sp, :nocc_sp] = D_occ_sp

        C_NO, occ_no, scalar_rdms = wfx_format._build_scalar_natural_orbitals_from_spinors(
            mol, ua_L, ub_L, [D_full_sp]
        )
        D_scalar = scalar_rdms[0]
        s_ao = mol.intor_symmetric('int1e_ovlp')
        ua_no = (C_NO.T @ s_ao) @ ua_L[:, :nocc_sp]
        ub_no = (C_NO.T @ s_ao) @ ub_L[:, :nocc_sp]

        keep_idx = (
            np.arange(C_NO.shape[1], dtype=np.int32)
            if C_NO.shape[1] <= 40
            else np.where(occ_no > 1e-16)[0].astype(np.int32)
        )
        if keep_idx.size == 0:
            keep_idx = np.arange(min(C_NO.shape[1], max(1, mol.nelectron)), dtype=np.int32)
        n_sp_act = int(keep_idx.size)

        ua_k = ua_no[keep_idx]
        ub_k = ub_no[keep_idx]
        M_pq_PQ = (
            np.einsum('pP,qQ->pqPQ', ua_k.conj(), ua_k)
            + np.einsum('pP,qQ->pqPQ', ub_k.conj(), ub_k)
        )
        rdm1_sp = np.real(np.einsum('pqPQ,PQ->pq', M_pq_PQ, D_occ_sp, optimize=True))
        rdm1_sp = 0.5 * (rdm1_sp + rdm1_sp.T)
        rdm2_sp = np.real(
            np.einsum('pqPQ,rsRS,PQRS->pqrs', M_pq_PQ, M_pq_PQ, G2_occ_sp, optimize=True)
        )

        prim_c, prim_t, prim_e, ext_mo_prim = wfx_format.unfold_mo_to_raw_primitives(mol, C_NO)
        mo_C_orig = np.ascontiguousarray(ext_mo_prim.T, dtype=np.float64)
        self._create_raw_prims_handle(
            atomic_Z, coords, prim_c, prim_t, prim_e, occ_no.copy(), mo_C_orig,
            rdm1_mo_optional=D_scalar, check_unit_mos=1,
        )
        if use_2rdm and n_sp_act > 0:
            self._set_active_2rdm(0, None, n_sp_act, keep_idx, mo_C_orig, rdm1_sp, rdm2_sp)
        self._attach_edf_if_present(edf)

        self._wfx_export_bundle = {
            'mol': mol,
            'mo_coeff': C_NO,
            'core_mo_coeff': C_NO,
            'core_mo_occ': occ_no,
            'energy_tot': e_tot,
            'mult': max(1, (mol.nelectron % 2) + 1),
            'model': f'{mc.hamiltonian_label}-{mc.__class__.__name__}',
            'state_rdms': [{'state_idx': 1, 'kind': 'CI_UNRELAXED', 'rdm': D_scalar}],
            'active_2rdms': (
                {
                    'act_idx': [int(i) + 1 for i in keep_idx],
                    'states': [{'state_idx': 1, 'rdm2': rdm2_sp}],
                }
                if (use_2rdm and n_sp_act > 0) else None
            ),
            'edf_primitives': edf,
            'nuclear_charges_override': atomic_Z,
        }

    def _scf_export_extras(self, mf):
        '''Keywords of ``write_wfx`` that describe the SCF operator: the native-operator record and,
        for a Kohn-Sham state, the unavailable pair density.  The libaim handle of a Kohn-Sham
        determinant is also marked, so that no BIE is computed from the determinant under the energy
        of a functional.'''
        extras = {'operator_record': aim_operator.scf_operator_record(mf)}
        if aim_operator._is_ks(mf):
            extras['pair_density_unavailable'] = True
            extras['xc_tier'] = AIM_XC_UNAVAILABLE
            dll = _require_libaim()
            rc = int(dll.aim_wfn_set_xc_metadata(self._ptr, AIM_XC_UNAVAILABLE, float('nan'), 0.0))
            if rc != AIM_OK:
                raise RuntimeError(f'aim_wfn_set_xc_metadata failed, {_status_text(rc)}')
        return extras

    def _init_from_scf(self, mf, use_2rdm, restore_ecp_edf, edf_primitives):
        mol = mf.mol
        self.mol = mol
        atomic_Z, edf = self._resolve_nuclear_charges_and_edf(mol, restore_ecp_edf, edf_primitives)
        coords = mol.atom_coords()
        e_tot = float(getattr(mf, 'e_tot', 0.0))

        if isinstance(mf, scf.dhf.DHF):
            n2c = mol.nao_2c()
            pos_mo = np.asarray(mf.mo_coeff[:, n2c:], dtype=np.complex128)
            pos_occ = np.asarray(mf.mo_occ[n2c:], dtype=np.float64)
            occ_mask = pos_occ > 1e-14
            unf = wfx_format.unfold_spinors_to_quaternion_primitives(mol, mf, pos_mo[:, occ_mask])
            p_c, p_t, p_e, qL_emb, qS_emb, _ = _merge_large_and_small_primitives(
                unf['prim_centers_L'], unf['prim_types_L'], unf['prim_exps_L'], unf['quat_L'],
                unf['prim_centers_S'], unf['prim_types_S'], unf['prim_exps_S'], unf['quat_S'],
            )
            C_rows, occ_rows = _split_spinors_to_normalized_channels(
                coords, p_c, p_t, p_e, qL_emb, qS_emb, pos_occ[occ_mask]
            )
            self._create_raw_prims_handle(
                atomic_Z, coords, p_c, p_t, p_e, occ_rows, C_rows,
                rdm1_mo_optional=None, check_unit_mos=0,
            )
            self._attach_edf_if_present(edf)
            return

        if isinstance(mf, scf.ghf.GHF) or (hasattr(mf, 'with_x2c') and np.iscomplexobj(mf.mo_coeff)):
            mo_sp = np.asarray(mf.mo_coeff, dtype=np.complex128)
            occ_sp = np.asarray(mf.mo_occ, dtype=np.float64)
            occ_mask = occ_sp > 1e-14
            unf = wfx_format.unfold_spinors_to_quaternion_primitives(mol, mf, mo_sp[:, occ_mask])
            C_rows, occ_rows = _split_spinors_to_normalized_channels(
                coords, unf['prim_centers_L'], unf['prim_types_L'], unf['prim_exps_L'],
                unf['quat_L'], None, occ_sp[occ_mask],
            )
            self._create_raw_prims_handle(
                atomic_Z, coords, unf['prim_centers_L'], unf['prim_types_L'], unf['prim_exps_L'],
                occ_rows, C_rows, rdm1_mo_optional=None, check_unit_mos=0,
            )
            self._attach_edf_if_present(edf)
            return

        is_uhf = isinstance(mf.mo_coeff, (tuple, list)) or (
            isinstance(mf.mo_coeff, np.ndarray) and mf.mo_coeff.ndim == 3
        )
        if is_uhf:
            mo_a = np.asarray(mf.mo_coeff[0], dtype=np.float64)
            mo_b = np.asarray(mf.mo_coeff[1], dtype=np.float64)
            occ_a = np.asarray(mf.mo_occ[0], dtype=np.float64)
            occ_b = np.asarray(mf.mo_occ[1], dtype=np.float64)
            idx_a = np.where(occ_a > 1e-14)[0]
            idx_b = np.where(occ_b > 1e-14)[0]

            mo_ab = np.hstack([mo_a[:, idx_a], mo_b[:, idx_b]])
            prim_c, prim_t, prim_e, prim_ab = wfx_format.unfold_mo_to_raw_primitives(mol, mo_ab)
            na_occ = idx_a.size
            rows_a = np.ascontiguousarray(prim_ab[:, :na_occ].T, dtype=np.float64)
            rows_b = np.ascontiguousarray(prim_ab[:, na_occ:].T, dtype=np.float64)
            C_rows = np.vstack([rows_a, rows_b])
            occ_rows = np.concatenate([occ_a[idx_a], occ_b[idx_b]])

            self._create_raw_prims_handle(
                atomic_Z, coords, prim_c, prim_t, prim_e, occ_rows, C_rows,
                rdm1_mo_optional=None, check_unit_mos=0,
            )
            if use_2rdm and occ_rows.sum() > 1.05:
                lams, mats = _build_slater_uhf_exchange_modes(rows_a, occ_a[idx_a], rows_b, occ_b[idx_b])
                self._set_cumulant_modes(lams, mats)
            self._attach_edf_if_present(edf)

            self._wfx_export_bundle = {
                'mol': mol,
                'mo_coeff': (mo_a, mo_b),
                'mo_occ': (occ_a, occ_b),
                'energy_tot': e_tot,
                'mult': int(mol.spin) + 1,
                'model': mf.__class__.__name__.upper(),
                'edf_primitives': edf,
                'nuclear_charges_override': atomic_Z,
                **self._scf_export_extras(mf),
            }
            return

        mo_coeff = np.asarray(mf.mo_coeff, dtype=np.float64)
        mo_occ = np.asarray(mf.mo_occ, dtype=np.float64)
        open_idx = np.where((mo_occ > 0.5) & (mo_occ < 1.5))[0]
        closed_idx = np.where(mo_occ >= 1.5)[0]

        if open_idx.size > 0 and use_2rdm:
            prim_c, prim_t, prim_e, ext_mo_prim = wfx_format.unfold_mo_to_raw_primitives(mol, mo_coeff)
            mo_C_orig = np.ascontiguousarray(ext_mo_prim.T, dtype=np.float64)
            D_mo = np.diag(mo_occ)
            self._create_raw_prims_handle(
                atomic_Z, coords, prim_c, prim_t, prim_e, mo_occ.copy(), mo_C_orig,
                rdm1_mo_optional=D_mo, check_unit_mos=1,
            )
            no = int(open_idx.size)
            eye_o = np.eye(no, dtype=np.float64)
            rdm2_open = np.einsum('uv,xy->uvxy', eye_o, eye_o) - np.einsum('uy,xv->uvxy', eye_o, eye_o)
            self._set_active_2rdm(
                int(closed_idx.size), closed_idx, no, open_idx, mo_C_orig, eye_o, rdm2_open
            )
            self._attach_edf_if_present(edf)
            self._wfx_export_bundle = {
                'mol': mol,
                'mo_coeff': mo_coeff,
                'core_mo_coeff': mo_coeff,
                'core_mo_occ': mo_occ,
                'energy_tot': e_tot,
                'mult': int(mol.spin) + 1,
                'model': mf.__class__.__name__.upper(),
                'state_rdms': [{'state_idx': 1, 'kind': 'CI_UNRELAXED', 'rdm': D_mo}],
                'active_2rdms': {
                    'act_idx': [int(i) + 1 for i in open_idx],
                    'states': [{'state_idx': 1, 'rdm2': rdm2_open}],
                },
                'edf_primitives': edf,
                'nuclear_charges_override': atomic_Z,
                **self._scf_export_extras(mf),
            }
            return

        occ_idx = np.where(mo_occ > 1e-14)[0]
        if occ_idx.size == 0:
            occ_idx = np.arange(min(1, mo_coeff.shape[1]))
        prim_c, prim_t, prim_e, occ_mo_prim = wfx_format.unfold_mo_to_raw_primitives(
            mol, mo_coeff[:, occ_idx]
        )
        mo_C_occ = np.ascontiguousarray(occ_mo_prim.T, dtype=np.float64)
        self._create_raw_prims_handle(
            atomic_Z, coords, prim_c, prim_t, prim_e, mo_occ[occ_idx], mo_C_occ,
            rdm1_mo_optional=None, check_unit_mos=1,
        )
        self._attach_edf_if_present(edf)
        self._wfx_export_bundle = {
            'mol': mol,
            'mo_coeff': mo_coeff,
            'mo_occ': mo_occ,
            'energy_tot': e_tot,
            'mult': int(mol.spin) + 1,
            'model': mf.__class__.__name__.upper(),
            'edf_primitives': edf,
            'nuclear_charges_override': atomic_Z,
            **self._scf_export_extras(mf),
        }

    # -----------------------------------------------------------------------
    # Basic Properties & Lifecycle
    # -----------------------------------------------------------------------

    @property
    def nao(self):
        return int(_require_libaim().aim_wfn_nao(self._ptr))

    @property
    def natoms(self):
        return int(_require_libaim().aim_wfn_natoms(self._ptr))

    @property
    def nelec(self):
        return float(_require_libaim().aim_wfn_nelec(self._ptr))

    def close(self):
        dll = _ensure_libaim()
        if getattr(self, '_ptr', None):
            if dll is not None:
                dll.aim_wfn_destroy(self._ptr)
            self._ptr = None
        if getattr(self, '_ctx', None):
            self._ctx.close()
            self._ctx = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()

    # -----------------------------------------------------------------------
    # Analytic Density, Maxwell Field, Critical Point, & Basin / BIE Kernels
    # -----------------------------------------------------------------------

    def eval_density(self, coords_bohr, deriv=2, need_kin=True):
        '''Evaluate analytic `rho(r)`, `grad_rho(r)`, `hess_rho(r)`, `laplacian(r)`,
        `G(r)`, `K(r)`, and regional Lagrangian density `L_density(r) = K(r) - G(r)`.
        '''
        dll = _require_libaim()
        pts = np.ascontiguousarray(np.atleast_2d(coords_bohr), dtype=np.float64)
        n_pts = int(pts.shape[0])
        rho = np.zeros(n_pts, dtype=np.float64)
        grad = np.zeros((n_pts, 3), dtype=np.float64) if deriv >= 1 else None
        hess = np.zeros((n_pts, 3, 3), dtype=np.float64) if deriv >= 2 else None
        lap = np.zeros(n_pts, dtype=np.float64) if (deriv >= 2 or need_kin) else None
        G_kin = np.zeros(n_pts, dtype=np.float64) if need_kin else None
        K_kin = np.zeros(n_pts, dtype=np.float64) if need_kin else None

        rc = int(dll.aim_eval_density_batch(
            self._ctx.ptr,
            self._ptr,
            n_pts,
            pts.ctypes.data_as(_p_f64),
            int(deriv),
            1 if need_kin else 0,
            rho.ctypes.data_as(_p_f64),
            grad.ctypes.data_as(_p_f64) if grad is not None else None,
            hess.ctypes.data_as(_p_f64) if hess is not None else None,
            lap.ctypes.data_as(_p_f64) if lap is not None else None,
            G_kin.ctypes.data_as(_p_f64) if G_kin is not None else None,
            K_kin.ctypes.data_as(_p_f64) if K_kin is not None else None,
        ))
        if rc != AIM_OK:
            raise RuntimeError(f'aim_eval_density_batch failed ({rc})')
        return {
            'rho': rho,
            'grad': grad,
            'hess': hess,
            'laplacian': lap,
            'G': G_kin,
            'K': K_kin,
            'L_density': (K_kin - G_kin) if (G_kin is not None and K_kin is not None) else None,
        }

    @property
    def bie_available(self):
        '''False when the data of this wavefunction do not determine the pair density
        (for instance fractional occupations without a 2-RDM, or spinor rows without
        explicit cumulant modes), or when a pseudopotential or ECP is part of the
        one-electron operator, which is not partitioned: no BIE quantity is computed.
        '''
        if self._has_pseudopotential():
            return False
        dll = _require_libaim()
        tier = c_int32(0)
        rc = int(dll.aim_wfn_xc_info(self._ptr, ctypes.byref(tier), None, None))
        if rc != AIM_OK:
            raise RuntimeError(f'aim_wfn_xc_info failed, {_status_text(rc)}')
        return int(tier.value) != AIM_XC_UNAVAILABLE

    @property
    def iqa_available(self):
        '''Deprecated name of :attr:`bie_available` (AIM 0.0.2 renamed IQA to BIE).'''
        warnings.warn('iqa_available is deprecated; use bie_available', DeprecationWarning, stacklevel=2)
        return self.bie_available

    def eval_maxwell_fields(self, coords_bohr, punctured_atom=0):
        '''Evaluate analytical McMurchie-Davidson / Boys-Hermite electrostatic
        potentials, electric fields, and 3D punctured-Maxwell BIE integrand `u_BIE,A(r)`.
        '''
        dll = _require_libaim()
        pts = np.ascontiguousarray(np.atleast_2d(coords_bohr), dtype=np.float64)
        n_pts = int(pts.shape[0])
        phi_tot = np.zeros(n_pts, dtype=np.float64)
        E_tot = np.zeros((n_pts, 3), dtype=np.float64)
        phi_e = np.zeros(n_pts, dtype=np.float64)
        E_e = np.zeros((n_pts, 3), dtype=np.float64)
        u_bie = np.zeros(n_pts, dtype=np.float64)

        want_u = int(punctured_atom) >= 0
        have_u = not want_u or self.bie_available
        if not have_u:
            u_bie[:] = np.nan
            why = (f'{_NO_BIE_PSEUDOPOTENTIAL} u_bie is NaN' if self._has_pseudopotential()
                   else 'the pair density is undetermined; u_bie is NaN')
            warnings.warn(f'AIM: {why}', RuntimeWarning, stacklevel=2)

        rc = int(dll.aim_eval_maxwell_fields_batch(
            self._ctx.ptr,
            self._ptr,
            n_pts,
            pts.ctypes.data_as(_p_f64),
            int(punctured_atom),
            phi_tot.ctypes.data_as(_p_f64),
            E_tot.ctypes.data_as(_p_f64),
            phi_e.ctypes.data_as(_p_f64),
            E_e.ctypes.data_as(_p_f64),
            u_bie.ctypes.data_as(_p_f64) if have_u else None,
        ))
        if rc != AIM_OK:
            raise RuntimeError(f'aim_eval_maxwell_fields_batch failed, {_status_text(rc)}')
        return {
            'phi_tot': phi_tot,
            'E_tot': E_tot,
            'phi_e': phi_e,
            'E_e': E_e,
            'u_bie': u_bie,
        }

    def refine_cp(self, seed_xyz_bohr, krawczyk_box_halfwidth=1e-4):
        dll = _require_libaim()
        seed_arr, seed_p = _as_f64_ptr(np.asarray(seed_xyz_bohr, dtype=np.float64).reshape(3))
        cp = AIMCP()
        rc = int(dll.aim_refine_and_certify_cp(
            self._ptr, seed_p, float(krawczyk_box_halfwidth), ctypes.byref(cp)
        ))
        _ = seed_arr
        if rc == AIM_ERR_CONVERGE:
            last = _cp_struct_to_dict(cp)
            raise RuntimeError(
                'aim_refine_and_certify_cp: Newton refinement from this seed did not '
                f'converge ({_status_text(rc)}); the last iterate {last["xyz"]} is not a '
                'critical point. Try a seed closer to one.')
        if rc != AIM_OK:
            raise RuntimeError(f'aim_refine_and_certify_cp failed, {_status_text(rc)}')
        return _cp_struct_to_dict(cp)

    def _search_critical_points(self, max_cps):
        '''``(n_found, cps, counts_nbrc, euler)`` of libaim's critical-point search.'''
        dll = _require_libaim()
        cp_buf = (AIMCP * max_cps)()
        nbrc = np.zeros(4, dtype=np.int32)
        euler = c_int32(0)
        n_found = int(dll.aim_find_critical_points(
            self._ctx.ptr,
            self._ptr,
            max_cps,
            cp_buf,
            nbrc.ctypes.data_as(_p_i32),
            ctypes.byref(euler),
        ))
        if n_found < 0:
            raise RuntimeError(f'aim_find_critical_points failed, {_status_text(n_found)}')
        if int(euler.value) != 1:
            warnings.warn(
                f'AIM critical-point search: Poincare-Hopf sum is {int(euler.value)}, not 1; '
                'critical points are missing', RuntimeWarning, stacklevel=3)
        return n_found, cp_buf, nbrc, int(euler.value)

    def find_critical_points(self, max_cps=128, _search=None):
        n_found, cp_buf, nbrc, euler = _search or self._search_critical_points(int(max_cps))
        cps = [_cp_struct_to_dict(cp_buf[i]) for i in range(n_found)]
        return {
            'cps': cps,
            'counts_nbrc': (int(nbrc[0]), int(nbrc[1]), int(nbrc[2]), int(nbrc[3])),
            'n': int(nbrc[0]),
            'b': int(nbrc[1]),
            'r': int(nbrc[2]),
            'c': int(nbrc[3]),
            'euler': euler,
        }

    def trace_bond_path(self, bcp_xyz_bohr, direction_sign=1, step_bohr=0.05, max_steps=400,
                        max_step_bohr=None):
        '''Gradient path from a bond critical point.  libaim 0.0.2 advances with an
        adaptive step bounded by ``max_step_bohr``; ``step_bohr`` is the same bound
        under its libaim 0.0.1 name and is used when ``max_step_bohr`` is not given.
        '''
        if max_step_bohr is not None:
            step_bohr = max_step_bohr
        dll = _require_libaim()
        bcp_arr, bcp_p = _as_f64_ptr(np.asarray(bcp_xyz_bohr, dtype=np.float64).reshape(3))
        path = np.zeros((int(max_steps), 3), dtype=np.float64)
        term_atom = c_int32(-1)
        n_pts = int(dll.aim_trace_bond_path(
            self._ptr,
            bcp_p,
            int(direction_sign),
            float(step_bohr),
            int(max_steps),
            path.ctypes.data_as(_p_f64),
            ctypes.byref(term_atom),
        ))
        _ = bcp_arr
        if n_pts < 0:
            raise RuntimeError(f'aim_trace_bond_path failed ({n_pts})')
        return {'path_xyz': path[:n_pts].copy(), 'terminal_atom': int(term_atom.value)}

    def _wfx3_sections(self, *tags):
        '''The numbers of the given sections of the WFX that libaim writes for the
        loaded wavefunction, None for a section it does not have.'''
        dll = _require_libaim()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'nuclei.wfx')
            rc = int(dll.aim_wfn_write_wfx3(self._ptr, path.encode('utf-8')))
            if rc != AIM_OK:
                raise RuntimeError(f'aim_wfn_write_wfx3 failed ({rc})')
            with open(path, encoding='utf-8') as fh:
                text = fh.read()
        out = []
        for tag in tags:
            if f'<{tag}>' not in text:
                out.append(None)
                continue
            body = text.split(f'<{tag}>', 1)[1].split(f'</{tag}>', 1)[0]
            out.append(np.array([float(x.replace('D', 'E')) for x in body.split()]))
        return out

    def _nuclear_framework(self):
        '''``(Z, xyz_bohr)`` of the loaded wavefunction, for the atom records of the
        host basin integration.
        '''
        if self._nuclei is None:
            z_arr, xyz_arr = self._wfx3_sections('Nuclear Charges', 'Nuclear Cartesian Coordinates')
            self._nuclei = (z_arr, xyz_arr.reshape(-1, 3))
        return self._nuclei

    def _core_replaced(self, z_arr):
        '''0 for an all-electron centre, 1 for one whose core electrons (at least one) a
        pseudopotential or ECP replaced and the model core of the EDF section puts back, 2 for
        one that goes without them.  A potential that replaces no electron counts as
        all-electron.  A loaded file tells only which cores are put back: libaim keeps
        no atomic numbers, so a core left out is not seen there.'''
        edf = self._wfx3_sections('EDF Primitive Centers')[0]
        mol = self.mol
        replaced = np.zeros(len(z_arr), dtype=np.int32)
        if mol is not None and mol.natm == len(z_arr):
            replaced[[mol.atom_nelec_core(i) > 0 for i in range(mol.natm)]] = 2
        if edf is not None:
            replaced[np.rint(edf).astype(int) - 1] = 1
        return replaced

    def _edf_primitives(self):
        '''``(atom, type, exponent, coefficient)`` of the core densities in the loaded
        wavefunction, atoms counted from 0; empty arrays without any.'''
        atom, ptype, exponent, coefficient = self._wfx3_sections(
            'EDF Primitive Centers', 'EDF Primitive Types', 'EDF Primitive Exponents', 'EDF Primitive Coefficients')
        if atom is None:
            return (np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), np.zeros(0), np.zeros(0))
        return (np.rint(atom).astype(np.int32) - 1, np.rint(ptype).astype(np.int32),
                np.asarray(exponent, dtype=np.float64), np.asarray(coefficient, dtype=np.float64))

    def _has_pseudopotential(self, replaced=None):
        '''Whether a pseudopotential or ECP is part of the one-electron operator, whether or not
        it replaces a core electron (a loaded file says it by its records, which libaim reads as
        the reason for no pair density, or by a replaced core).'''
        mol = self.mol
        if mol is not None and (getattr(mol, '_ecp', None) or getattr(mol, '_pseudo', None)):
            return True
        if mol is None:
            reason = ctypes.create_string_buffer(96)
            if (_require_libaim().aim_wfn_pair_density_unavailable(self._ptr, reason, len(reason)) > 0
                    and reason.value in (b'pseudopotential', b'effective_core_potential')):
                return True
        if replaced is None:
            replaced = self._core_replaced(self._nuclear_framework()[0])
        return bool(np.any(replaced))

    def _element_symbols(self, z_arr):
        if self.mol is not None and self.mol.natm == len(z_arr):
            return [self.mol.atom_pure_symbol(i) for i in range(self.mol.natm)]
        return [ELEMENTS[min(max(int(round(z)), 0), len(ELEMENTS) - 1)] for z in z_arr]

    def _log_note(self, line):
        if self.mol is not None:
            lib.logger.note(self.mol, '%s', line)

    def _nuclear_identities(self, z_arr):
        '''For the nucleus check: a number per centre, 0 for one without a positive charge
        (a ghost) and so no nucleus, and a name.'''
        numbers = np.where(z_arr > 0.0, np.maximum(np.rint(z_arr), 1.0), 0.0).astype(np.int32)
        if self.mol is not None and self.mol.natm == len(z_arr):
            names = [f'{self.mol.atom_pure_symbol(i)}{i + 1}' for i in range(self.mol.natm)]
        else:
            names = [str(i + 1) for i in range(len(z_arr))]
        return numbers, names

    def integrate_basins(
        self,
        n_theta=None,
        n_phi=None,
        n_rad=None,
        compute_bie=True,
        sym_mode=AIM_SYM_MAXIMAL,
        unfold_full_orbit=True,
        compute_iqa=None,
        _search=None,
    ):
        '''Integrate zero-flux atomic basins and local 3D punctured-Maxwell basin
        interaction energies (BIE) atom by atom via ``aim_host_integrate_basins``.

        libaim integrates every basin adaptively (since 0.0.2) to the tolerances of
        the host adapter (0.00005 electrons and 0.0003 hartree per atom), so the
        fixed grids ``n_theta``, ``n_phi`` and ``n_rad`` of libaim 0.0.1 no longer
        exist: the three arguments are ignored (kept only so that existing calls
        still run).  ``sym_mode`` and ``unfold_full_orbit`` are ignored as well.
        ``compute_iqa`` is the deprecated name of ``compute_bie``.

        Every entry of ``atoms`` is the basin of its own nucleus, so every nucleus
        needs a density maximum of its own within 0.3 bohr (ghost and point-charge
        centres are none).  Where one has none, the call raises
        :class:`AIMHeldNucleusError` before any integration; ``aim run`` on the
        exported file gives the basin table with the multinuclear basin.  A density
        maximum that belongs to no nucleus (Li2 has one) raises
        :class:`AIMNonNuclearMaximumError` likewise; ``aim run`` of AIM 1.2.0 gives it
        a basin of its own except for some very weak ones.  The maxima come from the
        critical-point search, which this call therefore runs (``host_basin`` is 0 in
        every entry and is not an assignment).

        A core that a pseudopotential or ECP replaces (at least one electron) needs no
        maximum of its own, and maxima within min(2.2, 0.48 d) bohr of it, d the
        distance to the nearest other nucleus, are its shell.  Before any integration
        it needs a shell of the valence density toward every other nucleus
        (:class:`AIMNoShellError`; the core densities that are put back are left out,
        or their maximum at the nucleus would pass the test); a core that is put back
        as a core density (the default for an ECP) must also have no maximum of its
        own apart from the one at the nucleus
        (:class:`AIMSeparateShellError`; the library cannot give such a shell to its
        atom).  After it, every |L(Omega)| must stay within 1e-4 hartree
        (:class:`AIMNotZeroFluxError`), and a table that passes is not certified where
        the library marks it not converged.  With any pseudopotential or ECP no basin
        interaction energy is computed: ``V_BIE``, ``E_BIE`` and ``sum_E_BIE`` are NaN
        and ``bie_reason`` is 'effective_core_potential'.  ``notes`` holds a line for
        each replaced core without a maximum and the depth of each shallowest shell.

        The result holds ``E_BIE``/``V_BIE`` per atom, ``sum_E_BIE`` and
        ``bie_available`` (False, with NaN energies, when the data do not determine
        the pair density).
        '''
        _warn_ignored_grid(n_theta, n_phi, n_rad)
        if compute_iqa is not None:
            warnings.warn('compute_iqa is deprecated; use compute_bie', DeprecationWarning, stacklevel=2)
            compute_bie = compute_iqa
        dll = _require_libaim()
        nat = self.natoms
        atoms_c = (AIMAtomResult * nat)()
        n_uniq = c_int32(0)
        delta_pair = np.zeros((nat, nat), dtype=np.float64)
        summary = np.zeros(4, dtype=np.float64)
        report = np.zeros((nat, 9), dtype=np.float64)
        n_unconv = c_int32(0)
        z_arr, xyz_arr = self._nuclear_framework()
        z_arr, z_p = _as_f64_ptr(z_arr)
        xyz_arr, xyz_p = _as_f64_ptr(xyz_arr)
        numbers, names = self._nuclear_identities(z_arr)
        numbers, numbers_p = _as_i32_ptr(numbers)
        replaced = self._core_replaced(z_arr)
        pseudo = self._has_pseudopotential(replaced)
        bie_requested = bool(compute_bie)
        if pseudo:
            compute_bie = False  # the operator of a pseudopotential is not partitioned
        replaced, replaced_p = _as_i32_ptr(replaced)
        edf_atom, edf_type, edf_exp, edf_coeff = self._edf_primitives()
        n_edf = len(edf_atom)
        edf_atom, edf_atom_p = _as_i32_ptr(edf_atom)
        edf_type, edf_type_p = _as_i32_ptr(edf_type)
        edf_exp, edf_exp_p = _as_f64_ptr(edf_exp)
        edf_coeff, edf_coeff_p = _as_f64_ptr(edf_coeff)
        gap = np.zeros((nat, 4), dtype=np.float64)
        n_cps, cps = (_search or self._search_critical_points(max(128, 16 * nat)))[:2]
        extra = np.zeros((max(int(n_cps), 1), 4), dtype=np.float64)
        n_extra = c_int32(0)
        toward = np.full(nat, -1, dtype=np.int32)
        depth = np.full(nat, -1.0, dtype=np.float64)
        apart = np.zeros(nat, dtype=np.int32)

        def host(checks_only):
            return int(dll.aim_host_integrate_basins(
                self._ctx.ptr,
                self._ptr,
                z_p,
                xyz_p,
                1 if compute_bie else 0,
                int(sym_mode),
                1 if unfold_full_orbit else 0,
                atoms_c,
                ctypes.byref(n_uniq),
                delta_pair.ctypes.data_as(_p_f64),
                summary.ctypes.data_as(_p_f64),
                report.ctypes.data_as(_p_f64),
                ctypes.byref(n_unconv),
                numbers_p,
                replaced_p,
                n_edf,
                edf_atom_p,
                edf_type_p,
                edf_exp_p,
                edf_coeff_p,
                n_cps,
                cps,
                gap.ctypes.data_as(_p_f64),
                extra.shape[0],
                extra.ctypes.data_as(_p_f64),
                ctypes.byref(n_extra),
                toward.ctypes.data_as(_p_i32),
                depth.ctypes.data_as(_p_f64),
                apart.ctypes.data_as(_p_i32),
                checks_only,
            ))

        rc = AIM_OK
        if np.any(replaced == 1):
            rc = host(1)  # the checks before the integration, to say that it can take long
            if rc == AIM_OK:
                sys.stderr.write('AIM: a restored core can make the integration take long.\n')
                sys.stderr.flush()
        if rc == AIM_OK:
            rc = host(0)
        _ = (z_arr, xyz_arr, numbers, replaced, edf_atom, edf_type, edf_exp, edf_coeff)
        symbols = self._element_symbols(z_arr)
        xyz = xyz_arr.reshape(-1, 3)
        if rc == AIM_HOST_NO_SHELL:
            bare = [(i, int(toward[i]), min(2.2, 0.48 * float(np.linalg.norm(xyz[toward[i]] - xyz[i]))))
                    for i in range(nat) if toward[i] >= 0 and depth[i] < 0.0]
            raise AIMNoShellError(bare, symbols)
        if rc == AIM_HOST_SEPARATE_SHELL:
            raise AIMSeparateShellError([i for i in range(nat) if apart[i]], symbols)
        notes = []
        for i in range(nat):
            if gap[i, 0] < -2.5:
                core = f'{self.mol.atom_nelec_core(i)} core' if self.mol is not None else 'core'
                notes.append(f'{symbols[i]} (centre {i + 1}): {core} electrons are replaced by a pseudopotential; '
                             'the valence density needs no maximum at this nucleus.')
        notes += [f'{symbols[i]} (centre {i + 1}): shallowest shell depth {depth[i]:.2f}, toward '
                  f'{symbols[toward[i]]} (centre {toward[i] + 1}) (maximum over the minimum behind it).'
                  for i in range(nat) if toward[i] >= 0 and depth[i] >= 0.0]
        for line in notes:
            self._log_note(line)
        aim_run = not np.any(replaced == 2)  # `aim run` on an exported valence density has the same fault
        if rc == AIM_HOST_REFUSED:
            maxima = [(extra[i, :3].copy(), float(extra[i, 3]))
                      for i in range(min(n_extra.value, extra.shape[0]))]
            held = [(i, names[i], xyz[i].copy(),
                     gap[i, 1:].copy() if gap[i, 0] >= 0.0 else None,
                     float(gap[i, 0]) if gap[i, 0] >= 0.0 else None)
                    for i in range(nat) if gap[i, 0] != -1.0 and gap[i, 0] > -2.5]
            if held:
                raise AIMHeldNucleusError(held, float(dll.aim_host_nucleus_radius()), maxima, aim_run)
            raise AIMNonNuclearMaximumError(maxima, aim_run)
        if rc == AIM_HOST_NOT_ZERO_FLUX:
            raise AIMNotZeroFluxError([(i, float(atoms_c[i].L)) for i in range(nat)
                                       if not abs(atoms_c[i].L) <= AIM_HOST_FLUX_LIMIT], symbols)
        if rc not in (AIM_OK, AIM_ERR_UNSUPPORTED):
            raise RuntimeError(f'aim_host_integrate_basins failed, {_status_text(rc)}')
        if rc == AIM_ERR_UNSUPPORTED:
            warnings.warn(
                'AIM: BIE is not available (the data do not determine the pair density); '
                'V_BIE, E_BIE and sum_E_BIE are NaN', RuntimeWarning, stacklevel=2)

        atoms = [_atom_struct_to_dict(atoms_c[i]) for i in range(nat)]
        for i, atom in enumerate(atoms):
            if report[i, 5] == 0:
                continue
            atom.update({
                'radial_error_N': float(report[i, 0]),
                'radial_error_L': float(report[i, 1]),
                'radial_error_E': float(report[i, 2]),
                'angular_error_N': float(report[i, 3]),
                'angular_error_E': float(report[i, 4]),
                'n_rays': int(report[i, 5]),
                'n_unconverged_panels': int(report[i, 7]),
                'converged': bool(report[i, 8]),
            })
        kinetic = _RESTORED_KINETIC if np.any(replaced == 1) else _VALENCE_KINETIC
        if pseudo:
            for atom in atoms:
                for key in ('V_BIE', 'E_BIE', 'radial_error_E', 'angular_error_E'):
                    if key in atom:
                        atom[key] = float('nan')
            if bie_requested:
                warnings.warn(f'AIM: {_NO_BIE_PSEUDOPOTENTIAL} {kinetic}', RuntimeWarning, stacklevel=2)
        if n_unconv.value:
            bad = [i for i, a in enumerate(atoms) if a.get('converged') is False]
            text = (f'AIM basin integration did NOT converge for atoms {bad} (0-based); their values and the '
                    'sums are not certified')
            if np.any(replaced):
                text += '. ' + _UNVERIFIED_CORE
            warnings.warn(text, RuntimeWarning, stacklevel=2)
        result = {
            'converged': n_unconv.value == 0,
            'n_unconverged_atoms': int(n_unconv.value),
            'bie_available': bool(compute_bie) and rc == AIM_OK,
            'atoms': atoms,
            'n_unique_computed': int(n_uniq.value),
            'N_closure_error': float(summary[0]),
            'sum_N': float(sum(a['N'] for a in atoms)),
            'sum_q': float(sum(a['q'] for a in atoms)),
            'sum_L': float(summary[1]),
            'sum_E_BIE': float('nan') if pseudo else float(summary[2]),
            'max_abs_L': float(summary[3]),
        }
        if pseudo:
            result['bie_reason'] = 'effective_core_potential'
        if notes:
            result['notes'] = notes
        return result

    def kernel(
        self,
        n_theta=None,
        n_phi=None,
        n_rad=None,
        compute_bie=True,
        sym_mode=AIM_SYM_MAXIMAL,
        compute_iqa=None,
    ):
        '''Run full critical-point topology + zero-flux basin / 3D BIE integration.
        ``n_theta``, ``n_phi`` and ``n_rad`` are ignored, see :meth:`integrate_basins`.
        Raises :class:`AIMHeldNucleusError` and :class:`AIMNonNuclearMaximumError`
        as that method does.'''
        search = self._search_critical_points(max(128, 16 * self.natoms))
        topo = self.find_critical_points(_search=search)
        basins = self.integrate_basins(
            n_theta=n_theta,
            n_phi=n_phi,
            n_rad=n_rad,
            compute_bie=compute_bie,
            sym_mode=sym_mode,
            compute_iqa=compute_iqa,
            _search=search,
        )
        return {'topology': topo, 'basins': basins}

    run = kernel

    # -----------------------------------------------------------------------
    # Lossless AIM-WFX-3.0, AIM HDF5 & Wide-WFN Export
    # -----------------------------------------------------------------------

    def export_wfx(self, filename, title=None, handle_rows=False):
        '''Export this wavefunction to an ``AIM-WFX-3.0`` file with exact bit-level
        primitive, RDM, `<EDF>`, and `<Active 2-RDMs>` parity against in-memory ``libaim``.

        A four-component SCF state is written as a spinor file with its operator record, state
        catalog and RDM archive (the file the ``aim`` command line reads; the scalar
        :meth:`from_file` refuses it).  ``handle_rows=True`` writes instead the channel rows of the
        in-memory libaim handle, which :meth:`from_file` reads back but which carry no operator.
        '''
        path = os.fspath(filename)
        if self._wfx_export_bundle is not None:
            kw = dict(self._wfx_export_bundle)
            if title is not None:
                kw['title'] = title
            sources = self._pyscf_source if isinstance(self._pyscf_source, tuple) else (self._pyscf_source,)
            if not (self._virial_known and all(aim_operator.has_coulomb_hcore(item) for item in sources)):
                kw['virial_ratio'] = False  # the arrays do not say which core Hamiltonian they solve
            return wfx_format.write_wfx(path, **kw)

        if self._pyscf_source is not None and self.mol is not None:
            source_items = self._pyscf_source if isinstance(self._pyscf_source, tuple) else (self._pyscf_source,)
            is_four_component = any(
                isinstance(item, scf.dhf.DHF) or
                str(getattr(item, 'basis_kind', '')).lower() == '4c'
                for item in source_items if item is not None
            )
            if is_four_component and len(source_items) == 1 and not handle_rows:
                # libaim writes the channel rows of its handle, not the spinor file: write the
                # four-component state itself, with its operator, state catalog and RDM archive
                return wfx_format.write_wfx(path, source_items[0], state=self.state, title=title)

        dll = _require_libaim()
        rc = int(dll.aim_wfn_write_wfx3(self._ptr, path.encode('utf-8')))
        if rc != AIM_OK:
            raise RuntimeError(f'aim_wfn_write_wfx3({path!r}) failed ({rc})')
        if self._pyscf_source is not None and self.mol is not None:
            source_items = self._pyscf_source if isinstance(self._pyscf_source, tuple) else (self._pyscf_source,)
            is_four_component = any(
                isinstance(item, scf.dhf.DHF) or
                str(getattr(item, 'basis_kind', '')).lower() == '4c'
                for item in source_items if item is not None
            )
            if not is_four_component:
                wfx_format.append_contracted_shell_archive(path, self.mol)
        return path

    def export_h5(self, filename, mol_id=None, title=None, include_integrals=True, include_2e=False):
        '''Export this wavefunction to a canonical 14-group ``AIM HDF5`` (``aimh5`` v1.0)
        file via :func:`pyscf.tools.aimh5_format.write_aimh5` (or ``wfx_to_aimh5`` for
        file-backed handles).
        '''
        path = os.fspath(filename)
        if self._pyscf_source is not None:
            return aimh5_format.write_aimh5(
                path,
                self._pyscf_source,
                mol_id=mol_id,
                state=self.state,
                restore_ecp_edf=self.restore_ecp_edf,
                edf_primitives=self.edf_primitives,
                title=title,
                include_integrals=include_integrals,
                include_2e=include_2e,
            )
        with tempfile.TemporaryDirectory() as tmp:
            wfx_tmp = os.path.join(tmp, 'export.wfx')
            self.export_wfx(wfx_tmp, title=title)
            return aimh5_format.wfx_to_aimh5(wfx_tmp, path, mol_id=mol_id)

    def export_wide_wfn(self, filename):
        '''Export free-form arbitrary-width ``Wide-WFN`` via ``aim_wfn_write_wide_wfn``.'''
        dll = _require_libaim()
        path = os.fspath(filename)
        rc = int(dll.aim_wfn_write_wide_wfn(self._ptr, path.encode('utf-8')))
        if rc != AIM_OK:
            raise RuntimeError(f'aim_wfn_write_wide_wfn({path!r}) failed ({rc})')
        return path
