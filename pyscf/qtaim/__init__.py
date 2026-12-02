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
PySCF Quantum Theory of Atoms in Molecules (`QTAIM`) and 3D Punctured-Maxwell
Interacting Quantum Atoms (`IQA`) Module (`libqtaim` ISO C17 Amalgamation).
'''

from pyscf.qtaim.bridge import (
    QTAIM,
    QTAIMContext,
    QTAIMCrystal,
    QTAIMCP,
    QTAIMAtomResult,
    QTAIM_KGRID_AUTO,
    QTAIM_EXEC_SERIAL,
    QTAIM_EXEC_OPENMP,
    QTAIM_EXEC_OSTHREAD,
    QTAIM_EXEC_CUSTOM,
    QTAIM_SYM_C1,
    QTAIM_SYM_MAXIMAL,
    QTAIM_LINALG_INTERNAL,
    QTAIM_LINALG_FETCH,
    QTAIM_LINALG_SYSTEM,
    QTAIM_FMT_UNKNOWN,
    QTAIM_FMT_WFN_CLASSIC,
    QTAIM_FMT_WIDE_WFN,
    QTAIM_FMT_WFX_1_0,
    QTAIM_FMT_PGA_WFX_2_0,
    QTAIM_FMT_QTAIM_WFX_3,
    QTAIM_CP_DEGENERATE,
    QTAIM_CP_ATTRACTOR,
    QTAIM_CP_BOND,
    QTAIM_CP_RING,
    QTAIM_CP_CAGE,
    get_version,
    has_openmp,
    linalg_tier,
    keith_type_to_lxyz_c,
    lxyz_to_keith_type_c,
    select_kgrid_auto,
)
from pyscf.qtaim.caveman import (
    CavemanPeriodicResult,
    caveman_qtaim,
)

__all__ = [
    'QTAIM',
    'QTAIMContext',
    'QTAIMCrystal',
    'QTAIMCP',
    'QTAIMAtomResult',
    'CavemanPeriodicResult',
    'caveman_qtaim',
    'select_kgrid_auto',
    'get_version',
    'has_openmp',
    'linalg_tier',
    'keith_type_to_lxyz_c',
    'lxyz_to_keith_type_c',
    'QTAIM_KGRID_AUTO',
    'QTAIM_EXEC_SERIAL',
    'QTAIM_EXEC_OPENMP',
    'QTAIM_EXEC_OSTHREAD',
    'QTAIM_EXEC_CUSTOM',
    'QTAIM_SYM_C1',
    'QTAIM_SYM_MAXIMAL',
    'QTAIM_LINALG_INTERNAL',
    'QTAIM_LINALG_FETCH',
    'QTAIM_LINALG_SYSTEM',
    'QTAIM_FMT_UNKNOWN',
    'QTAIM_FMT_WFN_CLASSIC',
    'QTAIM_FMT_WIDE_WFN',
    'QTAIM_FMT_WFX_1_0',
    'QTAIM_FMT_PGA_WFX_2_0',
    'QTAIM_FMT_QTAIM_WFX_3',
    'QTAIM_CP_DEGENERATE',
    'QTAIM_CP_ATTRACTOR',
    'QTAIM_CP_BOND',
    'QTAIM_CP_RING',
    'QTAIM_CP_CAGE',
]
