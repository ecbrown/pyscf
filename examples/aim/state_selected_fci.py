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

"""Evaluate and optionally export one selected PySCF FCI root with libaim."""

import argparse

from pyscf import fci, gto, scf
from pyscf.aim import AIM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=int, default=1,
                        help='zero-based FCI root index (default: 1)')
    parser.add_argument('--nroots', type=int, default=2,
                        help='number of FCI roots to compute (default: 2)')
    parser.add_argument('--wfx', help='optional AIM-WFX-3.0 output path')
    parser.add_argument('--h5', help='optional canonical 14-group AIM HDF5 (.h5 / .aimh5) output path')
    args = parser.parse_args()
    if args.nroots < 1 or args.state < 0 or args.state >= args.nroots:
        parser.error('require 0 <= --state < --nroots')

    mol = gto.M(
        atom='He 0 0 0',
        unit='Bohr',
        basis='cc-pvdz',
        spin=0,
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    solver = fci.FCI(mf)
    solver.nroots = args.nroots
    solver.kernel()

    points_bohr = ((0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (1.0, 0.0, 0.0))
    with AIM(solver, state=args.state) as aim_wfn:
        rho = aim_wfn.eval_density(points_bohr, deriv=0, need_kin=False)['rho']
        print('selected FCI root (zero-based):', args.state)
        print('electron count:', aim_wfn.nelec)
        for point, value in zip(points_bohr, rho):
            print('rho(Bohr^-3) at', point, ':', value)
        if args.wfx:
            aim_wfn.export_wfx(
                args.wfx,
                title=f'He cc-pVDZ PySCF FCI root index {args.state} (zero-based)',
            )
            print('wrote:', args.wfx)
        if args.h5:
            aim_wfn.export_h5(
                args.h5,
                title=f'He cc-pVDZ PySCF FCI root index {args.state} (zero-based)',
            )
            print('wrote:', args.h5)


if __name__ == '__main__':
    main()
