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

"""Run native topology and basin analysis for one-atom He RHF/STO-3G."""

from pyscf import gto, scf
from pyscf.aim import AIM


def main():
    mol = gto.M(
        atom='He 0 0 0',
        unit='Bohr',
        basis='sto-3g',
        spin=0,
        verbose=0,
    )
    mf = scf.RHF(mol).set(conv_tol=1e-13).run()

    with AIM(mf) as aim_wfn:
        result = aim_wfn.kernel(n_theta=24, n_phi=48, n_rad=40, compute_iqa=True)
    topology = result['topology']
    basins = result['basins']

    print(f'RHF/STO-3G energy (Ha): {mf.e_tot:.15f}')
    print('topology counts (n, b, r, c):', topology['counts_nbrc'])
    print('Poincare-Hopf / Euler sum:', topology['euler'])
    print('all critical points local_test_passed:',
          all(cp['local_test_passed'] for cp in topology['cps']))
    for cp in topology['cps']:
        print(
            'critical point:',
            cp['type_name'],
            'signature=', cp['signature'],
            'xyz_bohr=', cp['xyz'].tolist(),
            'rho=', cp['rho'],
            'local_test_passed=', cp['local_test_passed'],
        )

    print('basin integration converged:', basins['converged'])
    print('unconverged atoms:', basins['n_unconverged_atoms'])
    print('raw sum_N (electrons):', basins['sum_N'])
    print('raw N_closure_error (electrons):', basins['N_closure_error'])
    print('raw sum_q (electrons):', basins['sum_q'])
    print('IQA available:', basins['iqa_available'])
    for atom in basins['atoms']:
        print(
            'basin:',
            'atom_index=', atom['atom_index'],
            'N=', atom['N'],
            'q=', atom['q'],
            'converged=', atom['converged'],
            'radial_error_N=', atom['radial_error_N'],
            'angular_error_N=', atom['angular_error_N'],
            'unconverged_panels=', atom['n_unconverged_panels'],
        )


if __name__ == '__main__':
    main()
