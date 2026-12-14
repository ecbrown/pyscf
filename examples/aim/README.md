# Native AIM analysis from PySCF

`pyscf.aim.AIM` adapts supported PySCF wavefunctions directly to the optional
in-tree ISO C17 `libaim` library (`-DENABLE_AIM=ON`). This is an in-memory route;
it does not need to write or reread a WFX or HDF5 file. The examples cover
selected-root density evaluation and a small SCF topology and basin calculation.
For file-based export without building `libaim`, see `pyscf.tools.wfx_format`
(`AIM-WFX-3.0`) and `pyscf.tools.aimh5_format` (`AIM HDF5`).

Run from a PySCF source checkout after building `pyscf/lib/libaim`:

```sh
python examples/aim/state_selected_fci.py --state 1 --wfx he-root-1.wfx --h5 he-root-1.h5
python examples/aim/he_scf_topology_basins.py
```

The FCI example keeps its scope to the explicitly selected root's density and
optional `AIM-WFX-3.0` (`--wfx`) and `AIM HDF5` (`--h5`) exports. The helium RHF
example calls `AIM.kernel`, which runs critical-point search and zero-flux basin
integration. It prints each critical point's `local_test_passed` flag, the
topology counts and Euler sum, each basin's convergence and error fields, and the
unmodified electron-count closure. `N_closure_error` is reported as returned; the
example does not force closure.

`--state` is a zero-based index into PySCF's root list. For an FCI solver with
multiple CI vectors, `AIM(solver, state=i)` uses vector `i`. With
`state=None`, the current adapter forms an equal-weight average over the FCI
root list. For state-averaged CASSCF, `state=None` instead uses the normalized
weights in `mc.weights`; `state=i` selects state `i` from the state-averaged
solver. The corresponding Kramers-restricted adapter uses its stored state
average when `state=None` and selects `mc.ci[i]` when given a state index.
Choose `state` explicitly when the requested object is one selected root.

The optional WFX/HDF5 exports contain one density record whose file-local state
ordinal is 1. They do not encode the original zero-based PySCF root index as a
structured source-root field. Keep that root index in the surrounding file name
or application manifest if the exported file will be used separately.

`AIM.eval_density` accepts Cartesian coordinates in Bohr. The example uses
`AIM.nelec` to report the electron count represented by the constructed FCI
wavefunction. The SCF example uses the same coordinate convention and reports
the full topology and basin result.
