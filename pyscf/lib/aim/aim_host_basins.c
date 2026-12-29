/* Copyright (C) 2026 Eric C. Brown */
/*
 * aim_host_basins.c -- host adapter over the public libaim 1.2.0 API.
 *
 * Integrates every atom by itself with aim_integrate_atom_adaptive_flat and
 * returns each atom's report. Unlike legacy whole-frame calls it converges
 * atomic energies to tol_E = 3e-4 hartree per atom, returns each basin's
 * achieved error estimates and converged flag, and integrates a wavefunction
 * whose data do not determine the pair density without BIE.
 *
 * The adaptive integration chooses its own angular and radial grids; the
 * fixed-grid arguments of libaim 0.0.1 no longer exist and are not part of
 * this interface. sym_mode and unfold_full_orbit are accepted for caller
 * compatibility and ignored: every atom is integrated independently without
 * assuming symmetry.
 *
 * Every row is the basin of its own nucleus, and every nucleus needs a density
 * maximum of its own within 0.3 bohr (CONVENTIONS.md, K3). A nucleus is a
 * centre with atomic_number > 0 and a positive charge; ghost and point-charge
 * centres are none. The maxima are the (3,-3) points of the caller's
 * critical-point search, and nuclei and maxima are matched one to one, nearest
 * pair first. A nucleus left without one would get an empty basin of charge +Z,
 * and the basin that holds it would lack that charge, so the call returns
 * AIM_HOST_REFUSED before any integration. nucleus_gap_out then holds, for each
 * such nucleus, the distance to the nearest listed maximum (-2 when none is
 * listed) and that maximum's position; it holds -1 for every other centre. A
 * failed search (n_cps < 0) is returned as it is.
 *
 * Returns AIM_OK with every output written, also when basins are not converged
 * (*n_unconverged_atoms_out counts them). When compute_bie is asked of a
 * wavefunction whose data do not determine the pair density
 * (AIM_XC_UNAVAILABLE), the basins are integrated without BIE, V_BIE, E_BIE,
 * their sum and their error estimates are NaN, and AIM_ERR_UNSUPPORTED is
 * returned with every output written. On any other non-zero status the outputs
 * are not results.
 *
 * SPDX-License-Identifier: MIT
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <aim.h>

#if !AIM_VERSION_AT_LEAST(1, 2, 0)
#  error "the PySCF AIM bridge needs libaim 1.2.0 or later (aim_atom_result.host_basin)"
#endif

#define HOST_NUCLEUS_RADIUS 0.3   /* bohr */
#define AIM_HOST_REFUSED (-101)   /* outside the library's status codes */

/* The constants that pyscf/aim/bridge.py repeats. */
#define SAME(name, value) _Static_assert((name) == (value), #name " differs from pyscf/aim/bridge.py")
SAME(AIM_KGRID_AUTO, 0);
SAME(AIM_EXEC_SERIAL, 0);
SAME(AIM_EXEC_OPENMP, 1);
SAME(AIM_EXEC_OSTHREAD, 2);
SAME(AIM_EXEC_CUSTOM, 3);
SAME(AIM_SYM_C1, 0);
SAME(AIM_SYM_MAXIMAL, 1);
SAME(AIM_LINALG_INTERNAL, 0);
SAME(AIM_LINALG_FETCH, 1);
SAME(AIM_LINALG_SYSTEM, 2);
SAME(AIM_FMT_UNKNOWN, 0);
SAME(AIM_FMT_WFN_CLASSIC, 1);
SAME(AIM_FMT_WIDE_WFN, 2);
SAME(AIM_FMT_WFX_1_0, 3);
SAME(AIM_FMT_PGA_WFX_2_0, 4);
SAME(AIM_FMT_WFX_3_0, 5);
SAME(AIM_FMT_H5, 6);
SAME(AIM_OK, 0);
SAME(AIM_ERR_ARG, -1);
SAME(AIM_ERR_NOMEM, -2);
SAME(AIM_ERR_RANGE, -3);
SAME(AIM_ERR_IO, -4);
SAME(AIM_ERR_PARSE, -5);
SAME(AIM_ERR_CONVERGE, -6);
SAME(AIM_ERR_UNSUPPORTED, -8);
SAME(AIM_XC_UNAVAILABLE, 5);
SAME(AIM_CP_DEGENERATE, 0);
SAME(AIM_CP_ATTRACTOR, 1);
SAME(AIM_CP_BOND, 2);
SAME(AIM_CP_RING, 3);
SAME(AIM_CP_CAGE, 4);
#undef SAME

#define HOST_TOL_N    5e-5 /* electrons per atom */
#define HOST_TOL_E    3e-4 /* hartree per atom */
#define HOST_MAX_RAYS 400000

/* The radius within which a nucleus needs a density maximum of its own.
 * pyscf/aim/bridge.py loads only a library that has this function: one built
 * before the check would ignore the new arguments and give the old table. */
AIM_API double aim_host_nucleus_radius(void);

double aim_host_nucleus_radius(void)
{
    return HOST_NUCLEUS_RADIUS;
}

static double host_distance(const double *a, const double *b)
{
    return sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));
}

/* The number of nuclei without a maximum of their own, or AIM_ERR_NOMEM. */
static int32_t host_nuclei_without_maximum(
    int32_t nat, const int32_t *atomic_number, const double *atomic_Z, const double *atom_xyz,
    int32_t n_cps, const aim_cp *cps, double *gap_out)
{
    int32_t *owns = (int32_t *)calloc((size_t)nat, sizeof(*owns));
    int32_t *taken = (int32_t *)calloc((size_t)n_cps + 1u, sizeof(*taken));
    if (!owns || !taken) {
        free(owns);
        free(taken);
        return AIM_ERR_NOMEM;
    }
    for (;;) {
        double best = HOST_NUCLEUS_RADIUS;
        int32_t best_a = -1, best_i = -1;
        for (int32_t a = 0; a < nat; ++a) {
            if (owns[a] || atomic_number[a] <= 0 || !(atomic_Z[a] > 0.0)) continue;
            for (int32_t i = 0; i < n_cps; ++i) {
                if (taken[i] || cps[i].type != AIM_CP_ATTRACTOR) continue;
                double d = host_distance(cps[i].xyz, &atom_xyz[3 * a]);
                if (d <= best) { best = d; best_a = a; best_i = i; }
            }
        }
        if (best_a < 0) break;
        owns[best_a] = 1;
        taken[best_i] = 1;
    }
    int32_t missing = 0;
    for (int32_t a = 0; a < nat; ++a) {
        double *gap = &gap_out[4 * a];
        gap[0] = -1.0;
        gap[1] = gap[2] = gap[3] = 0.0;
        if (owns[a] || atomic_number[a] <= 0 || !(atomic_Z[a] > 0.0)) continue;
        ++missing;
        gap[0] = -2.0;
        for (int32_t i = 0; i < n_cps; ++i) {
            if (cps[i].type != AIM_CP_ATTRACTOR) continue;
            double d = host_distance(cps[i].xyz, &atom_xyz[3 * a]);
            if (gap[0] < 0.0 || d < gap[0]) {
                gap[0] = d;
                memcpy(&gap[1], cps[i].xyz, 3u * sizeof(double));
            }
        }
    }
    free(owns);
    free(taken);
    return missing;
}

AIM_API int32_t aim_host_integrate_basins(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    const double *atomic_Z,         /* [natom] */
    const double *atom_xyz,         /* [3 * natom] */
    int32_t compute_bie,
    int32_t sym_mode,               /* ignored */
    int32_t unfold_full_orbit,      /* ignored: every atom is integrated */
    aim_atom_result *atoms_out,
    int32_t *n_unique_computed_out, /* may be NULL; the number of atoms */
    double *delta_pair_out,         /* may be NULL */
    double *summary_out4,           /* may be NULL */
    double *report_out9,            /* [9 * natom], rows as aim_integrate_atom_adaptive_flat */
    int32_t *n_unconverged_atoms_out,
    const int32_t *atomic_number,   /* [natom], 0 for a ghost or point-charge centre */
    int32_t n_cps,                  /* what aim_find_critical_points returned */
    const aim_cp *cps,              /* [n_cps], its list */
    double *nucleus_gap_out);       /* [4 * natom] */

/* The size and then the offset of every field, in declaration order, of the
 * structures that pyscf/aim/bridge.py mirrors with ctypes: which = 0 is aim_cp,
 * which = 1 is aim_atom_result. Returns the number of values written, or
 * AIM_ERR_ARG for an unknown structure or a short array. */
AIM_API int32_t aim_host_struct_layout(int32_t which, int64_t *out, int32_t n_out);

int32_t aim_host_struct_layout(int32_t which, int64_t *out, int32_t n_out)
{
#define AT(type, field) (int64_t)offsetof(type, field)
    const int64_t cp[] = {
        (int64_t)sizeof(aim_cp),
        AT(aim_cp, xyz), AT(aim_cp, rho), AT(aim_cp, grad_norm), AT(aim_cp, hess_eig),
        AT(aim_cp, laplacian), AT(aim_cp, krawczyk_radius), AT(aim_cp, rank),
        AT(aim_cp, signature), AT(aim_cp, type), AT(aim_cp, local_test_passed),
    };
    const int64_t atom[] = {
        (int64_t)sizeof(aim_atom_result),
        AT(aim_atom_result, atom_index), AT(aim_atom_result, nuclear_charge),
        AT(aim_atom_result, center), AT(aim_atom_result, N), AT(aim_atom_result, q),
        AT(aim_atom_result, dipole), AT(aim_atom_result, volume), AT(aim_atom_result, G),
        AT(aim_atom_result, K), AT(aim_atom_result, L), AT(aim_atom_result, reserved_energy),
        AT(aim_atom_result, V_BIE), AT(aim_atom_result, E_BIE), AT(aim_atom_result, dV_surf),
        AT(aim_atom_result, lambda_loc), AT(aim_atom_result, host_basin),
    };
#undef AT
    const int64_t *src = which == 0 ? cp : which == 1 ? atom : NULL;
    const int32_t n = which == 0 ? (int32_t)(sizeof(cp) / sizeof(cp[0]))
                                 : (int32_t)(sizeof(atom) / sizeof(atom[0]));
    if (!src || !out || n_out < n) return AIM_ERR_ARG;
    memcpy(out, src, (size_t)n * sizeof(*out));
    return n;
}

int32_t aim_host_integrate_basins(
    aim_ctx *ctx,
    const aim_wfn *wfn,
    const double *atomic_Z,
    const double *atom_xyz,
    int32_t compute_bie,
    int32_t sym_mode,
    int32_t unfold_full_orbit,
    aim_atom_result *atoms_out,
    int32_t *n_unique_computed_out,
    double *delta_pair_out,
    double *summary_out4,
    double *report_out9,
    int32_t *n_unconverged_atoms_out,
    const int32_t *atomic_number,
    int32_t n_cps,
    const aim_cp *cps,
    double *nucleus_gap_out)
{
    (void)sym_mode;
    (void)unfold_full_orbit;
    if (!wfn || !atoms_out || !report_out9 || !n_unconverged_atoms_out || !atomic_Z || !atom_xyz ||
        !atomic_number || (n_cps > 0 && !cps) || !nucleus_gap_out) {
        return AIM_ERR_ARG;
    }
    *n_unconverged_atoms_out = 0;
    if (n_unique_computed_out) *n_unique_computed_out = 0;
    int32_t nat = aim_wfn_natoms(wfn);
    if (nat <= 0) return AIM_ERR_ARG;
    memset(atoms_out, 0, (size_t)nat * sizeof(aim_atom_result));
    memset(report_out9, 0, 9u * (size_t)nat * sizeof(double));
    if (n_cps < 0) return n_cps;
    int32_t missing = host_nuclei_without_maximum(nat, atomic_number, atomic_Z, atom_xyz, n_cps, cps, nucleus_gap_out);
    if (missing != 0) return missing < 0 ? missing : AIM_HOST_REFUSED;
    int32_t no_pair_density = 0;
    if (compute_bie) {
        int32_t tier = 0;
        int32_t rc_xc = aim_wfn_xc_info(wfn, &tier, NULL, NULL);
        if (rc_xc != AIM_OK) return rc_xc;
        if (tier == AIM_XC_UNAVAILABLE) {
            no_pair_density = 1;
            compute_bie = 0;
        }
    }
    double sum_N = 0.0, sum_L = 0.0, sum_E = 0.0, max_L = 0.0;
    for (int32_t a = 0; a < nat; ++a) {
        double row[14];
        int32_t rc = aim_integrate_atom_adaptive_flat(ctx, wfn, a, HOST_TOL_N, HOST_TOL_E, HOST_MAX_RAYS,
                                                      compute_bie, row, &report_out9[9 * a]);
        if (rc != AIM_OK) return rc;
        aim_atom_result *r = &atoms_out[a];
        r->atom_index = a;
        r->N = row[0]; r->q = row[1];
        r->dipole[0] = row[2]; r->dipole[1] = row[3]; r->dipole[2] = row[4];
        r->volume = row[5]; r->G = row[6]; r->K = row[7]; r->L = row[8];
        r->V_BIE = row[10]; r->E_BIE = row[11];
        r->dV_surf = row[12]; r->lambda_loc = row[13];
        r->nuclear_charge = atomic_Z[a];
        memcpy(r->center, &atom_xyz[3 * a], 3u * sizeof(double));
        if (no_pair_density) { /* not computed: never E_BIE = G */
            r->V_BIE = r->E_BIE = NAN;
            report_out9[9 * a + 2] = report_out9[9 * a + 4] = NAN;
        }
        sum_N += r->N;
        sum_L += r->L;
        sum_E += r->E_BIE;
        if (fabs(r->L) > max_L) max_L = fabs(r->L);
        if (report_out9[9 * a + 8] == 0.0) ++*n_unconverged_atoms_out;
    }
    if (n_unique_computed_out) *n_unique_computed_out = nat;
    if (delta_pair_out) memset(delta_pair_out, 0, (size_t)nat * (size_t)nat * sizeof(double));
    if (summary_out4) {
        summary_out4[0] = sum_N - aim_wfn_nelec(wfn);
        summary_out4[1] = sum_L;
        summary_out4[2] = no_pair_density ? NAN : sum_E;
        summary_out4[3] = max_L;
    }
    return no_pair_density ? AIM_ERR_UNSUPPORTED : AIM_OK;
}
