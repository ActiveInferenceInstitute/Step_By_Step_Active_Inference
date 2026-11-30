import numpy as np

from step_by_step.spm_peb import fit_spm_peb, reduce_spm_peb


def test_fixed_spm_peb_and_group_reduction_witness():
    """Six synthetic subjects run by scripts/run_spm_peb_reference.m."""
    prior = np.asarray([np.log(16), np.log(5), 0])
    positions = prior + np.asarray(
        [
            [0.15, -0.25, 0.06],
            [0.21, -0.20, 0.15],
            [0.16, -0.14, 0.03],
            [-0.11, 0.11, -0.03],
            [-0.19, 0.14, -0.12],
            [-0.15, 0.21, -0.05],
        ]
    )
    variances = [
        [0.05, 0.09, 0.11],
        [0.07, 0.08, 0.06],
        [0.09, 0.10, 0.07],
        [0.05, 0.06, 0.13],
        [0.08, 0.10, 0.11],
        [0.07, 0.12, 0.05],
    ]
    ages = np.asarray([22, 29, 35, 24, 37, 47])
    design = np.column_stack((np.ones(6), [1, 1, 1, -1, -1, -1], ages - ages.mean()))
    fit = fit_spm_peb(
        positions,
        [np.diag(row) for row in variances],
        design,
        prior,
        np.eye(3) / 4,
        log_evidence=np.full(6, -4),
    )
    means = [
        [2.7872206081965447, 1.588746209168487, 0.015841434960760188],
        [0.19265087020284022, -0.22056944943767337, 0.09363782704734427],
        [-0.0022489762367340223, 0.010055031615414668, -0.0012408418525120188],
    ]
    np.testing.assert_allclose(fit["mean"], means, atol=1e-11, rtol=0)
    np.testing.assert_allclose(
        fit["log_precision"],
        [0.02609965240271661, 0.018615248147294414, 0.02057778833644786],
        atol=1e-11,
        rtol=0,
    )
    np.testing.assert_allclose(fit["free_energy"], -45.707705339875126, atol=1e-10, rtol=0)
    assert fit["iterations"] == 26

    keep = np.ones((5, 9), dtype=bool)
    keep[1, 6:] = False
    keep[2, 3:6] = False
    keep[3, [3, 5, 7]] = False
    keep[4, 0] = False
    reduced = [reduce_spm_peb(fit, mask) for mask in keep]
    np.testing.assert_allclose(
        [model["relative_log_evidence"] for model in reduced],
        [-6.01685612e-8, 3.383535074252, 1.372155988375, 2.198293833578, -218.574374669065],
        atol=3e-7,
        rtol=0,
    )
    assert reduced[1]["covariance"][-1, -1] < 1.1e-8
