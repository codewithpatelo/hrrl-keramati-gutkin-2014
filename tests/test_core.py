import numpy as np

from hrrl import drive, drive_reduction, softmax_probs


def test_drive_matches_eq1():
    assert np.isclose(drive(-8.0, 0.0, 4, 3), 8 ** (4 / 3))
    assert np.isclose(drive(3.0, 3.0, 4, 3), 0.0)


def test_reward_is_drive_reduction():
    h, k = -10.0, 4.0
    assert np.isclose(drive_reduction(h, k, 0, 4, 2), 100 - 36)


def test_eq_s5_identity_random_trajectories():
    rng = np.random.default_rng(0)
    for _ in range(200):
        H = np.concatenate([rng.normal(0, 10, rng.integers(3, 40)), [0.0]])
        d = drive(H, 0, 4, 3)
        g = rng.uniform(0, 0.999)
        disc = g ** np.arange(len(H) - 1)
        sdr = np.sum(disc * (d[:-1] - d[1:]))
        sdd = np.sum(disc * d[1:])
        assert np.isclose(sdr, d[0] + (g - 1) * sdd, rtol=1e-12, atol=1e-9)


def test_softmax_normalised_and_monotone():
    p = softmax_probs(np.array([[0.0, 1.0, 2.0]]), 0.5)
    assert np.isclose(p.sum(), 1) and np.all(np.diff(p[0]) > 0)
