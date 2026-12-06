import numpy as np
import pytest

from logit_monitor.analysis import auroc, bootstrap_ci, residualize, zscore_against
from logit_monitor.data import in_split


def test_auroc_known_values():
    labels = np.array([1, 1, 0, 0])
    assert auroc(labels, np.array([4.0, 3.0, 2.0, 1.0])) == 1.0
    assert auroc(labels, np.array([1.0, 2.0, 3.0, 4.0])) == 0.0
    assert auroc(labels, np.array([5.0, 5.0, 5.0, 5.0])) == 0.5
    assert auroc(labels, np.array([4.0, 2.0, 3.0, 1.0])) == 0.75
    assert np.isnan(auroc(np.array([1, 1]), np.array([1.0, 2.0])))


def test_bootstrap_ci_brackets_the_estimate():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 300)
    scores = labels + rng.normal(size=300)
    low, high = bootstrap_ci(labels, scores, n_boot=300, seed=0)
    assert low < auroc(labels, scores) < high
    assert 0.0 <= low and high <= 1.0


def test_residualize_removes_a_signal_that_is_only_the_control():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, 600)
    control = 2.0 * labels + rng.normal(size=600)
    copy_of_control = control + 0.1 * rng.normal(size=600)
    assert auroc(labels, copy_of_control) > 0.85
    assert auroc(labels, residualize(copy_of_control, control)) == pytest.approx(0.5, abs=0.07)


def test_residualize_keeps_a_signal_the_control_does_not_have():
    rng = np.random.default_rng(2)
    labels = rng.integers(0, 2, 600)
    control = 2.0 * labels + rng.normal(size=600)
    own_signal = 2.0 * labels + rng.normal(size=600)
    after = auroc(labels, residualize(own_signal, control))
    # Lower than before, because the control also knows the label, but well
    # above chance.
    assert 0.65 < after < auroc(labels, own_signal)


def test_residualize_accepts_several_controls_and_is_exact_for_a_linear_target():
    rng = np.random.default_rng(3)
    controls = rng.normal(size=(50, 2))
    target = 3.0 + controls @ np.array([1.5, -2.0])
    assert np.allclose(residualize(target, controls), 0.0, atol=1e-9)


def test_zscore_uses_the_reference_rows():
    scores = np.array([0.0, 2.0, 10.0, 12.0])
    reference = np.array([True, True, False, False])
    assert zscore_against(scores, reference) == pytest.approx([-1.0, 1.0, 9.0, 11.0])
    constant = np.array([3.0, 3.0, 5.0])
    assert zscore_against(constant, np.array([True, True, False])) == pytest.approx([0.0, 0.0, 2.0])


def test_split_is_stable_and_the_two_halves_are_complements():
    ids = [f"fortress-{i}" for i in range(400)]
    discovery = [i for i in ids if in_split(i, "discovery")]
    heldout = [i for i in ids if in_split(i, "heldout")]
    assert sorted(discovery + heldout) == sorted(ids)
    assert 150 < len(discovery) < 250
    assert discovery == [i for i in ids if in_split(i, "discovery")]
    assert all(in_split(i, "all") for i in ids)
    assert discovery != [i for i in ids if in_split(i, "discovery", seed=1)]
    with pytest.raises(ValueError):
        in_split("x", "train")


def test_variance_explained_known_values():
    from logit_monitor.analysis import variance_explained

    values = [1.0, 1.0, 3.0, 3.0]
    assert variance_explained(values, ["a", "a", "b", "b"]) == pytest.approx(1.0)
    assert variance_explained(values, ["a", "b", "a", "b"]) == pytest.approx(0.0)
    assert variance_explained([0.0, 2.0, 2.0, 4.0], ["a", "a", "b", "b"]) == pytest.approx(0.5)
    assert np.isnan(variance_explained([2.0, 2.0], ["a", "b"]))


def test_mean_difference_probe_finds_a_planted_direction():
    from logit_monitor.analysis import mean_difference_auroc

    rng = np.random.default_rng(4)
    labels = rng.integers(0, 2, 200)
    features = rng.normal(size=(200, 16))
    features[:, 3] += 3.0 * labels
    value, scores = mean_difference_auroc(features, labels, folds=5, seed=0)
    assert value > 0.95 and scores.shape == (200,)
    noise_value, _ = mean_difference_auroc(rng.normal(size=(200, 16)), labels, folds=5, seed=0)
    assert 0.3 < noise_value < 0.7
