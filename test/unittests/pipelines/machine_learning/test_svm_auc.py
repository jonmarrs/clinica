import numpy as np
import pytest


@pytest.mark.parametrize("balanced", [True, False])
@pytest.mark.parametrize("c", [1e-6, 1e-3, 1.0, 100.0])
def test_dual_svm_auc(balanced: bool, c: float):
    """Check the AUC on two groups which are perfectly separated."""
    from clinica.pipelines.machine_learning.algorithm import DualSVMAlgorithm

    y = np.array([0, 1] * 20)
    x = np.random.default_rng(0).normal(size=(40, 3)) + 10 * y[:, np.newaxis]
    kernel = x @ x.T
    train, test = np.arange(28), np.arange(28, 40)
    algorithm = DualSVMAlgorithm(
        kernel,
        y,
        {"balanced": balanced, "grid_search_folds": 2, "c_range": [c], "n_threads": 1},
    )

    result = algorithm.evaluate(train, test)

    assert result["auc"] == 1.0
