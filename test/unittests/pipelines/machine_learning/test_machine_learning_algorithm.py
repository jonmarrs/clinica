import numpy as np
import pytest


@pytest.mark.parametrize("balanced", [True, False])
def test_logistic_regression(tmp_path, balanced: bool):
    from clinica.pipelines.machine_learning.algorithm import LogisticReg
    from clinica.pipelines.machine_learning.validation import RepeatedHoldOut

    y = np.array([0, 1] * 20)
    x = np.random.default_rng(0).normal(size=(40, 3)) + 10 * y[:, np.newaxis]
    algorithm = LogisticReg(
        x,
        y,
        {
            "balanced": balanced,
            "grid_search_folds": 2,
            "c_range": [0.1, 1.0],
            "n_threads": 1,
        },
    )
    validation = RepeatedHoldOut(algorithm, {"n_iterations": 2, "n_threads": 1})

    classifier, best_parameters, results = validation.validate(y)
    validation.save_results(str(tmp_path))

    assert classifier.class_weight == ("balanced" if balanced else None)
    assert 0.1 <= best_parameters["c"] <= 1.0
    assert classifier.C == best_parameters["c"]
    assert [r["evaluation"]["balanced_accuracy"] for r in results] == [1.0, 1.0]
    assert (tmp_path / "mean_results.tsv").exists()
