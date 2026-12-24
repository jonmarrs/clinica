import numpy as np
import pandas as pd
import pytest


@pytest.mark.parametrize("n_folds", [2, 5])
def test_repeated_k_fold_cross_validation(tmp_path, n_folds: int):
    from clinica.pipelines.machine_learning.algorithm import DualSVMAlgorithm
    from clinica.pipelines.machine_learning.validation import RepeatedKFoldCV

    n_iterations = 3
    evaluated_folds = []

    class RecordingDualSVMAlgorithm(DualSVMAlgorithm):
        def evaluate(self, train_index, test_index):
            evaluated_folds.append((train_index, test_index))
            return super().evaluate(train_index, test_index)

    y = np.array([0, 1] * 20)
    x = np.random.default_rng(0).normal(size=(40, 3)) + 10 * y[:, np.newaxis]
    algorithm = RecordingDualSVMAlgorithm(
        x @ x.T, y, {"grid_search_folds": 2, "c_range": [0.1, 1.0], "n_threads": 1}
    )
    validation = RepeatedKFoldCV(
        algorithm,
        {"n_iterations": n_iterations, "n_folds": n_folds, "n_threads": 1},
    )

    _, _, results = validation.validate(y)
    validation.save_results(str(tmp_path))

    assert [len(iteration) for iteration in results] == [n_folds] * n_iterations
    # Each fold is evaluated exactly once
    assert len(evaluated_folds) == n_iterations * n_folds
    # Within an iteration, each participant is in the test set exactly once
    for iteration in results:
        tested = np.concatenate([fold["y_index"] for fold in iteration])
        assert sorted(tested) == list(range(len(y)))
    mean_results = pd.read_csv(tmp_path / "mean_results.tsv", sep="\t")
    assert mean_results.balanced_accuracy[0] == 1.0
