import pytest


@pytest.mark.parametrize("input_data", ["t1-volume", "pet-volume"])
def test_spatial_svm_cli_input_data(tmp_path, input_data):
    """The command should accept the inputs that the pipeline can process."""
    from clinica.pipelines.machine_learning_spatial_svm.spatial_svm_cli import cli

    context = cli.make_context("cli", [str(tmp_path), "test", input_data])

    assert context.params["orig_input_data_ml"] == input_data
