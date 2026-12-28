import pytest


@pytest.fixture
def restore_logging(tmp_path, monkeypatch):
    """Logging and the configuration of Nipype are global: restore them after the test."""
    import logging

    import nipype

    monkeypatch.chdir(tmp_path)
    loggers = [logging.getLogger(name) for name in (None, "clinica", "nipype")]
    state = [(logger, logger.level, logger.handlers[:]) for logger in loggers]
    config = {
        section: dict(nipype.config._config.items(section))
        for section in ("execution", "logging")
    }
    yield
    nipype.config.update_config(config)
    for logger, level, handlers in state:
        logger.setLevel(level)
        logger.handlers = handlers


def _write_file_or_fail(value: int) -> str:
    from pathlib import Path

    if value == 1:
        raise ValueError("This image cannot be processed.")
    output = Path.cwd() / "output.txt"
    output.write_text(str(value))
    return str(output)


def test_other_images_are_processed_when_one_fails(tmp_path, restore_logging):
    import nipype.interfaces.utility as nutil
    import nipype.pipeline.engine as npe

    from clinica.cmdline import setup_logging

    setup_logging()
    node = npe.Node(
        nutil.Function(
            input_names=["value"],
            output_names=["output"],
            function=_write_file_or_fail,
        ),
        name="node",
        iterables=("value", [1, 2, 3]),
    )
    workflow = npe.Workflow(name="workflow", base_dir=str(tmp_path))
    workflow.add_nodes([node])

    with pytest.raises(Exception, match="This image cannot be processed."):
        workflow.run()

    outputs = (tmp_path / "workflow").rglob("output.txt")
    assert sorted(output.read_text() for output in outputs) == ["2", "3"]
