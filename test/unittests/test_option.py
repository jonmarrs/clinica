from enum import Enum

import click
import pytest
from click.testing import CliRunner

from clinica.converters.adni_to_bids._modality import ADNIModality
from clinica.utils.atlas import T1AndPetVolumeAtlasName
from clinica.utils.pet import ReconstructionMethod, SUVRReferenceRegion, Tracer


def _run(enumeration, args, **kwargs):
    from clinica.option import EnumChoice

    received = []

    @click.command()
    @click.option("--foo", type=EnumChoice(enumeration), **kwargs)
    def cli(foo):
        received.append(foo)

    return CliRunner().invoke(cli, args), received


@pytest.mark.parametrize(
    "member",
    [
        member
        for enumeration in (
            Tracer,
            SUVRReferenceRegion,
            ReconstructionMethod,
            T1AndPetVolumeAtlasName,
            ADNIModality,
        )
        for member in enumeration
    ],
)
def test_enum_choice(member):
    result, received = _run(type(member), ["--foo", member.value])

    assert result.exit_code == 0
    assert received == [member]
    assert isinstance(received[0], type(member))


def test_enum_choice_error():
    result, received = _run(Tracer, ["--foo", "foo"])

    assert result.exit_code == 2
    assert "'foo' is not one of" in result.output
    assert "'18FFDG'" in result.output
    assert received == []


def test_enum_choice_help():
    result, _ = _run(SUVRReferenceRegion, ["--help"])

    assert "[pons|cerebellumPons|pons2|cerebellumPons2]" in result.output


@pytest.mark.parametrize(
    "args,expected",
    [([], tuple(ADNIModality)), (["--foo", "fMRI"], (ADNIModality.FMRI,))],
)
def test_enum_choice_default(args, expected):
    result, received = _run(
        ADNIModality, args, multiple=True, default=list(ADNIModality)
    )

    assert result.exit_code == 0
    assert received == [expected]


def _get_parameter_types(command, path=()):
    if isinstance(command, click.Group):
        for name, subcommand in command.commands.items():
            yield from _get_parameter_types(subcommand, (*path, name))
    for param in command.params:
        yield " ".join((*path, param.name)), param.type


def test_command_line_does_not_expect_names_of_enumerations():
    """The names of the members would be expected with click 8.2 or later."""
    from clinica.cmdline import cli

    assert [
        name
        for name, type_ in _get_parameter_types(cli)
        if isinstance(type_, click.Choice)
        and any(isinstance(choice, Enum) for choice in type_.choices)
    ] == []
