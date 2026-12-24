"""Common CLI options used by Clinica tools."""

from enum import Enum
from multiprocessing import cpu_count
from typing import Optional, Type

import click
from click_option_group import optgroup

option = optgroup.option

global_option_group = optgroup.group(
    "Options common to all clinica tools", help="Options common to all clinica tools"
)


class EnumChoice(click.Choice):
    """Choice between the values of an enumeration.

    The value given by the user is converted to the corresponding member of
    the enumeration.

    This does not rely on the support of enumerations by `click.Choice`, because
    it expects the values of the members (e.g. '18FAV45') before click 8.2, and
    their names (e.g. 'AV45') since click 8.2.
    """

    def __init__(self, enumeration: Type[Enum]):
        super().__init__([member.value for member in enumeration])
        self.enumeration = enumeration

    def convert(
        self,
        value,
        param: Optional[click.Parameter],
        ctx: Optional[click.Context],
    ) -> Enum:
        if isinstance(value, self.enumeration):
            return value
        return self.enumeration(super().convert(value, param, ctx))


def validate_n_procs(ctx, param, value):
    if isinstance(value, int) and 1 <= value <= cpu_count():
        return value
    raise click.BadParameter(
        "The number of processes should be between 1 and the number "
        f"of CPU available on your system ({cpu_count()}). "
        f"A value of {value} was provided instead. "
    )


n_procs = option(
    "-np",
    "--n_procs",
    type=int,
    default=lambda: max(cpu_count() - 1, 1),
    show_default="Number of available CPU minus one",
    callback=validate_n_procs,
    help="Number of cores used to run in parallel.",
)
