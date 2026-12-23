from dataclasses import dataclass
from enum import Enum
from os import PathLike
from pathlib import Path
from typing import Union

__all__ = [
    "BIDSFileName",
    "BIDSLabel",
    "Extension",
    "Suffix",
]


class Extension(str, Enum):
    """Possible extensions in BIDS file names."""

    NIIGZ = ".nii.gz"
    NII = ".nii"
    JSON = ".json"
    TSV = ".tsv"
    MAT = ".mat"
    BVAL = ".bval"
    BVEC = ".bvec"


class Suffix(str, Enum):
    """Possible suffixes in BIDS file names."""

    DWI = "dwi"
    PET = "pet"
    T1W = "t1w"
    T2W = "t2w"
    FLAIR = "flair"
    AFFINE = "affine"
    PROBABILITY = "probability"
    DEFORMATION = "deformation"
    PHASEDIFF = "phasediff"
    MAGNITUDE1 = "magnitude1"
    BRAINMASK = "brainmask"
    STATISTICS = "statistics"
    DIFFMODEL = "diffmodel"
    PARCELLATION = "parcellation"


class BIDSLabel(str):
    """A BIDS label is a short string which does not contain symbols used for separating entities in BIDS terminology."""

    _min_size = 1
    _max_size = 100
    _forbidden_symbols = ("-", "_", ".", "/", "\\")

    def __new__(cls, string):
        if not isinstance(string, str):
            # Without this, a list/dict is silently stringified into a
            # label like "['acq']" (len() and iteration succeed on it),
            # and other types raise a bare TypeError from len().
            raise ValueError(
                f"Provided value {string!r} is not a valid BIDS label because "
                f"it is not a string."
            )
        # Normalize to the underlying value: a str Enum (e.g. Suffix.T1W)
        # validates as its value ("t1w") but str() renders "Suffix.T1W",
        # which would embed a forbidden '.' in the label.
        string = str.__str__(string)
        if not cls._min_size <= len(string) <= cls._max_size:
            raise ValueError(
                f"A string must be between {cls._min_size} and {cls._max_size} to be a valid BIDS label."
            )
        if any([symbol in string for symbol in cls._forbidden_symbols]):
            raise ValueError(
                f"Provided string {string!r} is not a valid BIDS label because "
                f"it contains at least one of these characters: {cls._forbidden_symbols}."
            )
        if any(character.isspace() for character in string):
            raise ValueError(
                f"Provided string {string!r} is not a valid BIDS label because "
                f"it contains whitespace."
            )
        if any(not character.isprintable() for character in string):
            raise ValueError(
                f"Provided string {string!r} is not a valid BIDS label because "
                f"it contains non-printable characters."
            )
        instance = super().__new__(cls, string)
        return instance


@dataclass
class BIDSFileName:
    """Class modeling a file name following the BIDS specifications."""

    _subject: BIDSLabel
    _session: BIDSLabel
    _suffix: Suffix
    _extension: Extension
    entities: dict[BIDSLabel, BIDSLabel]

    def __post_init__(self):
        # Validate and normalize exactly as ``from_name`` and the
        # property setters do. Without this, direct construction
        # bypasses every check: invalid labels, a duplicated
        # 'sub'/'ses' entity, or case-variant entities produce a name
        # that ``from_name`` itself rejects, and plain-string
        # suffix/extension values crash later with AttributeError
        # ('str' object has no attribute 'value') instead of being
        # coerced or rejected here.
        self._subject = BIDSLabel(self._subject)
        self._session = BIDSLabel(self._session)
        self._suffix = Suffix(self._suffix)
        self._extension = Extension(self._extension)
        if not isinstance(self.entities, dict):
            raise ValueError(
                f"The entities of a BIDS file name must be provided as a "
                f"dict of entity names to labels, not {self.entities!r}."
            )
        entities: dict[BIDSLabel, BIDSLabel] = {}
        for entity_name, entity_value in self.entities.items():
            entity_name = BIDSLabel(entity_name)
            _check_not_subject_or_session(entity_name)
            _check_not_case_variant(entity_name, entities)
            if entity_name in entities:
                # Only reachable with a str subclass whose __hash__
                # lies, letting two equal keys coexist in the caller's
                # dict; ``from_name`` rejects duplicate entities, so
                # do not silently keep the last value here either.
                raise ValueError(
                    f"The BIDS entity '{entity_name}' appears more than "
                    f"once in the entities {self.entities}. Each entity "
                    f"should appear at most once."
                )
            entities[entity_name] = BIDSLabel(entity_value)
        # Store the rebuilt dict so later mutation of the caller's
        # dict cannot smuggle an unvalidated entity into the name.
        self.entities = entities

    @property
    def subject(self) -> str:
        return self._subject

    @subject.setter
    def subject(self, subject: str):
        self._subject = BIDSLabel(subject)

    @property
    def session(self) -> str:
        return self._session

    @session.setter
    def session(self, session: str):
        self._session = BIDSLabel(session)

    @property
    def suffix(self) -> str:
        return self._suffix.value

    @suffix.setter
    def suffix(self, suffix: Union[str, Suffix]):
        self._suffix = Suffix(suffix)

    @property
    def extension(self) -> str:
        return self._extension.value

    @extension.setter
    def extension(self, extension: Union[str, Extension]):
        self._extension = Extension(extension)

    @property
    def sub_ses_id(self) -> str:
        return f"sub-{self.subject}_ses-{self.session}"

    @property
    def name(self) -> str:
        if self.entities:
            txt = "_".join([f"{k}-{v}" for k, v in self.entities.items()])
            return f"{self.sub_ses_id}_{txt}_{self.suffix}{self.extension}"
        return f"{self.sub_ses_id}_{self.suffix}{self.extension}"

    @classmethod
    def from_name(cls, filename: Union[str, PathLike]):
        filename, extension = _split_name_from_extension(filename)
        entities, suffix = _tokenize_filename_no_ext(filename)
        missing = [entity for entity in ("sub", "ses") if entity not in entities]
        if missing:
            raise ValueError(
                f"A valid BIDS filename should have at least "
                f"'sub-XXX_ses-YYY_suffix'. The filename {filename} is "
                f"missing the required entit{'y' if len(missing) == 1 else 'ies'}: "
                f"{', '.join(missing)}."
            )
        subject = entities.pop("sub")
        session = entities.pop("ses")
        return cls(
            BIDSLabel(subject),
            BIDSLabel(session),
            Suffix(suffix),
            Extension(extension),
            {BIDSLabel(k): BIDSLabel(v) for k, v in entities.items()},
        )

    def update_entity(self, entity_name: str, entity_value: str):
        # Normalize through BIDSLabel before the sub/ses check: a str
        # subclass overriding casefold() could otherwise lie to the
        # check ("sub" casefolding to something else) and slip a
        # duplicated 'sub'/'ses' entity into the name.
        entity_name = BIDSLabel(entity_name)
        _check_not_subject_or_session(entity_name)
        _check_not_case_variant(entity_name, self.entities)
        self.entities[entity_name] = BIDSLabel(entity_value)

    def delete_entity(self, entity_name: str):
        entity_name = BIDSLabel(entity_name)
        _check_not_subject_or_session(entity_name)
        _check_not_case_variant(entity_name, self.entities)
        if entity_name in self.entities:
            self.entities.pop(entity_name)


def _check_not_case_variant(entity_name: str, entities: dict):
    # Entity keys are unique up to case: 'acq' and 'ACQ' in one name are
    # the same entity spelled twice, which ``from_name`` rejects. Adding
    # a case variant through ``update_entity`` would produce such a name,
    # and deleting one would silently leave the existing entity in place.
    for existing in entities:
        if existing != entity_name and str.casefold(existing) == str.casefold(entity_name):
            raise ValueError(
                f"The entity '{entity_name}' differs only by case from the "
                f"existing entity '{existing}'. Use the existing spelling."
            )


def _check_not_subject_or_session(entity_name: str):
    # Subject and session are stored separately from the other entities and
    # always written first in the file name. Letting them into ``entities``
    # as well would produce a name with a duplicated 'sub'/'ses' entity,
    # which ``from_name`` rejects.
    if isinstance(entity_name, str) and str.casefold(entity_name) in ("sub", "ses"):
        raise ValueError(
            f"The '{entity_name}' entity cannot be updated or deleted through "
            f"the entities dictionary. Use the 'subject'/'session' property "
            f"of BIDSFileName instead."
        )


def _tokenize_filename_no_ext(
    filename_without_extension: str,
) -> tuple[dict[str, str], str]:
    if "_" not in filename_without_extension:
        raise ValueError(
            f"BIDS file names have entities separated by '_'. "
            f"You provided {filename_without_extension}."
        )
    tokens = filename_without_extension.split("_")
    if len(tokens) < 3:
        raise ValueError(
            f"A valid BIDS filename should have at least 'sub-XXX_ses-YYY_suffix'. "
            f"You provided {filename_without_extension}."
        )
    suffix = tokens.pop()
    if "-" in suffix:
        raise ValueError(
            f"When tokenizing the filename {filename_without_extension}, the suffix "
            f"found was '{suffix}'. It is invalid because it should not contain a '-' symbol."
        )
    if not all(["-" in token for token in tokens]):
        raise ValueError(
            "The BIDS entities should be key-value pairs separated by a '-' symbol."
            f"The entities found are: {tokens}."
        )
    entities: dict[str, str] = {}
    seen: set[str] = set()
    for token in tokens:
        key, _, value = token.partition("-")
        if key.casefold() in seen:
            raise ValueError(
                f"The BIDS entity '{key}' appears more than once in the "
                f"filename {filename_without_extension}. Each entity "
                f"should appear at most once."
            )
        seen.add(key.casefold())
        entities[key] = value
    return entities, suffix


def _split_name_from_extension(filename: Union[str, PathLike]) -> tuple[str, str]:
    extension = ""
    filename = Path(filename)
    # Key the loop on the suffix, not on "." in the name: for a dotfile
    # name (".nii") or a trailing dot ("..._t1w.") Path.suffix is "" and
    # Path.stem is the name unchanged, so a "."-keyed loop never makes
    # progress and hangs forever instead of rejecting the name.
    while filename.suffix:
        extension = filename.suffix + extension
        filename = Path(filename.stem)
    return filename.name, extension
