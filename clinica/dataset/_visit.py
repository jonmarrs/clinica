from dataclasses import dataclass

__all__ = ["Visit"]


# order=True generates the full ordering (<, <=, >, >=) from the
# (subject, session) field tuple. The previous hand-written __lt__/__gt__
# left <= and >= unsupported (TypeError even for equal visits) and leaked
# AttributeError when compared against a non-Visit instead of returning
# NotImplemented.
@dataclass(frozen=True, order=True)
class Visit:
    subject: str
    session: str

    def __str__(self) -> str:
        return f"{self.subject} {self.session}"
