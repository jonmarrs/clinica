import pytest

from clinica.dataset._visit import Visit


def test_visit_ordering():
    earlier = Visit(subject="sub-01", session="ses-M000")
    later_session = Visit(subject="sub-01", session="ses-M018")
    later_subject = Visit(subject="sub-02", session="ses-M000")

    assert earlier < later_session < later_subject
    assert later_subject > later_session > earlier
    # Equal visits must support <= and >= (previously TypeError).
    assert earlier <= Visit(subject="sub-01", session="ses-M000")
    assert earlier >= Visit(subject="sub-01", session="ses-M000")
    assert earlier <= later_session
    assert later_session >= earlier
    assert sorted([later_subject, later_session, earlier]) == [
        earlier,
        later_session,
        later_subject,
    ]


@pytest.mark.parametrize("other", ["sub-01 ses-M000", None, 42])
def test_visit_ordering_rejects_non_visit(other):
    # Comparing against a non-Visit must raise TypeError, not leak an
    # AttributeError about a missing ``subject`` attribute.
    with pytest.raises(TypeError):
        Visit(subject="sub-01", session="ses-M000") < other


def test_visit_str():
    assert str(Visit(subject="sub-01", session="ses-M000")) == "sub-01 ses-M000"
