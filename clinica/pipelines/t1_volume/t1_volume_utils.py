from os import PathLike
from typing import Optional

__all__ = ["save_sessions_with_t1w_image"]


def save_sessions_with_t1w_image(
    bids_directory: PathLike, subjects_sessions_tsv: Optional[PathLike] = None
) -> str:
    """Write the sessions which have a T1w image to a TSV file in the current folder.

    The first part of the T1-volume pipelines skips the sessions without T1w image.
    The next parts need the outputs of the first part for all the sessions of the list
    they receive, so that these sessions have to be removed from the list.

    Parameters
    ----------
    bids_directory : PathLike
        The path to the BIDS directory.

    subjects_sessions_tsv : PathLike, optional
        The TSV file provided by the user with the subjects and sessions to process.
        By default, all the subjects and sessions of the BIDS directory are considered.

    Returns
    -------
    str :
        The name of the TSV file.
    """
    import datetime
    import os
    from pathlib import Path

    from clinica.utils.filemanip import save_participants_sessions
    from clinica.utils.input_files import T1W_NII
    from clinica.utils.inputs import clinica_file_filter
    from clinica.utils.participant import get_subject_session_list

    subjects, sessions = get_subject_session_list(bids_directory, subjects_sessions_tsv)
    _, subjects, sessions = clinica_file_filter(
        subjects, sessions, Path(bids_directory), T1W_NII
    )
    tsv_file = f"{datetime.datetime.now().strftime('%H%M%S')}_participants.tsv"
    save_participants_sessions(subjects, sessions, os.getcwd(), tsv_file)

    return tsv_file
