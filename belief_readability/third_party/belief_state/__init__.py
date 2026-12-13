"""Three files of Artemy Kolchinsky's repository https://github.com/artemyk/belief-state (commit c7bf1d4, MIT licence,
see LICENSE), unchanged:

    mrrxor.py    the MRRXOR process: transition tensor, sampler, exact beliefs
    probing.py   the ridge probe whose penalty is chosen by leaving out one position at a time
    model.py     only here because probing.py imports it

probing.py imports the other two by their plain names, so their folder is put on the import path here.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import mrrxor  # noqa: E402
import probing  # noqa: E402

__all__ = ["mrrxor", "probing"]
