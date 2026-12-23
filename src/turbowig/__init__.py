"""Random access to local BigWig files with a per-handle block cache."""
import os
from importlib.metadata import version

from . import _native
from ._native import numpy, pyBigWig, remote

__version__ = version("turbowig")
__all__ = ["open", "numpy", "pyBigWig", "remote", "__version__"]


def open(
    file: str | os.PathLike[str], mode: str = "r", *, cache_bytes: int = 32 << 20
) -> pyBigWig:
    """Open a local file. Create a separate handle in each DataLoader worker.

    Parameters
    ----------
    file : str or path-like
        Local BigWig path. Environment variables and the home directory expand.
    mode : str
        Read by default. Use "w" only to create or overwrite a track.
    cache_bytes : int
        Per-handle budget for decompressed blocks. Zero disables reuse.
        The decoder always needs space to hold one block.

    Returns
    -------
    pyBigWig
        A file handle with the pyBigWig API, including context-manager support.
    """
    path = os.path.expanduser(os.path.expandvars(os.fspath(file)))
    return _native.open(path, mode, cache_bytes)
