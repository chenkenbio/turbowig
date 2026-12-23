"""Read oriented, fixed-length windows from open TurboWig handles."""
from operator import index

import numpy as np

from . import pyBigWig

__all__ = ["fetch_unstranded", "fetch_stranded"]


def fetch_unstranded(
    bw: pyBigWig, chrom: str, start: int, end: int, reverse: bool,
    *, nan_to_num: float | None = None, pad_value: float = np.nan,
) -> np.ndarray:
    """Read a window from a single open BigWig.

    Parameters
    ----------
    bw : pyBigWig
        Open read handle owned by the caller.
    chrom : str
        Chromosome name.
    start, end : int
        Zero-based, half-open genomic coordinates.
    reverse : bool
        Reverse the entire window, including any padding.
    nan_to_num : float or None
        Replacement for missing signal within the chromosome. None keeps NaNs.
    pad_value : float
        Value outside the chromosome, independent of missing signal.

    Returns
    -------
    numpy.ndarray
        Contiguous float32 array of length end - start.
    """
    if not isinstance(reverse, (bool, np.bool_)):
        raise TypeError("reverse must be a boolean")
    start, end = index(start), index(end)
    if end < start:
        raise ValueError("end must be at least start")
    size = bw.chroms(chrom)
    if size is None:
        raise ValueError(f"Unknown chromosome {chrom!r}")
    left, right = max(start, 0), min(end, size)
    if left >= right:
        return np.full(end - start, pad_value, dtype=np.float32)

    values = bw.values(chrom, left, right, numpy=True)
    if not values.size:  # Header-only BigWigs have no data index.
        fill = np.nan if nan_to_num is None else nan_to_num
        values = np.full(right - left, fill, dtype=np.float32)
    elif nan_to_num is not None:
        values[np.isnan(values)] = nan_to_num

    if left == start and right == end:
        return values[::-1].copy() if reverse else values
    padded = np.full(end - start, pad_value, dtype=np.float32)
    # Write through a reversed view so the returned array has positive strides.
    target = padded[::-1] if reverse else padded
    target[left - start:right - start] = values
    return padded


def fetch_stranded(
    plus: pyBigWig, minus: pyBigWig, chrom: str, start: int, end: int,
    strand: str, both_strands: bool = False,
    *, nan_to_num: float | None = None, pad_value: float = np.nan,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Read one or both tracks in the requested strand's 5′ to 3′ order.

    Parameters
    ----------
    plus, minus : pyBigWig
        Open plus- and minus-strand BigWigs in genomic order.
    chrom : str
        Chromosome name.
    start, end : int
        Zero-based, half-open genomic coordinates.
    strand : {"+", "-"}
        Select the sense track and the orientation of both outputs.
    both_strands : bool
        Also fetch the opposite strand when True.
    nan_to_num, pad_value : float, optional
        Handle missing signal and chromosome boundaries as in fetch_unstranded.

    Returns
    -------
    numpy.ndarray or tuple of numpy.ndarray
        Sense signal or a (sense, antisense) pair of contiguous float32 arrays.
    """
    if strand not in ("+", "-"):
        raise ValueError("strand must be '+' or '-'")
    reverse = strand == "-"
    sense, antisense = (minus, plus) if reverse else (plus, minus)
    if both_strands and plus.chroms(chrom) != minus.chroms(chrom):
        raise ValueError(f"Strand tracks have different lengths for {chrom!r}")
    signal = fetch_unstranded(sense, chrom, start, end, reverse,
                              nan_to_num=nan_to_num, pad_value=pad_value)
    if not both_strands:
        return signal
    opposite = fetch_unstranded(antisense, chrom, start, end, reverse,
                                nan_to_num=nan_to_num, pad_value=pad_value)
    return signal, opposite
