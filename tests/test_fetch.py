"""Check orientation and padding with distinct values on the two strands."""
from pathlib import Path

import numpy as np
import pyBigWig
import pytest

import turbowig
from turbowig.fetch import fetch_stranded, fetch_unstranded


@pytest.fixture(scope="module")
def tracks(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Write two asymmetric tracks with a gap at position zero."""
    root = tmp_path_factory.mktemp("paired")
    paths = root / "plus.bw", root / "minus.bw"
    for path, values in zip(paths, ([0., 2., 3., 4.], [-5., 6., 7., 8.])):
        with pyBigWig.open(str(path), "w") as bw:
            bw.addHeader([("chr1", 5)])
            bw.addEntries("chr1", 1, values=values, span=1, step=1)
    return paths


def test_required_orientation(tracks: tuple[Path, Path]) -> None:
    """Require an explicit direction and reject ambiguous inputs."""
    with turbowig.open(tracks[0]) as plus, turbowig.open(tracks[1]) as minus:
        with pytest.raises(TypeError, match="reverse"):
            fetch_unstranded(plus, "chr1", 0, 5)
        with pytest.raises(TypeError, match="strand"):
            fetch_stranded(plus, minus, "chr1", 0, 5)
        with pytest.raises(TypeError, match="reverse"):
            fetch_unstranded(plus, "chr1", 0, 5, reverse=None)
        with pytest.raises(ValueError, match="strand"):
            fetch_stranded(plus, minus, "chr1", 0, 5, strand=".")
        with pytest.raises(ValueError):
            fetch_unstranded(plus, "chr1", 4, 2, False)
        with pytest.raises(ValueError, match="chrX"):
            fetch_unstranded(plus, "chrX", 0, 5, False)


def test_unstranded(tracks: tuple[Path, Path]) -> None:
    """Keep in-range gaps, measured zeros and chromosome padding distinct."""
    with turbowig.open(tracks[0]) as bw:
        window = fetch_unstranded(bw, "chr1", np.int64(-1), 7, reverse=True,
                                  nan_to_num=-1, pad_value=-2)
        np.testing.assert_array_equal(window, [-2, -2, 4, 3, 2, 0, -1, -2])
        assert window.dtype == np.float32 and window.strides == (4,)
        forward = fetch_unstranded(bw, "chr1", 0, 3, reverse=False)
        np.testing.assert_array_equal(forward, [np.nan, 0, 2])
        for start, end in [(-5, -2), (6, 8), (2, 2)]:
            result = fetch_unstranded(bw, "chr1", start, end, False, nan_to_num=0)
            np.testing.assert_array_equal(result, np.full(end - start, np.nan))


def test_empty_track(tmp_path: Path) -> None:
    """An empty BigWig still supplies one missing value per requested base."""
    path = tmp_path / "empty.bw"
    with pyBigWig.open(str(path), "w") as bw:
        bw.addHeader([("chr1", 3)])
    with turbowig.open(path) as bw:
        result = fetch_unstranded(bw, "chr1", -1, 3, True, nan_to_num=0)
        np.testing.assert_array_equal(result, [0, 0, 0, np.nan])
        np.testing.assert_array_equal(fetch_unstranded(bw, "chr1", 0, 3, False),
                                      [np.nan, np.nan, np.nan])


def test_mismatched_tracks(tracks: tuple[Path, Path], tmp_path: Path) -> None:
    """Reject paired outputs for chromosomes with different lengths."""
    path = tmp_path / "other.bw"
    with pyBigWig.open(str(path), "w") as bw:
        bw.addHeader([("chr1", 10)])
    with turbowig.open(tracks[0]) as plus, turbowig.open(path) as minus:
        with pytest.raises(ValueError, match="different lengths"):
            fetch_stranded(plus, minus, "chr1", 1, 3, "+", both_strands=True)


@pytest.mark.parametrize("strand", ["+", "-"])
def test_stranded(tracks: tuple[Path, Path], strand: str) -> None:
    """Orient both tracks along the requested strand without negating values."""
    expected = ([0, 2, 3, 4], [-5, 6, 7, 8])
    if strand == "-":
        expected = ([8, 7, 6, -5], [4, 3, 2, 0])
    with turbowig.open(tracks[0]) as plus, turbowig.open(tracks[1]) as minus:
        pair = fetch_stranded(plus, minus, "chr1", 1, 5, strand, both_strands=True)
        assert isinstance(pair, tuple)
        for row, ref in zip(pair, expected, strict=True):
            np.testing.assert_array_equal(row, ref)
            assert row.dtype == np.float32 and row.strides == (4,)
        unused = minus if strand == "+" else plus
        unused.close()
        single = fetch_stranded(plus, minus, "chr1", 1, 5, strand)
        np.testing.assert_array_equal(single, expected[0])


class PairedWindows:
    """Open a pair of handles once per DataLoader worker."""

    def __init__(self, paths: tuple[Path, Path]) -> None:
        """Keep only paths until the first window is requested."""
        self.paths = paths
        self.handles = None

    def __len__(self) -> int:
        """Provide multiple batches per worker."""
        return 16

    def __getitem__(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Read both signals with alternating orientation and left padding."""
        if self.handles is None:
            self.handles = tuple(turbowig.open(path) for path in self.paths)
        return fetch_stranded(*self.handles, "chr1", -1, 3, "+-"[i % 2],
                              both_strands=True, nan_to_num=0, pad_value=-9)


@pytest.mark.parametrize("workers", [0, 2])
def test_paired_loader(tracks: tuple[Path, Path], workers: int) -> None:
    """Check each channel through two complete DataLoader epochs."""
    torch = pytest.importorskip("torch")
    loader = torch.utils.data.DataLoader(
        PairedWindows(tracks), batch_size=2, num_workers=workers,
        persistent_workers=bool(workers),
    )
    for _ in range(2):
        for sense, antisense in loader:
            assert sense.dtype == antisense.dtype == torch.float32
            assert sense.tolist() == [[-9, 0, 0, 2], [6, -5, 0, -9]]
            assert antisense.tolist() == [[-9, 0, -5, 6], [2, 0, 0, -9]]
