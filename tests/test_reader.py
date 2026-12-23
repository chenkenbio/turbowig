"""Round-trip the BigWig encodings independently of any local training data."""
from pathlib import Path

import numpy as np
import pyBigWig
import pytest

import turbowig


@pytest.fixture(scope="module")
def track(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write a track with all three encodings, gaps, long runs and multiple blocks."""
    path = tmp_path_factory.mktemp("bw") / "mixed.bw"
    with pyBigWig.open(str(path), "w") as bw:
        bw.addHeader([("chr1", 2_000_000), ("chr2", 100_000)])
        bw.addEntries(["chr1"] * 2, [1, 10], ends=[4, 1_000_010], values=[0., 8.5])
        bw.addEntries("chr1", [1_000_011, 1_000_020], values=[-1.5, 3.], span=3)
        bw.addEntries("chr1", 1_001_000, values=[1., 2., 3.], span=2, step=5)
        bw.addEntries("chr2", 100, values=np.arange(75_000, dtype=np.float32),
                      span=1, step=1)
    return path


@pytest.mark.parametrize("budget", [0, 1, 32 << 10, 32 << 20])
def test_mixed(track: Path, budget: int) -> None:
    """Compare lists and NumPy output before and after cache replacements."""
    regions = [("chr1", 0, 30), ("chr1", 502_130, 502_230),
               ("chr1", 999_990, 1_001_034), ("chr1", 1_900_000, 2_000_000),
               ("chr2", 91, 82_000), ("chr2", 6_000, 44_000)]
    with pyBigWig.open(str(track)) as ref, turbowig.open(track, cache_bytes=budget) as bw:
        assert bw.isBigWig() and not bw.isBigBed()
        assert bw.chroms() == ref.chroms() and bw.header() == ref.header()
        for region in regions + regions[::-1]:
            expected = ref.values(*region, numpy=True)
            actual = bw.values(*region, numpy=True)
            assert actual.dtype == np.float32 and actual.flags.owndata
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(bw.values(*region), expected)
        assert bw.intervals("chr1") == ref.intervals("chr1")
        assert bw.stats("chr1", 0, 300, exact=True) == ref.stats("chr1", 0, 300, exact=True)
        first = bw.values("chr2", np.int64(100), np.int64(200), numpy=True)
        bw.values("chr2", 70_000, 71_000, numpy=True)[:] = -1
        bw.values("chr2", 100, 200, numpy=True)[:] = -2
    np.testing.assert_array_equal(first, np.arange(100))


def test_paths_and_lifetime(track: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify path expansion, invalid inputs and operations on closed handles."""
    monkeypatch.setenv("TRACK_DIR", str(track.parent))
    with turbowig.open("$TRACK_DIR/mixed.bw") as bw:
        for args in [("chr1", -1, 2), ("chr1", 5, 5), ("chr3", 0, 1),
                     ("chr1", 1, 2_000_001)]:
            with pytest.raises(RuntimeError):
                bw.values(*args, numpy=True)
    bw.close()
    with pytest.raises(RuntimeError):
        bw.values("chr1", 0, 1)
    with pytest.raises(ValueError):
        turbowig.open(track, cache_bytes=-1)
    with pytest.raises(TypeError):
        turbowig.open(track, cache_bytes=1.5)


def test_writer_and_empty(tmp_path: Path) -> None:
    """Verify an upstream reader can reopen output and check an empty track."""
    path = tmp_path / "tiny.bw"
    with turbowig.open(path, "w") as bw:
        bw.addHeader([("chr1", 12)])
        bw.addEntries("chr1", 2, values=[0., 2.], span=1, step=1)
    with pyBigWig.open(str(path)) as stock:
        np.testing.assert_array_equal(stock.values("chr1", 1, 4), [np.nan, 0., 2.])
    with turbowig.open(path, "w") as bw:
        bw.addHeader([("chr1", 10)])
    with turbowig.open(path) as bw:
        assert bw.values("chr1", 0, 10) == []
        assert bw.values("chr1", 0, 10, numpy=True).shape == (0,)


class WindowDataset:
    """Keep one file per persistent DataLoader worker."""

    def __init__(self, path: Path) -> None:
        """Keep only the path before workers start."""
        self.path = path
        self.bw = None

    def __len__(self) -> int:
        """Provide multiple batches per worker."""
        return 32

    def __getitem__(self, i: int) -> np.ndarray:
        """Read a fixed-width training window from the local handle."""
        if self.bw is None:
            self.bw = turbowig.open(self.path)
        start = 100 + i * 2179
        return self.bw.values("chr2", start, start + 512, numpy=True)


@pytest.mark.parametrize("workers", [0, 2])
def test_training_loader(track: Path, workers: int) -> None:
    """Compare order, dtype and values through two complete training epochs."""
    torch = pytest.importorskip("torch")
    loader = torch.utils.data.DataLoader(
        WindowDataset(track), batch_size=4, num_workers=workers,
        persistent_workers=bool(workers),
    )
    expected = torch.arange(32)[:, None] * 2179 + torch.arange(512)
    for _ in range(2):
        actual = torch.cat(list(loader))
        assert actual.dtype == torch.float32
        assert torch.equal(actual, expected.float())
