"""Compare variable-length PyTorch DataLoader batches on a single local BigWig."""
import argparse
import hashlib
from importlib.metadata import version
import logging
import os
from pathlib import Path
import socket
from statistics import median
import sys
import time

for setting in ("GWSEQ_IO_THREADS", "GWSEQ_IO_IO_THREADS", "RAYON_NUM_THREADS"):
    os.environ[setting] = "1"

import numpy as np
import pyBigWig
import torch
from torch.utils.data import DataLoader
import turbowig


class Batches:
    """Use one persistent file per worker and return signal plus valid lengths."""

    def __init__(self, path: Path, method: str, points: list) -> None:
        """Keep the handle unopened until first access inside the worker."""
        self.path, self.method, self.points = str(path), method, points
        self.handle = None

    def open(self) -> None:
        """Limit each reader to serial computation within the worker."""
        if self.method == "figwig":
            from figwig import BigWigReader

            self.handle = BigWigReader(self.path)
        elif self.method == "gwseq-io":
            import gwseq_io

            self.handle = gwseq_io.open_bigwig(self.path, parallel=1, io_parallel=1)
        elif self.method == "pybbi":
            import bbi

            self.handle = bbi.open(self.path)
        elif self.method == "bx-python":
            from bx.bbi.bigwig_file import BigWigFile

            self.handle = BigWigFile(open(self.path, "rb"))
        elif self.method == "pybigtools":
            import pybigtools

            self.handle = pybigtools.open(self.path)
        else:
            module = turbowig if self.method == "turbowig" else pyBigWig
            self.handle = module.open(self.path)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Collate directly into contiguous float32 rows. Keep true gaps as NaN."""
        if self.handle is None:
            self.open()
        bw = self.handle
        names, starts, lengths, width = self.points[index]
        if self.method == "figwig":
            x = bw.read(names, starts, width, n_jobs=1, engine="isal", missing=np.nan)
        elif self.method == "gwseq-io":
            regions = [(c, a, a + width) for c, a in zip(names, starts)]
            x = bw.read_values(regions, def_value=None)
        elif self.method == "pybbi":
            x = bw.stackup(names, starts, [a + width for a in starts],
                           missing=np.nan).astype(np.float32)
        else:
            x = np.empty((len(names), width), np.float32)
            for i, (c, a, n) in enumerate(zip(names, starts, lengths)):
                if self.method == "pybigtools":
                    row = bw.values(c, a, a + n, fillna=None)
                elif self.method == "bx-python":
                    row = bw.get_as_array(c.encode(), a, a + n)
                else:
                    row = bw.values(c, a, a + n, numpy=True)
                x[i, :n] = row
        for i, n in enumerate(lengths):
            if n < width:
                x[i, n:] = 0.0
        return torch.from_numpy(x), torch.tensor(lengths, dtype=torch.int64)


def digest(outputs: list, points: list, indices: list[int]) -> str:
    """Verify shapes and lengths and compare signed zeros numerically."""
    h = hashlib.sha256()
    for (signal, lengths), i in zip(outputs, indices, strict=True):
        x = signal.numpy()
        lens, width = points[i][-2:]
        assert lengths.tolist() == lens and x.shape == (len(lens), width)
        assert x.dtype == np.float32 and x.flags.c_contiguous
        x[np.isnan(x)] = np.nan
        x[x == 0] = 0.0
        h.update(lengths.numpy())
        h.update(x)
    return h.hexdigest()


def generate(path: Path, args: argparse.Namespace) -> list:
    """Precompute four independent passes with a uniform ±5% length offset."""
    with pyBigWig.open(str(path)) as bw:
        sizes = bw.chroms()
    bp, count = args.length, args.batch_size
    bound = bp + bp // 20
    names = args.chroms or [c for c, n in sizes.items() if n >= bound]
    if not names or any(sizes.get(c, 0) < bound for c in names):
        raise ValueError("Each selected chromosome must fit the longest window")
    limits = np.array([sizes[c] - bound + 1 for c in names])
    points = []
    for epoch in range(4):
        rng = np.random.default_rng([20261222, bp, count, epoch])
        n = count * args.batches
        ids = rng.choice(len(names), n, p=limits / limits.sum())
        starts = rng.integers(0, limits[ids]).tolist()
        lengths = rng.integers(bp - bp // 20, bound + 1, size=n)
        for i in range(0, n, count):
            part = slice(i, i + count)
            lens = lengths[part]
            points.append(([names[j] for j in ids[part]], starts[part],
                           lens.tolist(), int(lens.max())))
    return points


def benchmark(args: argparse.Namespace) -> None:
    """Include padding and worker transfer and check values outside timing."""
    torch.set_num_threads(1)
    path = Path(os.path.expandvars(args.file)).expanduser()
    points = generate(path, args)
    workers, n = args.num_workers, args.batches
    references = []
    for method in dict.fromkeys(["pyBigWig", "turbowig", *args.compare]):
        order = []
        loader = DataLoader(Batches(path, method, points), sampler=order, batch_size=None,
                            num_workers=workers, persistent_workers=bool(workers))
        times = []
        for epoch in range(4):
            order[:] = range(epoch * n, (epoch + 1) * n)
            start = time.perf_counter()
            output = list(loader)
            times.append(time.perf_counter() - start)
            actual = digest(output, points, order)
            del output
            if method == "pyBigWig":
                references.append(actual)
            elif actual != references[epoch]:
                raise ValueError(f"Output mismatch for {method} in epoch {epoch}")
        del loader
        seconds = median(times[1:])
        logging.info("%s %s %.1f windows/s %.3f ms/batch, matched, seconds=%s",
                     method, version(method), n * args.batch_size / seconds,
                     1000 * seconds / n, times[1:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", help="Local BigWig path")
    parser.add_argument("--chroms", nargs="+", help="Default to all long enough chromosomes")
    parser.add_argument("--length", type=int, default=1000, help="Nominal window length")
    parser.add_argument("--batch-size", type=int, default=32, help="Windows per batch")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader processes")
    parser.add_argument("--batches", type=int, default=128, help="Batches per pass")
    parser.add_argument("--compare", nargs="+", default=[],
                        choices=["pybigtools", "gwseq-io", "figwig", "pybbi", "bx-python"],
                        help="Optional installed readers. FigWig requires isal.")
    args = parser.parse_args()
    if min(args.length, args.batch_size, args.batches) < 1 or args.num_workers < 0:
        parser.error("Sizes must be positive and num-workers must be nonnegative")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.info("host=%s cwd=%s command=%s", socket.gethostname(), os.getcwd(), sys.orig_argv)
    t0 = time.perf_counter()
    benchmark(args)
    logging.info("elapsed=%.2fs", time.perf_counter() - t0)
