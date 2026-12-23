# TurboWig

TurboWig reads random genomic windows from **existing local BigWig files**. It is
a fork of [pyBigWig 0.3.24](https://pypi.org/project/pyBigWig/0.3.24/)
with a separate Python import. Install both packages in one environment and
switch a training script with `import turbowig as pyBigWig`.

## PyTorch DataLoader performance

Across 60 matched workloads, TurboWig's median speedup was **1.09× over
pybigtools** and **2.50× over FigWig**. TurboWig led pybigtools in 42 cases
and FigWig in 58. The largest median gain over pybigtools came from reading
phyloP447way in the training process. On H3K4me1 with worker processes,
the two readers were effectively tied.

| BigWig track | `num_workers` | Cases | vs. pybigtools | vs. FigWig |
|---|---:|---:|---:|---:|
| phyloP447way | 0 | 9 | 1.81× | 10.78× |
| phyloP447way | >0 | 21 | 1.10× | 6.46× |
| H3K4me1 | 0 | 9 | 1.11× | 2.44× |
| H3K4me1 | >0 | 21 | 1.00× | 1.28× |

With 8 workers and batches of 128 random 10 kb phyloP windows,
TurboWig delivered **26,489 windows/s**, pybigtools 13,646 and FigWig 9,896.
With the same worker count and batches of four 1 Mb H3K4me1 windows,
FigWig led at 634 windows/s versus 605 for TurboWig and 397 for pybigtools.

We tested 100 bp to 1 Mb windows (±5%), batch sizes of 4, 32 and 128, and
0, 1, 4, 8, 16 or 32 workers. For each matched case we divided TurboWig's
windows/s by the other reader's windows/s, then took the median across cases.
All readers used the original BigWigs with a warm filesystem cache. We timed
CPU batch preparation and delivery, excluding GPU transfers and model execution.

[All 60 comparisons and methods](benchmarks/README.md) ·
[Per-pass timings](benchmarks/dataloader.tsv) ·
[Run the benchmark](#benchmark-a-training-workload)

## Installation

Building from the repository requires CPython 3.10 or later, a C compiler,
and development headers and libraries for libdeflate and zlib. On Debian and
Ubuntu the library packages are `libdeflate-dev` and `zlib1g-dev`. NumPy is the
only Python runtime dependency. The build uses NumPy 2 headers.

```sh
python -m pip install .
```

## Read a window

```python
import turbowig

with turbowig.open("track.bw") as bw:
    signal = bw.values("chr1", 100_000, 101_000, numpy=True)
```

Coordinates are zero-based and half-open. The returned NumPy array owns its
float32 data. It stays valid after closing the file. Uncovered positions are
NaN, and measured zeros remain zero. A completely empty file with no data
index returns an empty array. Omitting `numpy=True` returns a Python list.

## Fetch oriented windows

The optional `turbowig.fetch` module works with open BigWig handles. For a
single track, specify `reverse` explicitly. For a pair, pass the plus track
first and specify `strand` as `"+"` or `"-"`.

```python
import turbowig
from turbowig.fetch import fetch_stranded, fetch_unstranded

with turbowig.open("signal.bw") as bw:
    signal = fetch_unstranded(bw, "chr1", 100, 1100, reverse=False)

with turbowig.open("plus.bw") as plus, turbowig.open("minus.bw") as minus:
    sense = fetch_stranded(plus, minus, "chr1", 100, 1100, strand="+")
    sense, antisense = fetch_stranded(
        plus, minus, "chr1", 100, 1100, strand="-", both_strands=True
    )
```

By default, `fetch_stranded` reads only the requested strand. With
`both_strands=True`, the requested chromosome must have the same length
in both files. The function returns a `(sense, antisense)` tuple with both
arrays in the requested strand's 5′ to 3′ order. Reversal preserves the
sign of each value.

| `strand` | Sense | Antisense |
|---|---|---|
| `"+"` | Plus, genomic order | Minus, genomic order |
| `"-"` | Minus, reversed | Plus, reversed |

Each output is a contiguous `float32` NumPy array of length `end - start`,
ready for `torch.from_numpy`. Gaps within the chromosome (including an
empty track) and padding beyond either chromosome end both default to NaN.
Use `nan_to_num=0` to fill gaps with zero and `pad_value` to set padding
independently. Reversal includes the padding.

## PyTorch DataLoader

Open a file lazily inside each worker and reuse it. The example pads each
variable-length batch to its longest window and returns the original lengths.
Use the lengths to mask padding and handle missing signal separately.

```python
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
import turbowig


class Windows(Dataset):
    def __init__(self, path, regions):
        self.path = path
        self.regions = regions
        self.bw = None

    def __len__(self):
        return len(self.regions)

    def __getitem__(self, index):
        if self.bw is None:
            self.bw = turbowig.open(self.path)
        chrom, start, end = self.regions[index]
        return torch.from_numpy(self.bw.values(chrom, start, end, numpy=True))


def collate(rows):
    lengths = torch.tensor([row.numel() for row in rows])
    return pad_sequence(rows, batch_first=True), lengths


if __name__ == "__main__":
    regions = [("chr1", 100, 1100), ("chr1", 3000, 4025)]
    workers = 0
    loader = DataLoader(Windows("track.bw", regions), batch_size=32,
                        num_workers=workers, persistent_workers=workers > 0,
                        collate_fn=collate)
    signal, lengths = next(iter(loader))
```

Start with `num_workers=0` for small batches. Try several workers when reading
larger batches or longer sequences. Create a fresh dataset before switching
from in-process reads to multiprocessing. Inheriting an already-open file
across a fork can cause incorrect reads because file offsets are shared.

## Memory and implementation

- `turbowig.open(path, cache_bytes=32 << 20)` sets the default per-handle
  cache budget. Set `cache_bytes=0` to turn off reuse. Each active file still
  needs space for one decoded block and its index.
- Each handle lazily allocates up to 1,021 slots for decompressed BigWig
  blocks, keyed by file offset. Budgets multiply across open tracks and
  workers. Keep the underlying file unchanged while any handle is open.
- The reader uses libdeflate to decompress a block on a cache miss. It clips
  intervals to each query, fills the output during decoding, and copies
  contiguous unit-step, unit-span fixedStep data in bulk.
- This build supports local paths on little-endian systems. It excludes
  libcurl and remote URLs. The Python GIL remains held during reads. Use
  independent worker processes for parallel loading.

## Validation and provenance

Run `python -m pip install '.[test]'` and `python -m pytest -q`. Install
PyTorch separately to include the multiprocessing tests.

The first Git commit contains the C sources from the pyBigWig 0.3.24
[PyPI source distribution](https://pypi.org/project/pyBigWig/0.3.24/#files)
and its bundled libBigWig, with their original MIT notices. The source archive
has SHA-256 `bf0b6a025a77a1d34c9dc8f134f661780407ffea9c53d18f785e5f1e95b4983f`.
TurboWig changes are available in the subsequent Git history.

## Benchmark a training workload

Install PyTorch and stock pyBigWig in the same environment. The benchmark
checks labels and padding against stock pyBigWig outside the timed loop.
It generates independent random starts and lengths within 5% of the
nominal length, then reports medians over three passes after a warm-up.
Each dataset item is a whole batch, so readers with a batch API can use it.

```sh
python benchmarks/dataloader.py track.bw --length 1000 --batch-size 32 --num-workers 0 --compare pybigtools figwig
python benchmarks/dataloader.py track.bw --length 1000 --batch-size 32 --num-workers 8 --compare pybigtools figwig
python benchmarks/dataloader.py track.bw --length 1000000 --batch-size 4 --batches 32
```

Install optional readers before listing them in `--compare`. The first two
commands use `pybigtools`, `figwig` and `isal`. The benchmark
retains one pass of outputs for verification. For the last example, allow
at least 540 MB for the signal arrays and sufficient shared memory when
using worker processes. CPU timings end at batch delivery. Model execution
and host-to-GPU transfer are outside the timer.
