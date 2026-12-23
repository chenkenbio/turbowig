# PyTorch DataLoader benchmark

We compared TurboWig 0.1.0, pybigtools 0.3.0 and FigWig 0.3.2 on the same
random windows from two local hg38 BigWigs. Each row below gives **median
windows per second** over three timed passes after one warm-up. The last two
columns divide TurboWig throughput by the named reader's throughput.
Values below 1× favor the other reader. Bold marks the highest median in
each row. Small differences can reflect timing noise.

[Per-pass timings](dataloader.tsv) · [How we measured](#how-we-measured) ·
[Run a comparison](#run-a-comparison)

## phyloP447way

We sampled chromosome 1 of `hg38.phyloP447way.bw`. For 10 kb windows in
batches of 128, TurboWig led at every tested worker count. For 100 bp
windows in batches of four, TurboWig and pybigtools both peaked with
zero workers, while FigWig peaked with 32.

| bp ±5% | Batch | Workers | TurboWig | pybigtools | FigWig | vs. pybigtools | vs. FigWig |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 4 | 0 | **24,478.5** | 22,188.6 | 165.9 | 1.10× | 147.53× |
| 100 | 4 | 1 | 2,765.1 | **2,785.9** | 151.6 | 0.99× | 18.24× |
| 100 | 4 | 4 | 5,619.2 | **5,820.7** | 403.4 | 0.97× | 13.93× |
| 100 | 4 | 8 | 5,784.9 | **5,804.1** | 574.8 | 1.00× | 10.06× |
| 100 | 4 | 16 | **6,187.6** | 5,950.8 | 582.2 | 1.04× | 10.63× |
| 100 | 4 | 32 | 5,248.4 | **5,348.3** | 969.4 | 0.98× | 5.41× |
| 100 | 128 | 0 | **48,425.0** | 35,759.6 | 4,490.6 | 1.35× | 10.78× |
| 100 | 128 | 8 | **108,040.8** | 102,092.0 | 16,721.0 | 1.06× | 6.46× |
| 1,000 | 4 | 0 | **23,465.3** | 14,266.1 | 168.1 | 1.64× | 139.61× |
| 1,000 | 4 | 8 | 6,010.7 | **6,025.3** | 565.8 | 1.00× | 10.62× |
| 1,000 | 32 | 0 | **26,651.3** | 16,644.6 | 1,218.3 | 1.60× | 21.88× |
| 1,000 | 32 | 1 | **13,073.5** | 8,635.0 | 1,146.4 | 1.51× | 11.40× |
| 1,000 | 32 | 4 | **29,057.8** | 23,005.6 | 3,319.1 | 1.26× | 8.75× |
| 1,000 | 32 | 8 | **39,583.1** | 36,374.8 | 4,382.4 | 1.09× | 9.03× |
| 1,000 | 32 | 16 | **42,538.1** | 38,611.1 | 4,509.4 | 1.10× | 9.43× |
| 1,000 | 32 | 32 | **36,562.8** | 36,481.9 | 7,680.2 | 1.00× | 4.76× |
| 1,000 | 128 | 0 | **31,225.3** | 17,218.6 | 4,283.2 | 1.81× | 7.29× |
| 1,000 | 128 | 8 | **86,501.5** | 58,623.9 | 15,920.6 | 1.48× | 5.43× |
| 10,000 | 4 | 0 | **5,963.3** | 2,674.2 | 167.3 | 2.23× | 35.64× |
| 10,000 | 4 | 8 | **5,071.5** | 4,804.8 | 568.4 | 1.06× | 8.92× |
| 10,000 | 32 | 0 | **6,033.1** | 2,667.7 | 993.7 | 2.26× | 6.07× |
| 10,000 | 32 | 8 | **17,826.8** | 11,551.4 | 3,541.0 | 1.54× | 5.03× |
| 10,000 | 128 | 0 | **5,945.3** | 2,706.3 | 1,861.0 | 2.20× | 3.19× |
| 10,000 | 128 | 1 | **4,154.4** | 2,062.7 | 1,985.3 | 2.01× | 2.09× |
| 10,000 | 128 | 4 | **15,326.6** | 8,674.2 | 6,507.9 | 1.77× | 2.36× |
| 10,000 | 128 | 8 | **26,489.4** | 13,645.7 | 9,895.6 | 1.94× | 2.68× |
| 10,000 | 128 | 16 | **46,321.2** | 27,019.2 | 12,772.5 | 1.71× | 3.63× |
| 10,000 | 128 | 32 | **62,795.6** | 40,759.0 | 21,812.9 | 1.54× | 2.88× |
| 1,000,000 | 4 | 0 | **62.4** | 27.7 | 32.0 | 2.25× | 1.95× |
| 1,000,000 | 4 | 8 | **279.3** | 146.0 | 159.5 | 1.91× | 1.75× |

## H3K4me1

We sampled chromosomes 1–22 of the HepG2 H3K4me1 ChIP-seq signal track
(ENCODE file `ENCFF554XSR`). With eight workers, pybigtools led for 100 bp
windows at both batch sizes. FigWig led for 1 Mb windows. TurboWig led for
10 kb windows in batches of 32 or 128.

| bp ±5% | Batch | Workers | TurboWig | pybigtools | FigWig | vs. pybigtools | vs. FigWig |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 4 | 0 | 17,433.9 | **17,585.2** | 1,452.8 | 0.99× | 12.00× |
| 100 | 4 | 1 | 3,233.7 | **3,331.8** | 1,433.7 | 0.97× | 2.26× |
| 100 | 4 | 4 | 5,739.9 | **5,841.3** | 3,985.7 | 0.98× | 1.44× |
| 100 | 4 | 8 | 5,561.2 | **6,750.2** | 4,591.9 | 0.82× | 1.21× |
| 100 | 4 | 16 | **5,905.9** | 5,789.6 | 4,167.7 | 1.02× | 1.42× |
| 100 | 4 | 32 | **5,460.2** | 5,445.1 | 4,128.7 | 1.00× | 1.32× |
| 100 | 128 | 0 | 26,891.2 | **27,833.9** | 12,381.0 | 0.97× | 2.17× |
| 100 | 128 | 8 | 101,817.9 | **102,370.7** | 78,507.0 | 0.99× | 1.30× |
| 1,000 | 4 | 0 | **19,548.4** | 17,074.0 | 1,357.2 | 1.14× | 14.40× |
| 1,000 | 4 | 8 | 6,053.5 | **6,586.8** | 4,282.9 | 0.92× | 1.41× |
| 1,000 | 32 | 0 | 22,977.6 | **23,004.4** | 9,419.2 | 1.00× | 2.44× |
| 1,000 | 32 | 1 | **12,927.1** | 12,844.1 | 7,252.6 | 1.01× | 1.78× |
| 1,000 | 32 | 4 | **28,197.2** | 27,106.4 | 15,177.7 | 1.04× | 1.86× |
| 1,000 | 32 | 8 | 41,135.4 | **41,282.2** | 32,127.6 | 1.00× | 1.28× |
| 1,000 | 32 | 16 | 39,484.4 | **39,743.0** | 31,702.5 | 0.99× | 1.25× |
| 1,000 | 32 | 32 | 36,624.5 | **39,591.5** | 31,201.0 | 0.93× | 1.17× |
| 1,000 | 128 | 0 | **24,203.7** | 18,781.8 | 11,011.3 | 1.29× | 2.20× |
| 1,000 | 128 | 8 | **86,710.1** | 83,494.7 | 76,184.7 | 1.04× | 1.14× |
| 10,000 | 4 | 0 | **10,292.2** | 7,283.7 | 1,386.3 | 1.41× | 7.42× |
| 10,000 | 4 | 8 | 5,728.5 | **6,124.2** | 4,568.8 | 0.94× | 1.25× |
| 10,000 | 32 | 0 | **10,000.3** | 9,267.5 | 3,894.7 | 1.08× | 2.57× |
| 10,000 | 32 | 8 | **32,492.5** | 29,416.6 | 22,677.7 | 1.10× | 1.43× |
| 10,000 | 128 | 0 | **10,488.5** | 9,431.5 | 8,073.1 | 1.11× | 1.30× |
| 10,000 | 128 | 1 | **8,406.5** | 7,739.8 | 7,193.7 | 1.09× | 1.17× |
| 10,000 | 128 | 4 | 20,063.5 | 22,262.9 | **23,170.0** | 0.90× | 0.87× |
| 10,000 | 128 | 8 | **45,943.4** | 44,874.7 | 38,814.8 | 1.02× | 1.18× |
| 10,000 | 128 | 16 | **67,109.3** | 61,350.1 | 52,533.8 | 1.09× | 1.28× |
| 10,000 | 128 | 32 | **85,080.1** | 71,086.5 | 66,691.5 | 1.20× | 1.28× |
| 1,000,000 | 4 | 0 | **165.2** | 116.0 | 147.8 | 1.42× | 1.12× |
| 1,000,000 | 4 | 8 | 604.7 | 396.7 | **634.2** | 1.52× | 0.95× |

## How we measured

- **Hardware and software.** Two Intel Xeon Gold 6230 CPUs, Linux, Python
  3.12.10, NumPy 1.26.4 and PyTorch 2.7.1. Each run used one physical core
  for `num_workers=0` or one per worker with the parent sharing those cores.
  Some runs overlapped on separate cores and shared memory bandwidth.
  Linux reported zero bytes read from storage by the readers during timing.
- **Inputs.** Each pass used new coordinates shared across readers. Starts
  were drawn independently and uniformly over positions that could fit
  the longest possible window. Lengths varied independently and uniformly
  within ±5% of the nominal length. The 0 and 8 worker runs covered all
  nine length and batch size combinations per track. The 1, 4, 16 and 32
  worker runs each covered three combinations.
- **Loading.** Each dataset item supplied a whole batch
  (`DataLoader(batch_size=None)`). Persistent workers opened one handle
  each and used one compute thread. TurboWig used the default 32 MiB cache
  and `values(..., numpy=True)`. Both TurboWig and pybigtools read each
  window at its requested length. FigWig used `BigWigReader.read` on the
  original BigWig with `n_jobs=1`, `engine="isal"` (isal 1.9.1) and the
  longest length in the batch. We zeroed all padding and preserved NaNs
  within each requested window.
- **Timing and checks.** Timing included reading, float32 conversion,
  padding, tensor creation and delivery to the parent process. Coordinate
  generation, validation, GPU transfers and model execution were outside
  the timer. After normalizing NaN payloads, every signal tensor and its
  int64 lengths matched pyBigWig 0.3.24, including padding.
- **Aggregation.** The [TSV](dataloader.tsv) lists the three timed passes
  for each reader and case. Windows/s equals batch size times batches per
  pass divided by elapsed seconds. For each case we divided the median
  TurboWig rate by the median baseline rate before rounding. The
  [summary](../README.md#pytorch-dataloader-performance) takes the median
  of those ratios, giving each case equal weight.

## Run a comparison

Install [TurboWig](../README.md#installation), PyTorch, pyBigWig, pybigtools,
FigWig and isal. From the repository root, run the following command with
the phyloP BigWig to reproduce the 10 kb, 128-window, 8-worker workload.

```sh
python benchmarks/dataloader.py hg38.phyloP447way.bw --chroms chr1 \
    --length 10000 --batch-size 128 --batches 64 --num-workers 8 \
    --compare pybigtools figwig
```

For H3K4me1, use the ENCODE BigWig and pass `--chroms chr{1..22}` in Bash.
Use the batch count from the TSV to generate the same inputs. The
[standalone benchmark](dataloader.py) runs one case at a time. The original
sweep reused handles across successive cases for each reader and worker
count, so cache state and system load can differ.
