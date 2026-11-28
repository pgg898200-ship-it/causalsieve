# Ranking recoverable time on measured workflows

On November 28, 2026, we ranked every task in the archived Montage and Cycles workflows by the time saved if that task alone took zero time. All five methods agreed with exhaustive full replay on the original completion time, each task's saving and the entire ordering, including ties. The CLI reports additional per-task profile fields. These timings cover the ranking calculation only.

| Python method | Montage, 472 tasks (ms) | Cycles, 134 tasks (ms) |
| --- | ---: | ---: |
| Replay only tasks on one longest path | **1.146 / 1.164** | **0.216 / 0.217** |
| PathProbe duration index | 1.183 / 1.197 | 0.261 / 0.259 |
| Eager heap sensitivity index | 1.243 / 1.221 | 0.241 / 0.241 |
| Lazy critical-path cache | 1.443 / 1.477 | 0.265 / 0.257 |
| NetworkX 3.5 longest path with the same pruning | 9.275 / 8.277 | 1.296 / 1.217 |

Each cell gives the median from each of two fresh Python processes on the same host. Each process ran 20 timed trials per method and graph, rotating method order. Timings start with parsed task durations and dependency pairs, and include fresh graph preparation, sensitivity calculations and sorting by descending saving then task name. They exclude imports, file parsing and CLI formatting. The replay baselines assume valid fixtures. PathProbe performs its normal input validation. Users with a prepared NetworkX graph or a previously built index have different starting costs.

For a single ranking, tasks outside any one chosen longest path cannot shorten completion. The specialized replay baseline compiles integer adjacency lists once and replays only nonzero-duration tasks on that path. The NetworkX baseline uses its public weighted longest-path routine, converts node durations into incoming edge weights, reuses a topological order and restores each edited weight. The eager heap and lazy cache implementations come from the existing sensitivity benchmark.

The specialist won both workloads in both processes. The result gives little reason to choose PathProbe for speed alone on a one-off ranking. Its useful distinction is the same reusable index for later arbitrary edits, alongside a CLI, a browser demo and a C++ header. Critical-path and replacement-path methods are established and these implementations can be reproduced. The comparison establishes neither independent replication nor a durable algorithmic advantage.

## Reproduce

From the PathProbe directory, use the optional benchmark dependency to rerun the comparison:

```sh
uv run --no-project --with 'networkx==3.5' python bench/rank_compare.py
```

[Benchmark source](rank_compare.py) · [First process, raw timings and hashes](results-rank.json) · [Second process](results-rank-repeat.json) · [Source workflows](data/README.md)
