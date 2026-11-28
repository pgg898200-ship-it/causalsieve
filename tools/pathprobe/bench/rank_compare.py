"""Rank every single-task saving on the checked-in WfCommons traces."""
import hashlib
import json
import platform
import statistics
from time import perf_counter_ns

import networkx as nx

from compare import ROOT, CachedCriticalPath, HeapSensitivity, Recompute, host_details, source_hash
from pathprobe import DurationIndex


def ranked(baseline, savings):
    return baseline, sorted(savings.items(), key=lambda item: (-item[1], item[0]))


def networkx_rank(weights, edges):
    # NetworkX weights edges. Charge a task's duration to every incoming edge,
    # with a virtual source to account for the duration of original roots.
    graph = nx.DiGraph()
    source = object()
    graph.add_nodes_from(weights)
    graph.add_weighted_edges_from((a, b, weights[b]) for a, b in edges)
    roots = [v for v in graph if graph.in_degree(v) == 0]
    graph.add_weighted_edges_from((source, v, weights[v]) for v in roots)
    order = list(nx.topological_sort(graph))
    path = nx.dag_longest_path(graph, topo_order=order)
    baseline = nx.path_weight(graph, path, weight="weight")
    savings = dict.fromkeys(weights, 0)
    # Any task off this path leaves at least one longest path untouched.
    for node in path:
        if node is source or weights[node] == 0:
            continue
        incoming = list(graph.pred[node].values())
        for attrs in incoming:
            attrs["weight"] = 0
        edited = nx.dag_longest_path(graph, topo_order=order)
        savings[node] = baseline - nx.path_weight(graph, edited, weight="weight")
        for attrs in incoming:
            attrs["weight"] = weights[node]
    return ranked(baseline, savings)


def pruned_replay(weights, edges):
    graph = Recompute(weights, edges)
    finish = [0] * len(weights)
    previous = [-1] * len(weights)
    for v in graph.order:
        best_parent = -1
        for p in graph.parents[v]:
            if best_parent == -1 or finish[p] > finish[best_parent]:
                best_parent = p
        previous[v] = best_parent
        finish[v] = graph.weights[v] + (finish[best_parent] if best_parent >= 0 else 0)
    tail = max(graph.order, key=finish.__getitem__)
    baseline = finish[tail]
    by_id = [0] * len(weights)
    while tail != -1:
        if graph.weights[tail]:
            by_id[tail] = baseline - graph.longest(tail, 0)
        tail = previous[tail]
    return ranked(baseline, {name: by_id[i] for name, i in graph.ids.items()})


def indexed_rank(cls, weights, edges):
    index = cls(weights, edges)
    return ranked(index.makespan, {v: index.makespan - index.predict(v, 0) for v in weights})


def measure(name):
    fixture = ROOT / "bench" / "data" / (name + ".json")
    record = json.loads(fixture.read_text())
    weights, edges = record["durations"], record["edges"]
    oracle = Recompute(weights, edges)
    baseline = oracle.longest(-1, 0)
    expected = ranked(baseline, {v: baseline - oracle.predict(v, 0) for v in weights})
    methods = {
        "networkx_pruned": networkx_rank,
        "pruned_replay": pruned_replay,
        "lazy_cache": lambda w, e: indexed_rank(CachedCriticalPath, w, e),
        "eager_heap": lambda w, e: indexed_rank(HeapSensitivity, w, e),
        "pathprobe": lambda w, e: indexed_rank(DurationIndex, w, e),
    }
    names = list(methods)
    trials = {key: [] for key in names}
    for key in names:
        if methods[key](weights, edges) != expected:
            raise AssertionError(key)
    for trial in range(20):
        start = trial % len(names)
        for key in names[start:] + names[:start]:
            begin = perf_counter_ns()
            result = methods[key](weights, edges)
            elapsed = perf_counter_ns() - begin
            if result != expected:
                raise AssertionError(key)
            trials[key].append(elapsed)
    return {"graph": name, "tasks": len(weights), "edges": len(edges),
            "fixture_sha256": hashlib.sha256(fixture.read_bytes()).hexdigest(),
            "baseline_us": baseline, "top_three_us": expected[1][:3],
            "rank_sha256": hashlib.sha256(json.dumps(expected).encode()).hexdigest(),
            "median_ns": {k: statistics.median(v) for k, v in trials.items()}, "trials_ns": trials}


if __name__ == "__main__":
    print(json.dumps({"python": platform.python_version(), "networkx": nx.__version__,
                      **host_details(), "script_sha256": source_hash("bench/rank_compare.py"),
                      "graphs": [measure(n) for n in ("montage", "cycles")]}, indent=2))
