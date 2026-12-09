"""Shortest-path solver for the Shortest Path Blitz bounty.

Reads one case from /input/<id>.in and writes one answer per query to
/output/<id>.out (the harness names both directories in the environment
as MAKEFUN_INPUT_DIR and MAKEFUN_OUTPUT_DIR on every driver; /input
and /output are the fallback).  Input: N M Q, then M lines "u v w" (a directed edge
u -> v of non-negative integer weight w), then Q lines "s t" (a query).
Output: the least total weight of a directed path from s to t, or -1
when t is unreachable; s == t answers 0.  All arithmetic is exact
Python integers (path totals can pass 2**53), never floats.

Method: Dijkstra with a binary heap, run once per distinct query
source, with the queries grouped by source and duplicate (s, t) pairs
answered from a cache.  Each run stops as soon as every target asked
from that source has been settled.  Distances live in one reusable
list guarded by a per-source stamp, so a run never allocates or clears
an N-sized structure per source.
"""

import os
import sys
from heapq import heappop, heappush

INF = 1 << 62


def solve(data):
    nums = list(map(int, data.split()))
    n = nums[0]
    m = nums[1]
    q = nums[2]

    # Adjacency as a list of (neighbour, weight) pairs per node.
    adj = [[] for _ in range(n)]
    pos = 3
    for _ in range(m):
        u = nums[pos]
        v = nums[pos + 1]
        w = nums[pos + 2]
        pos += 3
        adj[u].append((v, w))

    queries = [None] * q
    by_source = {}
    for i in range(q):
        s = nums[pos]
        t = nums[pos + 1]
        pos += 2
        queries[i] = (s, t)
        group = by_source.get(s)
        if group is None:
            by_source[s] = [i]
        else:
            group.append(i)

    answers = [0] * q
    dist = [0] * n
    stamp = [0] * n
    mark = 0

    for s, idxs in by_source.items():
        # Distinct targets asked from this source, and the query
        # indices waiting on each target.
        waiting = {}
        for i in idxs:
            t = queries[i][1]
            lst = waiting.get(t)
            if lst is None:
                waiting[t] = [i]
            else:
                lst.append(i)

        mark += 1
        dist[s] = 0
        stamp[s] = mark
        heap = [(0, s)]
        left = len(waiting)
        push = heappush
        pop = heappop
        while heap and left:
            d, u = pop(heap)
            if stamp[u] != mark or dist[u] != d:
                continue
            hit = waiting.get(u)
            if hit is not None:
                for i in hit:
                    answers[i] = d
                left -= 1
                if not left:
                    break
            for v, w in adj[u]:
                nd = d + w
                if stamp[v] != mark:
                    stamp[v] = mark
                    dist[v] = nd
                    push(heap, (nd, v))
                elif nd < dist[v]:
                    dist[v] = nd
                    push(heap, (nd, v))

        if left:
            # Targets never settled are unreachable from this source.
            for t, idxs_t in waiting.items():
                if stamp[t] != mark:
                    for i in idxs_t:
                        answers[i] = -1

    return "\n".join(str(a) for a in answers) + "\n"


def main():
    if len(sys.argv) > 2:
        in_path = sys.argv[1]
        out_path = sys.argv[2]
    else:
        # The harness mounts the case at /input and the answers at
        # /output, and names both in the environment (MAKEFUN_INPUT_DIR
        # and MAKEFUN_OUTPUT_DIR) on every driver; the paths are the
        # fallback when the variables are absent.
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        names = os.listdir(in_dir)
        name = names[0]
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(
            out_dir, os.path.splitext(name)[0] + ".out"
        )
    with open(in_path, "rb") as fh:
        data = fh.read()
    text = solve(data)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w") as fh:
        fh.write(text)


if __name__ == "__main__":
    main()
