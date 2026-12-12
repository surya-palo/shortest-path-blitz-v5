# SPDX-License-Identifier: MIT
"""Shortest Path Blitz solver.

Reads one case from $MAKEFUN_INPUT_DIR/<id>.in (fallback /input) and writes
answers to $MAKEFUN_OUTPUT_DIR/<id>.out (fallback /output).

Strategy, tuned on the practice case and synthetic replicas of the hidden
test shapes (sparse / chain / fan-out / many-ties / grid / many-sources):

* Parse with translate+json: spaces and LFs become commas and the whole
  input becomes one JSON array of ints. Measured ~1.6x faster than
  split()+map(int) on the 629 KB practice input; exact for weights up to
  10^12 and answers past 2^53 (Python ints throughout, never floats).
* Group queries by source; run one Dijkstra per distinct source and stop
  as soon as every target asked from that source is settled. Repeated
  pairs and s == t cost no search. Targets are tracked in a bytearray
  mark (cheaper than a set lookup per pop).
* Heap entries are single ints (dist << 15 | node; N <= 25000 < 2^15),
  which heapq compares and sifts faster than (dist, node) tuples.
* When every edge weight is <= 64 (the many-ties shape: weights 0/1/2
  plus a few shortcuts), a bucket queue (dict distance -> node list, with
  a small heap of live bucket distances) beats the binary heap by ~2x,
  because most pushes share a distance with many others. Zero-weight
  relaxations append straight onto the bucket being drained.
"""
import heapq
import json
import os

INF = 10 ** 30
_TABLE = bytes.maketrans(b" \n", b",,")


def solve(data):
    if data[-1:] == b"\n":
        a = json.loads(b"[" + data.translate(_TABLE)[:-1] + b"]")
    else:
        a = json.loads(b"[" + data.translate(_TABLE) + b"]")
    n, m, q = a[0], a[1], a[2]
    adj = [[] for _ in range(n)]
    e = 3 + 3 * m
    for i in range(3, e, 3):
        adj[a[i]].append((a[i + 1], a[i + 2]))
    small_weights = m == 0 or max(a[5:e:3]) <= 64
    # group query indices by source: source -> [targets, indices]
    by_source = {}
    ans = [0] * q
    j = e
    for idx in range(q):
        s = a[j]
        t = a[j + 1]
        j += 2
        if s != t:
            entry = by_source.get(s)
            if entry is None:
                by_source[s] = [[t], [idx]]
            else:
                entry[0].append(t)
                entry[1].append(idx)
    mark = bytearray(n)
    push = heapq.heappush
    pop = heapq.heappop
    for src, (targets, indices) in by_source.items():
        dist = [INF] * n
        dist[src] = 0
        remaining = 0
        for t in targets:
            if not mark[t]:
                mark[t] = 1
                remaining += 1
        if small_weights:
            buckets = {0: [src]}
            live = [0]
            get = buckets.get
            while live:
                d = pop(live)
                lst = buckets.pop(d, None)
                if lst is None:
                    continue
                for u in lst:
                    if d != dist[u]:
                        continue
                    if mark[u]:
                        mark[u] = 0
                        remaining -= 1
                        if remaining == 0:
                            break
                    for v, w in adj[u]:
                        nd = d + w
                        if nd < dist[v]:
                            dist[v] = nd
                            if w == 0:
                                lst.append(v)
                            else:
                                b = get(nd)
                                if b is None:
                                    buckets[nd] = [v]
                                    push(live, nd)
                                else:
                                    b.append(v)
                if remaining == 0:
                    break
        else:
            heap = [src]  # (dist << 15) | node; dist of src is 0
            while heap:
                p = pop(heap)
                d = p >> 15
                u = p & 32767
                if d != dist[u]:
                    continue
                if mark[u]:
                    mark[u] = 0
                    remaining -= 1
                    if remaining == 0:
                        break
                for v, w in adj[u]:
                    nd = d + w
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd << 15) | v)
        for t in targets:
            mark[t] = 0
        for t, idx in zip(targets, indices):
            d = dist[t]
            ans[idx] = -1 if d == INF else d
    return "\n".join(map(str, ans)) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()
    out = solve(data)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as f:
        f.write(out)


if __name__ == "__main__":
    main()
