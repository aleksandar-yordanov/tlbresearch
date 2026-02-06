#!/usr/bin/env python3
import sys
from collections import defaultdict

if len(sys.argv) != 3:
    print(f"Usage: {sys.argv[0]} input.gr output.graph")
    sys.exit(1)

inp, outp = sys.argv[1], sys.argv[2]

num_nodes = None
adj = defaultdict(set)

with open(inp, "r") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue

        # Skip comments
        if line.startswith("c") or line.startswith("C"):
            continue

        parts = line.split()

        # Problem line: p sp <nodes> <edges>
        if parts[0] == "p":
            # e.g. "p sp 1000 128000"
            if len(parts) < 4:
                raise ValueError(f"Bad problem line: {line}")
            num_nodes = int(parts[2])
            # num_edges = int(parts[3])  # you can ignore if you re-count later
            continue

        # Edge line: a u v w
        if parts[0] == "a":
            if num_nodes is None:
                raise ValueError("Saw edge before problem line")

            u = int(parts[1])
            v = int(parts[2])
            # w = parts[3]  # weight (ignored for coloring)

            if u == v:
                continue  # drop self-loops, they don't matter for color

            # Treat as UNDIRECTED for coloring
            adj[u].add(v)
            adj[v].add(u)

# Make sure every vertex [1..num_nodes] has an entry
for i in range(1, num_nodes + 1):
    if i not in adj:
        adj[i] = set()

# Count undirected edges: sum of adjacency sizes / 2
m = sum(len(neighs) for neighs in adj.values()) // 2

with open(outp, "w") as f:
    # First line: n m
    f.write(f"{num_nodes} {m}\n")

    # Then adjacency lists for vertices 1..n
    for i in range(1, num_nodes + 1):
        neighs = sorted(adj[i])
        if neighs:
            f.write(" ".join(str(v) for v in neighs) + "\n")
        else:
            f.write("\n")

