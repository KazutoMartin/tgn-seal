"""Node-age and decay-weight statistics for the enclosing subgraphs.

Run from the repository root (same place as train_self_supervised.py):
    python node_age_stats.py -d <dataset_name> [--n_events 5000]

It extracts the baseline 2-hop enclosing subgraphs (no cache) for a random
sample of training events (positives and their negatives), and reports:
  - node ages a_i = t - t_i (what the decay actually uses), split into
    target nodes, 1-hop nodes (adjacent to a target), and the rest (2-hop),
  - edge ages t - t_e for comparison,
  - the decay weights lambda^(a_i / 1 day) for lambda = 0.55 and 0.9.
"""
import argparse

import numpy as np

from utils.data_processing import get_data
from utils.utils import RandEdgeSampler, get_neighbor_finder

DAY = 86400.0

parser = argparse.ArgumentParser()
parser.add_argument("-d", "--data", required=True)
parser.add_argument("--n_events", type=int, default=5000)
args = parser.parse_args()

(_, _, full_data, train_data, *_rest) = get_data(args.data)
finder = get_neighbor_finder(train_data, False, use_temporal_decay=True)
sampler = RandEdgeSampler(train_data.sources, train_data.destinations, seed=0)

rng = np.random.default_rng(0)
n = min(args.n_events, len(train_data.sources))
idx = np.sort(rng.choice(len(train_data.sources), size=n, replace=False))
src = train_data.sources[idx]
dst = train_data.destinations[idx]
ts = train_data.timestamps[idx]
_, neg = sampler.sample(n)

node_ages = {"target": [], "1-hop": [], "2-hop": []}
edge_ages = []

for y, other in ((1, dst), (0, neg)):
    subgraphs = finder.extract_enclosing_subgraph(
        src, other, ts, y=y, hop=2, n_neighbors=10, use_cache=False
    )
    for data, t in zip(subgraphs, ts):
        a = t - np.asarray(data.node_timestamps, dtype=np.float64)
        z = data.z.numpy()
        ei = data.edge_index.numpy()
        targets = set(np.where(z == 1)[0].tolist())
        one_hop = set()
        for s, d in zip(ei[0], ei[1]):
            if s in targets:
                one_hop.add(int(d))
            if d in targets:
                one_hop.add(int(s))
        for i, age in enumerate(a):
            if i in targets:
                node_ages["target"].append(age)
            elif i in one_hop:
                node_ages["1-hop"].append(age)
            else:
                node_ages["2-hop"].append(age)
        edge_ages.extend((t - np.asarray(data.edge_time, dtype=np.float64)).tolist())


def report(name, values):
    v = np.asarray(values, dtype=np.float64) / DAY
    if v.size == 0:
        print(f"{name:7s} (none)")
        return
    q = np.percentile(v, [10, 25, 50, 75, 90])
    print(f"{name:7s} n={v.size:7d}  age in days, 10/25/50/75/90%: "
          + "  ".join(f"{x:6.2f}" for x in q))
    for lam in (0.55, 0.9):
        w = lam ** v
        print(f"        lambda={lam:<4}  median weight={np.median(w):.3g}   "
              f"share with weight < 0.01: {np.mean(w < 0.01):5.1%}")


print(f"Dataset {args.data}, {n} sampled training events (positives + negatives)\n")
print("Node ages (used by the decay):")
for k, v in node_ages.items():
    report(k, v)
report("all", sum(node_ages.values(), []))
print("\nEdge ages (for comparison):")
report("edges", edge_ages)