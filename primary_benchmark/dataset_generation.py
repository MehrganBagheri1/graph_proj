import multiprocessing as mp
import os
import random
import time
import networkx as nx
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


def generate_random_graph_adj(n, threshold):
    """
    Generate a symmetric adjacency matrix for a random undirected simple graph
    following Algorithm 1 of the reference papers.
    """
    while True:
        rand_matrix = np.random.rand(n, n)
        A = np.zeros((n, n), dtype=int)
        lower_indices = np.tril_indices(n, -1)
        A[lower_indices] = (rand_matrix[lower_indices] > threshold).astype(int)
        A = A + A.T
        if np.count_nonzero(A) > 0:
            return A


def extract_features(A):
    """
    Extract the exact 14 matrix-based features from the reference papers.
    """
    n = A.shape[0]
    nnz = np.count_nonzero(A)
    col_sums = np.sum(A, axis=0)

    avg_nnz = np.mean(col_sums)
    tril_nnz = np.count_nonzero(np.tril(A, -1))
    nc = np.count_nonzero(col_sums > 0)
    r = (n * n) / nnz
    F = np.linalg.norm(A, "fro")

    nonzero_rows, nonzero_cols = np.nonzero(A)
    lowband = np.max(nonzero_rows - nonzero_cols)
    upband = np.max(nonzero_cols - nonzero_rows)
    maxband = np.max(nonzero_rows) - np.min(nonzero_cols)

    S = nnz / (n * n)
    l = tril_nnz / (n * n)
    max_S = np.max(col_sums)
    min_S = np.min(col_sums)

    return [
        n,
        nnz,
        avg_nnz,
        tril_nnz,
        nc,
        r,
        F,
        lowband,
        upband,
        maxband,
        S,
        l,
        max_S,
        min_S,
    ]


def exact_chromatic_number(A):
    """
    Compute the EXACT chromatic number chi(G) using Bitmask DSATUR Branch-and-Bound
    with a Greedy Clique lower bound and Greedy DSATUR upper bound.
    """
    n = A.shape[0]
    adj = [0] * n
    deg = [0] * n
    for i in range(n):
        mask = 0
        for j in range(n):
            if A[i, j]:
                mask |= 1 << j
        adj[i] = mask
        deg[i] = mask.bit_count()

    # 1. Greedy Clique Lower Bound
    order = sorted(range(n), key=lambda v: deg[v], reverse=True)
    best_clique = 1
    for start in order[: min(n, 10)]:
        clique_mask = 1 << start
        cand = adj[start]
        while cand:
            best_v = -1
            best_c = -1
            tmp = cand
            while tmp:
                lsb = tmp & -tmp
                v = lsb.bit_length() - 1
                c = (adj[v] & cand).bit_count()
                if c > best_c:
                    best_c = c
                    best_v = v
                tmp ^= lsb
            clique_mask |= 1 << best_v
            cand &= adj[best_v]
        if clique_mask.bit_count() > best_clique:
            best_clique = clique_mask.bit_count()

    # 2. Initial Greedy DSATUR Upper Bound
    sat_mask = [0] * n
    uncolored = (1 << n) - 1
    ub = 0
    for _ in range(n):
        best_v = -1
        best_key = (-1, -1)
        tmp = uncolored
        while tmp:
            lsb = tmp & -tmp
            v = lsb.bit_length() - 1
            key = (sat_mask[v].bit_count(), deg[v])
            if key > best_key:
                best_key = key
                best_v = v
            tmp ^= lsb
        used = sat_mask[best_v]
        c = 0
        while (used >> c) & 1:
            c += 1
        if c + 1 > ub:
            ub = c + 1
        uncolored ^= 1 << best_v
        nbrs = adj[best_v] & uncolored
        while nbrs:
            lsb = nbrs & -nbrs
            u = lsb.bit_length() - 1
            sat_mask[u] |= 1 << c
            nbrs ^= lsb

    if best_clique == ub:
        return ub

    # 3. Exact DSATUR Branch-and-Bound
    best_ub = ub
    lb = best_clique
    sat = [0] * n

    def dfs(uncolored_mask, num_colors):
        nonlocal best_ub
        if uncolored_mask == 0:
            if num_colors < best_ub:
                best_ub = num_colors
            return
        if num_colors >= best_ub:
            return

        best_v = -1
        best_sat = -1
        best_deg = -1
        tmp = uncolored_mask
        while tmp:
            lsb = tmp & -tmp
            v = lsb.bit_length() - 1
            s = sat[v].bit_count()
            if s > best_sat or (s == best_sat and deg[v] > best_deg):
                best_sat = s
                best_deg = deg[v]
                best_v = v
            tmp ^= lsb

        used_colors = sat[best_v]
        next_uncolored = uncolored_mask ^ (1 << best_v)
        nbrs = adj[best_v] & next_uncolored

        limit = min(num_colors + 1, best_ub)
        for c in range(limit):
            if not ((used_colors >> c) & 1):
                changed = []
                t = nbrs
                c_bit = 1 << c
                while t:
                    lsb = t & -t
                    u = lsb.bit_length() - 1
                    if not (sat[u] & c_bit):
                        sat[u] |= c_bit
                        changed.append(u)
                    t ^= lsb

                dfs(next_uncolored, max(num_colors, c + 1))

                for u in changed:
                    sat[u] ^= c_bit
                if best_ub == lb:
                    return

    dfs((1 << n) - 1, 0)
    return best_ub


def compute_targets(A):
    """
    Compute exact target graph properties:
    1. Exact chromatic number chi(G) via Bitmask DSATUR Branch-and-Bound.
    2. Number of triangles: trace(A^3) / 6.
    3. Average clustering coefficient.
    """
    G = nx.from_numpy_array(A)

    t0 = time.perf_counter()
    chromatic_num = exact_chromatic_number(A)
    t_chrom = time.perf_counter() - t0

    t1 = time.perf_counter()
    num_triangles = float(round(np.trace(np.linalg.matrix_power(A, 3)) / 6.0))
    t_tri = time.perf_counter() - t1

    t2 = time.perf_counter()
    clustering_coeff = float(nx.average_clustering(G))
    t_clust = time.perf_counter() - t2

    return chromatic_num, num_triangles, clustering_coeff, t_chrom, t_tri, t_clust


def _worker_generate(args):
    idx, min_n, max_n, base_seed = args
    rng = random.Random(base_seed + idx)
    np.random.seed((base_seed + idx) % (2**32 - 1))

    n = rng.randint(min_n, max_n)
    threshold = rng.uniform(0.1, 0.9)

    A = generate_random_graph_adj(n, threshold)

    tf0 = time.perf_counter()
    features = extract_features(A)
    t_feat = time.perf_counter() - tf0

    chromatic_num, num_triangles, clustering_coeff, t_chrom, t_tri, t_clust = compute_targets(A)

    tabular_row = features + [chromatic_num, num_triangles, clustering_coeff]
    edge_index = torch.tensor(np.array(np.nonzero(A)), dtype=torch.long)
    graph_item = {
        "n": n,
        "edge_index": edge_index,
        "chromatic_number": chromatic_num,
        "num_triangles": num_triangles,
        "clustering_coeff": clustering_coeff,
    }
    timing_row = [n, t_chrom, t_tri, t_clust, t_feat]
    return tabular_row, graph_item, timing_row


def generate_dataset(num_samples=100000, min_n=4, max_n=50, seed=42, num_workers=None):
    """
    Generate a unified, deduplicated dataset with EXACT chromatic number, triangles,
    and clustering coefficient for both tabular ML (.csv) and GNNs (.pt),
    plus exact vs. feature-extraction runtime logs for Time Improvement analysis.
    """
    if num_workers is None:
        num_workers = max(1, mp.cpu_count() - 1)

    columns = [
        "n",
        "nnz",
        "avg_nnz",
        "tril_nnz",
        "nc",
        "r",
        "F",
        "lowband",
        "upband",
        "maxband",
        "S",
        "l",
        "max_S",
        "min_S",
        "chromatic_number",
        "num_triangles",
        "clustering_coeff",
    ]

    tasks = [(i, min_n, max_n, seed) for i in range(num_samples)]
    tabular_data = []
    graph_data = []
    timing_data = []
    seen_keys = set()
    dup_count = 0

    total_label_time = 0.0
    total_feature_time = 0.0

    print(f"Generating {num_samples} candidate graphs (n in [{min_n}, {max_n}]) using {num_workers} workers...")
    with mp.Pool(processes=num_workers) as pool:
        for tab_row, g_item, t_row in tqdm(
            # imap (not imap_unordered) keeps the task order, so the dataset order and
            # every random split derived from it are the same on every run.
            pool.imap(_worker_generate, tasks, chunksize=100),
            total=num_samples,
            desc="Generating Unified Dataset",
        ):
            # Offline cost counts every candidate, including later-removed duplicates
            total_label_time += t_row[1] + t_row[2] + t_row[3]
            total_feature_time += t_row[4]

            # Deduplicate using rounded feature/target signature to prevent train-test overlap
            key = tuple(round(float(v), 8) for v in tab_row)
            if key in seen_keys:
                dup_count += 1
                continue
            seen_keys.add(key)

            tabular_data.append(tab_row)
            graph_data.append(g_item)
            timing_data.append(t_row)

    print(f"Removed {dup_count} duplicate instances. Retained {len(tabular_data)} unique graphs.")

    df = pd.DataFrame(tabular_data, columns=columns)
    df.to_csv("graph_properties_dataset.csv", index=False)

    # Graphs that share all 14 features (targets then necessarily differ after deduplication)
    collisions = int(df[columns[:14]].round(8).duplicated(keep=False).sum())
    pd.DataFrame(
        [
            {
                "Generated": num_samples,
                "Duplicates_Removed": dup_count,
                "Retained": len(df),
                "Feature_Collision_Instances": collisions,
                "Label_Time_All_s": round(total_label_time, 2),
                "Feature_Time_All_s": round(total_feature_time, 2),
            }
        ]
    ).to_csv("dataset_summary.csv", index=False)
    print(f"Feature-collision instances: {collisions}")
    torch.save(graph_data, "unified_graphs.pt")

    df_time = pd.DataFrame(
        timing_data,
        columns=["n", "time_chromatic_exact", "time_triangles", "time_clustering", "time_features"],
    )
    df_time.to_csv("runtime_benchmark.csv", index=False)

    print(
        "\nSaved unique datasets: 'graph_properties_dataset.csv', 'unified_graphs.pt', and 'runtime_benchmark.csv'!"
    )
    return df


if __name__ == "__main__":
    generate_dataset(num_samples=int(os.environ.get("GRAPH_SAMPLES", 100000)), min_n=4, max_n=50)