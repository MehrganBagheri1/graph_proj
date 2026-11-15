import random
import networkx as nx
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


def generate_random_graph_adj(n, threshold):
	"""
	Generate a symmetric adjacency matrix for a random undirected simple graph
	following Algorithm 1 of the reference paper.
	"""
	while True:
		rand_matrix = np.random.rand(n, n)
		A = np.zeros((n, n), dtype=int)
		lower_indices = np.tril_indices(n, -1)
		A[lower_indices] = (rand_matrix[lower_indices] > threshold).astype(int)
		A = A + A.T
		# Ensure the graph has at least one edge to prevent division-by-zero (inf) in feature extraction
		if np.count_nonzero(A) > 0:
			return A


def extract_features(A):
	"""
	Extract 14 matrix-based features from the reference paper
	plus 2 topological graph features (16 features in total).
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

	# Additional topological features relevant to chromatic number and spectral properties
	num_triangles = np.trace(np.linalg.matrix_power(A, 3)) / 6.0
	G = nx.from_numpy_array(A)
	clustering_coeff = nx.average_clustering(G)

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
		num_triangles,
		clustering_coeff,
	]


def compute_targets(A):
	"""
	Compute target graph properties:
	1. Largest eigenvalue (lambda_1) of the adjacency matrix.
	2. Tight upper bound on the chromatic number using multiple greedy coloring heuristics.
	"""
	eigenvalues = np.linalg.eigvalsh(A)
	lambda_1 = float(np.max(eigenvalues))

	G = nx.from_numpy_array(A)
	strategies = ["DSATUR", "largest_first", "connected_sequential_bfs"]
	best_chromatic_upper = float("inf")
	for strat in strategies:
		colors = nx.coloring.greedy_color(G, strategy=strat)
		num_colors = max(colors.values()) + 1 if colors else 0
		if num_colors < best_chromatic_upper:
			best_chromatic_upper = num_colors

	return lambda_1, best_chromatic_upper


def generate_dataset(num_samples=50000, min_n=4, max_n=50, seed=42):
	"""
	Generate a unified dataset for both tabular ML models (.csv)
	and Graph Neural Networks (.pt) to ensure exact pairwise evaluation.
	"""
	random.seed(seed)
	np.random.seed(seed)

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
		"num_triangles",
		"clustering_coeff",
		"lambda_1",
		"chromatic_number",
	]

	tabular_data = []
	graph_data = []

	print(f"Starting generation of {num_samples} unified graphs...")
	for _ in tqdm(range(num_samples), desc="Generating Unified Dataset"):
		n = random.randint(min_n, max_n)
		threshold = random.uniform(0.1, 0.9)

		A = generate_random_graph_adj(n, threshold)
		features = extract_features(A)
		lambda_1, chromatic_num = compute_targets(A)

		# Save tabular feature row
		tabular_data.append(features + [lambda_1, chromatic_num])

		# Save sparse edge representation (COO format) for PyTorch Geometric
		edge_index = torch.tensor(np.array(np.nonzero(A)), dtype=torch.long)
		graph_data.append({
			"n": n,
			"edge_index": edge_index,
			"lambda_1": lambda_1,
			"chromatic_number": chromatic_num,
		})

	df = pd.DataFrame(tabular_data, columns=columns)
	df.to_csv("graph_properties_dataset.csv", index=False)
	torch.save(graph_data, "unified_graphs.pt")
	print(
		"\nDatasets successfully saved as 'graph_properties_dataset.csv' and"
		" 'unified_graphs.pt'!"
	)
	return df


if __name__ == "__main__":
	generate_dataset(num_samples=50000)