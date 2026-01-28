import numpy as np
import networkx as nx
from pipeline_generator import (
    load_csr_matrix,
    load_vocab,
    load_target_words,
    main as run_pipeline
)


def _load_matrix_and_words(matrix_type, decade):
    # Ensure decade does not have .npz extension
    if str(decade).endswith('.npz'):
        decade = str(decade).replace('.npz', '')

    try:
        matrix = load_csr_matrix(matrix_type, decade)
        wordtoidx, _ = load_vocab()
    except FileNotFoundError:
        print("Data not available, running pipeline to generate data...")
        run_pipeline()
        matrix = load_csr_matrix(matrix_type, decade)
        wordtoidx, _ = load_vocab()

    words = list(wordtoidx.keys())
    arr = matrix.toarray()
    return arr, words


def get_ppmi_matrix_and_words(decade):
    return _load_matrix_and_words("ppmi", decade)


def get_cooc_matrix_and_words(decade):
    return _load_matrix_and_words("cooc", decade)


def get_target_words():
    try:
        return load_target_words()
    except FileNotFoundError:
        print("Data not available, running pipeline to generate data...")
        run_pipeline()
        return load_target_words()


# Adapted from: NetworkX Tutorial, "Creating Graphs and Adding Edges"
# URL: https://networkx.org/documentation/stable/tutorial.html
# Retrieved: September 2025
def build_networkx_graph_from_matrix(arr, words, threshold=0.1):
    G = nx.Graph()
    G.add_nodes_from(words)
    n = len(words)

    for i in range(n):
        for j in range(i + 1, n):
            weight = arr[i, j]
            if weight > threshold:
                G.add_edge(words[i], words[j], weight=weight)

    return G


def compute_threshold(arr, matrix_type, tval):
    # Convert DataFrame to numpy array if needed
    if hasattr(arr, 'values'):
        arr = arr.values

    if matrix_type == "ppmi":
        return tval

    pos = arr[arr > 0]
    if pos.size == 0:
        return 0

    return np.percentile(pos, tval * 18 + 10)


# Adapted from: NetworkX Developers, "spring_layout — NetworkX v3.3 Documentation"
# URL: https://networkx.org/documentation/stable/reference/generated/networkx.drawing.layout.spring_layout.html
# Retrieved: September 2025
def spring_pos(G, k=2, iters=100, seed=42):
    return nx.spring_layout(G, k=k, iterations=iters, seed=seed)


# Based on ideas from: NetworkX Documentation, "Graph Construction from Matrices"
# URL: https://networkx.org/documentation/stable/reference/generated/networkx.convert_matrix.from_numpy_array.html
# Retrieved: September 2025
def build_knn_graph(arr, words, threshold, k=2):
    G = nx.Graph()
    G.add_nodes_from(words)
    n = len(words)

    for i, w1 in enumerate(words):
        row = arr[i].copy()
        row[i] = 0  # Remove self-connection

        # Get top-k neighbors above threshold
        sel_indices = np.argsort(row)[::-1]
        count = 0

        for j in sel_indices:
            if row[j] > threshold and count < k:
                if not G.has_edge(w1, words[j]):
                    G.add_edge(w1, words[j], weight=float(row[j]))
                count += 1
            if count >= k:
                break

    return G


# Adapted from: NetworkX Tutorial, "Graph Creation and Edge Attributes"
# URL: https://networkx.org/documentation/stable/tutorial.html
# Retrieved: September 2025
def build_threshold_graph(arr, words, threshold):
    G = nx.Graph()
    G.add_nodes_from(words)
    n = len(words)

    for i, w1 in enumerate(words):
        row = arr[i].copy()
        row[i] = 0  # Remove self-connection

        for j, w2 in enumerate(words):
            if i != j and row[j] > threshold and not G.has_edge(w1, w2):
                G.add_edge(w1, w2, weight=float(row[j]))

    return G


# Based on ideas from: NetworkX Developers, "degree_centrality — NetworkX v3.3 Documentation"
# URL: https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.centrality.degree_centrality.html
# Retrieved: September 2025
def filter_by_degree_centrality(G, threshold_percentile):
    if G.number_of_nodes() == 0 or threshold_percentile == 0:
        return G

    degree_centrality = dict(nx.degree_centrality(G))
    values = list(degree_centrality.values())

    if not values:
        return G

    threshold_value = np.percentile(values, threshold_percentile)
    nodes_to_keep = [
        node for node, cent in degree_centrality.items()
        if cent >= threshold_value
    ]

    return G.subgraph(nodes_to_keep).copy()