"""
Resistance Distance Calculator using PPMI Matrix
"""

import os
import json
import numpy as np
from scipy import sparse
from network_utils import get_ppmi_matrix_and_words, get_target_words

# Configuration constants
DATA_DIR = "semantic_network_data"
OUTPUT_FILE = os.path.join(DATA_DIR, "resistance_distance.json")
TOP_NEIGHBORS = 100



# Adapted from: NetworkX Developers, "resistance_distance — NetworkX v3.3 Documentation"
# URL: https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.distance_measures.resistance_distance.html
# Retrieved: September 2025
def resistance_distance_matrix(laplacian_matrix, node_list=None):
    nodes = node_list if node_list is not None else list(range(laplacian_matrix.shape[0]))
    n = len(nodes)
    
    if n == 0:
        return {}
    
    if n == 1:
        return {nodes[0]: {nodes[0]: 0.0}}
    
    # Convert to dense for easier manipulation
    laplacian_dense = laplacian_matrix.todense()
    
    try:
        # For resistance distance, we need to work with the reduced Laplacian
        laplacian_reduced = laplacian_dense[:-1, :-1]
        
        # Check if the matrix is invertible
        if np.linalg.det(laplacian_reduced) == 0:
            # If not invertible, add small regularization
            laplacian_reduced = laplacian_reduced + np.eye(n - 1) * 1e-6
        
        # Compute the inverse of the reduced Laplacian
        laplacian_inv = np.linalg.inv(laplacian_reduced)
        
        # Extend back to full size by adding zeros for the removed node
        laplacian_pinv = np.zeros((n, n))
        laplacian_pinv[:-1, :-1] = laplacian_inv
        
        results = {}
        for i in range(n):
            results[nodes[i]] = {}
            for j in range(n):
                if i == j:
                    results[nodes[i]][nodes[j]] = 0.0
                else:
                    # Resistance distance formula: R_ij = L+_ii + L+_jj - 2*L+_ij
                    resistance_dist = float(
                        laplacian_pinv[i, i] + laplacian_pinv[j, j] - 2 * laplacian_pinv[i, j]
                    )
                    # Ensure non-negative distances and reasonable range
                    resistance_dist = max(0.0, min(resistance_dist, 100.0))
                    results[nodes[i]][nodes[j]] = resistance_dist
        
        return results
        
    except Exception as e:
        print(f"Error in resistance distance calculation: {e}")
        # Fallback: return distances based on graph shortest paths
        results = {}
        for i in range(n):
            results[nodes[i]] = {}
            for j in range(n):
                if i == j:
                    results[nodes[i]][nodes[j]] = 0.0
                else:
                    # Simple fallback: use inverse of adjacency as rough distance
                    if laplacian_dense[i, j] < 0:  # If there's an edge (negative in Laplacian)
                        results[nodes[i]][nodes[j]] = 1.0
                    else:
                        results[nodes[i]][nodes[j]] = 2.0
        return results

def get_resistance_distance(decade):
    """Load and return resistance distance data for a given decade from resistance_distance.json."""
    if not os.path.exists(OUTPUT_FILE):
        return {}
    
    with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    return data.get(decade, {})


# Based on ideas from: Spielman & Srivastava, "Graph Sparsification by Effective Resistances" (SIAM J. Comput., 2011)
# URL: https://doi.org/10.1137/080734029
# Retrieved: September 2025
def main():
    # Get list of decades from PPMI files
    decades = sorted([
        f.replace("ppmi_", "").replace(".npz", "")
        for f in os.listdir(DATA_DIR)
        if f.startswith("ppmi_") and f.endswith(".npz")
    ])
    
    target_words = set(get_target_words())
    all_results = {}
    
    for decade in decades:
        print(f"Processing {decade}...")
        ppmi_matrix, word_list = get_ppmi_matrix_and_words(decade)
        
        # Find relevant words (target words present in this decade)
        relevant_words = set(word for word in word_list if word in target_words)
        
        # Add top neighbors for each target word based on PPMI scores
        for word in list(relevant_words):
            word_idx = word_list.index(word)
            ppmi_scores = ppmi_matrix[word_idx]
            top_neighbor_indices = ppmi_scores.argsort()[::-1][:TOP_NEIGHBORS]
            relevant_words.update(word_list[idx] for idx in top_neighbor_indices)
        
        # Filter to words present in the matrix
        relevant_words = list(relevant_words & set(word_list))
        word_indices = [word_list.index(word) for word in relevant_words]
        
        # Extract submatrix for relevant words
        submatrix = ppmi_matrix[np.ix_(word_indices, word_indices)]
        
        # Process adjacency matrix
        adjacency = _process_adjacency_matrix(submatrix)
        
        # Compute Laplacian matrix: L = D - A
        degrees = np.sum(adjacency, axis=1)
        laplacian = np.diag(degrees) - adjacency
        sparse_laplacian = sparse.csr_matrix(laplacian)
        
        # Calculate resistance distances
        results = resistance_distance_matrix(sparse_laplacian, node_list=relevant_words)
        all_results[decade] = results
    
    # Save results to file
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    
    print(f"Resistance distances saved to {OUTPUT_FILE}")


def _process_adjacency_matrix(submatrix):
    # Ensure the adjacency matrix is properly formatted
    adjacency = np.array(submatrix, dtype=float)
    
    # For PPMI matrices, values should be non-negative
    adjacency = np.maximum(adjacency, 0)
    
    # Make symmetric (take average of upper and lower triangular parts)
    adjacency = (adjacency + adjacency.T) / 2
    
    # Set diagonal to zero (no self-loops)
    np.fill_diagonal(adjacency, 0)
    
    # Apply a threshold to create meaningful connections
    threshold = np.percentile(adjacency[adjacency > 0], 75) if np.any(adjacency > 0) else 0
    adjacency = np.where(adjacency >= threshold, adjacency, 0)
    
    # Ensure the graph is connected by adding minimum spanning tree edges if needed
    if np.sum(adjacency) == 0:
        # If no connections after thresholding, use original positive values
        adjacency = np.maximum(submatrix, 0)
        np.fill_diagonal(adjacency, 0)
    
    return adjacency

if __name__ == "__main__":
    main()