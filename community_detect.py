
"""
It performs community detection on semantic networks using the Louvain algorithm.
"""

import os
import json
import numpy as np

try:
    from community import community_louvain
except ImportError:
    try:
        import community.community_louvain as community_louvain
    except ImportError:
        print("Warning: Community detection library not found. Install with: pip install python-louvain")
        community_louvain = None

from network_utils import (
    get_ppmi_matrix_and_words,
    get_target_words,
    build_networkx_graph_from_matrix
)

# Configuration constants
DATA_DIR = "semantic_network_data"
OUTFILE = os.path.join(DATA_DIR, "community_labels.json")
CHANGEFILE = os.path.join(DATA_DIR, "community_change.json")

PPMI_THRESHOLD = 0.1
LOUVAIN_RESOLUTION = 1.0
LOUVAIN_RANDOM_STATE = 42

def get_community_labels(decade):
    if not os.path.exists(OUTFILE):
        return {}
    
    try:
        with open(OUTFILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get(decade, {})
    except (IOError, json.JSONDecodeError) as e:
        print(f"Error reading community labels: {e}")
        return {}


def get_decades_from_data_dir():
    if not os.path.exists(DATA_DIR):
        print(f"Data directory {DATA_DIR} not found")
        return []
    
    decades = []
    for filename in os.listdir(DATA_DIR):
        if filename.startswith("ppmi_") and filename.endswith(".npz"):
            decade = filename.replace("ppmi_", "").replace(".npz", "")
            decades.append(decade)
    
    return sorted(decades)


def _get_network_indices(arr, words, target_words):
    # Calculate word strengths (sum of PPMI values)
    word_strengths = np.sum(arr, axis=1)
    
    # Get top words by strength
    top_n = min(500, len(words))
    top_indices = np.argsort(word_strengths)[-top_n:]
    
    # Ensure all target words are included
    target_indices = [i for i, word in enumerate(words) if word in target_words]
    
    # Include top semantic neighbors of each target word
    neighbor_indices = set()
    for target_word in target_words:
        if target_word in words:
            target_idx = words.index(target_word)
            target_row = arr[target_idx]
            # Get top 20 neighbors for each target word
            top_neighbors = np.argsort(target_row)[-21:]  # -21 to exclude self
            neighbor_indices.update(top_neighbors.tolist())
    
    # Combine all indices
    all_indices = list(set(top_indices.tolist() + target_indices + list(neighbor_indices)))
    selected_words = [words[i] for i in all_indices]
    
    return all_indices, selected_words


# Adapted from: NetworkX Tutorial, "Creating Graphs and Adding Edges"
# URL: https://networkx.org/documentation/stable/tutorial.html
# Retrieved: September 2025
def _build_network_graph(arr, words, target_words, decade):
    # Get relevant words (only target words present in vocabulary)
    relevant_words = [word for word in target_words if word in words]
    
    if not relevant_words:
        print(f"  No relevant words found for {decade}")
        return None
    
    try:
        # Get indices for expanded network
        all_indices, selected_words = _get_network_indices(arr, words, target_words)
        
        # Create submatrix for selected words
        arr_sub = arr[np.ix_(all_indices, all_indices)]
        
        print(f"  Building network with {len(selected_words)} words")
        
        # Build network graph with lower threshold for broader connectivity
        G = build_networkx_graph_from_matrix(
            arr_sub, selected_words, threshold=max(0.01, PPMI_THRESHOLD * 0.1)
        )
        
    except Exception as e:
        print(f"  Error building expanded network for {decade}: {e}")
        # Fallback to original approach
        indices = [words.index(word) for word in relevant_words]
        arr_sub = arr[np.ix_(indices, indices)]
        G = build_networkx_graph_from_matrix(
            arr_sub, relevant_words, threshold=0.01
        )
    
    return G


# Adapted from: python-louvain Developers, "community.best_partition — API Documentation"
# URL: https://python-louvain.readthedocs.io/en/latest/api.html
# Retrieved: September 2025
def process_decade(decade, target_words):
    print(f"Processing {decade}...")
    
    try:
        arr, words = get_ppmi_matrix_and_words(decade)
    except Exception as e:
        print(f"  Error loading data for {decade}: {e}")
        return {}
    
    # Build network graph
    G = _build_network_graph(arr, words, target_words, decade)
    
    if G is None:
        return {}
    
    if G.number_of_nodes() == 0:
        print(f"  No nodes in network for {decade}")
        return {}
    
    if G.number_of_edges() == 0:
        print(f"  No edges in network for {decade}")
        return {}
    
    # Detect communities using Louvain algorithm
    try:
        if community_louvain is None:
            print(f"  Community detection library not available for {decade}")
            return {}
            
        partition = community_louvain.best_partition(
            G,
            resolution=LOUVAIN_RESOLUTION,
            random_state=LOUVAIN_RANDOM_STATE
        )
        
        print(f"  Found {len(set(partition.values()))} communities total")
        print(f"  Network includes {len(partition)} words")
        target_communities = len(set(partition[w] for w in target_words if w in partition))
        print(f"  Target words in {target_communities} communities")
        
        return partition
    except Exception as e:
        print(f"  Error detecting communities for {decade}: {e}")
        return {}


def save_results(community_labels, word_community_by_decade):
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
        
        with open(OUTFILE, "w", encoding="utf-8") as f:
            json.dump(community_labels, f, ensure_ascii=False, indent=2)
        print(f"Community labels saved to {OUTFILE}")
        
        with open(CHANGEFILE, "w", encoding="utf-8") as f:
            json.dump(word_community_by_decade, f, ensure_ascii=False, indent=2)
        print(f"Community changes saved to {CHANGEFILE}")
        
    except IOError as e:
        print(f"Error saving results: {e}")


def _initialize_data_structures(target_words):
    community_labels = {}
    word_community_by_decade = {word: {} for word in target_words}
    return community_labels, word_community_by_decade


def _process_all_decades(decades, target_words):
    community_labels, word_community_by_decade = _initialize_data_structures(target_words)
    
    for decade in decades:
        partition = process_decade(decade, target_words)
        
        if partition:
            community_labels[decade] = partition
            
            # Track community assignments for target words
            for word in target_words:
                word_community_by_decade[word][decade] = partition.get(word, None)
    
    return community_labels, word_community_by_decade


def main():
    print("Starting community detection analysis...")
    
    # Get list of decades to process
    decades = get_decades_from_data_dir()
    if not decades:
        print("No PPMI data files found")
        return
    
    print(f"Found {len(decades)} decades to process: {decades}")
    
    # Get target words to track
    try:
        target_words = set(get_target_words())
        print(f"Tracking {len(target_words)} target words")
    except Exception as e:
        print(f"Error loading target words: {e}")
        return
    
    # Process all decades
    community_labels, word_community_by_decade = _process_all_decades(decades, target_words)
    
    # Save results
    if community_labels:
        save_results(community_labels, word_community_by_decade)
        print("Community detection analysis completed successfully")
    else:
        print("No communities detected for any decade")


if __name__ == "__main__":
    main()