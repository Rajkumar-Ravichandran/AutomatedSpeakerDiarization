"""Small input checks for the diarization pipeline."""


def can_cluster_embedding_count(embedding_count, n_clusters):
    """Return whether there are enough embeddings for the requested clusters."""
    if isinstance(embedding_count, bool) or not isinstance(embedding_count, int) or embedding_count < 0:
        raise ValueError("embedding_count must be a non-negative integer")
    if isinstance(n_clusters, bool) or not isinstance(n_clusters, int) or n_clusters <= 0:
        raise ValueError("n_clusters must be a positive integer")
    return embedding_count >= n_clusters
