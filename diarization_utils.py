"""Small input checks for the diarization pipeline."""


def validate_cluster_count(n_clusters):
    """Validate and return a positive integer cluster count."""
    if isinstance(n_clusters, bool) or not isinstance(n_clusters, int) or n_clusters <= 0:
        raise ValueError("n_clusters must be a positive integer")
    return n_clusters


def can_cluster_embedding_count(embedding_count, n_clusters):
    """Return whether there are enough embeddings for the requested clusters."""
    validate_cluster_count(n_clusters)
    if isinstance(embedding_count, bool) or not isinstance(embedding_count, int) or embedding_count < 0:
        raise ValueError("embedding_count must be a non-negative integer")
    return embedding_count >= n_clusters
