"""Small input checks for the diarization pipeline."""

import math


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


def validate_similarity_threshold(threshold):
    """Validate a cosine-similarity cutoff and return it as a float."""
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not -1 <= threshold <= 1
    ):
        raise ValueError("similarity_threshold must be a finite number from -1 to 1")
    return float(threshold)


def validate_known_speaker_embeddings(embeddings):
    """Require at least one successfully loaded speaker reference."""
    if not embeddings:
        raise ValueError("at least one known-speaker embedding must be loaded")
    return embeddings
