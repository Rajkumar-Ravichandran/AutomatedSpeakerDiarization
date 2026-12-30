"""Small input checks for the diarization pipeline."""

import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np


def speaker_label_from_path(path):
    """Derive a speaker label from a recording filename without truncating dotted names."""
    return Path(path).stem


def speaker_labels_from_paths(paths):
    """Derive unique speaker labels for reference recordings or reject collisions."""
    labels = [speaker_label_from_path(path) for path in paths]
    seen = set()
    duplicates = set()
    for label in labels:
        if label in seen:
            duplicates.add(label)
        seen.add(label)
    if duplicates:
        duplicate_names = ", ".join(repr(label) for label in sorted(duplicates))
        raise ValueError(
            "known-speaker recording filenames produce duplicate labels: "
            f"{duplicate_names}"
        )
    return labels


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


def compare_durations(clean_seconds, noisy_seconds):
    """Return noisy-minus-clean seconds and percentage, or None for a zero baseline."""
    for name, value in (("clean_seconds", clean_seconds), ("noisy_seconds", noisy_seconds)):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"{name} must be a finite non-negative number")
    difference = noisy_seconds - clean_seconds
    percentage = difference / clean_seconds * 100 if clean_seconds else None
    return difference, percentage


def validate_known_speaker_embeddings(embeddings, expected_dimension=None, *, allow_empty=False):
    """Validate finite, non-zero 1D reference vectors of a shared dimension."""
    if not isinstance(embeddings, Mapping) or not embeddings:
        if allow_empty and isinstance(embeddings, Mapping):
            return embeddings
        raise ValueError("at least one known-speaker embedding must be loaded")
    if expected_dimension is not None and (
        isinstance(expected_dimension, bool)
        or not isinstance(expected_dimension, int)
        or expected_dimension <= 0
    ):
        raise ValueError("expected_dimension must be a positive integer")
    vector_dimension = None
    for speaker, embedding in embeddings.items():
        try:
            vector = np.asarray(embedding, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError(f"embedding for {speaker!r} must be a numeric vector") from error
        if vector.ndim != 1 or vector.size == 0:
            raise ValueError(f"embedding for {speaker!r} must be a non-empty 1D vector")
        if not np.isfinite(vector).all():
            raise ValueError(f"embedding for {speaker!r} must contain only finite values")
        if not np.any(vector):
            raise ValueError(f"embedding for {speaker!r} must not be all zeros")
        if vector_dimension is None:
            vector_dimension = vector.size
        elif vector.size != vector_dimension:
            raise ValueError("known-speaker embeddings must all have the same dimension")
        if expected_dimension is not None and vector.size != expected_dimension:
            raise ValueError(f"embedding for {speaker!r} must have dimension {expected_dimension}")
    return embeddings
