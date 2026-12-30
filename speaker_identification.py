#This code implements an automated speaker diarization and identification pipeline that processes audio recordings to detect and label speakers. 
#It combines speech transcription, speaker embedding extraction, clustering, and speaker recognition to analyze clean and noisy audio samples.

#Speech Transcription: Uses the Whisper model to convert speech to text and segment the conversation.
#Speaker Embeddings: Extracts speaker features from each segment using SpeechBrain’s ECAPA-TDNN model.
#Clustering: Applies K-Means clustering to group segments based on speaker similarity.
#Speaker Identification: Matches clusters to known speakers by comparing embeddings using cosine similarity.
#Analysis: Compares clean vs. noisy audio in terms of:
#Speaker similarity scores
#Cluster reliability at different thresholds
#Segment count and total duration changes
#The final output provides insights into how noise affects speaker recognition accuracy and identifies high-confidence speaker clusters.


# Step 1: Import necessary modules
import argparse
import traceback
from datetime import timedelta

import librosa
import numpy as np
import pandas as pd
import torch
from pyannote.audio import Audio
from pyannote.core import Segment
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from speechbrain.inference.classifiers import EncoderClassifier

from diarization_utils import (
    can_cluster_embedding_count,
    compare_durations,
    speaker_labels_from_paths,
    validate_cluster_count,
    validate_known_speaker_embeddings,
    validate_similarity_threshold,
)

# Step 3: Define helper functions

def convert_time(secs):
    """Convert seconds to a timestamp string without discarding subsecond precision."""
    return str(timedelta(seconds=secs))

def build_segment_results(segments, segment_clusters, speaker_assignments):
    """Keep every transcript segment, including those without a usable embedding."""
    results = []
    for segment_index, segment in enumerate(segments):
        cluster_id = segment_clusters.get(segment_index)
        results.append({
            "Start": convert_time(segment['start']),
            "End": convert_time(segment['end']),
            "Start_Seconds": segment['start'],
            "End_Seconds": segment['end'],
            "Text": segment['text'],
            "Cluster": cluster_id,
            "Speaker_ID": speaker_assignments.get(cluster_id, "Unknown"),
        })
    return results

def transcribe_audio(
    audio_file,
    model_name="base",
    language="en",
    beam_size=5,
    best_of=5,
    backend="whisper",
    tinyasr_model_path=None,
    tinyasr_vad_path=None,
    tinyasr_language_id_path=None,
    tinyasr_worker=None,
    tinyasr_threads=1,
):
    """Transcribe audio with Whisper or the optional local TinyASR backend."""
    if backend == "tinyasr":
        if not tinyasr_model_path or not tinyasr_vad_path:
            raise ValueError(
                "tinyasr_model_path and tinyasr_vad_path are required for the TinyASR backend"
            )
        from tinyasr_backend import transcribe_with_tinyasr

        print(f"Transcribing {audio_file} with local TinyASR ({language})...")
        formatted_segments = transcribe_with_tinyasr(
            audio_file,
            language=language,
            asr_model=tinyasr_model_path,
            vad_model=tinyasr_vad_path,
            language_id_model=tinyasr_language_id_path,
            worker=tinyasr_worker,
            beam_size=beam_size,
            threads=tinyasr_threads,
        )
    elif backend == "whisper":
        from faster_whisper import WhisperModel

        print(f"Transcribing {audio_file} with Whisper {model_name} model...")
        model = WhisperModel(model_name, device="cpu", compute_type="int8")
        segments, _ = model.transcribe(
            audio_file,
            language=language,
            beam_size=beam_size,
            best_of=best_of,
        )
        formatted_segments = [
            {"start": segment.start, "end": segment.end, "text": segment.text}
            for segment in segments
        ]
    else:
        raise ValueError("backend must be 'whisper' or 'tinyasr'")

    print(f"Transcription completed. Found {len(formatted_segments)} segments.")
    return formatted_segments

def extract_segment_embedding(audio_file, segment, total_duration, embedding_model):
    """Extract speaker embedding for a specific segment."""
    try:
        # Initialize audio processor
        audio = Audio()

        # Extract start and end times from the segment
        start = segment['start']
        end = min(segment['end'], total_duration)  # Ensure end time doesn't exceed total duration

        # Create a segment object
        segment_obj = Segment(start, end)

        # Crop the waveform for the segment
        waveform, _sample_rate = audio.crop(audio_file, segment_obj)

        # Convert to torch tensor if needed
        if not torch.is_tensor(waveform):
            waveform = torch.tensor(waveform)

        # Make sure waveform has the right shape for the model
        # SpeechBrain expects [batch, time] format
        if len(waveform.shape) == 1:
            waveform = waveform.unsqueeze(0)

        # Get speaker embedding using the speechbrain model
        with torch.no_grad():
            embedding = embedding_model.encode_batch(waveform)
            embedding = embedding.squeeze().cpu().numpy()

        return embedding

    except Exception as e:  # noqa: BLE001 - skip one invalid segment and continue diarization.
        print(f"Error extracting embedding for segment {segment}: {e}")
        traceback.print_exc()
        return None

def compute_segment_embeddings(audio_file, segments, embedding_model, return_indices=False):
    """Compute segment embeddings, optionally returning their source segment indices.

    Failed crops are omitted from the embedding matrix. Callers that align embeddings back to
    transcript segments can request the retained indices to avoid shifting speaker labels.
    """
    # Load audio to get total duration
    waveform, sample_rate = librosa.load(audio_file, sr=16000, mono=True)
    duration = librosa.get_duration(y=waveform, sr=sample_rate)

    # Initialize list to store embeddings
    embeddings = []
    valid_indices = []

    # Process each segment
    for index, segment in enumerate(segments):
        embedding = extract_segment_embedding(audio_file, segment, duration, embedding_model)
        if embedding is not None:
            embeddings.append(embedding)
            valid_indices.append(index)

    # Stack embeddings into a 2D array
    if embeddings:
        embeddings = np.stack(embeddings)
    else:
        embeddings = np.array([])

    if return_indices:
        return embeddings, duration, valid_indices
    return embeddings, duration

def cluster_embeddings(embeddings, n_clusters):
    """Cluster segment embeddings using KMeans."""
    if isinstance(n_clusters, bool) or not isinstance(n_clusters, int) or n_clusters <= 0:
        raise ValueError("n_clusters must be a positive integer")
    if embeddings.ndim != 2 or embeddings.shape[0] == 0 or embeddings.shape[1] == 0:
        raise ValueError("embeddings must be a non-empty 2D array")
    if n_clusters > len(embeddings):
        raise ValueError("n_clusters cannot exceed the number of segment embeddings")
    if not np.isfinite(embeddings).all():
        raise ValueError("embeddings must contain only finite values")

    # Initialize KMeans
    clustering = KMeans(n_clusters=n_clusters, random_state=42)

    # Fit KMeans to embeddings
    clustering.fit(embeddings)

    # Get cluster labels and centroids
    labels = clustering.labels_
    centroids = clustering.cluster_centers_

    return labels, centroids

def compute_cluster_averages(embeddings, labels, n_clusters):
    """Calculate average embedding for each cluster."""
    # Initialize dictionary for cluster average embeddings
    cluster_avg_embeddings = {}

    # Calculate average embedding for each cluster
    for cluster_id in np.unique(labels):
        # Select embeddings belonging to this cluster
        cluster_embeddings = embeddings[labels == cluster_id]

        # Calculate mean embedding for the cluster
        avg_embedding = np.mean(cluster_embeddings, axis=0)

        # Store in dictionary
        cluster_avg_embeddings[cluster_id] = avg_embedding

    return cluster_avg_embeddings

def load_known_speaker_embeddings(known_speaker_files, embedding_model):
    """Load and compute embeddings for known speakers."""
    # Initialize dictionary for known speaker embeddings
    known_speaker_embeddings = {}
    known_speaker_files = list(known_speaker_files)
    speaker_labels = speaker_labels_from_paths(known_speaker_files)

    # Process each known speaker file
    for file, speaker_label in zip(known_speaker_files, speaker_labels):
        try:
            # Load audio file with librosa
            waveform, _sample_rate = librosa.load(file, sr=16000, mono=True)

            # Convert to torch tensor
            waveform = torch.tensor(waveform).unsqueeze(0)

            # Compute embedding
            with torch.no_grad():
                embedding = embedding_model.encode_batch(waveform)
                embedding = embedding.squeeze().cpu().numpy()

            # Store in dictionary
            known_speaker_embeddings[speaker_label] = embedding

        except Exception as e:  # noqa: BLE001 - skip one invalid reference and keep valid speakers.
            print(f"Error processing known speaker file {file}: {e}")
            traceback.print_exc()

    print(f"Loaded embeddings for {len(known_speaker_embeddings)} known speakers.")
    return known_speaker_embeddings

def assign_speaker_labels(cluster_avg_embeddings, known_speaker_embeddings, similarity_threshold=0.7):
    """Assign speaker labels to clusters based on similarity to known speakers."""
    similarity_threshold = validate_similarity_threshold(similarity_threshold)
    expected_dimension = None
    if cluster_avg_embeddings:
        expected_dimension = next(iter(cluster_avg_embeddings.values())).size
    validate_known_speaker_embeddings(
        known_speaker_embeddings, expected_dimension=expected_dimension
    )
    # Initialize dictionary for speaker assignments
    speaker_assignments = {}

    # Store the similarity scores for analysis
    similarity_scores = {}

    # For each cluster, find the best matching known speaker
    for cluster_id, avg_emb in cluster_avg_embeddings.items():
        best_score = float("-inf")
        best_speaker = None

        # Compare with each known speaker
        for speaker, known_emb in known_speaker_embeddings.items():
            # Reshape embeddings for cosine_similarity
            avg_emb_reshaped = avg_emb.reshape(1, -1)
            known_emb_reshaped = np.asarray(known_emb, dtype=float).reshape(1, -1)

            # Calculate cosine similarity
            similarity = cosine_similarity(avg_emb_reshaped, known_emb_reshaped)[0][0]

            # Update best match if this is better
            if similarity > best_score:
                best_score = similarity
                best_speaker = speaker

        # Store the best similarity score
        similarity_scores[cluster_id] = best_score

        # Assign speaker label based on threshold
        if best_score >= similarity_threshold:
            speaker_assignments[cluster_id] = best_speaker
        else:
            speaker_assignments[cluster_id] = "Unknown"

    return speaker_assignments, similarity_scores

def run_pipeline(
    audio_file,
    embedding_model,
    known_speaker_embeddings,
    n_clusters=3,
    whisper_model_name="base",
    similarity_threshold=0.7,
    transcription_backend="whisper",
    language="en",
    tinyasr_model_path=None,
    tinyasr_vad_path=None,
    tinyasr_language_id_path=None,
    tinyasr_worker=None,
    tinyasr_threads=1,
):
    """Run the complete speaker diarization and identification pipeline."""
    validate_cluster_count(n_clusters)
    validate_known_speaker_embeddings(known_speaker_embeddings)
    similarity_threshold = validate_similarity_threshold(similarity_threshold)
    print("\n" + "="*50)
    print(f"Processing audio file: {audio_file}")
    print("="*50)

    # Step 1: Transcribe audio
    segments = transcribe_audio(
        audio_file,
        model_name=whisper_model_name,
        language=language,
        backend=transcription_backend,
        tinyasr_model_path=tinyasr_model_path,
        tinyasr_vad_path=tinyasr_vad_path,
        tinyasr_language_id_path=tinyasr_language_id_path,
        tinyasr_worker=tinyasr_worker,
        tinyasr_threads=tinyasr_threads,
    )

    # Step 2: Compute segment embeddings
    embeddings, _duration, segment_indices = compute_segment_embeddings(
        audio_file, segments, embedding_model, return_indices=True
    )

    # Step 3: Cluster only when enough embeddings exist for the requested speakers.
    if can_cluster_embedding_count(len(embeddings), n_clusters):
        validate_known_speaker_embeddings(
            known_speaker_embeddings, expected_dimension=embeddings.shape[1]
        )
        labels, centroids = cluster_embeddings(embeddings, n_clusters)

        # Step 4: Compute average embeddings per cluster
        cluster_avg_embeddings = compute_cluster_averages(embeddings, labels, n_clusters)

        # Step 5: Assign speaker labels to clusters
        speaker_assignments, similarity_scores = assign_speaker_labels(
            cluster_avg_embeddings,
            known_speaker_embeddings,
            similarity_threshold
        )

        # Step 6: Annotate every transcript segment. Segments whose embedding
        # extraction failed remain visible as unassigned instead of disappearing.
        segment_clusters = {
            segment_index: int(labels[embedding_index])
            for embedding_index, segment_index in enumerate(segment_indices)
        }
        results = build_segment_results(segments, segment_clusters, speaker_assignments)

        # Create DataFrame from results
        df = pd.DataFrame(results)

        # Print diarization results
        print("\nDiarization Results:")
        print(df[["Start", "End", "Cluster", "Speaker_ID"]])

        # Print similarity scores
        print("\nSimilarity Scores:")
        for cluster_id, score in similarity_scores.items():
            print(f"Cluster {cluster_id} -> Best similarity: {score:.3f}, Assigned to: {speaker_assignments[cluster_id]}")

        return df, len(segments), centroids, similarity_scores
    else:
        print(
            f"Only {len(embeddings)} valid embeddings are available for "
            f"{n_clusters} requested clusters. Pipeline cannot continue."
        )
        results = build_segment_results(segments, {}, {})
        return pd.DataFrame(results), len(segments), None, {}

def main():
    parser = argparse.ArgumentParser(description="Run local speaker diarization and identification.")
    parser.add_argument("--backend", choices=("whisper", "tinyasr"), default="whisper")
    parser.add_argument("--language", default="en", help="One language code, or 'auto' for TinyASR with TinyLID.")
    parser.add_argument("--tinyasr-model", help="Path to an uncompressed TinyASR .tzf model.")
    parser.add_argument("--tinyasr-vad", help="Path to the TinyASR Silero VAD .onnx model.")
    parser.add_argument("--tinyasr-language-id-model", help="Optional TinyLID model path. Required with --language auto.")
    parser.add_argument("--tinyasr-worker", help="Path to a built tinyasr-worker executable.")
    parser.add_argument("--tinyasr-threads", type=int, default=1, help="TinyASR worker threads (1 to 32).")
    parser.add_argument("--clean-audio", default="sample.wav")
    parser.add_argument("--noisy-audio", default="sample_noisy.wav")
    args = parser.parse_args()

    # Step 4: Load models and process audio files

    # Set device to CPU
    device = "cpu"

    # Load speaker embedding model
    print("Loading speaker embedding model...")
    embedding_model = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="pretrained_models/spkrec-ecapa-voxceleb",
        run_opts={"device": device}
    )

    # Download and extract audio files if needed
    # !wget https://drive.google.com/file/d/1ZcSTNF43seMPo0nF8sdXY5922Luc2bqn/view?usp=sharing -O wavs.tar.gz
    # !tar -xvf wavs.tar.gz

    # Load known speaker embeddings
    known_speaker_files = [
        "speaker_A.wav",
        "speaker_B.wav",
        "speaker_C.wav",
        "speaker_D.wav",
        "speaker_E.wav"
    ]
    known_speaker_embeddings = load_known_speaker_embeddings(known_speaker_files, embedding_model)

    # Process clean audio sample
    df_clean, n_segments_clean, _centroids_clean, similarity_scores_clean = run_pipeline(
        args.clean_audio,
        embedding_model,
        known_speaker_embeddings,
        n_clusters=3,
        whisper_model_name="base",
        similarity_threshold=0.7,
        transcription_backend=args.backend,
        language=args.language,
        tinyasr_model_path=args.tinyasr_model,
        tinyasr_vad_path=args.tinyasr_vad,
        tinyasr_language_id_path=args.tinyasr_language_id_model,
        tinyasr_worker=args.tinyasr_worker,
        tinyasr_threads=args.tinyasr_threads,
    )

    # Process noisy audio sample
    df_noisy, n_segments_noisy, _centroids_noisy, similarity_scores_noisy = run_pipeline(
        args.noisy_audio,
        embedding_model,
        known_speaker_embeddings,
        n_clusters=3,
        whisper_model_name="base",
        similarity_threshold=0.7,
        transcription_backend=args.backend,
        language=args.language,
        tinyasr_model_path=args.tinyasr_model,
        tinyasr_vad_path=args.tinyasr_vad,
        tinyasr_language_id_path=args.tinyasr_language_id_model,
        tinyasr_worker=args.tinyasr_worker,
        tinyasr_threads=args.tinyasr_threads,
    )

    # Step 5: Infer targeted insights

    # Calculate average cosine similarity scores when at least one cluster was produced.
    if similarity_scores_clean:
        avg_sim_clean = sum(similarity_scores_clean.values()) / len(similarity_scores_clean)
        print(f"\n Average cosine similarity score for clean audio: {avg_sim_clean:.3f}")
    else:
        print("\n Average cosine similarity score for clean audio: unavailable (no clusters)")

    if similarity_scores_noisy:
        avg_sim_noisy = sum(similarity_scores_noisy.values()) / len(similarity_scores_noisy)
        print(f"\n Average cosine similarity score for noisy audio: {avg_sim_noisy:.3f}")
    else:
        print("\n Average cosine similarity score for noisy audio: unavailable (no clusters)")

    # Count clusters in clean sample that meet/exceed threshold of 0.7
    reliable_clean = sum(1 for score in similarity_scores_clean.values() if score >= 0.7)
    print(f"\n Clusters in clean sample with similarity >= 0.7: {reliable_clean}")

    # Count clusters in noisy sample that meet/exceed threshold of 0.7
    reliable_noisy = sum(1 for score in similarity_scores_noisy.values() if score >= 0.7)
    print(f"\n Clusters in noisy sample with similarity >= 0.7: {reliable_noisy}")

    # Calculate percentage increase only when a clean transcript provides a baseline.
    if n_segments_clean:
        pct_increase = ((n_segments_noisy - n_segments_clean) / n_segments_clean) * 100
        print(f"\n Percentage increase in segments from clean to noisy: {pct_increase:.2f}%")
    else:
        print("\n Percentage increase in segments from clean to noisy: unavailable (no clean segments)")

    clean_duration = None
    if not df_clean.empty:
        clean_duration = float(sum(df_clean["End_Seconds"] - df_clean["Start_Seconds"]))
        print(f"\n Total annotated duration (seconds) for clean sample: {clean_duration:.2f}")
    else:
        print("\n Total duration for clean sample: unavailable (no annotated segments)")

    noisy_duration = None
    if not df_noisy.empty:
        noisy_duration = float(sum(df_noisy["End_Seconds"] - df_noisy["Start_Seconds"]))
        print(f"\n Total annotated duration (seconds) for noisy sample: {noisy_duration:.2f}")
    else:
        print("\n Total duration for noisy sample: unavailable (no annotated segments)")

    if clean_duration is not None and noisy_duration is not None:
        duration_delta, duration_pct = compare_durations(clean_duration, noisy_duration)
        print(f"\n Noisy-minus-clean annotated duration: {duration_delta:+.2f} seconds")
        if duration_pct is None:
            print(" Percentage duration change: unavailable (clean duration is zero)")
        else:
            print(f" Percentage duration change: {duration_pct:+.2f}%")

    # Check which cluster would be assigned at threshold 0.65
    print("\n Checking which cluster would be assigned at threshold 0.65 but not at 0.7:")
    for cluster_id, score in similarity_scores_noisy.items():
        if 0.65 <= score < 0.7:
            print(f"Cluster {cluster_id} has score {score:.3f}")

    # Find the highest confidence cluster only when clean clusters were produced.
    if similarity_scores_clean:
        cluster_id, max_score = max(similarity_scores_clean.items(), key=lambda item: item[1])
        speaker_label = df_clean.groupby("Cluster")["Speaker_ID"].first().get(cluster_id)
        print(
            f"\n Highest confidence cluster in clean sample: Cluster {cluster_id} "
            f"→ {speaker_label} with score {max_score:.3f}"
        )
    else:
        print("\n Highest confidence cluster in clean sample: unavailable (no clusters)")


if __name__ == "__main__":
    main()
