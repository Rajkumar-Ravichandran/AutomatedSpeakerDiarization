"""Optional local TinyASR transcription backend for the diarization pipeline."""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import threading
import time
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_CONTEXT_PHRASES = 64
MAX_CONTEXT_PHRASE_CHARS = 256
MAX_CONTEXT_BYTES = 8 * 1024
MAX_CONTEXT_JSON_BYTES = 16 * 1024
MAX_CONTEXT_FILE_BYTES = 16 * 1024
CONTEXT_PHRASES_ENV = "TINYASR_CONTEXT_PHRASES_JSON"
BATCH_START = (2**32 - 1).to_bytes(4, "little")
MAX_BATCH_CHUNK_SAMPLES = 16_384


@dataclass(frozen=True, slots=True)
class TinyASRBatchResult:
    """Results from one persistent TinyASR worker process."""

    segments: list[list[dict[str, float | str]]]
    model_load_seconds: float
    inference_seconds: list[float]
    process_seconds: float


def normalize_context_phrases(phrases: Sequence[str]) -> list[str]:
    """Validate and de-duplicate local TinyASR vocabulary phrases."""
    if isinstance(phrases, (str, bytes)) or not isinstance(phrases, Sequence):
        raise TypeError("context phrases must be a sequence of strings")
    if len(phrases) > MAX_CONTEXT_PHRASES:
        raise ValueError(
            f"context phrases must contain at most {MAX_CONTEXT_PHRASES} items"
        )

    normalized: list[str] = []
    seen: set[str] = set()
    total_bytes = 0
    for index, phrase in enumerate(phrases):
        if not isinstance(phrase, str):
            raise TypeError(f"context phrase {index} must be a string")
        value = phrase.strip()
        if not value:
            raise ValueError(f"context phrase {index} must not be empty")
        if len(value) > MAX_CONTEXT_PHRASE_CHARS:
            raise ValueError(
                f"context phrase {index} must be at most {MAX_CONTEXT_PHRASE_CHARS} characters"
            )
        if any(unicodedata.category(character) == "Cc" for character in value):
            raise ValueError(
                f"context phrase {index} must not contain control characters"
            )
        try:
            phrase_bytes = value.encode("utf-8")
        except UnicodeEncodeError as error:
            raise ValueError(
                f"context phrase {index} must contain valid Unicode text"
            ) from error
        key = value.casefold()
        if key in seen:
            continue
        seen.add(key)
        total_bytes += len(phrase_bytes)
        if total_bytes > MAX_CONTEXT_BYTES:
            raise ValueError(
                f"context phrases must use at most {MAX_CONTEXT_BYTES} UTF-8 bytes"
            )
        normalized.append(value)
    encoded = json.dumps(normalized, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )
    if len(encoded) > MAX_CONTEXT_JSON_BYTES:
        raise ValueError(
            f"encoded context phrases must use at most {MAX_CONTEXT_JSON_BYTES} UTF-8 bytes"
        )
    return normalized


def load_context_phrases(path: str | Path) -> list[str]:
    """Load a bounded JSON array of local TinyASR vocabulary phrases."""
    source = Path(path).expanduser()
    try:
        size = source.stat().st_size
        if size > MAX_CONTEXT_FILE_BYTES:
            raise ValueError(
                f"TinyASR context file exceeds the {MAX_CONTEXT_FILE_BYTES}-byte limit"
            )
        with source.open("rb") as context_file:
            raw = context_file.read(MAX_CONTEXT_FILE_BYTES + 1)
    except OSError as error:
        raise ValueError(f"cannot read TinyASR context file: {source}") from error
    if len(raw) > MAX_CONTEXT_FILE_BYTES:
        raise ValueError(
            f"TinyASR context file exceeds the {MAX_CONTEXT_FILE_BYTES}-byte limit"
        )
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(
            "TinyASR context file must contain a JSON array of strings"
        ) from error
    if not isinstance(payload, list):
        raise TypeError("TinyASR context file must contain a JSON array of strings")
    return normalize_context_phrases(payload)


def words_to_segments(
    words: list[dict[str, Any]],
    *,
    pause_seconds: float = 0.7,
    max_seconds: float = 15.0,
) -> list[dict[str, float | str]]:
    """Group timed TinyASR words into utterance-like segments for speaker embeddings."""
    if (
        isinstance(pause_seconds, bool)
        or not isinstance(pause_seconds, (int, float))
        or not math.isfinite(pause_seconds)
        or pause_seconds < 0
    ):
        raise ValueError("pause_seconds must be a finite non-negative number")
    if (
        isinstance(max_seconds, bool)
        or not isinstance(max_seconds, (int, float))
        or not math.isfinite(max_seconds)
        or max_seconds <= 0
    ):
        raise ValueError("max_seconds must be a finite positive number")

    normalized: list[tuple[str, float, float, bool]] = []
    previous_start = -1.0
    for index, word in enumerate(words):
        if not isinstance(word, dict):
            raise TypeError(f"word {index} must be an object")
        text = word.get("text")
        start = word.get("start")
        end = word.get("end")
        join = word.get("join", False)
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"word {index} must have non-empty text")
        if (
            isinstance(start, bool)
            or not isinstance(start, (int, float))
            or isinstance(end, bool)
            or not isinstance(end, (int, float))
            or not math.isfinite(start)
            or not math.isfinite(end)
            or start < 0
            or end < start
            or start < previous_start
        ):
            raise ValueError(f"word {index} must have finite, ordered timestamps")
        if not isinstance(join, bool):
            raise TypeError(f"word {index} join value must be a boolean")
        normalized.append((text, float(start), float(end), join))
        previous_start = float(start)

    segments: list[dict[str, float | str]] = []
    current: list[tuple[str, float, float, bool]] = []

    def emit() -> None:
        if not current:
            return
        text = ""
        for word_text, _, _, join in current:
            if text and not join:
                text += " "
            text += word_text
        segments.append(
            {"start": current[0][1], "end": current[-1][2], "text": text.strip()}
        )
        current.clear()

    for word in normalized:
        if current:
            gap = max(0.0, word[1] - current[-1][2])
            duration = word[2] - current[0][1]
            previous_text = current[-1][0].rstrip()
            has_sentence_end = previous_text.endswith((".", "?", "!", "。", "？", "！"))
            would_exceed_max = word[2] - current[0][1] > max_seconds
            if (
                gap >= pause_seconds
                or has_sentence_end
                or duration > max_seconds
                or would_exceed_max
            ):
                emit()
        current.append(word)
    emit()
    return segments


def _resolve_worker(worker: str | Path | None) -> Path:
    candidate = worker or os.environ.get("TINYASR_WORKER")
    if candidate is None:
        candidate = (
            Path(__file__).parent
            / "native"
            / "tinyasr-worker"
            / "target"
            / "release"
            / "tinyasr-worker"
        )
    path = Path(candidate).expanduser().resolve()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise FileNotFoundError(
            f"TinyASR worker is not executable: {path}. Build it with "
            "cargo build --release --manifest-path native/tinyasr-worker/Cargo.toml."
        )
    return path


def _iter_audio_chunks(audio_path: Path, *, chunk_frames: int = 8_192):
    """Read, downmix, and resample audio in bounded chunks for the TinyASR worker."""
    import numpy as np

    try:
        import soundfile as sf
        import soxr
    except ImportError as error:
        raise RuntimeError(
            "TinyASR audio loading requires numpy, soundfile, and soxr"
        ) from error

    with sf.SoundFile(audio_path) as audio:
        resampler = soxr.ResampleStream(
            audio.samplerate, 16_000, num_channels=1, dtype="float32", quality="HQ"
        )
        while True:
            frames = audio.read(chunk_frames, dtype="float32", always_2d=True)
            if not frames.size:
                break
            if not np.isfinite(frames).all():
                raise ValueError("audio contains non-finite samples")
            if np.max(np.abs(frames), initial=0.0) > 1.0:
                raise ValueError("audio samples must be in the range -1 to 1")
            mono = frames.mean(axis=1, dtype=np.float32)
            samples = resampler.resample_chunk(mono, last=False)
            if samples.size:
                yield np.asarray(samples, dtype="<f4")
        tail = resampler.resample_chunk(np.empty(0, dtype=np.float32), last=True)
        if tail.size:
            yield np.asarray(tail, dtype="<f4")


def transcribe_with_tinyasr(
    audio_file: str | Path,
    *,
    language: str,
    asr_model: str | Path,
    vad_model: str | Path,
    language_id_model: str | Path | None = None,
    worker: str | Path | None = None,
    beam_size: int = 4,
    threads: int = 1,
    context_phrases: Sequence[str] = (),
    timeout_seconds: float | None = 1800,
) -> list[dict[str, float | str]]:
    """Transcribe local audio with the pinned TinyASR worker and return timed segments."""
    if (
        not isinstance(language, str)
        or not language.strip()
        or any(char in language for char in ",;|+ ")
    ):
        raise ValueError("language must be one TinyASR language code or 'auto'")
    if language.strip() == "auto" and language_id_model is None:
        raise ValueError("auto language detection requires the optional TinyLID model")
    if language.strip() != "auto" and language_id_model is not None:
        raise ValueError("TinyLID model is only used with language='auto'")
    if (
        isinstance(beam_size, bool)
        or not isinstance(beam_size, int)
        or not 1 <= beam_size <= 16
    ):
        raise ValueError("beam_size must be an integer from 1 to 16")
    if (
        isinstance(threads, bool)
        or not isinstance(threads, int)
        or not 1 <= threads <= 32
    ):
        raise ValueError("threads must be an integer from 1 to 32")
    if timeout_seconds is not None and (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError("timeout_seconds must be a finite positive number or None")
    normalized_context = normalize_context_phrases(context_phrases)

    audio_path = Path(audio_file).expanduser().resolve()
    asr_path = Path(asr_model).expanduser().resolve()
    vad_path = Path(vad_model).expanduser().resolve()
    language_id_path = (
        Path(language_id_model).expanduser().resolve() if language_id_model else None
    )
    for label, path in (
        ("audio", audio_path),
        ("ASR model", asr_path),
        ("VAD model", vad_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} file does not exist: {path}")
    if language_id_path is not None and not language_id_path.is_file():
        raise FileNotFoundError(
            f"TinyLID model file does not exist: {language_id_path}"
        )

    try:
        import numpy as np
    except ImportError as error:
        raise RuntimeError(
            "TinyASR audio loading requires numpy, soundfile, and soxr"
        ) from error

    command = [
        str(_resolve_worker(worker)),
        str(asr_path),
        str(vad_path),
        language.strip(),
        str(beam_size),
        str(threads),
        str(language_id_path) if language_id_path else "-",
    ]
    process_env = os.environ.copy()
    # Prevent an ambient value from changing a transcription when the caller
    # did not request context phrases. The vocabulary never enters trace output.
    process_env.pop(CONTEXT_PHRASES_ENV, None)
    if normalized_context:
        process_env[CONTEXT_PHRASES_ENV] = json.dumps(
            normalized_context, ensure_ascii=False, separators=(",", ":")
        )
    with (
        tempfile.TemporaryFile() as stdout_file,
        tempfile.TemporaryFile() as stderr_file,
    ):
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=stdout_file,
            stderr=stderr_file,
            env=process_env,
        )
        assert process.stdin is not None
        stream_errors: list[Exception] = []
        stop_feeding = threading.Event()

        def feed_audio() -> None:
            try:
                for samples in _iter_audio_chunks(audio_path):
                    if stop_feeding.is_set():
                        break
                    if not np.isfinite(samples).all():
                        raise ValueError("audio contains non-finite samples")
                    if np.max(np.abs(samples), initial=0.0) > 1.0:
                        raise ValueError("audio samples must be in the range -1 to 1")
                    process.stdin.write(samples.tobytes())
            except BrokenPipeError:
                pass
            except Exception as error:  # noqa: BLE001 - propagate feeder errors
                stream_errors.append(error)
            finally:
                try:
                    process.stdin.close()
                except OSError:
                    pass

        feeder = threading.Thread(target=feed_audio, name="tinyasr-audio-feeder")
        feeder.start()
        try:
            process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            stop_feeding.set()
            if process.poll() is None:
                process.kill()
            process.wait()
            feeder.join()
            raise
        except KeyboardInterrupt:
            stop_feeding.set()
            if process.poll() is None:
                process.kill()
                process.wait()
            feeder.join()
            raise
        stop_feeding.set()
        feeder.join()
        if stream_errors:
            raise stream_errors[0]
        stdout_file.seek(0)
        stderr_file.seek(0)
        stdout = stdout_file.read()
        stderr = stderr_file.read()

    if process.returncode != 0:
        detail = stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            detail or f"TinyASR worker exited with status {process.returncode}"
        )
    try:
        payload = json.loads(stdout)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("TinyASR worker returned invalid JSON") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("words"), list):
        raise TypeError("TinyASR worker response must contain a words array")
    if language.strip() == "auto":
        detected = payload.get("language")
        probability = payload.get("language_probability")
        if detected is None:
            print("TinyASR did not detect speech in the first 30 seconds.")
        elif (
            not isinstance(detected, str)
            or isinstance(probability, bool)
            or not isinstance(probability, (int, float))
            or not math.isfinite(probability)
            or not 0 <= probability <= 1
        ):
            raise TypeError(
                "TinyASR worker returned invalid language detection metadata"
            )
        else:
            print(f"TinyASR detected {detected} (probability {probability:.2f}).")
    return words_to_segments(payload["words"])


def transcribe_many_with_tinyasr(
    audio_files: Sequence[str | Path],
    *,
    language: str,
    asr_model: str | Path,
    vad_model: str | Path,
    worker: str | Path | None = None,
    beam_size: int = 4,
    threads: int = 1,
    context_phrases: Sequence[str] = (),
    timeout_seconds: float | None = 1800,
) -> TinyASRBatchResult:
    """Transcribe files in one worker and keep model load outside row timing."""
    if isinstance(audio_files, (str, bytes)) or not isinstance(audio_files, Sequence):
        raise TypeError("audio_files must be a sequence of paths")
    paths = [Path(path).expanduser().resolve() for path in audio_files]
    if not paths:
        raise ValueError("audio_files must contain at least one path")
    if (
        not isinstance(language, str)
        or not language.strip()
        or language.strip() == "auto"
        or any(char in language for char in ",;|+ ")
    ):
        raise ValueError("batch mode needs one explicit TinyASR language code")
    if (
        isinstance(beam_size, bool)
        or not isinstance(beam_size, int)
        or not 1 <= beam_size <= 16
    ):
        raise ValueError("beam_size must be an integer from 1 to 16")
    if (
        isinstance(threads, bool)
        or not isinstance(threads, int)
        or not 1 <= threads <= 32
    ):
        raise ValueError("threads must be an integer from 1 to 32")
    if timeout_seconds is not None and (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError("timeout_seconds must be a finite positive number or None")
    normalized_context = normalize_context_phrases(context_phrases)
    asr_path = Path(asr_model).expanduser().resolve()
    vad_path = Path(vad_model).expanduser().resolve()
    for label, path in (("ASR model", asr_path), ("VAD model", vad_path)):
        if not path.is_file():
            raise FileNotFoundError(f"{label} file does not exist: {path}")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"audio file does not exist: {path}")

    try:
        import numpy as np
    except ImportError as error:
        raise RuntimeError(
            "TinyASR audio loading requires numpy, soundfile, and soxr"
        ) from error

    command = [
        str(_resolve_worker(worker)),
        str(asr_path),
        str(vad_path),
        language.strip(),
        str(beam_size),
        str(threads),
        "-",
        "--batch",
    ]
    process_env = os.environ.copy()
    process_env.pop(CONTEXT_PHRASES_ENV, None)
    if normalized_context:
        process_env[CONTEXT_PHRASES_ENV] = json.dumps(
            normalized_context, ensure_ascii=False, separators=(",", ":")
        )
    stream_errors: list[Exception] = []
    stop_feeding = threading.Event()
    process_started = time.perf_counter()
    with (
        tempfile.TemporaryFile() as stdout_file,
        tempfile.TemporaryFile() as stderr_file,
    ):
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=stdout_file,
            stderr=stderr_file,
            env=process_env,
        )
        assert process.stdin is not None

        def feed_audio() -> None:
            try:
                for audio_path in paths:
                    if stop_feeding.is_set():
                        break
                    process.stdin.write(BATCH_START)
                    for samples in _iter_audio_chunks(audio_path):
                        if stop_feeding.is_set():
                            break
                        if not np.isfinite(samples).all():
                            raise ValueError("audio contains non-finite samples")
                        if np.max(np.abs(samples), initial=0.0) > 1.0:
                            raise ValueError(
                                "audio samples must be in the range -1 to 1"
                            )
                        for start in range(0, len(samples), MAX_BATCH_CHUNK_SAMPLES):
                            chunk = samples[start : start + MAX_BATCH_CHUNK_SAMPLES]
                            process.stdin.write(len(chunk).to_bytes(4, "little"))
                            process.stdin.write(chunk.tobytes())
                    process.stdin.write(b"\0\0\0\0")
            except BrokenPipeError:
                pass
            except Exception as error:  # noqa: BLE001 - propagate feeder failures
                stream_errors.append(error)
            finally:
                try:
                    process.stdin.close()
                except OSError:
                    pass

        feeder = threading.Thread(target=feed_audio, name="tinyasr-batch-audio-feeder")
        feeder.start()
        try:
            process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            stop_feeding.set()
            if process.poll() is None:
                process.kill()
            process.wait()
            feeder.join()
            raise
        except KeyboardInterrupt:
            stop_feeding.set()
            if process.poll() is None:
                process.kill()
                process.wait()
            feeder.join()
            raise
        stop_feeding.set()
        feeder.join()
        process_seconds = time.perf_counter() - process_started
        stdout_file.seek(0)
        stderr_file.seek(0)
        stdout = stdout_file.read()
        stderr = stderr_file.read()
    if stream_errors:
        raise stream_errors[0]
    if process.returncode != 0:
        detail = stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            detail or f"TinyASR worker exited with status {process.returncode}"
        )
    try:
        lines = stdout.decode("utf-8").splitlines()
        messages = [json.loads(line) for line in lines]
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("TinyASR batch worker returned invalid JSONL") from error
    if len(messages) != len(paths) + 1:
        raise RuntimeError("TinyASR batch worker returned an unexpected result count")
    ready, *results = messages
    load_seconds = ready.get("model_load_seconds") if isinstance(ready, dict) else None
    if (
        not isinstance(ready, dict)
        or ready.get("type") != "ready"
        or isinstance(load_seconds, bool)
        or not isinstance(load_seconds, (int, float))
        or not math.isfinite(load_seconds)
        or load_seconds < 0
    ):
        raise RuntimeError("TinyASR batch worker returned invalid readiness metadata")
    segments, inference_seconds = [], []
    for index, result in enumerate(results):
        elapsed = result.get("elapsed_seconds") if isinstance(result, dict) else None
        if (
            not isinstance(result, dict)
            or result.get("type") != "result"
            or result.get("language") != language.strip()
            or not isinstance(result.get("words"), list)
            or isinstance(elapsed, bool)
            or not isinstance(elapsed, (int, float))
            or not math.isfinite(elapsed)
            or elapsed < 0
        ):
            raise RuntimeError(f"TinyASR batch worker returned invalid result {index}")
        segments.append(words_to_segments(result["words"]))
        inference_seconds.append(float(elapsed))
    return TinyASRBatchResult(
        segments=segments,
        model_load_seconds=float(load_seconds),
        inference_seconds=inference_seconds,
        process_seconds=process_seconds,
    )
