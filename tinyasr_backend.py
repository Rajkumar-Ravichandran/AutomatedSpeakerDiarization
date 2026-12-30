"""Optional local TinyASR transcription backend for the diarization pipeline."""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any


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
    with (
        tempfile.TemporaryFile() as stdout_file,
        tempfile.TemporaryFile() as stderr_file,
    ):
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=stdout_file,
            stderr=stderr_file,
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
