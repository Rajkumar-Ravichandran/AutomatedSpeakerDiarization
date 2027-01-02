# Speaker Diarization and Identification Pipeline

## Overview
This project implements an **automated speaker diarization and identification pipeline** that processes audio recordings to detect and label speakers. It leverages state-of-the-art **speech recognition, speaker embeddings, clustering, and speaker identification** techniques to analyze both clean and noisy audio samples.

## Features
- **Speech Transcription:** Uses faster-whisper by default, with optional local TinyASR.
- **Speaker Embedding Extraction:** Utilizes SpeechBrain's ECAPA-TDNN model to generate speaker embeddings.
- **Speaker Clustering:** Implements K-Means clustering to group speech segments based on speaker similarity.
- **Speaker Identification:** Matches clusters to known speakers using cosine similarity.
- **Performance Analysis:** Compares diarization results between clean and noisy audio, evaluating similarity scores and segment changes.

## Dependencies

Use Python 3.11 or newer. Install the full diarization stack in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-pipeline.txt
```

TinyASR-only transcription and development packages are listed in `requirements-dev.txt`.

## How It Works
1. **Transcribe Audio:**
   - Uses faster-whisper by default or TinyASR for local transcription with timestamps.
2. **Extract Speaker Embeddings:**
   - Uses SpeechBrain to extract speaker representations from audio segments.
3. **Cluster Speech Segments:**
   - Applies K-Means to group similar speaker embeddings.
4. **Assign Speaker Labels:**
   - Matches clustered embeddings with known speaker profiles based on cosine similarity.
5. **Analyze and Compare Results:**
   - Computes similarity scores, evaluates reliability of clusters, and assesses impact of noise.

## Usage
### 1. Load Required Models
```python
from speechbrain.inference.classifiers import EncoderClassifier
from speaker_identification import load_known_speaker_embeddings, run_pipeline

embedding_model = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models/spkrec-ecapa-voxceleb"
)
```

### 2. Load Known Speaker Embeddings
```python
known_speaker_files = ["speaker_A.wav", "speaker_B.wav", "speaker_C.wav"]
known_speaker_embeddings = load_known_speaker_embeddings(known_speaker_files, embedding_model)
```

### 3. Run the Speaker Diarization Pipeline
```python
df_clean, n_segments_clean, centroids_clean, similarity_scores_clean = run_pipeline(
    "sample.wav", embedding_model, known_speaker_embeddings, n_clusters=3, whisper_model_name="base", similarity_threshold=0.7
)
```

### 4. Compare Clean vs Noisy Audio
```python
_, n_segments_noisy, _, _ = run_pipeline(
    "sample_noisy.wav", embedding_model, known_speaker_embeddings, n_clusters=3,
    whisper_model_name="base", similarity_threshold=0.7
)

if n_segments_clean:
    pct_increase = ((n_segments_noisy - n_segments_clean) / n_segments_clean) * 100
    print(f"Percentage increase in segments from clean to noisy: {pct_increase:.2f}%")
else:
    print("Percentage increase is unavailable because clean audio has no transcript segments.")
```

## Results and Insights
- Computes the average **cosine similarity score** for speaker identification.
- Identifies clusters with high confidence and labels them.
- Assesses **how noise affects speaker recognition accuracy**.


## Local tests

Run the offline unit tests from the repository root:

```bash
python3 -m unittest discover -s tests -v
ruff check speaker_identification.py diarization_utils.py tinyasr_backend.py scripts tests
```

The tests stub model-heavy dependencies and do not download audio, model weights, or data.

### Measure diarization quality

The pipeline can compare its CSV output with a reference RTTM file. This produces duration-weighted diarization error rate (DER), with missed speech, false alarms, and speaker confusion reported separately. Speaker names are matched by one global, one-to-one assignment for the recording. Overlapping reference turns count each active speaker. The scorer ignores transcript text.

```bash
python3 -m scripts.evaluate_diarization \
  --reference meeting.rttm \
  --hypothesis meeting-diarization.csv \
  --uri meeting \
  --channel 1 \
  --uem meeting.uem \
  --collar-seconds 0.0 \
  --output meeting-der.json
```

Use `--uri` when the RTTM or UEM file has more than one recording ID. Use `--channel` when the selected recording has multiple channels. RTTM channels are scored separately. UEM channel `*` applies to every selected channel. The optional four-field UEM file limits scoring to its annotated time regions. Overlapping or adjacent regions are combined. The default collar is zero. A collar value is the total excluded time centered on each reference turn boundary; overlapping collars are combined. The JSON report includes DER, component durations, unassigned-speaker time, reference speaker-time, the speaker mapping, collar size, scored regions, and the requested recording and channel filters. It also lists each scored error interval with missed, false-alarm, and speaker-confusion durations, plus active reference and mapped hypothesis speakers. Use these intervals to locate errors in the recording. A null filter means no explicit filter was requested.

Run the bundled synthetic overlap example without audio or model downloads:

```bash
python3 -m scripts.evaluate_diarization \
  --reference examples/diarization-reference.rttm \
  --hypothesis examples/diarization-hypothesis.csv \
  --uri synthetic-meeting
```

The checked output is [`examples/diarization-example-report.json`](examples/diarization-example-report.json). It has zero DER because the two anonymous clusters match the two reference speakers, including one second of overlapping speech. The example checks the scorer; it is not a model-performance result.

When the pipeline has no named speaker references, its CSV uses `Unknown` for `Speaker_ID` and retains anonymous cluster IDs in `Cluster`. The scorer uses those cluster IDs. Rows without a cluster have unassigned speaker identity and cannot receive identity credit. Each such row counts as a separate active hypothesis speaker, and its duration is reported separately. This preserves simultaneous activity without claiming that separate rows belong to the same person. The current pipeline emits one label per transcript segment and cannot represent simultaneous hypothesis speakers. Reference overlap is still scored and can add missed speaker-time. This score measures diarization labels and speech intervals; it does not measure transcript accuracy.

## Local TinyASR transcription

Use Python 3.11 or newer. Install the audio and development packages in a project virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

The pipeline can use TinyASR instead of faster-whisper for on-device transcription. It needs no speech API key. Audio stays on the local device during recognition. The installer supports all 38 verified model packs from the pinned asset revision below. It downloads only the selected pack. Use a language code from the table below. Automatic language detection checks the languages in the selected pack; the default pack has four.

The diarization command allows up to 1,800 seconds for TinyASR by default. For long recordings, set `--tinyasr-timeout-seconds` to a larger positive value. The timeout applies to the ASR worker, including model load and audio processing.

| Pack ID | Language codes accepted by TinyASR |
| --- | --- |
| `am` | `am` |
| `ar` | `ar`, `ar-EG`, `ar-Levantine`, `ar-Gulf`, `ar-IQ`, `ar-MA`, `ar-DZ`, `ar-TN`, `ar-LY`, `ar-SD`, `ar-YE`, `ar-MR` |
| `be` | `be` |
| `bg-sr-hr-bs-sl-mk` | `bg`, `sr`, `sr_latn`, `hr`, `bs`, `sl`, `mk` |
| `bn` | `bn` |
| `el` | `el` |
| `en-es-it-pt` | `en`, `es`, `it`, `pt` |
| `en-fa` | `en`, `fa` |
| `en-km` | `en`, `km` |
| `en-ru-uk` | `en`, `ru`, `uk` |
| `fa` | `fa` |
| `fr-de` | `fr`, `de` |
| `gu-bn-pa-si-or-as` | `gu`, `bn`, `pa`, `si`, `or`, `as` |
| `he` | `he` |
| `hi-mr-ur` | `hi`, `hi-Deva`, `mr`, `mr-Deva`, `ur` |
| `hu-fi-et` | `hu`, `fi`, `et` |
| `id-ms` | `id`, `ms` |
| `ja` | `ja`, `ja-Hira`, `ja-Kana` |
| `ka-hy` | `ka`, `hy` |
| `kk-ky` | `kk`, `ky` |
| `ko` | `ko` |
| `ku` | `ku-Kurmanji`, `ku-Sorani` |
| `lt-lv` | `lt`, `lv` |
| `mn` | `mn` |
| `my` | `my` |
| `nl-sv-no-da-is-af` | `nl`, `sv`, `no-Bokmål`, `no-Nynorsk`, `da`, `is`, `af` |
| `pl-cs-sk` | `pl`, `cs`, `sk` |
| `ro-sq` | `ro`, `sq` |
| `ta-te-kn-ml` | `ta`, `te`, `kn`, `ml` |
| `tg` | `tg` |
| `th-lo` | `th`, `lo` |
| `tk` | `tk` |
| `tr-az` | `tr`, `az` |
| `tt-ba` | `tt`, `ba` |
| `uz` | `uz` |
| `vi` | `vi` |
| `yue` | `yue` |
| `zh` | `zh-Hans`, `zh-Hant` |

The checked model files are pinned to asset commit `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`. The Rust worker is pinned separately to source commit `82df8aaa266baacd80f54f80459028dd24e55b31`. The setup script checks the SHA-256 digest of each compressed and uncompressed file. It does not add model weights to Git.

Install [Rust with rustup](https://rustup.rs/). This repo pins Rust 1.101.0 in `rust-toolchain.toml`. Then build the worker and download the default model pack:

```bash
cargo build --release --manifest-path native/tinyasr-worker/Cargo.toml
python3 scripts/download_tinyasr_models.py
```

To add the Hindi, Marathi, and Urdu pack to the same versioned model directory, run:

```bash
python3 scripts/download_tinyasr_models.py --language-pack hi-mr-ur
```

The installer verifies both compressed and extracted files. If the default pack is already installed, this command adds the new pack and keeps the default pack. A fresh model folder contains only the selected pack and the shared VAD model. The Hindi, Marathi, and Urdu file is 42,916,681 bytes (about 40.9 MiB) after extraction. Run Hindi transcription with `--language hi` and `--tinyasr-model tinyasr-models/tinyasr-c2e03f26442a/hi-mr-ur.tzf`.

To add the Bengali pack, run:

```sh
python scripts/download_tinyasr_models.py --language-pack bn
```

The Bengali pack is pinned to an official model revision. The installer checks the compressed and extracted SHA-256 hashes. It is about 34 MiB compressed. Run Bengali transcription with `--language bn` and `--tinyasr-model tinyasr-models/tinyasr-c2e03f26442a/bn.tzf`.

To install another pack, use its ID from the table. For example, Japanese:

```sh
python3 scripts/download_tinyasr_models.py --language-pack ja
```

Then pass `--language ja` and the resulting `ja.tzf` path to the pipeline. Every archive and extracted model has a pinned SHA-256 digest. Model files stay outside Git.

Run the existing local diarization pipeline with TinyASR:

```bash
python3 speaker_identification.py \
  --audio meeting.wav \
  --speakers 3 \
  --backend tinyasr \
  --language en \
  --tinyasr-threads 4 \
  --tinyasr-model tinyasr-models/tinyasr-c2e03f26442a/en-es-it-pt.tzf \
  --tinyasr-vad tinyasr-models/tinyasr-c2e03f26442a/silero_vad.onnx \
  --output meeting-diarization.csv
```

### Optional local vocabulary hints

TinyASR can bias recognition toward up to 64 names or technical phrases that are likely to occur in a recording. Create the ignored local file `tinyasr-context.local.json` as a JSON array of strings:

```json
["Ada Lovelace", "OpenTelemetry", "PostgreSQL"]
```

Then add `--tinyasr-context-file tinyasr-context.local.json` to the command above. The file is read on this device and passed only to the local TinyASR worker. The phrases are not added to the transcript report. The file must be no larger than 16 KiB; each phrase must be no longer than 256 characters, and the total phrase text must be no larger than 8 KiB. Context phrases can also increase false insertions when they do not match the audio. They are optional recognition hints, not verified facts. Check the resulting transcript against the recording.

The one-utterance local smoke check is in [`docs/verification/tinyasr-context-biasing-smoke.md`](docs/verification/tinyasr-context-biasing-smoke.md). It uses macOS text-to-speech. Its result is a wiring check, not a real-speech accuracy benchmark.

This command groups the recording into three anonymous speaker clusters. Add one `--speaker-ref path/to/name.wav` option per known speaker to compare clusters with reference voices. The reference filename becomes the speaker label. The CSV contains segment times, text, cluster IDs, and speaker labels. The pipeline downloads its separate SpeechBrain speaker-embedding model the first time it runs.

Run `python3 speaker_identification.py --help` to view CLI options without installing or loading the model stack.

The worker accepts 16 kHz mono audio and emits timed words. The Python adapter reads recordings in bounded chunks, downmixes stereo audio, and resamples to 16 kHz while it sends samples to the worker. It does not load a complete recording into memory for transcription. The thread count is configurable; use one thread for low CPU use or test higher counts on the target device. The adapter groups words at sentence endings, long pauses, and a 15-second limit. These groups feed the existing speaker-embedding step. The model does not perform speaker diarization.

For local language detection, install the optional 4.4 MB TinyLID model and set `--language auto`:

```bash
python3 scripts/download_tinyasr_models.py --with-language-id
python3 speaker_identification.py \
  --audio meeting.wav --speakers 3 \
  --backend tinyasr --language auto --tinyasr-threads 4 \
  --tinyasr-model tinyasr-models/tinyasr-c2e03f26442a/en-es-it-pt.tzf \
  --tinyasr-vad tinyasr-models/tinyasr-c2e03f26442a/silero_vad.onnx \
  --tinyasr-language-id-model tinyasr-models/tinyasr-c2e03f26442a/tinylid.bin \
  --output meeting-diarization.csv
```

TinyLID checks up to the first 30 seconds of audio and selects the most likely language in this ASR pack. Its weights use about 31 MB of runtime memory. TinyLID always selects the closest candidate for speech, even when the recording uses a language outside the pack. Check the reported language and probability. This probability is among the installed language candidates; it is not a calibrated confidence score. If TinyLID detects no speech in the first 30 seconds, the app returns no transcript. The ASR pack and TinyLID model remain separate downloads; the default setup does not download TinyLID.

The four-language local smoke results and their limits are in [`docs/verification/tinyasr-language-id-smoke.md`](docs/verification/tinyasr-language-id-smoke.md).

The English, Spanish, Italian, and Portuguese model pack is 36,923,569 bytes (about 35.2 MiB). The separate VAD model is 2,204,103 bytes (about 2.1 MiB). The loaded recognizer and the rest of this diarization pipeline need more memory. The full project also uses a separate speaker-embedding model. TinyASR does not make the full application a 34 MiB download.

### Evaluate TinyASR on public speech data

The independent evaluator uses pinned validation and test splits from [Google FLEURS](https://huggingface.co/datasets/google/fleurs), licensed CC BY 4.0. It pins the dataset revision, evaluates evenly spaced rows, and reports word error rate (WER) and character error rate (CER). It does not use TinyASR's own benchmark data. The default split is `test`; use `--split validation` to evaluate the pinned validation split.

The full 394-row English validation run measured 10.39% WER and 5.33% CER. The full 647-row English test run measured 10.05% WER and 5.10% CER. These results use scoring normalization v2, which removes internal apostrophes without splitting words. Older multilingual, paired, noise, and subgroup reports use normalization v1 and are marked in their result files. TinyASR's [published benchmark](https://dkaraush.github.io/tinyasr/benchmark.html) reports 7.77% WER on English FLEURS, with up to 400 clips per benchmark. That page does not identify the exact row IDs or enough scoring details to reproduce the same evaluation. Treat the published score and these results as separate measurements. See the [validation result and method](docs/verification/tinyasr-fleurs-en-us-validation.md).

Install the evaluation dependency and run all 647 rows in the pinned split:

```bash
python -m pip install -r requirements-dev.txt -r requirements-evaluation.txt
python -m scripts.evaluate_tinyasr_fleurs --limit 647 --beam-size 4 --threads 4 \
  --output docs/verification/tinyasr-fleurs-en-us-test.json
```

The default uses 50 evenly spaced rows from the pinned split. The full split takes longer. The evaluator requires the TinyASR worker and verified local models from the setup steps above. It stores per-row error counts and aggregate metrics, not the dataset audio or transcripts. The current streamed-input check and its 50-row result are in [`docs/verification/tinyasr-streaming-fleurs-en-us-50.md`](docs/verification/tinyasr-streaming-fleurs-en-us-50.md).

Use `--worker-mode persistent` to load TinyASR once and reuse it for the selected split. This mode also reuses the same model for each requested synthetic-noise condition. It needs the batch-capable worker built from this repository. Do not set `TINYASR_WORKER` or pass `--worker` in persistent mode.

```bash
cargo build --release --manifest-path native/tinyasr-worker/Cargo.toml
python -m scripts.evaluate_tinyasr_fleurs --config en_us --limit 50 \
  --threads 4 --worker-mode persistent \
  --output /tmp/tinyasr-fleurs-en-us-persistent.json
```

Persistent reports separate one-time model load time from worker process time. Per-recording
TinyASR time excludes model load in persistent mode. In the default `per-recording` mode, each
recording time includes worker startup and model load. Keep the mode and report fields in view when
you compare timing. The report does not include dataset download or preparation time.

The paired 50-recording check preserved the same WER and CER in both modes. In this one run, total
worker time was 11.859 seconds in per-recording mode and 4.157 seconds in persistent mode. This
single run does not establish a general speed gain. See the [persistent evaluation report](docs/verification/tinyasr-persistent-fleurs-en-us-50.json)
and [paired comparison](docs/verification/tinyasr-persistent-worker-comparison-2027-01-02.md)
for the exact setup and limits.

Each new evaluation report also records per-recording TinyASR call time, recording duration,
and real-time factor (call time divided by audio duration). The summary reports median and
nearest-rank p95 call latency. A call includes the local worker startup and model load, so this
measures one-file end-to-end latency for this adapter. Aggregate real-time factor is total
TinyASR call time divided by total audio duration. It does not measure sustained streaming,
memory use, or performance on other hardware. The [50-recording runtime report](docs/verification/tinyasr-runtime-fleurs-en-us-50.md)
includes the exact run settings and machine-readable results.

The [runtime revision comparison](docs/verification/tinyasr-runtime-revision-comparison-2027-01-01.md)
uses the same 50 FLEURS recordings, normalization, model files, and settings for both workers.
The candidate runtime reduced WER by 1.66 percentage points in this sample. Its paired 95% interval
was -4.21 to -0.18 points. CER fell by 1.46 points, but its interval includes zero. These results
cover one read-speech locale and test split. Timing is descriptive for one run and does not establish
a speed improvement.

Run all rows in the English validation split with:

```bash
python -m scripts.evaluate_tinyasr_fleurs --split validation --limit 394 \
  --beam-size 4 --threads 4 \
  --output docs/verification/tinyasr-fleurs-en-us-validation.json
```

To measure performance under controlled synthetic background noise, add `--noise-snr-db` with
one or more signal-to-noise ratios in decibels. The evaluator makes deterministic zero-mean
Gaussian white-noise copies for each selected recording, runs TinyASR on each copy, and reports
WER and CER beside the clean result. It records the base seed and each row-condition seed. Noise
SNR uses full-clip RMS before TinyASR resamples the audio, including any leading and trailing
silence. The generated WAV files stay in a temporary
folder and are deleted when the run ends. The JSON stores only row IDs and error counts.

Run the full pinned English validation split at 20, 10, and 0 dB:

```bash
python -m scripts.evaluate_tinyasr_fleurs --config en_us --split validation --limit 394 \
  --beam-size 4 --threads 4 --noise-snr-db 20 10 0 --noise-seed 20261231 \
  --output docs/verification/tinyasr-fleurs-en-us-noise-validation.json
```

The report describes this FLEURS split and these synthetic noise levels. White noise does not
represent room acoustics, competing speech, reverberation, or device noise. The command does not
calculate confidence intervals. It records per-recording noisy inference time and the noisy-to-clean
latency ratio, plus the median ratio for each noise condition. This ratio includes worker startup
and model load on both calls, so treat it as a descriptive paired measure for this run. Use the paired sentence-cluster bootstrap to summarize changes
from clean audio:

```bash
python -m scripts.summarize_tinyasr_noise_bootstrap \
  docs/verification/tinyasr-fleurs-en-us-noise-validation.json \
  --replicates 10000 --seed 20261231 \
  --output docs/verification/tinyasr-fleurs-en-us-noise-validation-summary.json \
  --markdown-output docs/verification/tinyasr-fleurs-en-us-noise-validation-summary.md
```

The saved noise summary uses normalization v1 and reports noisy-minus-clean WER and CER changes in percentage points. It resamples
FLEURS sentence IDs and keeps repeated prompts together. The intervals describe sampling variation
in this read-speech benchmark. They do not measure model, device, or real-world uncertainty and are
not a deployment guarantee. Intervals across the three SNR conditions are not adjusted for multiple
comparisons.

The full 394-row English validation result measured 10.6% clean WER, 12.5% at 20 dB, 22.1% at
10 dB, and 61.7% at 0 dB. The paired WER increases were 1.95 points (95% CI 0.96 to 3.11),
11.51 points (9.42 to 13.77), and 51.12 points (47.85 to 54.42). See the [machine-readable run](docs/verification/tinyasr-fleurs-en-us-noise-validation.json)
and the [bootstrap summary](docs/verification/tinyasr-fleurs-en-us-noise-validation-summary.md).

### Audit recorded speech output

Use `scripts.evaluate_recorded_speech` to compare two sets of generated or recorded speech against
the same expected text. This supports local voice-agent and speech-synthesis checks. It uses the
same local TinyASR worker as the diarization pipeline. It does not call a hosted service.

Create a UTF-8 JSON Lines manifest. Each turn needs one row for each variant:

```jsonl
{"turn_id":"turn-001","variant":"baseline","audio":"baseline/turn-001.wav","reference":"The expected spoken words."}
{"turn_id":"turn-001","variant":"candidate","audio":"candidate/turn-001.wav","reference":"The expected spoken words."}
```

Keep the recordings under one audio root. The validator rejects incomplete pairs, duplicate rows,
reference mismatches, paths outside the root, symbolic links, unsupported audio, and oversized files.
Run the comparison with the installed TinyASR model files:

```bash
python -m scripts.evaluate_recorded_speech \
  --manifest /path/to/manifest.jsonl \
  --audio-root /path/to/recordings \
  --language en \
  --asr-model tinyasr-models/tinyasr-c2e03f26442a/en-es-it-pt.tzf \
  --vad-model tinyasr-models/tinyasr-c2e03f26442a/silero_vad.onnx \
  --baseline baseline --candidate candidate \
  --output /path/to/recorded-speech-report.json
```

The report includes WER, CER, per-recording inference time, model load time, and a paired
turn-cluster bootstrap interval for the candidate-minus-baseline WER difference. It omits reference
text, recognized text, and audio paths. It copies turn IDs, so use pseudonymous IDs. WER and CER
measure agreement with one ASR system. They are not human listening scores and do not prove that
the audio sounds natural or is easy for people to understand. A result applies to the supplied
recordings, language, TinyASR model, and worker revision.

The [evaluation contract](docs/verification/recorded-speech-output-audit.md) describes the input,
privacy, and statistical limits.

### Review error rates by FLEURS gender label

The subgroup report reuses saved per-recording error counts. It streams the pinned FLEURS `id` and `gender` columns, then joins each saved result by row ordinal and checks the FLEURS ID. It does not run either speech model or save audio, transcript text, row IDs, or individual labels in the aggregate report.

Run it after you create the six saved test results listed in the script:

```bash
python -m scripts.analyze_tinyasr_fleurs_gender \
  --output docs/verification/tinyasr-fleurs-gender-stratified-2026-12-30.json \
  --markdown-output docs/verification/tinyasr-fleurs-gender-stratified-2026-12-30.md
```

The report gives weighted WER and CER by dataset label, with sentence-ID cluster-bootstrap intervals. When a saved Faster Whisper comparison exists, it also reports paired differences. The label is a dataset class, not a verified personal identity attribute. FLEURS does not provide speaker IDs for these rows. The intervals therefore do not adjust for speaker effects and do not establish fairness or speaker-level performance.

The split counts for all supported locales are pinned in the evaluator and checked against the metadata at the dataset revision above.

Add `--compare-whisper` to score the repository's Faster Whisper base backend on each same recording. The comparison uses a pinned model revision, CPU int8, and the selected thread count. It needs no API key. Faster Whisper 1.2.1 from PyPI fails with PyAV 19. An upstream fix is merged but is not in that release, so the requirements pin PyAV below 19 until a fixed release is available. See the [upstream compatibility issue](https://github.com/SYSTRAN/faster-whisper/issues/1589).

Run the full paired comparison with:

```bash
python -m scripts.evaluate_tinyasr_fleurs --limit 647 --beam-size 5 \
  --threads 4 --compare-whisper \
  --output docs/verification/tinyasr-vs-faster-whisper-fleurs-en-us-test.json
```

The historical v1 paired run measured 11.71% WER and 6.74% CER across 647 recordings. This scorer splits internal apostrophes. It is not directly comparable with the updated v2 English result. See the [paired result and method](docs/verification/tinyasr-vs-faster-whisper-fleurs-en-us-test.md). This is read English speech; it does not establish performance on spontaneous speech, noisy recordings, or overlapping speakers.

On the same full split under v1 scoring, Faster Whisper base measured 9.78% WER and 4.55% CER. TinyASR used less disk space and had a shorter inference time in this evaluation loop, but the models had different load lifecycles. See the [paired comparison and its timing limits](docs/verification/tinyasr-vs-faster-whisper-fleurs-en-us-test.md).

The pinned TinyASR pack also supports Spanish, Italian, and Portuguese. Their FLEURS test splits have different sizes, so use each full count:

```bash
python -m scripts.evaluate_tinyasr_fleurs --config es_419 --limit 908 \
  --threads 4 --compare-whisper \
  --output docs/verification/tinyasr-fleurs-es-419-test.json
python -m scripts.evaluate_tinyasr_fleurs --config it_it --limit 865 \
  --threads 4 --compare-whisper \
  --output docs/verification/tinyasr-fleurs-it-it-test.json
python -m scripts.evaluate_tinyasr_fleurs --config pt_br --limit 919 \
  --threads 4 --compare-whisper \
  --output docs/verification/tinyasr-fleurs-pt-br-test.json
```

The [multilingual comparison](docs/verification/tinyasr-multilingual-fleurs-results.md) reports complete-split scores for the four supported locales under v1 scoring. It includes per-recording errors and explains the limits of this read-speech benchmark. These values are not directly comparable with the updated English v2 scores.

The paired comparisons also have [sentence-cluster bootstrap intervals](docs/verification/tinyasr-fleurs-paired-bootstrap.md). These historical v1 results place TinyASR's WER 1.93 percentage points above Faster Whisper in English and 4.92, 11.05, and 5.60 points below it in Spanish, Italian, and Brazilian Portuguese. They are not directly comparable with the updated English v2 result. The bootstrap resamples repeated FLEURS sentence IDs as groups and keeps each model pair together. The saved rows do not retain speaker IDs, so these intervals cannot adjust for a speaker appearing under different prompts. Read them as prompt-cluster uncertainty, not speaker-level generalization. They are descriptive and are not adjusted for multiple comparisons. The report uses saved per-recording counts; it does not rerun models or add audio or transcript text.

Rebuild the uncertainty report with 10,000 deterministic bootstrap draws per locale:

```bash
python -m scripts.summarize_tinyasr_fleurs_bootstrap
```

Evaluate the Hindi pack on all 418 rows:

```bash
python -m scripts.evaluate_tinyasr_fleurs --config hi_in --limit 418 \
  --threads 4 \
  --output docs/verification/tinyasr-fleurs-hi-in-test.json
```

The evaluator selects the Hindi model file for `hi_in` by default. The historical v1 score measured 13.30% WER and 9.26% CER. See the [result and method](docs/verification/tinyasr-fleurs-hi-in-test.md). This is read Hindi speech. It does not establish performance for all accents, spontaneous speech, noise, or overlapping speakers. Faster Whisper base often returned Latin or Urdu script during sample checks, so its exact-script score is not included as a Hindi baseline.

Evaluate Bengali on all 920 rows:

```sh
python scripts/download_tinyasr_models.py --language-pack bn
python -m scripts.evaluate_tinyasr_fleurs --config bn_in --limit 920 --threads 4 \
  --output docs/verification/tinyasr-fleurs-bn-in-test.json
```

The evaluator selects `bn.tzf` for Bengali. The historical v1 score measured 14.83% WER and 5.19% CER. See the [result and method](docs/verification/tinyasr-fleurs-bn-in-test.md). This is read Bengali speech from one split. It does not establish performance on spontaneous speech, noise, overlapping speakers, or all Bengali dialects.

Cite the [FLEURS paper](https://arxiv.org/abs/2205.12446) when you use its results.

The TinyASR library and its models use Apache-2.0. This project remains under MIT. See the [upstream license and model notes](https://github.com/dkaraush/tinyasr#license) before redistributing model files or a packaged application.

## Acknowledgments
- [SpeechBrain](https://speechbrain.github.io/)
- [OpenAI Whisper](https://github.com/openai/whisper)
- [TinyASR](https://github.com/dkaraush/tinyasr)

## License
This project is open-source and free to use under the MIT License.



Importing `speaker_identification` defines the pipeline helpers without downloading models or processing audio. A CLI run downloads the SpeechBrain model on first use.
