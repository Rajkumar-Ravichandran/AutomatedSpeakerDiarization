use std::env::VarError;
use std::error::Error;
use std::io::{self, Read};
use std::path::PathBuf;

use tinyasr::{Models, Transcription, Word};

const CONTEXT_PHRASES_ENV: &str = "TINYASR_CONTEXT_PHRASES_JSON";
const MAX_CONTEXT_PHRASES: usize = 64;
const MAX_CONTEXT_PHRASE_CHARS: usize = 256;
const MAX_CONTEXT_TEXT_BYTES: usize = 8 * 1024;
const MAX_CONTEXT_JSON_BYTES: usize = 16 * 1024;

fn read_context_phrases() -> Result<Vec<String>, Box<dyn Error>> {
    let encoded = match std::env::var(CONTEXT_PHRASES_ENV) {
        Ok(value) => value,
        Err(VarError::NotPresent) => return Ok(Vec::new()),
        Err(VarError::NotUnicode(_)) => {
            return Err("TinyASR context phrases must be valid UTF-8".into());
        }
    };
    if encoded.len() > MAX_CONTEXT_JSON_BYTES {
        return Err("TinyASR context phrases exceed the 16 KiB encoded limit".into());
    }
    let phrases: Vec<String> = serde_json::from_str(&encoded)
        .map_err(|_| "TinyASR context phrases must be a JSON array of strings")?;
    if phrases.len() > MAX_CONTEXT_PHRASES {
        return Err("TinyASR context phrases exceed the 64 phrase limit".into());
    }
    let mut total_text_bytes = 0_usize;
    for phrase in &phrases {
        if phrase.trim().is_empty()
            || phrase.chars().count() > MAX_CONTEXT_PHRASE_CHARS
            || phrase.chars().any(char::is_control)
        {
            return Err(
                "TinyASR context phrases must be non-empty, at most 256 characters, and contain no control characters"
                    .into(),
            );
        }
        total_text_bytes = total_text_bytes.saturating_add(phrase.len());
        if total_text_bytes > MAX_CONTEXT_TEXT_BYTES {
            return Err("TinyASR context phrase text exceeds the 8 KiB limit".into());
        }
    }
    Ok(phrases)
}

fn drain_ready(transcription: &mut Transcription<'_>, words: &mut Vec<Word>) {
    words.extend(transcription.by_ref().flatten());
}

fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().collect();
    if args.len() != 7 {
        return Err(
            "usage: tinyasr-worker ASR_MODEL VAD_MODEL LANGUAGE BEAM THREADS TINYLID_MODEL_OR_DASH"
                .into(),
        );
    }

    let asr_path = PathBuf::from(&args[1]);
    let vad_path = PathBuf::from(&args[2]);
    let language = args[3].to_str().ok_or("LANGUAGE must be valid UTF-8")?;
    let beam: usize = args[4]
        .to_str()
        .ok_or("BEAM must be valid UTF-8")?
        .parse()?;
    if beam == 0 || beam > 16 {
        return Err("BEAM must be between 1 and 16".into());
    }
    let threads: usize = args[5]
        .to_str()
        .ok_or("THREADS must be valid UTF-8")?
        .parse()?;
    if threads == 0 || threads > 32 {
        return Err("THREADS must be between 1 and 32".into());
    }

    let mut models = Models::load_file(asr_path, &vad_path)
        .map_err(|error| format!("cannot load TinyASR models: {error}"))?;
    models.set_threads(threads);
    let mut words = Vec::new();
    let mut input = io::stdin().lock();
    let mut bytes = [0_u8; 64 * 1024];
    let mut pending = Vec::with_capacity(bytes.len() + 3);
    let language_model = args[6]
        .to_str()
        .ok_or("TINYLID_MODEL must be valid UTF-8")?;
    let mut detection_prefix = None;
    let (selected_language, language_probability) = if language == "auto" {
        if language_model == "-" {
            return Err(
                "auto language mode requires the TinyLID model; install with --with-language-id"
                    .into(),
            );
        }
        let lid_bytes = std::fs::read(language_model)
            .map_err(|error| format!("cannot read TinyLID model: {error}"))?;
        let vad_bytes = std::fs::read(&vad_path)
            .map_err(|error| format!("cannot read VAD model for TinyLID: {error}"))?;
        let mut lid = tinyasr::lid::Model::from_bytes(&lid_bytes)
            .map_err(|error| format!("cannot load TinyLID model: {error}"))?;
        lid.set_vad(&vad_bytes)
            .map_err(|error| format!("cannot configure TinyLID VAD: {error}"))?;

        // Keep the detection prefix to 30 seconds. Replay it into ASR, then
        // continue reading the rest of the recording in bounded chunks.
        let prefix_limit = 30 * 16_000 * 4;
        let mut prefix_bytes = Vec::with_capacity(prefix_limit);
        while prefix_bytes.len() < prefix_limit {
            let remaining = prefix_limit - prefix_bytes.len();
            let read_len = remaining.min(64 * 1024);
            let count = input.read(&mut bytes[..read_len])?;
            if count == 0 {
                break;
            }
            prefix_bytes.extend_from_slice(&bytes[..count]);
        }
        if prefix_bytes.len() % 4 != 0 {
            return Err("audio input ended with an incomplete float32 sample".into());
        }
        let prefix: Vec<f32> = prefix_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|sample| f32::from_le_bytes(*sample))
            .collect();
        if prefix
            .iter()
            .any(|sample| !sample.is_finite() || !(-1.0..=1.0).contains(sample))
        {
            return Err("audio input must contain finite float32 samples from -1 to 1".into());
        }
        let candidates = models.langs();
        let detected = lid.detect(&prefix, &candidates);
        let Some((detected_language, probability)) = detected else {
            let output =
                serde_json::json!({"language": null, "language_probability": null, "words": []});
            println!("{}", serde_json::to_string(&output)?);
            return Ok(());
        };
        detection_prefix = Some(prefix);
        (detected_language, Some(probability))
    } else {
        if language_model != "-" {
            return Err("TinyLID model is only used when LANGUAGE is auto".into());
        }
        (language.to_string(), None)
    };
    let mut transcription = Transcription::new(&models, &selected_language, beam)
        .map_err(|error| format!("cannot start TinyASR for {selected_language}: {error}"))?;
    let context_phrases = read_context_phrases()?;
    if !context_phrases.is_empty() {
        let phrases: Vec<&str> = context_phrases.iter().map(String::as_str).collect();
        transcription.set_context_phrases(&phrases, 0.0);
    }
    if let Some(prefix) = detection_prefix {
        for chunk in prefix.chunks(16_000) {
            transcription.push(chunk);
            drain_ready(&mut transcription, &mut words);
        }
    }
    loop {
        let count = input.read(&mut bytes)?;
        if count == 0 {
            break;
        }
        pending.extend_from_slice(&bytes[..count]);
        let complete = pending.len() / 4 * 4;
        let chunk: Vec<f32> = pending[..complete]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|sample| f32::from_le_bytes(*sample))
            .collect();
        if chunk
            .iter()
            .any(|sample| !sample.is_finite() || !(-1.0..=1.0).contains(sample))
        {
            return Err("audio input must contain finite float32 samples from -1 to 1".into());
        }
        transcription.push(&chunk);
        drain_ready(&mut transcription, &mut words);
        pending.drain(..complete);
    }
    if !pending.is_empty() {
        return Err("audio input ended with an incomplete float32 sample".into());
    }

    transcription.finish();
    drain_ready(&mut transcription, &mut words);
    let output = serde_json::json!({
        "language": transcription.lang(),
        "language_probability": language_probability,
        "words": words.iter().map(|word| serde_json::json!({
            "text": word.text,
            "start": word.start,
            "end": word.end,
            "join": word.join,
        })).collect::<Vec<_>>(),
    });
    println!("{}", serde_json::to_string(&output)?);
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("tinyasr-worker: {error}");
        std::process::exit(2);
    }
}
