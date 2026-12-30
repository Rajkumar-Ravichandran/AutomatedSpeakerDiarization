use std::error::Error;
use std::io::{self, Read};
use std::path::PathBuf;

use tinyasr::{Models, Transcription, Word};

fn drain_ready(transcription: &mut Transcription<'_>, words: &mut Vec<Word>) {
    words.extend(transcription.by_ref().flatten());
}

fn run() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().collect();
    if args.len() != 6 {
        return Err("usage: tinyasr-worker ASR_MODEL VAD_MODEL LANGUAGE BEAM THREADS".into());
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

    let mut models = Models::load_file(asr_path, vad_path)
        .map_err(|error| format!("cannot load TinyASR models: {error}"))?;
    models.set_threads(threads);
    let mut transcription = Transcription::new(&models, language, beam)
        .map_err(|error| format!("cannot start TinyASR for {language}: {error}"))?;
    let mut words = Vec::new();
    let mut input = io::stdin().lock();
    let mut bytes = [0_u8; 64 * 1024];
    let mut pending = Vec::with_capacity(bytes.len() + 3);

    loop {
        let count = input.read(&mut bytes)?;
        if count == 0 {
            break;
        }
        pending.extend_from_slice(&bytes[..count]);
        let complete = pending.len() / 4 * 4;
        let samples: Vec<f32> = pending[..complete]
            .chunks_exact(4)
            .map(|sample| f32::from_le_bytes(sample.try_into().expect("four-byte sample")))
            .collect();
        if samples
            .iter()
            .any(|sample| !sample.is_finite() || !(-1.0..=1.0).contains(sample))
        {
            return Err("audio input must contain finite float32 samples from -1 to 1".into());
        }
        transcription.push(&samples);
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
