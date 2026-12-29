use std::ffi::OsString;
use std::path::Path;

use serde::Deserialize;

use super::engine::StemOutput;
use crate::error::SplitterError;

/// The projection script, run with the bundled Python via `python -c`.
/// See the header comment in `consistency.py` for the math. The file only
/// defines functions (the Stem Fission script reuses them), so the entry-point
/// call is appended here.
const SCRIPT: &str = concat!(include_str!("consistency.py"), "\nmain()\n");

/// How closely the stems summed to the mix before and after projection, as
/// signal-to-distortion ratios in dB. Infinite when the sum is bit-exact.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct ConsistencyReport {
    pub sdr_before_db: f64,
    pub sdr_after_db: f64,
}

/// Project Demucs's stems onto the mixture so they sum back to `mix`.
///
/// Demucs's stems don't add up to its input exactly (htdemucs_ft is off by
/// ~20-24 dB SDR), which leaves the instrumental slightly off from "mix minus
/// vocals" and leaves residue nowhere. This redistributes that residual over
/// the stems in STFT space, weighted by each stem's energy per bin, and
/// rewrites the stem WAVs in place as float32. `mix` must be the file Demucs
/// separated; `bin_dir` goes on PATH so demucs's audio loader finds ffmpeg.
pub async fn project(
    python_bin: &Path,
    bin_dir: &Path,
    mix: &Path,
    stems: &StemOutput,
) -> Result<ConsistencyReport, SplitterError> {
    let mut cmd = crate::process::command(python_bin);
    cmd.arg("-c").arg(SCRIPT).arg(mix);
    for stem in [&stems.vocals, &stems.drums, &stems.bass, &stems.other] {
        cmd.arg(stem);
    }

    if bin_dir.exists() {
        let mut path = OsString::from(bin_dir);
        if let Some(existing) = std::env::var_os("PATH") {
            path.push(if cfg!(windows) { ";" } else { ":" });
            path.push(existing);
        }
        cmd.env("PATH", path);
    }

    let output = cmd
        .output()
        .await
        .map_err(|e| SplitterError::Inference(format!("failed to run consistency pass: {e}")))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let tail: Vec<&str> = stderr.lines().rev().take(10).collect();
        let tail: Vec<&str> = tail.into_iter().rev().collect();
        return Err(SplitterError::Inference(format!(
            "consistency pass exited with code {}: {}",
            output.status.code().unwrap_or(-1),
            tail.join("\n")
        )));
    }

    parse_report(&String::from_utf8_lossy(&output.stdout))
        .ok_or_else(|| SplitterError::Inference("consistency pass printed no report".to_string()))
}

/// The report is the last JSON line on stdout; anything torch prints before
/// it is ignored. Python's json writes infinity as `Infinity`, which serde
/// rejects, so it's mapped to a large finite number first.
fn parse_report(stdout: &str) -> Option<ConsistencyReport> {
    let line = stdout
        .lines()
        .rev()
        .find(|l| l.trim_start().starts_with('{'))?;
    serde_json::from_str(&line.replace("Infinity", "1e308")).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_last_json_line() {
        let out = "some torch warning\n{\"sdr_before_db\": 22.5, \"sdr_after_db\": 141.2}\n";
        let r = parse_report(out).unwrap();
        assert!((r.sdr_before_db - 22.5).abs() < 1e-9);
        assert!((r.sdr_after_db - 141.2).abs() < 1e-9);
    }

    #[test]
    fn parses_infinite_sdr() {
        let r = parse_report("{\"sdr_before_db\": 20.0, \"sdr_after_db\": Infinity}").unwrap();
        assert!(r.sdr_after_db > 1e300);
    }

    #[test]
    fn missing_report_is_none() {
        assert!(parse_report("Traceback ...\n").is_none());
    }

    #[test]
    fn script_takes_mix_then_four_stems() {
        assert!(SCRIPT.contains("<mix> <vocals> <drums> <bass> <other>"));
        assert!(SCRIPT.contains("subtype=\"FLOAT\""));
    }
}
