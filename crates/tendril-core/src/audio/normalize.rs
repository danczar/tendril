use std::path::{Path, PathBuf};

use crate::error::AudioError;

use super::loudnorm::{self, LoudnormMeasurement};

/// Sample rate to fall back on when ffprobe can't report the input's rate.
/// Matches the rate yt-dlp downloads at and the models' native rate.
const FALLBACK_SAMPLE_RATE: u32 = 44_100;

/// ffprobe arguments that print just the first audio stream's sample rate.
const PROBE_ARGS: &[&str] = &[
    "-v",
    "error",
    "-select_streams",
    "a:0",
    "-show_entries",
    "stream=sample_rate",
    "-of",
    "default=noprint_wrappers=1:nokey=1",
];

/// Loudness-normalize `input` to `target_lufs`, writing a lossless 24-bit FLAC.
///
/// This is the *only* place loudness normalization happens in the pipeline.
/// Everything downstream — the preserved full mix, the four stems, the
/// instrumental — is derived from this file, so a single gain adjustment is
/// baked in once and the relative balance between stems is whatever the
/// original mix had.
///
/// Normalizing each stem individually (what this pipeline used to do) is
/// wrong: an isolated bass stem sits far below the full mix's integrated
/// loudness, so loudnorm would boost it by ~10-15 dB to hit the same target
/// as the vocal. That wrecks the mix balance and breaks the property that
/// vocals+drums+bass+other sums back to the source.
pub async fn normalize(
    ffmpeg_bin: &Path,
    input: &Path,
    output_path: &Path,
    target_lufs: f32,
) -> Result<PathBuf, AudioError> {
    let sample_rate = probe_sample_rate(ffmpeg_bin, input)
        .await
        .unwrap_or(FALLBACK_SAMPLE_RATE);

    let measurement = measure(ffmpeg_bin, input, target_lufs).await;
    let filter = match &measurement {
        Some(m) => {
            let gain = loudnorm::gain_db(target_lufs, m);
            tracing::info!(
                "loudness: {:.1} LUFS, peak {:.1} dBTP; applying {gain:+.2} dB",
                m.input_i,
                m.input_tp
            );
            loudnorm::gain_filter(gain)
        }
        None => {
            tracing::warn!(
                "couldn't measure the loudness of {} (silent?); leaving its level alone",
                input.display()
            );
            loudnorm::gain_filter(0.0)
        }
    };

    let output = crate::process::command(ffmpeg_bin)
        .arg("-y")
        .arg("-i")
        .arg(input)
        .arg("-vn")
        .args(["-af", &filter])
        // Keep the source's own rate, whatever the filter chain does.
        .args(["-ar", &sample_rate.to_string()])
        // 24-bit so the post-gain signal isn't requantized back onto the
        // source's 16-bit grid before the model ever sees it. compression_level 0
        // keeps the encode fast — this file is a temp intermediate.
        .args([
            "-c:a",
            "flac",
            "-sample_fmt",
            "s32",
            "-compression_level",
            "0",
        ])
        .arg(output_path)
        .output()
        .await
        .map_err(|e| AudioError::Conversion {
            message: e.to_string(),
        })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
        return Err(AudioError::FfmpegProcess {
            code: output.status.code().unwrap_or(-1),
            stderr,
        });
    }

    Ok(output_path.to_path_buf())
}

/// Pass-1: run loudnorm in measure-only mode and parse the JSON summary.
/// Output is discarded via `-f null -`.
async fn measure(ffmpeg_bin: &Path, input: &Path, target_lufs: f32) -> Option<LoudnormMeasurement> {
    let filter = loudnorm::measure_filter(target_lufs);
    let out = crate::process::command(ffmpeg_bin)
        .arg("-i")
        .arg(input)
        .arg("-vn")
        .args(["-af", &filter])
        .args(["-f", "null", "-"])
        .output()
        .await
        .ok()?;
    if !out.status.success() {
        return None;
    }
    loudnorm::parse_measurement(&String::from_utf8_lossy(&out.stderr))
}

/// Read the input's sample rate using the ffprobe that ships alongside our
/// managed ffmpeg. Returns `None` on any failure so the caller can fall back.
async fn probe_sample_rate(ffmpeg_bin: &Path, input: &Path) -> Option<u32> {
    let ffprobe = ffmpeg_bin.with_file_name(ffprobe_name());
    let out = crate::process::command(&ffprobe)
        .args(PROBE_ARGS)
        .arg(input)
        .output()
        .await
        .ok()?;
    if !out.status.success() {
        return None;
    }
    parse_sample_rate(&String::from_utf8_lossy(&out.stdout))
}

const fn ffprobe_name() -> &'static str {
    if cfg!(windows) {
        "ffprobe.exe"
    } else {
        "ffprobe"
    }
}

/// Parse ffprobe's bare sample-rate output. Rejects 0 (which some containers
/// report for streams ffprobe couldn't inspect) so the caller falls back to a
/// sane default rather than handing ffmpeg `-ar 0`.
fn parse_sample_rate(stdout: &str) -> Option<u32> {
    let rate: u32 = stdout.trim().lines().next()?.trim().parse().ok()?;
    (rate > 0).then_some(rate)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_sample_rate_reads_bare_value() {
        assert_eq!(parse_sample_rate("44100\n"), Some(44_100));
        assert_eq!(parse_sample_rate("  48000  "), Some(48_000));
    }

    #[test]
    fn parse_sample_rate_takes_first_stream_only() {
        assert_eq!(parse_sample_rate("44100\n48000\n"), Some(44_100));
    }

    #[test]
    fn parse_sample_rate_rejects_junk_and_zero() {
        assert_eq!(parse_sample_rate(""), None);
        assert_eq!(parse_sample_rate("N/A\n"), None);
        // `-ar 0` would make ffmpeg fail; fall back instead.
        assert_eq!(parse_sample_rate("0\n"), None);
    }

    #[test]
    fn ffprobe_is_resolved_next_to_ffmpeg() {
        let ffmpeg = Path::new("/opt/tendril/bin/ffmpeg");
        let ffprobe = ffmpeg.with_file_name(ffprobe_name());
        assert_eq!(ffprobe.parent(), ffmpeg.parent());
        assert!(
            ffprobe
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("ffprobe"))
        );
    }
}
