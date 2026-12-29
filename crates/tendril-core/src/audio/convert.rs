use std::path::{Path, PathBuf};

use crate::config::OutputFormat;
use crate::error::AudioError;

/// Codec arguments for each output format.
///
/// The lossless formats are pinned to 16-bit. Without an explicit sample
/// format ffmpeg inherits the input's, which would silently promote outputs
/// to 24-bit whenever the source is deeper — the normalized intermediate is
/// 24-bit precisely so gain isn't requantized before separation, and that depth
/// has no business leaking into the delivered files. ffmpeg's resampler
/// applies triangular dither on the 24→16 reduction by default.
///
/// The lossy formats take no sample-format argument: their encoders pick
/// their own internal representation and bit depth is meaningless there.
pub(crate) const fn codec_args(format: OutputFormat) -> &'static [&'static str] {
    match format {
        OutputFormat::Wav => &["-c:a", "pcm_s16le"],
        OutputFormat::Flac => &[
            "-c:a",
            "flac",
            "-sample_fmt",
            "s16",
            "-compression_level",
            "0",
        ],
        OutputFormat::Mp3 => &["-c:a", "libmp3lame", "-q:a", "0"],
        OutputFormat::Aac => &["-c:a", "aac", "-b:a", "320k"],
        // Planar 16-bit is ALAC's own 16-bit input format.
        OutputFormat::Alac => &["-c:a", "alac", "-sample_fmt", "s16p"],
    }
}

/// Convert an audio file to the target format, deriving the output filename
/// from the input's stem.
pub async fn convert(
    ffmpeg_bin: &Path,
    input: &Path,
    format: OutputFormat,
    output_dir: &Path,
) -> Result<PathBuf, AudioError> {
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");

    let output_path = output_dir.join(format!("{stem}.{}", format.extension()));
    convert_to(ffmpeg_bin, input, format, &output_path).await
}

/// Convert an audio file to the target format, writing to an explicit output
/// path.
///
/// This is a straight transcode with no gain applied. Loudness is handled
/// exactly once, on the source, by [`super::normalize::normalize`] — every
/// input reaching this function is already downstream of that pass, so
/// touching gain here would re-normalize each stem in isolation and destroy
/// the mix balance.
pub async fn convert_to(
    ffmpeg_bin: &Path,
    input: &Path,
    format: OutputFormat,
    output_path: &Path,
) -> Result<PathBuf, AudioError> {
    let output = crate::process::command(ffmpeg_bin)
        .arg("-y")
        .arg("-i")
        .arg(input)
        .arg("-vn")
        .args(codec_args(format))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lossless_formats_are_pinned_to_16_bit() {
        // Without these, ffmpeg inherits the 24-bit normalized intermediate's
        // depth and silently ships 24-bit files.
        assert!(codec_args(OutputFormat::Wav).contains(&"pcm_s16le"));
        let flac = codec_args(OutputFormat::Flac);
        assert!(
            flac.contains(&"-sample_fmt") && flac.contains(&"s16"),
            "got: {flac:?}"
        );
        let alac = codec_args(OutputFormat::Alac);
        assert!(
            alac.contains(&"alac") && alac.contains(&"s16p"),
            "got: {alac:?}"
        );
    }

    #[test]
    fn lossy_formats_do_not_set_a_sample_format() {
        for format in [OutputFormat::Mp3, OutputFormat::Aac] {
            let args = codec_args(format);
            assert!(
                !args.contains(&"-sample_fmt"),
                "{format:?} encoder picks its own format, got: {args:?}"
            );
        }
    }

    #[test]
    fn no_codec_args_apply_gain() {
        // Loudness is normalize()'s job and happens exactly once, upstream.
        for format in [
            OutputFormat::Wav,
            OutputFormat::Flac,
            OutputFormat::Mp3,
            OutputFormat::Aac,
            OutputFormat::Alac,
        ] {
            for arg in codec_args(format) {
                assert!(
                    !arg.contains("loudnorm") && !arg.contains("volume"),
                    "{format:?} must not apply gain, got: {arg}"
                );
            }
        }
    }
}
