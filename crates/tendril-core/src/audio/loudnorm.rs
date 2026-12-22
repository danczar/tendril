use serde::Deserialize;

/// Highest true peak the gain may push a song to, in dBTP. Leaves headroom
/// for lossy encoders, which overshoot.
const MAX_TRUE_PEAK: f32 = -1.5;

/// Loudness values from ffmpeg's `loudnorm` filter in measure mode
/// (`print_format=json`). Only its EBU R128 meter is used; the gain is ours
/// (see [`gain_db`]).
///
/// loudnorm emits numeric fields as JSON *strings* (`"input_i" : "-9.45"`),
/// so each field uses a `parse_f32_str` deserializer.
#[derive(Debug, Clone, Deserialize)]
pub struct LoudnormMeasurement {
    /// Integrated loudness, LUFS.
    #[serde(deserialize_with = "parse_f32_str")]
    pub input_i: f32,
    /// True peak, dBTP.
    #[serde(deserialize_with = "parse_f32_str")]
    pub input_tp: f32,
}

fn parse_f32_str<'de, D: serde::Deserializer<'de>>(d: D) -> Result<f32, D::Error> {
    let s = String::deserialize(d)?;
    s.parse().map_err(serde::de::Error::custom)
}

/// Measures the input and prints a JSON summary to stderr. The filter's
/// output is discarded (via `-f null -` at the caller).
pub fn measure_filter(target_lufs: f32) -> String {
    format!("loudnorm=I={target_lufs}:LRA=11:TP={MAX_TRUE_PEAK}:print_format=json")
}

/// The one gain, in dB, that brings a song to `target_lufs`, or as close as
/// its peaks allow.
///
/// loudnorm's own second pass is not used to apply it: even with
/// `linear=true` it silently switches to dynamic, moment-by-moment gain when
/// the peaks would pass its ceiling (or the loudness range is wide), which
/// changes the song's dynamics. A song without the headroom lands a little
/// under the target instead.
pub fn gain_db(target_lufs: f32, m: &LoudnormMeasurement) -> f32 {
    (target_lufs - m.input_i).min(MAX_TRUE_PEAK - m.input_tp)
}

/// ffmpeg filter applying a fixed gain.
pub fn gain_filter(gain_db: f32) -> String {
    format!("volume={gain_db:.2}dB:precision=double")
}

/// Extract the loudnorm JSON object from ffmpeg stderr.
///
/// loudnorm prints one JSON block near the end of stderr (after all
/// progress logging). We scan from the back for the last `{ ... }` pair,
/// which is reliable because the JSON has no nested objects.
///
/// Returns `None` if a measurement is non-finite: silent input measures as
/// `-inf`, which `f32` parses happily but no gain can fix.
pub fn parse_measurement(stderr: &str) -> Option<LoudnormMeasurement> {
    let start = stderr.rfind('{')?;
    let end = stderr.rfind('}')?;
    if end <= start {
        return None;
    }
    let m: LoudnormMeasurement = serde_json::from_str(&stderr[start..=end]).ok()?;
    (m.input_i.is_finite() && m.input_tp.is_finite()).then_some(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measure_filter_requests_json_output() {
        let f = measure_filter(-14.0);
        assert!(f.contains("print_format=json"), "got: {f}");
    }

    #[test]
    fn gain_reaches_the_target_unless_peaks_run_out_of_room() {
        let m = |input_i, input_tp| LoudnormMeasurement { input_i, input_tp };
        // Loud master: turned down to the target.
        assert!((gain_db(-14.0, &m(-9.0, 0.2)) - -5.0).abs() < 1e-4);
        // Quiet with headroom: turned up to the target.
        assert!((gain_db(-14.0, &m(-20.0, -10.0)) - 6.0).abs() < 1e-4);
        // Quiet with loud peaks: stops at the peak ceiling.
        assert!((gain_db(-14.0, &m(-20.0, -3.0)) - 1.5).abs() < 1e-4);
        // Near the target but peaking over the ceiling: turned down.
        assert!((gain_db(-14.0, &m(-14.2, 0.25)) - -1.75).abs() < 1e-4);
    }

    #[test]
    fn gain_filter_is_a_plain_volume_change() {
        assert_eq!(gain_filter(-3.256), "volume=-3.26dB:precision=double");
    }

    /// Realistic loudnorm stderr blob with the JSON at the end (matches
    /// ffmpeg 7.x output format).
    const SAMPLE_STDERR: &str = r#"
ffmpeg version 7.1.1 Copyright (c) 2000-2025 the FFmpeg developers
[Parsed_loudnorm_0 @ 0x600003204000] Stream level: -9.45 LUFS
size=N/A time=00:03:42.10 bitrate=N/A speed= 18x
[Parsed_loudnorm_0 @ 0x600003204000]
{
	"input_i" : "-9.45",
	"input_tp" : "-2.28",
	"input_lra" : "9.10",
	"input_thresh" : "-19.80",
	"output_i" : "-14.65",
	"output_tp" : "-2.96",
	"output_lra" : "8.20",
	"output_thresh" : "-25.04",
	"normalization_type" : "dynamic",
	"target_offset" : "0.65"
}
"#;

    #[test]
    fn parse_measurement_extracts_loudness_and_peak() {
        let m = parse_measurement(SAMPLE_STDERR).expect("parse");
        assert!((m.input_i - -9.45).abs() < 1e-4);
        assert!((m.input_tp - -2.28).abs() < 1e-4);
    }

    #[test]
    fn parse_measurement_returns_none_when_no_json() {
        assert!(parse_measurement("").is_none());
        assert!(parse_measurement("ffmpeg version 7.1.1 nothing else").is_none());
        // braces in the wrong order still rejected
        assert!(parse_measurement("} prefix garbage {").is_none());
    }

    #[test]
    fn parse_measurement_returns_none_on_inf_values() {
        // Silent audio measures as "-inf". The caller leaves the level alone.
        let stderr_inf = r#"
[Parsed_loudnorm_0 @ 0x1]
{
	"input_i" : "-inf",
	"input_tp" : "-inf",
	"input_lra" : "0.00",
	"input_thresh" : "-inf",
	"output_i" : "-inf",
	"target_offset" : "0.00"
}
"#;
        assert!(parse_measurement(stderr_inf).is_none());
    }
}
