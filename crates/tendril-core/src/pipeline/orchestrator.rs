use std::path::Path;
use std::sync::Arc;

use futures::future::try_join_all;
use tokio::sync::watch;

use crate::config::{GpuBackend, OutputFormat};
use crate::error::{PipelineError, SplitterError};
use crate::pipeline::job::JobSource;
use crate::progress::{PipelineStage, ProgressEvent};

/// All paths and config the pipeline needs to run a job.
pub struct PipelineContext {
    pub ytdlp_bin: std::path::PathBuf,
    pub ffmpeg_bin: std::path::PathBuf,
    pub python_bin: std::path::PathBuf,
    pub models_dir: std::path::PathBuf,
    pub cache_dir: std::path::PathBuf,
    pub output_dir: std::path::PathBuf,
    pub output_format: OutputFormat,
    pub gpu_backend: GpuBackend,
    pub model_name: String,
    pub preserve_full_mix: bool,
    pub create_instrumental: bool,
    pub target_lufs: f32,
}

/// Run the full processing pipeline for a single job:
/// download → normalize → split → convert → mix.
///
/// Loudness normalization happens once, on the source, before splitting.
/// Demucs then separates the *normalized* mix, so the stems inherit that
/// single gain adjustment and every output — full mix, stems, instrumental —
/// stays on one consistent level with the original balance intact.
pub async fn run(
    ctx: &PipelineContext,
    source: JobSource,
    progress_tx: Arc<watch::Sender<ProgressEvent>>,
    cancel_rx: watch::Receiver<bool>,
) -> Result<(), PipelineError> {
    // Temp artifacts are tracked as they're created and swept afterwards on
    // every exit path — success, failure, or cancellation. Doing the cleanup
    // inline at the end of `run_inner` would skip it on the `?` paths and
    // leave multi-hundred-MB downloads and stem WAVs in the cache dir.
    let mut temps = TempArtifacts::default();
    let result = run_inner(ctx, &source, progress_tx, cancel_rx, &mut temps).await;
    cleanup_temp_files(&temps).await;
    result
}

/// Cache-dir intermediates created by a single run, tracked so they can be
/// removed regardless of how the run ends.
///
/// Each field is populated only once the file actually exists, and only for
/// files we own — a `LocalFile` job's source belongs to the user and is never
/// recorded here.
#[derive(Default)]
struct TempArtifacts {
    download: Option<std::path::PathBuf>,
    normalized: Option<std::path::PathBuf>,
    stem_dir: Option<std::path::PathBuf>,
}

async fn run_inner(
    ctx: &PipelineContext,
    source: &JobSource,
    progress_tx: Arc<watch::Sender<ProgressEvent>>,
    cancel_rx: watch::Receiver<bool>,
    temps: &mut TempArtifacts,
) -> Result<(), PipelineError> {
    let send = |stage, fraction, message: &str| {
        let _ = progress_tx.send(ProgressEvent {
            stage,
            fraction,
            message: message.to_string(),
        });
    };

    // ── Stage 1: Download (YouTube only) ──
    let audio_path = match source {
        JobSource::Youtube { video_id, title } => {
            send(
                PipelineStage::Downloading,
                0.0,
                &format!("Downloading {title}..."),
            );

            let download_dir = ctx.cache_dir.join("downloads");
            let ffmpeg_dir = ctx
                .ffmpeg_bin
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf();

            let path = crate::youtube::download::download_audio(
                &ctx.ytdlp_bin,
                &ffmpeg_dir,
                video_id,
                &download_dir,
            )
            .await
            .map_err(|e| PipelineError::StageFailed {
                stage: "download".into(),
                message: e.to_string(),
            })?;

            // Recorded before the cancel check so a cancel landing right after
            // the download still sweeps the file.
            temps.download = Some(path.clone());

            check_cancelled(&cancel_rx)?;
            send(PipelineStage::Downloading, 1.0, "Download complete");
            path
        }
        // The user's own file — never recorded as a temp artifact.
        JobSource::LocalFile { path } => path.clone(),
    };

    // Build the final output dir up front so we can write the full mix
    // before the (long) splitting stage runs.
    let song_name =
        crate::pipeline::job::output_folder_name(source.display_name(), source.video_id());
    let final_dir = ctx.output_dir.join(&song_name);
    tokio::fs::create_dir_all(&final_dir)
        .await
        .map_err(|e| PipelineError::StageFailed {
            stage: "convert".into(),
            message: e.to_string(),
        })?;

    let ext = ctx.output_format.extension();

    let source_stem = audio_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown");

    // ── Stage 2: Normalize loudness ──
    // The single point where gain is applied. Everything after this — the
    // preserved full mix, the stems Demucs separates, the instrumental sum —
    // inherits this one adjustment, so their relative balance is untouched.
    // Reported as Converting rather than Downloading — local-file jobs never
    // download, and this stage is a transcode either way.
    send(PipelineStage::Converting, 0.0, "Normalizing loudness...");

    let normalized_dir = ctx.cache_dir.join("normalized");
    tokio::fs::create_dir_all(&normalized_dir)
        .await
        .map_err(|e| PipelineError::StageFailed {
            stage: "normalize".into(),
            message: e.to_string(),
        })?;

    // Same file stem as the source so Demucs's `<output>/<model>/<stem>/`
    // layout — and therefore `stem_dir` below — is unaffected.
    let normalized_path = normalized_dir.join(format!("{source_stem}.flac"));
    // Recorded before the call, not after: a normalize that fails or is killed
    // partway still leaves a partial FLAC behind.
    temps.normalized = Some(normalized_path.clone());
    crate::audio::normalize::normalize(
        &ctx.ffmpeg_bin,
        &audio_path,
        &normalized_path,
        ctx.target_lufs,
    )
    .await
    .map_err(|e| PipelineError::StageFailed {
        stage: "normalize".into(),
        message: e.to_string(),
    })?;

    check_cancelled(&cancel_rx)?;

    // ── Preserve full mix (optional) ──
    // Written before the (long) splitting stage so the user has a usable
    // artifact even if a later stage fails or is cancelled. Source is the
    // normalized lossless intermediate, so this is a clean reencode.
    if ctx.preserve_full_mix {
        send(PipelineStage::Converting, 0.5, "Saving full mix...");

        let full_mix_path = final_dir.join(format!("full_mix.{ext}"));
        crate::audio::convert::convert_to(
            &ctx.ffmpeg_bin,
            &normalized_path,
            ctx.output_format,
            &full_mix_path,
        )
        .await
        .map_err(|e| PipelineError::StageFailed {
            stage: "convert".into(),
            message: e.to_string(),
        })?;

        check_cancelled(&cancel_rx)?;
    }

    // ── Stage 3: Split stems ──
    send(PipelineStage::Splitting, 0.0, "Separating stems...");

    let stem_dir = ctx.cache_dir.join("stems").join(source_stem);
    // Likewise recorded up front — a cancelled or failed demucs run leaves
    // partially written stem WAVs in here.
    temps.stem_dir = Some(stem_dir.clone());

    let bin_dir = ctx
        .ffmpeg_bin
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();

    let stems = crate::splitter::engine::separate(
        &normalized_path,
        &stem_dir,
        &ctx.model_name,
        ctx.gpu_backend,
        &ctx.python_bin,
        &ctx.models_dir,
        &bin_dir,
        Some(progress_tx.clone()),
        Some(cancel_rx.clone()),
    )
    .await
    .map_err(|e| match e {
        SplitterError::Cancelled => PipelineError::Cancelled,
        other => PipelineError::StageFailed {
            stage: "split".into(),
            message: other.to_string(),
        },
    })?;

    check_cancelled(&cancel_rx)?;

    // ── Stage 4: Convert stems to output format ──
    send(
        PipelineStage::Converting,
        0.0,
        "Converting to output format...",
    );

    let stem_paths = [&stems.vocals, &stems.drums, &stems.bass, &stems.other];

    // Each ffmpeg invocation is single-threaded for typical stem codecs, so
    // run all 4 concurrently (~10s saved per job on multi-core machines).
    // Progress is reported once at start and once after the batch completes
    // rather than per-stem, since per-stem completion ordering with parallel
    // futures isn't worth the extra plumbing for a few-second operation.
    send(PipelineStage::Converting, 0.0, "Converting 4 stems...");

    let convert_futs = stem_paths.iter().map(|stem_path| {
        crate::audio::convert::convert(&ctx.ffmpeg_bin, stem_path, ctx.output_format, &final_dir)
    });

    try_join_all(convert_futs)
        .await
        .map_err(|e| PipelineError::StageFailed {
            stage: "convert".into(),
            message: e.to_string(),
        })?;

    // Cancellation is checked once after the batch completes; a cancel signal
    // arriving mid-batch lets the in-flight ffmpegs run a few extra seconds
    // before we honor it. Acceptable tradeoff for the simpler control flow.
    check_cancelled(&cancel_rx)?;

    send(PipelineStage::Converting, 1.0, "Converted 4/4");

    // ── Stage 5: Create instrumental mix (optional) ──
    if ctx.create_instrumental {
        send(PipelineStage::Mixing, 0.0, "Creating instrumental mix...");

        let instrumental_path = final_dir.join(format!("instrumental.{ext}"));

        crate::audio::mix::create_instrumental(
            &ctx.ffmpeg_bin,
            &stems.drums,
            &stems.bass,
            &stems.other,
            &instrumental_path,
            ctx.output_format,
        )
        .await
        .map_err(|e| PipelineError::StageFailed {
            stage: "mix".into(),
            message: e.to_string(),
        })?;
    }

    // ── Done ──
    send(PipelineStage::Complete, 1.0, "Done!");

    Ok(())
}

/// Check if the job has been cancelled.
fn check_cancelled(cancel_rx: &watch::Receiver<bool>) -> Result<(), PipelineError> {
    if *cancel_rx.borrow() {
        return Err(PipelineError::Cancelled);
    }
    Ok(())
}

/// Remove every cache-dir intermediate the run created.
///
/// Runs on success, failure, and cancellation alike, so a job that dies at the
/// splitting stage doesn't strand a lossless download plus a normalized copy
/// of it in the cache. Only paths recorded in `TempArtifacts` are touched, so
/// a local-file job's source is never at risk.
///
/// Every removal is best-effort: a partial run may not have created the file
/// at all, and a still-dying subprocess can briefly hold a handle on Windows.
/// Nothing here should turn a cleanup miss into a job failure, so misses are
/// logged at debug and real errors at warn.
async fn cleanup_temp_files(temps: &TempArtifacts) {
    for (label, path) in [
        ("download", &temps.download),
        ("normalized mix", &temps.normalized),
    ] {
        let Some(path) = path else { continue };
        match tokio::fs::remove_file(path).await {
            Ok(()) => tracing::debug!("Cleaned up {label} {}", path.display()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                tracing::debug!("No {label} to clean up at {}", path.display());
            }
            Err(e) => tracing::warn!("Failed to clean up {label} {}: {e}", path.display()),
        }
    }

    if let Some(stem_dir) = &temps.stem_dir
        && stem_dir.exists()
        && let Err(e) = tokio::fs::remove_dir_all(stem_dir).await
    {
        tracing::warn!("Failed to clean up stems {}: {e}", stem_dir.display());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn fresh_test_dir(label: &str) -> std::path::PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let dir = std::env::temp_dir().join(format!("tendril-cleanup-test-{label}-{pid}-{n}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test dir");
        dir
    }

    #[tokio::test]
    async fn cleanup_removes_every_recorded_artifact() {
        let dir = fresh_test_dir("all");
        let download = dir.join("video.flac");
        let normalized = dir.join("video-normalized.flac");
        let stem_dir = dir.join("stems");
        std::fs::write(&download, b"x").unwrap();
        std::fs::write(&normalized, b"x").unwrap();
        std::fs::create_dir_all(stem_dir.join("htdemucs/video")).unwrap();
        std::fs::write(stem_dir.join("htdemucs/video/bass.wav"), b"x").unwrap();

        cleanup_temp_files(&TempArtifacts {
            download: Some(download.clone()),
            normalized: Some(normalized.clone()),
            stem_dir: Some(stem_dir.clone()),
        })
        .await;

        assert!(!download.exists(), "download should be swept");
        assert!(!normalized.exists(), "normalized mix should be swept");
        assert!(!stem_dir.exists(), "stem dir should be swept recursively");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A local-file job never records its source, so cleanup must not touch
    /// the user's own file even though the run created a normalized copy.
    #[tokio::test]
    async fn cleanup_never_touches_an_unrecorded_source() {
        let dir = fresh_test_dir("local");
        let users_file = dir.join("my-song.flac");
        let normalized = dir.join("normalized.flac");
        std::fs::write(&users_file, b"x").unwrap();
        std::fs::write(&normalized, b"x").unwrap();

        cleanup_temp_files(&TempArtifacts {
            download: None,
            normalized: Some(normalized.clone()),
            stem_dir: None,
        })
        .await;

        assert!(
            users_file.exists(),
            "user's local file must survive cleanup"
        );
        assert!(!normalized.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A run that died before creating anything records paths that were never
    /// written. Cleanup must absorb that rather than panicking.
    #[tokio::test]
    async fn cleanup_tolerates_missing_files() {
        let dir = fresh_test_dir("missing");
        cleanup_temp_files(&TempArtifacts {
            download: Some(dir.join("never-written.flac")),
            normalized: Some(dir.join("never-written-2.flac")),
            stem_dir: Some(dir.join("no-such-dir")),
        })
        .await;
        cleanup_temp_files(&TempArtifacts::default()).await;
        let _ = std::fs::remove_dir_all(&dir);
    }
}
