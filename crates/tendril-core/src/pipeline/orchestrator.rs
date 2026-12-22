use std::path::Path;
use std::sync::Arc;

use futures::future::try_join_all;
use tokio::sync::watch;

use crate::config::{GpuBackend, ModelVariant, OutputFormat};
use crate::error::{PipelineError, SplitterError};
use crate::pipeline::job::JobSource;
use crate::progress::{PipelineStage, ProgressEvent};

/// All paths and config the pipeline needs to run a job.
pub struct PipelineContext {
    pub ytdlp_bin: std::path::PathBuf,
    pub deno_bin: std::path::PathBuf,
    pub ffmpeg_bin: std::path::PathBuf,
    pub python_bin: std::path::PathBuf,
    pub models_dir: std::path::PathBuf,
    pub cache_dir: std::path::PathBuf,
    pub output_dir: std::path::PathBuf,
    /// Index of which local file each output folder came from; see
    /// [`crate::pipeline::output_folder`].
    pub local_outputs: std::path::PathBuf,
    pub output_format: OutputFormat,
    pub gpu_backend: GpuBackend,
    pub model_variant: ModelVariant,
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
    if result.is_err() {
        remove_empty_output_dir(&temps).await;
    }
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
    /// Download dir plus the `"{video_id}."` file-name prefix. yt-dlp writes
    /// the source (`.webm`, `.m4a`, `.part`, …) and the extracted FLAC under
    /// that prefix, so a failed or cancelled download is swept by prefix
    /// rather than by the single final path.
    download: Option<(std::path::PathBuf, String)>,
    normalized: Option<std::path::PathBuf>,
    stem_dir: Option<std::path::PathBuf>,
    /// A half-downloaded BS-RoFormer checkpoint (`.ckpt.tmp`). Only ever
    /// removed: a finished download has already been renamed into place.
    partial_model: Option<std::path::PathBuf>,
    /// The song's output folder, recorded only when this run created it. On
    /// failure it is removed if still empty, so an empty folder never makes a
    /// song look already processed.
    created_output_dir: Option<std::path::PathBuf>,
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

            // Recorded before the call: a failed or cancelled yt-dlp leaves
            // partial files behind too.
            temps.download = Some((download_dir.clone(), format!("{video_id}.")));

            let path = cancellable(
                &cancel_rx,
                crate::youtube::download::download_audio(
                    &ctx.ytdlp_bin,
                    &ctx.deno_bin,
                    &ffmpeg_dir,
                    video_id,
                    &download_dir,
                ),
            )
            .await?
            .map_err(|e| PipelineError::StageFailed {
                stage: "download".into(),
                message: e.to_string(),
            })?;
            send(PipelineStage::Downloading, 1.0, "Download complete");
            path
        }
        // The user's own file — never recorded as a temp artifact.
        JobSource::LocalFile { path } => path.clone(),
    };

    // Build the final output dir up front so we can write the full mix
    // before the (long) splitting stage runs.
    let final_dir =
        crate::pipeline::output_folder::claim(&ctx.output_dir, source, &ctx.local_outputs);
    if !final_dir.exists() {
        temps.created_output_dir = Some(final_dir.clone());
    }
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
    cancellable(
        &cancel_rx,
        crate::audio::normalize::normalize(
            &ctx.ffmpeg_bin,
            &audio_path,
            &normalized_path,
            ctx.target_lufs,
        ),
    )
    .await?
    .map_err(|e| PipelineError::StageFailed {
        stage: "normalize".into(),
        message: e.to_string(),
    })?;

    // ── Preserve full mix (optional) ──
    // Written before the (long) splitting stage so the user has a usable
    // artifact even if a later stage fails or is cancelled. Source is the
    // normalized lossless intermediate, so this is a clean reencode.
    if ctx.preserve_full_mix {
        send(PipelineStage::Converting, 0.5, "Saving full mix...");

        let full_mix_path = final_dir.join(format!("full_mix.{ext}"));
        cancellable(
            &cancel_rx,
            crate::audio::convert::convert_to(
                &ctx.ffmpeg_bin,
                &normalized_path,
                ctx.output_format,
                &full_mix_path,
            ),
        )
        .await?
        .map_err(|e| PipelineError::StageFailed {
            stage: "convert".into(),
            message: e.to_string(),
        })?;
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

    let map_split_err = |e| match e {
        SplitterError::Cancelled => PipelineError::Cancelled,
        other => PipelineError::StageFailed {
            stage: "split".into(),
            message: other.to_string(),
        },
    };

    let stems = if ctx.model_variant == ModelVariant::HybridRoformer {
        // First use downloads the 610 MB vocal model into models_dir.
        temps.partial_model = Some(crate::splitter::hybrid::partial_checkpoint_path(
            &ctx.models_dir,
        ));
        let checkpoint = cancellable(
            &cancel_rx,
            crate::splitter::hybrid::ensure_checkpoint(&ctx.models_dir, |fraction, message| {
                send(PipelineStage::Splitting, fraction, &message)
            }),
        )
        .await?
        .map_err(map_split_err)?;

        // No separate consistency pass: hybrid.py already projects drums,
        // bass and other onto mix - vocals, so all four sum to the mix.
        crate::splitter::hybrid::separate(
            &normalized_path,
            &stem_dir,
            &checkpoint,
            ctx.gpu_backend,
            &ctx.python_bin,
            &ctx.models_dir,
            &bin_dir,
            Some(progress_tx.clone()),
            Some(cancel_rx.clone()),
        )
        .await
        .map_err(map_split_err)?
    } else {
        let stems = crate::splitter::engine::separate(
            &normalized_path,
            &stem_dir,
            ctx.model_variant.model_name(),
            ctx.gpu_backend,
            &ctx.python_bin,
            &ctx.models_dir,
            &bin_dir,
            Some(progress_tx.clone()),
            Some(cancel_rx.clone()),
        )
        .await
        .map_err(map_split_err)?;

        check_cancelled(&cancel_rx)?;

        // ── Stage 3b: Mixture consistency ──
        // Make the stems sum back to the mix Demucs separated, so the
        // instrumental (drums + bass + other) is exactly the mix minus
        // vocals. Best-effort: if it fails, the raw Demucs stems are still
        // good output.
        send(
            PipelineStage::Splitting,
            0.97,
            "Matching stems to the mix...",
        );
        match cancellable(
            &cancel_rx,
            crate::splitter::consistency::project(
                &ctx.python_bin,
                &bin_dir,
                &normalized_path,
                &stems,
            ),
        )
        .await?
        {
            Ok(report) => tracing::info!(
                "mixture consistency: stems→mix SDR {:.1} dB → {:.1} dB",
                report.sdr_before_db,
                report.sdr_after_db
            ),
            Err(e) => tracing::warn!("mixture consistency skipped: {e}"),
        }
        stems
    };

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

    cancellable(&cancel_rx, try_join_all(convert_futs))
        .await?
        .map_err(|e| PipelineError::StageFailed {
            stage: "convert".into(),
            message: e.to_string(),
        })?;

    send(PipelineStage::Converting, 1.0, "Converted 4/4");

    // ── Stage 5: Create instrumental mix (optional) ──
    if ctx.create_instrumental {
        send(PipelineStage::Mixing, 0.0, "Creating instrumental mix...");

        let instrumental_path = final_dir.join(format!("instrumental.{ext}"));

        cancellable(
            &cancel_rx,
            crate::audio::mix::create_instrumental(
                &ctx.ffmpeg_bin,
                &stems.drums,
                &stems.bass,
                &stems.other,
                &instrumental_path,
                ctx.output_format,
            ),
        )
        .await?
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

/// Run a stage until it finishes or the job is cancelled, whichever is first.
///
/// On cancel the stage future is dropped, and because every subprocess is
/// spawned with `kill_on_drop` (see `crate::process::command`), that kills
/// its ffmpeg/yt-dlp child immediately instead of letting it run to the end.
/// A dropped sender means the job was removed from the queue, which is
/// treated as a cancel too.
async fn cancellable<T>(
    cancel_rx: &watch::Receiver<bool>,
    stage: impl std::future::Future<Output = T>,
) -> Result<T, PipelineError> {
    check_cancelled(cancel_rx)?;
    let mut rx = cancel_rx.clone();
    tokio::select! {
        out = stage => Ok(out),
        _ = rx.wait_for(|cancelled| *cancelled) => Err(PipelineError::Cancelled),
    }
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
    let mut files = Vec::new();
    if let Some((dir, prefix)) = &temps.download
        && let Ok(mut entries) = tokio::fs::read_dir(dir).await
    {
        while let Ok(Some(entry)) = entries.next_entry().await {
            if entry
                .file_name()
                .to_string_lossy()
                .starts_with(prefix.as_str())
            {
                files.push(("download", entry.path()));
            }
        }
    }
    if let Some(path) = &temps.normalized {
        files.push(("normalized mix", path.clone()));
    }
    if let Some(path) = &temps.partial_model {
        files.push(("partial model download", path.clone()));
    }

    for (label, path) in files {
        match tokio::fs::remove_file(&path).await {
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

/// Remove the song's output folder after a failed or cancelled run, but only
/// if this run created it and nothing was written into it. A preserved full
/// mix written before a later failure is kept, since it's still usable.
async fn remove_empty_output_dir(temps: &TempArtifacts) {
    let Some(dir) = &temps.created_output_dir else {
        return;
    };
    // `remove_dir` refuses non-empty directories, which is exactly the guard.
    if tokio::fs::remove_dir(dir).await.is_ok() {
        tracing::debug!("Removed empty output folder {}", dir.display());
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
        let download = dir.join("vid123.flac");
        let partial = dir.join("vid123.webm.part");
        let other_job = dir.join("other.flac");
        let normalized = dir.join("video-normalized.flac");
        let stem_dir = dir.join("stems");
        std::fs::write(&download, b"x").unwrap();
        std::fs::write(&partial, b"x").unwrap();
        std::fs::write(&other_job, b"x").unwrap();
        std::fs::write(&normalized, b"x").unwrap();
        std::fs::create_dir_all(stem_dir.join("htdemucs/video")).unwrap();
        std::fs::write(stem_dir.join("htdemucs/video/bass.wav"), b"x").unwrap();
        let partial_model = dir.join("model.ckpt.tmp");
        let finished_model = dir.join("model.ckpt");
        std::fs::write(&partial_model, b"x").unwrap();
        std::fs::write(&finished_model, b"x").unwrap();

        cleanup_temp_files(&TempArtifacts {
            download: Some((dir.clone(), "vid123.".into())),
            normalized: Some(normalized.clone()),
            stem_dir: Some(stem_dir.clone()),
            partial_model: Some(partial_model.clone()),
            created_output_dir: None,
        })
        .await;

        assert!(!download.exists(), "download should be swept");
        assert!(
            !partial_model.exists(),
            "half-downloaded model should be swept"
        );
        assert!(
            finished_model.exists(),
            "a finished model must never be swept"
        );
        assert!(!partial.exists(), "partial download should be swept");
        assert!(other_job.exists(), "another job's download must survive");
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
            normalized: Some(normalized.clone()),
            ..Default::default()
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
            download: Some((dir.join("no-such-downloads"), "never-written.".into())),
            normalized: Some(dir.join("never-written-2.flac")),
            stem_dir: Some(dir.join("no-such-dir")),
            partial_model: Some(dir.join("never-written.ckpt.tmp")),
            created_output_dir: None,
        })
        .await;
        cleanup_temp_files(&TempArtifacts::default()).await;
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A failed run removes the output folder it created only while empty;
    /// a preserved full mix written before the failure keeps it alive.
    #[tokio::test]
    async fn failed_run_removes_only_an_empty_created_output_dir() {
        let dir = fresh_test_dir("outdir");
        let empty = dir.join("empty song (id1)");
        let kept = dir.join("kept song (id2)");
        std::fs::create_dir_all(&empty).unwrap();
        std::fs::create_dir_all(&kept).unwrap();
        std::fs::write(kept.join("full_mix.flac"), b"x").unwrap();

        for d in [&empty, &kept] {
            remove_empty_output_dir(&TempArtifacts {
                created_output_dir: Some(d.clone()),
                ..Default::default()
            })
            .await;
        }

        assert!(!empty.exists(), "empty output folder should be removed");
        assert!(kept.exists(), "folder with a full mix must be kept");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn cancellable_stops_a_stage_when_cancelled() {
        let (tx, rx) = watch::channel(false);
        let stage = async {
            tokio::time::sleep(std::time::Duration::from_secs(30)).await;
        };
        let cancel = async {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            let _ = tx.send(true);
        };
        let (res, ()) = tokio::join!(cancellable(&rx, stage), cancel);
        assert!(matches!(res, Err(PipelineError::Cancelled)));
    }
}
