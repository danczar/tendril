//! "Hybrid HQ" separation: BS-RoFormer vocals, then htdemucs_ft's drums,
//! bass and other specialists on the exact instrumental (mix - vocals), then
//! mixture consistency. The Python side lives in `hybrid.py`; the model code
//! is vendored in `bs_roformer.py`, so nothing extra is pip-installed.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;

use sha2::{Digest, Sha256};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::watch;

use super::engine::StemOutput;
use crate::config::GpuBackend;
use crate::error::SplitterError;
use crate::progress::{PipelineStage, ProgressEvent};

/// The script fed to Python on stdin: the vendored model, the consistency
/// helpers, then the hybrid pipeline, which runs itself at the end. Stdin
/// rather than `-c` because together they're too long for a Windows command
/// line (32 KB).
const SCRIPT: &str = concat!(
    include_str!("bs_roformer.py"),
    "\n",
    include_str!("consistency.py"),
    "\n",
    include_str!("hybrid.py"),
);

/// viperx BS-RoFormer ep_317 (vocals SDR 12.98), as published in UVR's model
/// repo. The model shape it needs is built into `hybrid.py`, so its YAML
/// config isn't downloaded.
const CHECKPOINT_URL: &str = "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/model_bs_roformer_ep_317_sdr_12.9755.ckpt";
const CHECKPOINT_FILE: &str = "model_bs_roformer_ep_317_sdr_12.9755.ckpt";
const CHECKPOINT_SIZE: u64 = 639_331_213;
const CHECKPOINT_SHA256: &str = "5b84f37e8d444c8cb30c79d77f613a41c05868ff9c9ac6c7049c00aefae115aa";

/// Folder name under the stem dir, mirroring Demucs's `<out>/<model>/<song>/`.
pub const OUTPUT_DIR_NAME: &str = "hybrid_roformer";

/// Where the checkpoint lives once downloaded.
pub fn checkpoint_path(models_dir: &Path) -> PathBuf {
    models_dir.join("roformer").join(CHECKPOINT_FILE)
}

/// The in-progress download, renamed into place only after it verifies.
pub fn partial_checkpoint_path(models_dir: &Path) -> PathBuf {
    models_dir
        .join("roformer")
        .join(format!("{CHECKPOINT_FILE}.tmp"))
}

/// Make sure the BS-RoFormer checkpoint is in `models_dir`, downloading it on
/// first use. The download streams into a `.tmp` file, is checked against
/// the pinned size and SHA-256, and only then renamed into place, so a
/// cancelled or corrupt download never looks like a usable model. A file
/// already in place is trusted if its size matches (hashing 610 MB on every
/// run would cost a couple of seconds).
pub async fn ensure_checkpoint(
    models_dir: &Path,
    progress: impl Fn(f32, String),
) -> Result<PathBuf, SplitterError> {
    let path = checkpoint_path(models_dir);
    if let Ok(meta) = tokio::fs::metadata(&path).await {
        if meta.len() == CHECKPOINT_SIZE {
            return Ok(path);
        }
        tracing::warn!(
            "BS-RoFormer checkpoint has the wrong size ({} bytes); downloading again",
            meta.len()
        );
    }

    let dir = path.parent().expect("checkpoint path has a parent");
    tokio::fs::create_dir_all(dir)
        .await
        .map_err(|e| download_error(format!("can't create {}: {e}", dir.display())))?;
    let partial = partial_checkpoint_path(models_dir);

    // No overall timeout (the shared client caps whole requests at 15 s,
    // far too short for 610 MB); fail only if the connection stalls.
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .read_timeout(Duration::from_secs(30))
        .build()
        .map_err(|e| download_error(e.to_string()))?;

    tracing::info!("Downloading BS-RoFormer checkpoint from {CHECKPOINT_URL}");
    let resp = client
        .get(CHECKPOINT_URL)
        .send()
        .await
        .and_then(|r| r.error_for_status())
        .map_err(|e| download_error(e.to_string()))?;

    let total_mb = CHECKPOINT_SIZE / (1024 * 1024);
    let mut file = tokio::fs::File::create(&partial)
        .await
        .map_err(|e| download_error(format!("can't write {}: {e}", partial.display())))?;
    let mut hasher = Sha256::new();
    let mut done: u64 = 0;
    let mut last_mb = u64::MAX;

    use futures::StreamExt;
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| download_error(e.to_string()))?;
        hasher.update(&chunk);
        file.write_all(&chunk)
            .await
            .map_err(|e| download_error(e.to_string()))?;
        done += chunk.len() as u64;
        let mb = done / (1024 * 1024);
        if mb != last_mb {
            last_mb = mb;
            progress(
                (done as f32 / CHECKPOINT_SIZE as f32).min(1.0),
                format!("Downloading vocal model ({mb}/{total_mb} MB)..."),
            );
        }
    }
    file.flush()
        .await
        .map_err(|e| download_error(e.to_string()))?;
    drop(file);

    let digest = hex(&hasher.finalize());
    if done != CHECKPOINT_SIZE || digest != CHECKPOINT_SHA256 {
        let _ = tokio::fs::remove_file(&partial).await;
        return Err(download_error(format!(
            "checksum mismatch ({done} bytes, sha256 {digest})"
        )));
    }
    tokio::fs::rename(&partial, &path)
        .await
        .map_err(|e| download_error(e.to_string()))?;
    tracing::info!("BS-RoFormer checkpoint saved to {}", path.display());
    Ok(path)
}

fn download_error(message: String) -> SplitterError {
    SplitterError::Inference(format!(
        "couldn't download the BS-RoFormer vocal model: {message}"
    ))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// The device argument for `hybrid.py`; "auto" is resolved in Python, which
/// can see what torch actually supports.
fn device_arg(gpu_backend: GpuBackend) -> &'static str {
    match gpu_backend {
        GpuBackend::Auto => "auto",
        GpuBackend::Mps => "mps",
        GpuBackend::Cuda => "cuda",
        GpuBackend::Cpu => "cpu",
    }
}

/// Run the hybrid separation on `input` (the normalized mix).
///
/// Uses the same subprocess conventions as [`super::engine::separate`]:
/// `TORCH_HOME` points at `models_dir` (where htdemucs_ft is cached), the
/// managed ffmpeg is on `PATH`, stdout goes nowhere, stderr is parsed for
/// progress, and a cancel kills the whole process tree.
#[allow(clippy::too_many_arguments)]
pub async fn separate(
    input: &Path,
    output_dir: &Path,
    checkpoint: &Path,
    gpu_backend: GpuBackend,
    python_bin: &Path,
    models_dir: &Path,
    bin_dir: &Path,
    progress_tx: Option<Arc<watch::Sender<ProgressEvent>>>,
    cancel_rx: Option<watch::Receiver<bool>>,
) -> Result<StemOutput, SplitterError> {
    if !python_bin.exists() {
        return Err(SplitterError::Inference(format!(
            "Python not found at {} — install dependencies first",
            python_bin.display()
        )));
    }

    let input_stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown");
    let out_dir = output_dir.join(OUTPUT_DIR_NAME).join(input_stem);
    tokio::fs::create_dir_all(&out_dir)
        .await
        .map_err(|e| SplitterError::Inference(format!("failed to create output dir: {e}")))?;

    let mut cmd = crate::process::command(python_bin);
    cmd.arg("-")
        .arg(input)
        .arg(checkpoint)
        .arg(&out_dir)
        .arg(device_arg(gpu_backend));
    cmd.env("TORCH_HOME", models_dir);
    // Lets any op Metal lacks run on the CPU instead of failing. None did in
    // testing on torch 2.7.1, but MPS coverage varies by macOS version.
    cmd.env("PYTORCH_ENABLE_MPS_FALLBACK", "1");
    if bin_dir.exists() {
        let mut path = std::ffi::OsString::from(bin_dir);
        if let Some(existing) = std::env::var_os("PATH") {
            path.push(if cfg!(windows) { ";" } else { ":" });
            path.push(existing);
        }
        cmd.env("PATH", path);
    }
    cmd.stdin(Stdio::piped());
    cmd.stdout(Stdio::null());
    cmd.stderr(Stdio::piped());

    tracing::debug!(
        "Running hybrid split: device={} input={} out={}",
        device_arg(gpu_backend),
        input.display(),
        out_dir.display()
    );

    let mut child = cmd
        .spawn()
        .map_err(|e| SplitterError::Inference(format!("failed to start hybrid split: {e}")))?;
    let child_pid = child.id();

    // Feed the script, then close stdin so Python starts running it.
    let mut stdin = child.stdin.take().expect("stdin was piped above");
    stdin
        .write_all(SCRIPT.as_bytes())
        .await
        .map_err(|e| SplitterError::Inference(format!("failed to send hybrid script: {e}")))?;
    drop(stdin);

    let stderr = child.stderr.take().expect("stderr was piped above");
    let stderr_task = tokio::spawn(read_stderr(stderr, progress_tx));

    let status = if let Some(mut rx) = cancel_rx {
        tokio::select! {
            result = child.wait() => result.map_err(|e| SplitterError::Inference(format!("failed to wait on hybrid split: {e}")))?,
            _ = async {
                while !*rx.borrow() {
                    if rx.changed().await.is_err() { break; }
                }
            } => {
                super::engine::kill_process_tree(&mut child, child_pid).await;
                let _ = child.wait().await;
                let _ = stderr_task.await;
                return Err(SplitterError::Cancelled);
            }
        }
    } else {
        child
            .wait()
            .await
            .map_err(|e| SplitterError::Inference(format!("failed to wait on hybrid split: {e}")))?
    };

    let log = stderr_task.await.unwrap_or_default();
    if !status.success() {
        tracing::debug!("hybrid split failed; full stderr:\n{log}");
        let tail: Vec<&str> = log.lines().rev().take(15).collect();
        let tail: Vec<&str> = tail.into_iter().rev().collect();
        return Err(SplitterError::Inference(format!(
            "hybrid split exited with code {}: {}",
            status.code().unwrap_or(-1),
            tail.join("\n")
        )));
    }
    if let Some(report) = log.lines().find(|l| l.starts_with("REPORT ")) {
        tracing::info!("hybrid split: {}", &report["REPORT ".len()..]);
    }

    let stems = StemOutput {
        vocals: out_dir.join("vocals.wav"),
        drums: out_dir.join("drums.wav"),
        bass: out_dir.join("bass.wav"),
        other: out_dir.join("other.wav"),
    };
    for path in [&stems.vocals, &stems.drums, &stems.bass, &stems.other] {
        if !path.exists() {
            return Err(SplitterError::Inference(format!(
                "hybrid split output not found: {}",
                path.display()
            )));
        }
    }
    Ok(stems)
}

/// Forward `PROGRESS` lines as progress events; keep everything else (minus
/// progress) for error messages and the debug log.
async fn read_stderr(
    stderr: tokio::process::ChildStderr,
    progress_tx: Option<Arc<watch::Sender<ProgressEvent>>>,
) -> String {
    let mut log = String::new();
    let mut lines = BufReader::new(stderr).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        match parse_progress(&line) {
            Some(event) => {
                if let Some(tx) = &progress_tx {
                    let _ = tx.send(event);
                }
            }
            None => {
                log.push_str(&line);
                log.push('\n');
            }
        }
    }
    log
}

/// `PROGRESS <0..1> <message>` → a Splitting event. Capped at 0.95, like the
/// Demucs parser, so the bar doesn't sit full while files are written.
fn parse_progress(line: &str) -> Option<ProgressEvent> {
    let rest = line.strip_prefix("PROGRESS ")?;
    let (fraction, message) = rest.split_once(' ').unwrap_or((rest, ""));
    let fraction: f32 = fraction.parse().ok()?;
    Some(ProgressEvent {
        stage: PipelineStage::Splitting,
        fraction: fraction.clamp(0.0, 0.95),
        message: format!("{message}..."),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_progress_lines() {
        let e = parse_progress("PROGRESS 0.4500 Separating drums (Demucs 1/3)").unwrap();
        assert_eq!(e.stage, PipelineStage::Splitting);
        assert!((e.fraction - 0.45).abs() < 1e-6);
        assert_eq!(e.message, "Separating drums (Demucs 1/3)...");
        assert!((parse_progress("PROGRESS 1.0 done").unwrap().fraction - 0.95).abs() < 1e-6);
    }

    #[test]
    fn ignores_other_lines() {
        assert!(parse_progress("Traceback (most recent call last):").is_none());
        assert!(parse_progress("PROGRESS nan-ish oops").is_none());
        assert!(parse_progress("REPORT sum_to_mix_db=149.3").is_none());
    }

    #[test]
    fn script_runs_hybrid_last_and_defines_its_parts() {
        assert!(SCRIPT.contains("class BSRoformer"));
        assert!(SCRIPT.contains("def project("));
        assert!(SCRIPT.trim_end().ends_with("hybrid_main()"));
        // consistency.py must not run its own main() when included here.
        assert!(!SCRIPT.contains("\nmain()\n"));
    }

    #[test]
    fn checkpoint_paths_live_under_models_dir() {
        let m = Path::new("/models");
        assert_eq!(
            checkpoint_path(m),
            Path::new("/models/roformer/model_bs_roformer_ep_317_sdr_12.9755.ckpt")
        );
        assert!(
            partial_checkpoint_path(m)
                .to_string_lossy()
                .ends_with(".ckpt.tmp")
        );
    }

    #[test]
    fn hex_encodes_lowercase() {
        assert_eq!(hex(&[0x00, 0xab, 0xff]), "00abff");
    }
}
