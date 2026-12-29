//! Stem Fission separation. The Python side lives in `fission.py` and the
//! model code is vendored in `stem_fission.py`, so nothing extra is
//! pip-installed; `deps::fission` fetches the weights.

use std::path::Path;
use std::process::Stdio;
use std::sync::Arc;

use tokio::io::AsyncWriteExt;
use tokio::sync::watch;

use super::engine::StemOutput;
use crate::config::GpuBackend;
use crate::error::SplitterError;
use crate::progress::{PipelineStage, ProgressEvent};

/// The script fed to Python on stdin: the vendored model, the consistency
/// helpers, then the runner, which starts itself at the end. Stdin rather
/// than `-c` because together they're too long for a Windows command line
/// (32 KB).
const SCRIPT: &str = concat!(
    include_str!("stem_fission.py"),
    "\n",
    include_str!("consistency.py"),
    "\n",
    include_str!("fission.py"),
);

/// Folder name under the stem dir, mirroring Demucs's `<out>/<model>/<song>/`.
const OUTPUT_DIR_NAME: &str = "stem_fission";

/// The device argument for `fission.py`; "auto" is resolved in Python, which
/// can see what torch actually supports.
fn device_arg(gpu_backend: GpuBackend) -> &'static str {
    match gpu_backend {
        GpuBackend::Auto => "auto",
        GpuBackend::Mps => "mps",
        GpuBackend::Cuda => "cuda",
        GpuBackend::Cpu => "cpu",
    }
}

/// Separate `input` (the normalized mix). The stems already sum to it: the
/// script applies the mixture-consistency step itself.
///
/// Uses the same subprocess conventions as [`super::engine::separate`]:
/// stdout goes nowhere, stderr is parsed for progress, and a cancel kills the
/// whole process tree.
#[allow(clippy::too_many_arguments)]
pub async fn separate(
    input: &Path,
    output_dir: &Path,
    gpu_backend: GpuBackend,
    python_bin: &Path,
    models_dir: &Path,
    ffmpeg_bin: &Path,
    progress_tx: Option<Arc<watch::Sender<ProgressEvent>>>,
    cancel_rx: Option<watch::Receiver<bool>>,
) -> Result<StemOutput, SplitterError> {
    if !python_bin.exists() {
        return Err(SplitterError::Inference(format!(
            "Python not found at {} — install dependencies first",
            python_bin.display()
        )));
    }
    if !crate::deps::fission::installed(models_dir) {
        return Err(SplitterError::Inference(
            "Stem Fission isn't installed — install dependencies first".into(),
        ));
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
        .arg(crate::deps::fission::weights_dir(models_dir))
        .arg(&out_dir)
        .arg(device_arg(gpu_backend))
        .arg(ffmpeg_bin);
    // Lets any op Metal lacks run on the CPU instead of failing. MPS coverage
    // varies by macOS version.
    cmd.env("PYTORCH_ENABLE_MPS_FALLBACK", "1");
    cmd.stdin(Stdio::piped());
    cmd.stdout(Stdio::null());
    cmd.stderr(Stdio::piped());

    tracing::debug!(
        "Running Stem Fission: device={} input={} out={}",
        device_arg(gpu_backend),
        input.display(),
        out_dir.display()
    );

    let mut child = cmd
        .spawn()
        .map_err(|e| SplitterError::Inference(format!("failed to start Stem Fission: {e}")))?;
    let child_pid = child.id();

    // Feed the script, then close stdin so Python starts running it.
    let mut stdin = child.stdin.take().expect("stdin was piped above");
    stdin.write_all(SCRIPT.as_bytes()).await.map_err(|e| {
        SplitterError::Inference(format!("failed to send Stem Fission script: {e}"))
    })?;
    drop(stdin);

    let stderr = child.stderr.take().expect("stderr was piped above");
    let stderr_task = tokio::spawn(read_stderr(stderr, progress_tx));

    let status = if let Some(mut rx) = cancel_rx {
        tokio::select! {
            result = child.wait() => result.map_err(|e| SplitterError::Inference(format!("failed to wait on Stem Fission: {e}")))?,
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
            .map_err(|e| SplitterError::Inference(format!("failed to wait on Stem Fission: {e}")))?
    };

    let log = stderr_task.await.unwrap_or_default();
    if !status.success() {
        tracing::debug!("Stem Fission failed; full stderr:\n{log}");
        let tail: Vec<&str> = log.lines().rev().take(15).collect();
        let tail: Vec<&str> = tail.into_iter().rev().collect();
        return Err(SplitterError::Inference(format!(
            "Stem Fission exited with code {}: {}",
            status.code().unwrap_or(-1),
            tail.join("\n")
        )));
    }
    if let Some(report) = log.lines().find(|l| l.starts_with("REPORT ")) {
        tracing::info!("Stem Fission: {}", &report["REPORT ".len()..]);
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
                "Stem Fission output not found: {}",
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
    let mut lines = crate::process::lossy_lines(stderr);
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
        let e = parse_progress("PROGRESS 0.4500 Separating stems").unwrap();
        assert_eq!(e.stage, PipelineStage::Splitting);
        assert!((e.fraction - 0.45).abs() < 1e-6);
        assert_eq!(e.message, "Separating stems...");
        assert!((parse_progress("PROGRESS 1.0 done").unwrap().fraction - 0.95).abs() < 1e-6);
    }

    #[test]
    fn ignores_other_lines() {
        assert!(parse_progress("Traceback (most recent call last):").is_none());
        assert!(parse_progress("PROGRESS nan-ish oops").is_none());
        assert!(parse_progress("REPORT sum_to_mix_db=149.3").is_none());
    }

    #[test]
    fn script_runs_fission_last_and_defines_its_parts() {
        assert!(SCRIPT.contains("class Separator("));
        assert!(SCRIPT.contains("def project("));
        assert!(SCRIPT.trim_end().ends_with("fission_main()"));
        // consistency.py must not run its own main() when included here.
        assert!(!SCRIPT.contains("\nmain()\n"));
    }

    /// The parts share one namespace, so a constant defined twice would
    /// silently change the model.
    #[test]
    fn script_defines_no_constant_twice() {
        let mut seen = std::collections::HashSet::new();
        for line in SCRIPT.lines() {
            if let Some((name, _)) = line.split_once(" = ")
                && name
                    .chars()
                    .all(|c| c.is_ascii_uppercase() || c == '_' || c.is_ascii_digit())
            {
                assert!(seen.insert(name), "{name} is defined twice");
            }
        }
        assert!(seen.contains("N_FFT"));
    }
}
