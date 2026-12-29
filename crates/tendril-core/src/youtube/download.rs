use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use crate::error::YoutubeError;

/// How many trailing output lines to retain for diagnostics when yt-dlp fails
/// but writes its error to stdout (or nowhere obvious) instead of stderr.
const TAIL_LINES: usize = 40;

/// How many times to run yt-dlp when YouTube refuses the download.
const ATTEMPTS: u32 = 3;
/// Pause before the second attempt; the third waits twice as long.
const RETRY_DELAY: Duration = Duration::from_secs(2);

/// Download a YouTube video's audio as FLAC at 44.1 kHz using yt-dlp.
///
/// We keep a lossless copy of the decoded source so the optional preserved
/// full mix never goes through a lossy→lossy reencode, and we pin 44.1 kHz
/// to match the models' native rate so the full mix and instrumental line up.
///
/// YouTube sporadically answers a brand-new download link with 403. yt-dlp
/// treats that as final, but running it again gets a new link that works, so
/// that is what happens here. Any other failure is returned at once.
///
/// `deno_bin` is the JavaScript runtime for yt-dlp. If it isn't there, yt-dlp
/// looks for one on PATH and otherwise makes do without.
pub async fn download_audio(
    ytdlp_bin: &Path,
    deno_bin: &Path,
    ffmpeg_dir: &Path,
    video_id: &str,
    output_dir: &Path,
) -> Result<PathBuf, YoutubeError> {
    download_with_retries(
        ytdlp_bin,
        deno_bin,
        ffmpeg_dir,
        video_id,
        output_dir,
        RETRY_DELAY,
    )
    .await
}

async fn download_with_retries(
    ytdlp_bin: &Path,
    deno_bin: &Path,
    ffmpeg_dir: &Path,
    video_id: &str,
    output_dir: &Path,
    delay: Duration,
) -> Result<PathBuf, YoutubeError> {
    let mut attempt = 1;
    loop {
        match download_once(ytdlp_bin, deno_bin, ffmpeg_dir, video_id, output_dir).await {
            Err(e) if attempt < ATTEMPTS && is_refusal(&e) => {
                tracing::warn!(
                    "YouTube refused the download of {video_id} (attempt {attempt}/{ATTEMPTS}); \
                     trying again with a new link"
                );
                tokio::time::sleep(delay * attempt).await;
                attempt += 1;
            }
            result => return result,
        }
    }
}

fn is_refusal(e: &YoutubeError) -> bool {
    matches!(e, YoutubeError::Process { stderr, .. } if stderr.contains("HTTP Error 403"))
}

async fn download_once(
    ytdlp_bin: &Path,
    deno_bin: &Path,
    ffmpeg_dir: &Path,
    video_id: &str,
    output_dir: &Path,
) -> Result<PathBuf, YoutubeError> {
    std::fs::create_dir_all(output_dir).map_err(|e| YoutubeError::Download {
        url: video_id.to_string(),
        message: e.to_string(),
    })?;

    let url = format!("https://www.youtube.com/watch?v={video_id}");
    let output_path = output_dir.join(format!("{video_id}.flac"));
    let output_template = output_dir.join(format!("{video_id}.%(ext)s"));

    tracing::debug!("[yt-dlp] downloading {url}");

    let mut cmd = crate::process::command(ytdlp_bin);
    if deno_bin.exists() {
        let mut runtime = std::ffi::OsString::from("deno:");
        runtime.push(deno_bin);
        cmd.arg("--js-runtimes").arg(runtime);
    }
    let mut child = cmd
        .args([
            "-f",
            "bestaudio",
            "-x",
            "--audio-format",
            "flac",
            "--audio-quality",
            "0",
            "--postprocessor-args",
            "ffmpeg:-ar 44100",
            "--no-playlist",
            "--ffmpeg-location",
            &ffmpeg_dir.to_string_lossy(),
            "-o",
            &output_template.to_string_lossy(),
            &url,
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| YoutubeError::Download {
            url: url.clone(),
            message: e.to_string(),
        })?;

    // Stream both pipes line-by-line so yt-dlp's progress and errors show up
    // live at debug level (instead of being buffered until exit), and so the
    // pipe buffers never fill and stall the child. We keep the full stderr and
    // a tail of stdout to build a useful error message — yt-dlp writes some
    // fatal errors to stdout, so stderr alone is often empty.
    let stdout_task = child.stdout.take().map(|s| {
        tokio::spawn(async move {
            let mut tail: Vec<String> = Vec::new();
            let mut lines = crate::process::lossy_lines(s);
            while let Ok(Some(line)) = lines.next_line().await {
                tracing::debug!("[yt-dlp] {line}");
                tail.push(line);
                if tail.len() > TAIL_LINES {
                    tail.remove(0);
                }
            }
            tail
        })
    });

    let stderr_task = child.stderr.take().map(|s| {
        tokio::spawn(async move {
            let mut buf = String::new();
            let mut lines = crate::process::lossy_lines(s);
            while let Ok(Some(line)) = lines.next_line().await {
                tracing::debug!("[yt-dlp] stderr: {line}");
                buf.push_str(&line);
                buf.push('\n');
            }
            buf
        })
    });

    let status = child.wait().await.map_err(|e| YoutubeError::Download {
        url: url.clone(),
        message: e.to_string(),
    })?;

    let stdout_tail = match stdout_task {
        Some(t) => t.await.unwrap_or_default(),
        None => Vec::new(),
    };
    let stderr_buf = match stderr_task {
        Some(t) => t.await.unwrap_or_default(),
        None => String::new(),
    };

    if !status.success() {
        // Prefer stderr, but fall back to the stdout tail when yt-dlp logged
        // its error there — otherwise the user sees an exit code and nothing else.
        let detail = if stderr_buf.trim().is_empty() {
            stdout_tail.join("\n")
        } else {
            stderr_buf
        };
        return Err(YoutubeError::Process {
            code: status.code().unwrap_or(-1),
            stderr: detail.trim().to_string(),
        });
    }

    if output_path.exists() {
        Ok(output_path)
    } else {
        let tail = stdout_tail.join("\n");
        Err(YoutubeError::Download {
            url,
            message: format!(
                "FLAC file not found after download — ffmpeg conversion may have failed.\n\
                 Last yt-dlp output:\n{tail}"
            ),
        })
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    /// Run against a stand-in yt-dlp that logs each call, fails with `error`
    /// for its first `failures` calls, then succeeds. Returns the result and
    /// the logged calls.
    async fn run(
        label: &str,
        failures: u32,
        error: &str,
    ) -> (Result<PathBuf, YoutubeError>, Vec<String>) {
        let dir = std::env::temp_dir().join(format!("tendril-dl-{label}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (tool, deno, calls) = (dir.join("yt-dlp"), dir.join("deno"), dir.join("calls"));
        std::fs::write(&deno, "").unwrap();
        std::fs::write(
            &tool,
            format!(
                "#!/bin/sh\necho \"$*\" >> '{calls}'\n\
                 if [ $(wc -l < '{calls}') -le {failures} ]; then echo '{error}' >&2; exit 1; fi\n\
                 echo audio > '{out}'\n",
                calls = calls.display(),
                out = dir.join("abc.flac").display(),
            ),
        )
        .unwrap();
        std::fs::set_permissions(&tool, std::fs::Permissions::from_mode(0o755)).unwrap();

        let result = download_with_retries(&tool, &deno, &dir, "abc", &dir, Duration::ZERO).await;
        let calls = std::fs::read_to_string(&calls).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        (result, calls.lines().map(String::from).collect())
    }

    const REFUSED: &str = "ERROR: unable to download video data: HTTP Error 403: Forbidden";

    #[tokio::test]
    async fn refused_downloads_are_tried_again() {
        let (result, calls) = run("retry", 2, REFUSED).await;
        assert!(result.is_ok(), "got: {result:?}");
        assert_eq!(calls.len(), 3);
        assert!(calls[0].starts_with("--js-runtimes deno:/"), "{}", calls[0]);
    }

    #[tokio::test]
    async fn refusals_are_reported_after_the_last_attempt() {
        let (result, calls) = run("give-up", 9, REFUSED).await;
        assert!(result.unwrap_err().to_string().contains("403"));
        assert_eq!(calls.len(), 3);
    }

    #[tokio::test]
    async fn other_failures_are_not_retried() {
        let (result, calls) = run("final", 9, "ERROR: Video unavailable").await;
        assert!(result.is_err());
        assert_eq!(calls.len(), 1);
    }
}
