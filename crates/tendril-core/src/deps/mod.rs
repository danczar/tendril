//! External tools Tendril depends on: a managed Python environment (Python,
//! PyTorch), the selected separation model, yt-dlp, the Deno it runs
//! JavaScript with, and ffmpeg (managed, or the user's own).
//!
//! Update policy:
//! - Python and PyTorch are pinned per Tendril release; a mismatch is shown
//!   as "Repair".
//! - Only the model selected in the settings is tracked: Stem Fission's
//!   weights, or the demucs package. The other's files are left alone.
//! - Stem Fission is pinned, code and weights together.
//! - demucs floats, but every pip run holds PyTorch at its pin, and an
//!   update that doesn't load is rolled back.
//! - yt-dlp floats and updates itself daily, since YouTube changes break
//!   old releases.
//! - Deno is pinned. Jobs still run without it, since yt-dlp mostly can.
//! - A system ffmpeg is never touched; the managed macOS/Linux build is
//!   pinned, the Windows build is installed once.
//!
//! [`DepsService`] owns all of it; see `service.rs`.

pub mod demucs_bundle;
pub mod deno;
pub mod ffmpeg;
pub mod fission;
pub mod github_release;
mod remove;
pub mod service;
pub mod status;
pub mod update_check;
pub mod version_compare;
pub mod ytdlp;

use std::time::Duration;

pub use service::{Activity, DepsService, DepsSnapshot};
pub use status::{Dep, DepState, DependencyStatus};
pub use version_compare::version_eq_normalized;

/// How long a connection may take to open.
const HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// How long a response may go without sending a byte before it's abandoned.
const HTTP_STALL_TIMEOUT: Duration = Duration::from_secs(30);
/// Overall cap for small API lookups (release metadata, version checks),
/// applied per request. Never used for downloads.
pub(crate) const API_TIMEOUT: Duration = Duration::from_secs(15);

/// Build the reqwest client the dependency manager shares.
///
/// Default `reqwest::Client::new()` has *no* timeout, so a stalled
/// connection would wedge the dep manager indefinitely. But an overall cap
/// is wrong for downloads: Python, ffmpeg and yt-dlp are tens of MB, which
/// a slow connection can't finish in any fixed time. So the client only
/// gives up on a connection that stalls; small API calls add their own
/// overall cap with [`API_TIMEOUT`].
pub(crate) fn build_client() -> reqwest::Client {
    client_with(HTTP_STALL_TIMEOUT)
}

fn client_with(stall: Duration) -> reqwest::Client {
    reqwest::Client::builder()
        .read_timeout(stall)
        .connect_timeout(HTTP_CONNECT_TIMEOUT)
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}

/// Move every file from `src` over the matching name in `dest`,
/// replacing existing files atomically (per-file rename).
async fn swap_in_directory(src: &std::path::Path, dest: &std::path::Path) -> std::io::Result<()> {
    let mut entries = tokio::fs::read_dir(src).await?;
    while let Some(entry) = entries.next_entry().await? {
        let from = entry.path();
        let Some(name) = from.file_name() else {
            continue;
        };
        let to = dest.join(name);

        // On Windows, rename fails if dest exists; remove first.
        #[cfg(target_os = "windows")]
        let _ = tokio::fs::remove_file(&to).await;

        tokio::fs::rename(&from, &to).await?;
    }
    Ok(())
}

#[cfg(target_os = "windows")]
pub fn ytdlp_binary_name() -> &'static str {
    "yt-dlp.exe"
}
#[cfg(not(target_os = "windows"))]
pub fn ytdlp_binary_name() -> &'static str {
    "yt-dlp"
}

#[cfg(target_os = "windows")]
pub fn ffmpeg_binary_name() -> &'static str {
    "ffmpeg.exe"
}
#[cfg(not(target_os = "windows"))]
pub fn ffmpeg_binary_name() -> &'static str {
    "ffmpeg"
}

#[cfg(test)]
mod client_tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// Serve one HTTP response whose body arrives in `chunks` pieces, `gap`
    /// apart, then `stall` of silence before the last byte.
    async fn slow_server(chunks: usize, gap: Duration, stall: Duration) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 1024];
            let _ = sock.read(&mut buf).await;
            let len = chunks + 1;
            let head = format!("HTTP/1.1 200 OK\r\ncontent-length: {len}\r\n\r\n");
            let _ = sock.write_all(head.as_bytes()).await;
            for _ in 0..chunks {
                tokio::time::sleep(gap).await;
                let _ = sock.write_all(b"x").await;
            }
            tokio::time::sleep(stall).await;
            let _ = sock.write_all(b"x").await;
        });
        format!("http://{addr}/")
    }

    #[tokio::test]
    async fn slow_steady_download_is_not_cut_off() {
        // ~2.4 s in total, far past the 0.5 s stall limit, but never silent
        // for that long: it must complete.
        let url = slow_server(12, Duration::from_millis(200), Duration::ZERO).await;
        let body = client_with(Duration::from_millis(500))
            .get(&url)
            .send()
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        assert_eq!(body.len(), 13);
    }

    #[tokio::test]
    async fn stalled_download_gives_up() {
        let url = slow_server(2, Duration::from_millis(50), Duration::from_secs(5)).await;
        let start = std::time::Instant::now();
        let result = client_with(Duration::from_millis(500))
            .get(&url)
            .send()
            .await
            .unwrap()
            .bytes()
            .await;
        assert!(result.is_err(), "a stalled body must fail");
        assert!(
            start.elapsed() < Duration::from_secs(3),
            "{:?}",
            start.elapsed()
        );
    }

    /// The real client, on a download that takes ~20 s: longer than the old
    /// 15 s cap. Slow, so run by hand: cargo test -- --ignored
    #[tokio::test]
    #[ignore]
    async fn real_client_survives_a_20s_download() {
        let url = slow_server(20, Duration::from_secs(1), Duration::ZERO).await;
        let body = build_client()
            .get(&url)
            .send()
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap();
        assert_eq!(body.len(), 21);
    }
}
