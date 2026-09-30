//! External tools Tendril depends on: a managed Python environment (Python,
//! PyTorch, demucs), yt-dlp, and ffmpeg (managed, or the user's own).
//!
//! Update policy:
//! - Python and PyTorch are pinned per Tendril release; a mismatch is shown
//!   as "Repair". PyTorch is pinned because moving it has broken audio I/O.
//! - demucs floats, but every pip run holds PyTorch at its pin, and an
//!   update that doesn't load is rolled back.
//! - yt-dlp floats and updates itself daily, since YouTube changes break
//!   old releases.
//! - A system ffmpeg is never touched; the managed macOS/Linux build is
//!   pinned, the Windows build is installed once.
//!
//! [`DepsService`] owns all of it; see `service.rs`.

pub mod demucs_bundle;
pub mod ffmpeg;
pub mod github_release;
pub mod service;
pub mod status;
pub mod update_check;
pub mod version_compare;
pub mod ytdlp;

use std::time::Duration;

pub use service::{Activity, DepsService, DepsSnapshot};
pub use status::{Dep, DepState, DependencyStatus};
pub use version_compare::version_eq_normalized;

/// HTTP client timeouts for dependency downloads/checks.
const HTTP_TIMEOUT: Duration = Duration::from_secs(15);
const HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// Build a reqwest client with sane timeouts.
///
/// Default `reqwest::Client::new()` has *no* timeout, so a stalled
/// connection wedges the dep manager indefinitely.
pub(crate) fn build_client() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(HTTP_TIMEOUT)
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
