use std::path::{Path, PathBuf};
use std::process::Stdio;

use crate::deps::github_release;
use crate::deps::status::{Dep, DepState, DependencyStatus};
use crate::error::DependencyError;

#[cfg(target_os = "windows")]
const BINARY_NAME: &str = "ffmpeg.exe";
#[cfg(not(target_os = "windows"))]
const BINARY_NAME: &str = "ffmpeg";

#[cfg(target_os = "windows")]
const FFPROBE_BINARY_NAME: &str = "ffprobe.exe";
#[cfg(not(target_os = "windows"))]
const FFPROBE_BINARY_NAME: &str = "ffprobe";

/// Pinned eugeneware/ffmpeg-static release (macOS/Linux).
///
/// Pinned rather than tracking `latest` so the bundled ffmpeg is reproducible
/// and Tendril never silently inherits an upstream ffmpeg change. These are
/// immutable git tags (`bX.Y.Z`); `b6.1.1` is the newest as of this writing.
#[cfg(not(target_os = "windows"))]
pub(crate) const FFMPEG_STATIC_TAG: &str = "b6.1.1";

/// Sidecar recording which release tag the managed ffmpeg came from. The
/// binaries' own `-version` output doesn't match the tag (eugeneware's
/// `b6.1.1` release ships ffmpeg 6.0), so the tag is what we compare.
const TAG_FILE: &str = "ffmpeg.tag";

/// Resolve the ffmpeg the pipeline should run, with its state.
///
/// Priority:
/// - **macOS/Linux**: working system ffmpeg > managed. Prefer whatever the
///   user already has installed; system installs are theirs to manage.
/// - **Windows**: managed > working system ffmpeg, keeping the bundled,
///   known-good build in control.
pub fn resolve(bin_dir: &Path) -> Option<(PathBuf, DepState)> {
    let managed = is_install_complete(bin_dir).then(|| bin_dir.join(BINARY_NAME));
    let system = find_working_system_ffmpeg();

    #[cfg(target_os = "windows")]
    let order = [
        managed.map(|p| (p, DepState::Installed)),
        system.map(|p| (p, DepState::System)),
    ];
    #[cfg(not(target_os = "windows"))]
    let order = [
        system.map(|p| (p, DepState::System)),
        managed.map(|p| (p, DepState::Installed)),
    ];
    order.into_iter().flatten().next()
}

/// Live ffmpeg status for the dependency panel.
pub(crate) fn status(bin_dir: &Path) -> DependencyStatus {
    let mut s = DependencyStatus {
        dep: Dep::Ffmpeg,
        state: DepState::Missing,
        version: None,
        required_version: None,
        latest_version: None,
        update_available: false,
        location: None,
        error: None,
    };
    let Some((path, state)) = resolve(bin_dir) else {
        return s;
    };
    s.version = query_version(&path);
    s.state = state;
    s.location = Some(path);

    // Only the managed macOS/Linux build is pinned; Windows installs BtbN's
    // rolling build once and never flags it.
    #[cfg(not(target_os = "windows"))]
    if state == DepState::Installed {
        let wanted = FFMPEG_STATIC_TAG.trim_start_matches('b');
        s.required_version = Some(wanted.to_string());
        // Installs from before the tag file existed all came from this same
        // pinned tag, so a missing file counts as current.
        let tag = std::fs::read_to_string(bin_dir.join(TAG_FILE)).ok();
        if tag.is_some_and(|t| t.trim() != FFMPEG_STATIC_TAG) {
            s.state = DepState::Mismatch;
        }
    }
    s
}

/// Install (or replace) the managed ffmpeg + ffprobe.
///
/// Downloads into a staging folder, verifies the binary runs, then moves
/// each file over the old one, so a failed download never breaks an
/// existing install. Never touches a system ffmpeg.
pub(crate) async fn install_managed(
    client: &reqwest::Client,
    bin_dir: &Path,
) -> Result<(), DependencyError> {
    let staging = bin_dir.join(".ffmpeg-staging");
    if staging.exists() {
        let _ = tokio::fs::remove_dir_all(&staging).await;
    }
    tokio::fs::create_dir_all(&staging)
        .await
        .map_err(DependencyError::Extract)?;

    let result = async {
        tracing::info!("Downloading ffmpeg...");
        let tag = download_into(client, &staging).await?;
        let staged = staging.join(BINARY_NAME);
        if !runs_ok(&staged) {
            return Err(DependencyError::Install(
                "downloaded ffmpeg failed its -version check".into(),
            ));
        }
        tokio::fs::write(staging.join(TAG_FILE), &tag)
            .await
            .map_err(DependencyError::Extract)?;
        super::swap_in_directory(&staging, bin_dir)
            .await
            .map_err(DependencyError::Extract)
    }
    .await;

    let _ = tokio::fs::remove_dir_all(&staging).await;
    result
}

/// Check if the managed ffmpeg installation is complete.
fn is_install_complete(bin_dir: &Path) -> bool {
    let has_ffmpeg = bin_dir.join(BINARY_NAME).exists();
    let has_ffprobe = bin_dir.join(FFPROBE_BINARY_NAME).exists();

    if !has_ffmpeg || !has_ffprobe {
        return false;
    }

    // The Windows shared build needs its DLLs next to the executables.
    #[cfg(target_os = "windows")]
    if !has_shared_libs(bin_dir) {
        return false;
    }

    true
}

/// Download ffmpeg and ffprobe into `target_dir` using the platform's
/// source, returning the release tag they came from.
async fn download_into(
    client: &reqwest::Client,
    target_dir: &Path,
) -> Result<String, DependencyError> {
    #[cfg(target_os = "windows")]
    {
        download_shared_build(client, target_dir).await
    }

    #[cfg(not(target_os = "windows"))]
    {
        download_static_builds(client, target_dir).await
    }
}

/// `ffmpeg -version` → "7.1.1" (third token of "ffmpeg version 7.1.1 …").
fn query_version(bin: &Path) -> Option<String> {
    let out = crate::process::std_command(bin)
        .arg("-version")
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    text.split_whitespace().nth(2).map(String::from)
}

// ── Windows: BtbN/FFmpeg-Builds shared build ──────────────────────────

/// Check for FFmpeg shared library DLLs in bin_dir.
#[cfg(target_os = "windows")]
fn has_shared_libs(bin_dir: &Path) -> bool {
    std::fs::read_dir(bin_dir)
        .map(|entries| {
            entries.filter_map(|e| e.ok()).any(|e| {
                let name = e.file_name();
                let name = name.to_string_lossy();
                name.starts_with("avutil-") && name.ends_with(".dll")
            })
        })
        .unwrap_or(false)
}

/// Download the shared FFmpeg build from BtbN/FFmpeg-Builds.
///
/// This provides ffmpeg.exe, ffprobe.exe, and the FFmpeg DLLs they link
/// against.
#[cfg(target_os = "windows")]
async fn download_shared_build(
    client: &reqwest::Client,
    bin_dir: &Path,
) -> Result<String, DependencyError> {
    let release = github_release::latest_release(client, "BtbN", "FFmpeg-Builds").await?;

    let asset = release
        .assets
        .iter()
        .find(|a| a.name.contains("win64-lgpl-shared") && a.name.ends_with(".zip"))
        .ok_or_else(|| DependencyError::NoRelease {
            tool: "ffmpeg".into(),
        })?;

    tracing::info!("Downloading {}", asset.name);

    let bytes = client
        .get(&asset.browser_download_url)
        .send()
        .await?
        .error_for_status()
        .map_err(|e| DependencyError::GitHubApi {
            message: format!("Failed to download FFmpeg: {e}"),
        })?
        .bytes()
        .await?;

    let bin_dir_owned = bin_dir.to_path_buf();
    tokio::task::spawn_blocking(move || extract_zip_bin(&bytes, &bin_dir_owned))
        .await
        .map_err(|e| DependencyError::Extract(std::io::Error::other(e)))??;

    tracing::info!("FFmpeg shared build downloaded to {}", bin_dir.display());
    Ok(release.tag_name)
}

/// Extract files from the bin/ subdirectory of a BtbN FFmpeg zip archive.
///
/// The zip contains a top-level directory like
/// `ffmpeg-nX.Y.Z-...-win64-lgpl-shared-X.Y/bin/` with ffmpeg.exe,
/// ffprobe.exe, and all shared library DLLs (avcodec-*.dll, etc.).
#[cfg(target_os = "windows")]
fn extract_zip_bin(zip_bytes: &[u8], bin_dir: &Path) -> Result<(), DependencyError> {
    let reader = std::io::Cursor::new(zip_bytes);
    let mut archive = zip::ZipArchive::new(reader)
        .map_err(|e| DependencyError::Extract(std::io::Error::other(e)))?;

    for i in 0..archive.len() {
        let mut file = archive
            .by_index(i)
            .map_err(|e| DependencyError::Extract(std::io::Error::other(e)))?;

        let path = file.name().to_string();

        // Extract only files from the bin/ subdirectory.
        // Zip paths look like: ffmpeg-nX.Y.Z-xxx-win64-lgpl-shared-X.Y/bin/ffmpeg.exe
        if let Some(pos) = path.find("/bin/") {
            let filename = &path[pos + 5..];
            if !filename.is_empty() && !filename.contains('/') {
                let dest = bin_dir.join(filename);
                let mut out = std::fs::File::create(&dest).map_err(DependencyError::Extract)?;
                std::io::copy(&mut file, &mut out).map_err(DependencyError::Extract)?;
                tracing::debug!("Extracted {filename}");
            }
        }
    }

    Ok(())
}

// ── macOS/Linux: eugeneware/ffmpeg-static ─────────────────────────────

/// Platform-specific asset names from eugeneware/ffmpeg-static releases.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const ASSET_NAME: &str = "ffmpeg-darwin-arm64";
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const ASSET_NAME: &str = "ffmpeg-linux-x64";
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const ASSET_NAME: &str = "ffmpeg-linux-arm64";

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const FFPROBE_ASSET_NAME: &str = "ffprobe-darwin-arm64";
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const FFPROBE_ASSET_NAME: &str = "ffprobe-linux-x64";
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const FFPROBE_ASSET_NAME: &str = "ffprobe-linux-arm64";

/// Download static ffmpeg and ffprobe from eugeneware/ffmpeg-static.
#[cfg(not(target_os = "windows"))]
async fn download_static_builds(
    client: &reqwest::Client,
    bin_dir: &Path,
) -> Result<String, DependencyError> {
    let release =
        github_release::tagged_release(client, "eugeneware", "ffmpeg-static", FFMPEG_STATIC_TAG)
            .await?;

    let ffmpeg_path = bin_dir.join(BINARY_NAME);
    download_asset(client, &release, ASSET_NAME, &ffmpeg_path, "ffmpeg").await?;

    let ffprobe_path = bin_dir.join(FFPROBE_BINARY_NAME);
    download_asset(
        client,
        &release,
        FFPROBE_ASSET_NAME,
        &ffprobe_path,
        "ffprobe",
    )
    .await?;

    Ok(release.tag_name)
}

/// Download a single asset from a GitHub release.
#[cfg(not(target_os = "windows"))]
async fn download_asset(
    client: &reqwest::Client,
    release: &github_release::Release,
    asset_name: &str,
    dest: &Path,
    tool_name: &str,
) -> Result<(), DependencyError> {
    let asset = release
        .assets
        .iter()
        .find(|a| a.name == asset_name)
        .ok_or_else(|| DependencyError::NoRelease {
            tool: tool_name.into(),
        })?;

    let bytes = client
        .get(&asset.browser_download_url)
        .send()
        .await?
        .error_for_status()
        .map_err(|e| DependencyError::GitHubApi {
            message: e.to_string(),
        })?
        .bytes()
        .await?;

    tokio::fs::write(dest, &bytes)
        .await
        .map_err(DependencyError::Extract)?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        tokio::fs::set_permissions(dest, std::fs::Permissions::from_mode(0o755))
            .await
            .map_err(DependencyError::Extract)?;
    }

    tracing::info!("{tool_name} downloaded to {}", dest.display());
    Ok(())
}

// ── Shared utilities ──────────────────────────────────────────────────

/// Verify a binary actually launches: `<bin> -version` must exit 0.
///
/// A binary can be present and on PATH yet still be unusable — the classic
/// case is a Homebrew ffmpeg whose shared libraries were removed by an
/// unrelated `brew upgrade` (e.g. a bumped libass), so it dyld-faults the
/// instant it's executed. yt-dlp detects ffmpeg the same way, so if this
/// check fails, yt-dlp will also report "ffmpeg not found".
fn runs_ok(bin: &Path) -> bool {
    crate::process::std_command(bin)
        .arg("-version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// Find a *usable* system ffmpeg, or `None` to fall back to the managed build.
///
/// "Usable" means stricter than "on PATH": we require a co-located `ffprobe`
/// (yt-dlp needs both, and `--ffmpeg-location` points at one directory) and
/// that both binaries actually execute. This is what makes ffmpeg resolution
/// universal across machines — a broken or partial system install is skipped
/// in favor of Tendril's self-contained static build instead of failing the
/// download with a confusing "ffmpeg not found".
pub fn find_working_system_ffmpeg() -> Option<PathBuf> {
    let ffmpeg = find_on_path(BINARY_NAME)?;
    let dir = ffmpeg.parent()?;
    let ffprobe = dir.join(FFPROBE_BINARY_NAME);

    if !ffprobe.is_file() {
        tracing::warn!(
            "System ffmpeg at {} has no ffprobe alongside it; using managed build",
            ffmpeg.display()
        );
        return None;
    }
    if !runs_ok(&ffmpeg) || !runs_ok(&ffprobe) {
        tracing::warn!(
            "System ffmpeg at {} failed to execute (missing shared libraries?); using managed build",
            ffmpeg.display()
        );
        return None;
    }
    Some(ffmpeg)
}

/// Resolve a binary name to its absolute path: PATH first, then well-known
/// install prefixes so we still find ffmpeg when launched from Finder/Dock.
///
/// macOS .app bundles inherit launchd's minimal PATH, not the user's shell
/// PATH — so a Homebrew ffmpeg at `/opt/homebrew/bin/ffmpeg` is invisible
/// to a `find_on_path` that only consults `$PATH`. The fallback list covers
/// the common package-manager prefixes; first hit wins.
pub fn find_on_path(name: &str) -> Option<PathBuf> {
    if let Some(path_var) = std::env::var_os("PATH")
        && let Some(found) = std::env::split_paths(&path_var).find_map(|dir| {
            let candidate = dir.join(name);
            candidate.is_file().then_some(candidate)
        })
    {
        return Some(found);
    }

    for prefix in fallback_prefixes() {
        let candidate = std::path::Path::new(prefix).join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

#[cfg(target_os = "macos")]
fn fallback_prefixes() -> &'static [&'static str] {
    &[
        "/opt/homebrew/bin", // Apple Silicon Homebrew
        "/usr/local/bin",    // Intel Homebrew, manual installs
        "/opt/local/bin",    // MacPorts
        "/usr/bin",          // system (rare for ffmpeg)
    ]
}

#[cfg(target_os = "linux")]
fn fallback_prefixes() -> &'static [&'static str] {
    &["/usr/local/bin", "/usr/bin", "/snap/bin"]
}

#[cfg(target_os = "windows")]
fn fallback_prefixes() -> &'static [&'static str] {
    &[]
}
