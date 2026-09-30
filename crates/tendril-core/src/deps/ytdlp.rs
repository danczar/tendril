use std::path::{Path, PathBuf};

use crate::deps::github_release;
use crate::error::DependencyError;

#[cfg(target_os = "macos")]
const ASSET_NAME: &str = "yt-dlp_macos";
#[cfg(target_os = "windows")]
const ASSET_NAME: &str = "yt-dlp.exe";
#[cfg(target_os = "linux")]
const ASSET_NAME: &str = "yt-dlp_linux";

/// Smallest plausible yt-dlp binary; the real one is ~30 MB.
const MIN_SIZE: u64 = 1_000_000;

/// Sidecar next to the binary holding its version. `yt-dlp --version` is a
/// PyInstaller launch that can take a second, too slow to run on every
/// status probe.
fn version_file(bin: &Path) -> PathBuf {
    bin.with_extension("version")
}

/// Version of the installed yt-dlp: from the sidecar, or by asking the
/// binary once and writing the sidecar.
pub(crate) fn installed_version(bin: &Path) -> Option<String> {
    let sidecar = version_file(bin);
    if let Ok(v) = std::fs::read_to_string(&sidecar)
        && !v.trim().is_empty()
    {
        return Some(v.trim().to_string());
    }
    let out = crate::process::std_command(bin)
        .arg("--version")
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let v = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let _ = std::fs::write(&sidecar, &v);
    Some(v)
}

/// Install or replace yt-dlp with the latest release, atomically.
///
/// Downloads to a temp file, checks its size and that `--version` runs,
/// then renames it over the existing binary. On any failure the existing
/// install is untouched. Returns the installed version.
pub(crate) async fn install(
    client: &reqwest::Client,
    bin_dir: &Path,
) -> Result<String, DependencyError> {
    tokio::fs::create_dir_all(bin_dir)
        .await
        .map_err(DependencyError::Extract)?;
    let final_path = bin_dir.join(super::ytdlp_binary_name());
    let temp_path = bin_dir.join(format!("{}.new", super::ytdlp_binary_name()));
    let _ = tokio::fs::remove_file(&temp_path).await;

    let result = async {
        download_to(client, &temp_path).await?;

        let size = tokio::fs::metadata(&temp_path)
            .await
            .map_err(DependencyError::Extract)?
            .len();
        if size < MIN_SIZE {
            return Err(DependencyError::Install(format!(
                "yt-dlp download too small ({size} bytes)"
            )));
        }

        let out = crate::process::command(&temp_path)
            .arg("--version")
            .output()
            .await
            .map_err(DependencyError::Extract)?;
        if !out.status.success() {
            return Err(DependencyError::Install(format!(
                "downloaded yt-dlp failed its --version check: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            )));
        }
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
    }
    .await;

    let version = match result {
        Ok(v) => v,
        Err(e) => {
            let _ = tokio::fs::remove_file(&temp_path).await;
            return Err(e);
        }
    };

    // Windows can't rename over an existing file.
    #[cfg(target_os = "windows")]
    let _ = tokio::fs::remove_file(&final_path).await;
    tokio::fs::rename(&temp_path, &final_path)
        .await
        .map_err(DependencyError::Extract)?;
    let _ = tokio::fs::write(version_file(&final_path), &version).await;

    tracing::info!("yt-dlp {version} installed to {}", final_path.display());
    Ok(version)
}

/// Download the latest yt-dlp binary to `dest` and make it executable.
async fn download_to(client: &reqwest::Client, dest: &Path) -> Result<(), DependencyError> {
    let release = github_release::latest_release(client, "yt-dlp", "yt-dlp").await?;
    let asset = release
        .assets
        .iter()
        .find(|a| a.name == ASSET_NAME)
        .ok_or_else(|| DependencyError::NoRelease {
            tool: "yt-dlp".into(),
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

    Ok(())
}
