//! The managed Python environment the models run in: python-build-standalone,
//! a pinned PyTorch, and (when a Demucs model is selected) a floating demucs.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use crate::dirs::AppDirs;
use crate::error::DependencyError;

/// Progress callback: overall fraction (0.0 = indeterminate) and a message.
pub type Progress<'a> = &'a (dyn Fn(f32, &str) + Send + Sync);

/// Python version to install from python-build-standalone.
pub(crate) const PYTHON_VERSION: &str = "3.13.12";
const PYTHON_BUILD_TAG: &str = "20260203";

/// Pinned PyTorch version.
///
/// Pinned rather than floating so every install runs the version this release
/// was tested with. demucs itself floats (see `update_demucs`), but every pip
/// run is constrained to this version so a demucs install can never move it.
///
/// torchaudio is deliberately not installed. From 2.9 on it does audio I/O
/// through `torchcodec`, which needs ffmpeg *shared libraries* from the host.
/// Neither Stem Fission nor demucs (since 4.1) uses it to separate.
///
/// Windows and Linux stay on the CUDA 12.6 builds, which still support older
/// NVIDIA cards and drivers; 2.14 is the last PyTorch published for them.
#[cfg(target_os = "macos")]
pub(crate) const TORCH_VERSION: &str = "2.16.0";
#[cfg(not(target_os = "macos"))]
pub(crate) const TORCH_VERSION: &str = "2.14.1";

/// Oldest demucs that works without torchaudio.
pub(crate) const DEMUCS_MIN_VERSION: &str = "4.1.0";

/// How long the post-update `import demucs` check may take. The first import
/// loads torch, which can take a while on a cold disk.
const SMOKE_TEST_TIMEOUT: Duration = Duration::from_secs(180);

/// Platform triple for python-build-standalone.
fn python_triple() -> &'static str {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        "aarch64-apple-darwin"
    }
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        "x86_64-pc-windows-msvc"
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        "x86_64-unknown-linux-gnu"
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        "aarch64-unknown-linux-gnu"
    }
}

/// Directory where pip installs packages inside the managed Python env.
pub(crate) fn site_packages_dir(dirs: &AppDirs) -> PathBuf {
    let python_root = dirs.demucs_dir().join("python");
    if cfg!(target_os = "windows") {
        python_root.join("Lib").join("site-packages")
    } else {
        let major_minor = PYTHON_VERSION
            .rsplit_once('.')
            .map_or(PYTHON_VERSION, |(mm, _)| mm);
        python_root
            .join("lib")
            .join(format!("python{major_minor}"))
            .join("site-packages")
    }
}

/// True when an installed version satisfies a pin. CUDA wheels carry a
/// local suffix, e.g. "2.14.1+cu126".
pub(crate) fn matches_pin(version: &str, pin: &str) -> bool {
    version == pin
        || version
            .strip_prefix(pin)
            .is_some_and(|rest| rest.starts_with('+'))
}

/// `python --version` → "3.13.12".
pub(crate) fn python_version(python_bin: &Path) -> Option<String> {
    let out = crate::process::std_command(python_bin)
        .arg("--version")
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .last()
        .map(String::from)
}

/// Build the download URL for python-build-standalone.
fn python_download_url() -> String {
    let triple = python_triple();
    let tarball = format!(
        "cpython-{PYTHON_VERSION}+{PYTHON_BUILD_TAG}-{triple}-install_only_stripped.tar.gz"
    );
    format!(
        "https://github.com/astral-sh/python-build-standalone/releases/download/{PYTHON_BUILD_TAG}/{tarball}"
    )
}

/// Install a fresh standalone Python, replacing any existing one.
///
/// The archive is extracted into a staging folder and renamed into place
/// only once complete, so a failed or interrupted install never leaves a
/// half-extracted Python that looks installed. Replacing Python also drops
/// every installed package, so callers reinstall what they need after.
pub async fn install_python(
    client: &reqwest::Client,
    dirs: &AppDirs,
    progress: Progress<'_>,
) -> Result<(), DependencyError> {
    let demucs_dir = dirs.demucs_dir();
    let staging = demucs_dir.join(".python-staging");
    let final_dir = demucs_dir.join("python");
    if staging.exists() {
        let _ = tokio::fs::remove_dir_all(&staging).await;
    }
    tokio::fs::create_dir_all(&staging)
        .await
        .map_err(DependencyError::Extract)?;

    let url = python_download_url();
    progress(0.0, "Downloading Python...");
    tracing::info!("Downloading Python from {url}");

    let resp = client
        .get(&url)
        .send()
        .await?
        .error_for_status()
        .map_err(|e| DependencyError::GitHubApi {
            message: format!("Failed to download Python: {e}"),
        })?;

    let total_size = resp.content_length().unwrap_or(0);
    let mut downloaded: u64 = 0;
    let mut body = Vec::with_capacity(total_size as usize);

    use futures::StreamExt;
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        downloaded += chunk.len() as u64;
        body.extend_from_slice(&chunk);
        if total_size > 0 {
            let mb_done = downloaded / (1024 * 1024);
            let mb_total = total_size / (1024 * 1024);
            progress(
                0.3 * downloaded as f32 / total_size as f32,
                &format!("Downloading Python ({mb_done}/{mb_total} MB)..."),
            );
        }
    }

    progress(0.3, "Extracting Python...");
    let staging_c = staging.clone();
    tokio::task::spawn_blocking(move || {
        let decoder = flate2::read::GzDecoder::new(&body[..]);
        tar::Archive::new(decoder).unpack(&staging_c)
    })
    .await
    .map_err(|e| DependencyError::Extract(std::io::Error::other(e)))?
    .map_err(DependencyError::Extract)?;

    // The install_only archives unpack to a top-level `python/` folder.
    let extracted = staging.join("python");
    if !extracted.is_dir() {
        let _ = tokio::fs::remove_dir_all(&staging).await;
        return Err(DependencyError::Install(
            "Python archive did not contain a python/ folder".into(),
        ));
    }
    if final_dir.exists() {
        tokio::fs::remove_dir_all(&final_dir)
            .await
            .map_err(DependencyError::Extract)?;
    }
    tokio::fs::rename(&extracted, &final_dir)
        .await
        .map_err(DependencyError::Extract)?;
    let _ = tokio::fs::remove_dir_all(&staging).await;

    let python_bin = dirs.python_bin();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if python_bin.exists() {
            tokio::fs::set_permissions(&python_bin, std::fs::Permissions::from_mode(0o755))
                .await
                .map_err(DependencyError::Extract)?;
        }
    }
    if !python_bin.exists() {
        return Err(DependencyError::BinaryNotFound { path: python_bin });
    }
    tracing::info!("Python installed at {}", python_bin.display());
    Ok(())
}

/// Install the pinned PyTorch, plus soundfile for reading and writing WAVs.
///
/// On Windows/Linux, installs CUDA-enabled PyTorch which falls back to CPU if
/// no GPU is present. On macOS, installs the default (MPS-capable) build from
/// PyPI. torchaudio is intentionally NOT installed — see `TORCH_VERSION`.
pub async fn install_torch(dirs: &AppDirs, progress: Progress<'_>) -> Result<(), DependencyError> {
    let python_bin = dirs.python_bin();
    let torch = format!("torch=={TORCH_VERSION}");

    // PyTorch goes last: it's what the status probe looks for, so a failure
    // here can't leave the stack looking complete.
    progress(0.35, "Installing soundfile...");
    pip(&python_bin, &["install", "soundfile"], progress, 0.35).await?;

    // Older Tendril releases installed torchaudio, which is built against one
    // exact PyTorch and would be broken by this one.
    let site = site_packages_dir(dirs);
    if super::status::installed_package_version(&site, "torchaudio").is_some() {
        pip(
            &python_bin,
            &["uninstall", "-y", "torchaudio"],
            progress,
            0.35,
        )
        .await?;
    }

    progress(0.4, "Installing PyTorch (this may take a few minutes)...");
    if cfg!(target_os = "macos") {
        tracing::info!("Installing {torch} from PyPI (macOS)");
        pip(&python_bin, &["install", &torch], progress, 0.4).await
    } else {
        let index_url = "https://download.pytorch.org/whl/cu126";
        tracing::info!("Installing CUDA-enabled {torch} from {index_url}");
        pip(
            &python_bin,
            &["install", &torch, "--index-url", index_url],
            progress,
            0.4,
        )
        .await
    }
}

/// Install the newest demucs that works with the pinned PyTorch.
///
/// The constraints file holds torch at its pin, so pip picks the newest
/// demucs compatible with it rather than moving PyTorch.
pub async fn install_demucs(dirs: &AppDirs, progress: Progress<'_>) -> Result<(), DependencyError> {
    progress(0.75, "Installing demucs...");
    let constraints = write_constraints(dirs).await?;
    let demucs = format!("demucs>={DEMUCS_MIN_VERSION}");
    pip(
        &dirs.python_bin(),
        &["install", &demucs, "soundfile", "-c", &constraints],
        progress,
        0.75,
    )
    .await
}

/// Result of a demucs update that didn't fail outright.
pub enum DemucsUpdate {
    Updated {
        from: String,
        to: String,
    },
    /// pip kept the installed version, usually because the newest demucs
    /// needs a different PyTorch than Tendril pins. Carries a user-facing
    /// explanation.
    Held(String),
}

/// Update demucs to the newest version compatible with the pinned PyTorch.
///
/// After pip finishes, `import demucs.separate` must succeed; if it doesn't,
/// the previous version is reinstalled so a bad release can't leave Tendril
/// unable to split.
pub async fn update_demucs(
    dirs: &AppDirs,
    latest: Option<&str>,
    progress: Progress<'_>,
) -> Result<DemucsUpdate, DependencyError> {
    let python_bin = dirs.python_bin();
    let site = site_packages_dir(dirs);
    let prev = super::status::installed_package_version(&site, "demucs")
        .ok_or_else(|| DependencyError::Install("demucs is not installed".into()))?;
    let constraints = write_constraints(dirs).await?;

    progress(0.0, "Updating demucs...");
    pip(
        &python_bin,
        &["install", "--upgrade", "demucs", "-c", &constraints],
        progress,
        0.0,
    )
    .await?;

    let now = super::status::installed_package_version(&site, "demucs").unwrap_or_default();
    if now == prev {
        let msg = match latest {
            Some(latest) if latest != prev => format!(
                "demucs {latest} needs a different PyTorch than Tendril uses \
                 ({TORCH_VERSION}); staying on {prev}"
            ),
            _ => format!("demucs {prev} is already the newest version"),
        };
        return Ok(DemucsUpdate::Held(msg));
    }

    progress(0.0, &format!("Checking demucs {now}..."));
    if let Err(why) = smoke_test(&python_bin).await {
        tracing::warn!("demucs {now} failed its import check, rolling back to {prev}: {why}");
        progress(0.0, &format!("Rolling back to demucs {prev}..."));
        let pinned = format!("demucs=={prev}");
        let rollback = pip(
            &python_bin,
            &["install", &pinned, "-c", &constraints],
            progress,
            0.0,
        )
        .await;
        let tail = match rollback {
            Ok(()) => format!("rolled back to {prev}"),
            Err(e) => format!("rollback to {prev} also failed: {e}"),
        };
        return Err(DependencyError::Install(format!(
            "demucs {now} didn't load ({why}); {tail}"
        )));
    }

    Ok(DemucsUpdate::Updated {
        from: prev,
        to: now,
    })
}

/// Write the pip constraints file that holds PyTorch at its pin.
async fn write_constraints(dirs: &AppDirs) -> Result<String, DependencyError> {
    let path = dirs.demucs_dir().join("constraints.txt");
    let body = format!("torch=={TORCH_VERSION}\n");
    tokio::fs::write(&path, body)
        .await
        .map_err(DependencyError::Extract)?;
    Ok(path.to_string_lossy().into_owned())
}

/// Confirm demucs actually loads: `python -c "import demucs.separate"`.
async fn smoke_test(python_bin: &Path) -> Result<(), String> {
    let run = crate::process::command(python_bin)
        .args(["-c", "import demucs.separate"])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output();
    match tokio::time::timeout(SMOKE_TEST_TIMEOUT, run).await {
        Err(_) => Err("import timed out".into()),
        Ok(Err(e)) => Err(e.to_string()),
        Ok(Ok(out)) if out.status.success() => Ok(()),
        Ok(Ok(out)) => {
            let stderr = String::from_utf8_lossy(&out.stderr);
            Err(stderr.lines().last().unwrap_or("import failed").to_string())
        }
    }
}

/// Run `python -m pip <args>` (the first is the subcommand), streaming output to the debug log and
/// forwarding "Collecting"/"Downloading" lines as progress so the UI doesn't
/// look frozen during the multi-minute torch install.
async fn pip(
    python_bin: &Path,
    args: &[&str],
    progress: Progress<'_>,
    fraction: f32,
) -> Result<(), DependencyError> {
    let mut full_args = vec!["-m", "pip", "--no-input"];
    full_args.extend_from_slice(args);

    let mut child = crate::process::command(python_bin)
        .args(&full_args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(DependencyError::Extract)?;

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    // Drain stderr on its own task so pip's pipe buffers never block it.
    let stderr_task = tokio::spawn(async move {
        let mut buf = String::new();
        if let Some(s) = stderr {
            let mut lines = crate::process::lossy_lines(s);
            while let Ok(Some(line)) = lines.next_line().await {
                tracing::debug!(target: "deps::pip", "stderr: {line}");
                buf.push_str(&line);
                buf.push('\n');
            }
        }
        buf
    });

    if let Some(s) = stdout {
        let mut lines = crate::process::lossy_lines(s);
        while let Ok(Some(line)) = lines.next_line().await {
            tracing::debug!(target: "deps::pip", "{line}");
            let trimmed = line.trim();
            if trimmed.starts_with("Downloading ")
                || trimmed.starts_with("Collecting ")
                || trimmed.starts_with("Installing collected packages")
            {
                progress(fraction, trimmed);
            }
        }
    }

    let status = child.wait().await.map_err(DependencyError::Extract)?;
    let stderr_buf = stderr_task.await.unwrap_or_default();

    if !status.success() {
        return Err(DependencyError::Install(format!(
            "pip {} failed: {}",
            args.join(" "),
            stderr_buf.trim()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pin_matching_accepts_local_suffix_only() {
        assert!(matches_pin("2.7.1", "2.7.1"));
        assert!(matches_pin("2.7.1+cu126", "2.7.1"));
        assert!(!matches_pin("2.7.10", "2.7.1"));
        assert!(!matches_pin("2.8.0", "2.7.1"));
    }
}
