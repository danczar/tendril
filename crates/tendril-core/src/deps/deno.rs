//! Deno, the JavaScript runtime yt-dlp uses to solve YouTube's player
//! challenges. Without one, yt-dlp falls back to fewer YouTube clients, a mode
//! it calls deprecated.

use std::path::{Path, PathBuf};
use std::process::Stdio;

use sha2::{Digest, Sha256};

use crate::error::DependencyError;

/// Pinned release, installed only if the archive matches its checksum.
pub(crate) const DENO_VERSION: &str = "2.9.9";

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const ASSET: (&str, &str) = (
    "deno-aarch64-apple-darwin.zip",
    "09a92f9c78ae8f6215631156dd5585f038aa81f9e20d185d6f8a7dcfe925e17f",
);
#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const ASSET: (&str, &str) = (
    "deno-x86_64-pc-windows-msvc.zip",
    "efdeb5d780faba02b4af2dddaaae6b360c188f97f0e43774df56e0240b7aeade",
);
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const ASSET: (&str, &str) = (
    "deno-x86_64-unknown-linux-gnu.zip",
    "96d071a7efe3104f3aab665ea4cfd7be8268a9b0e1ecdb4648b0108da91dd909",
);
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const ASSET: (&str, &str) = (
    "deno-aarch64-unknown-linux-gnu.zip",
    "038787cef2029b4c8260abfea17bbfd7b7af2d62e023d4d629d0006848c36df1",
);

const BINARY_NAME: &str = if cfg!(windows) { "deno.exe" } else { "deno" };

/// Where the managed Deno lives.
pub fn path(bin_dir: &Path) -> PathBuf {
    bin_dir.join(BINARY_NAME)
}

/// `deno --version` → "2.9.9" (from "deno 2.9.9 (stable, …)"), or `None` if
/// it doesn't run.
pub(crate) fn version(bin: &Path) -> Option<String> {
    let out = crate::process::std_command(bin)
        .arg("--version")
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    text.split_whitespace().nth(1).map(String::from)
}

/// Install (or replace) the managed Deno. It is unpacked into a staging
/// folder and moved into place only once it runs, so a failed download never
/// breaks an existing install.
pub(crate) async fn install(
    client: &reqwest::Client,
    bin_dir: &Path,
) -> Result<(), DependencyError> {
    let (asset, sha256) = ASSET;
    let url = format!("https://github.com/denoland/deno/releases/download/v{DENO_VERSION}/{asset}");
    tracing::info!("Downloading Deno from {url}");
    let bytes = client
        .get(&url)
        .send()
        .await?
        .error_for_status()?
        .bytes()
        .await?;

    let staging = bin_dir.join(".deno-staging");
    let _ = tokio::fs::remove_dir_all(&staging).await;
    tokio::fs::create_dir_all(&staging)
        .await
        .map_err(DependencyError::Extract)?;

    let result = async {
        let staged = path(&staging);
        let unpacked = staged.clone();
        tokio::task::spawn_blocking(move || {
            verify(&bytes, sha256)?;
            unpack(&bytes, &unpacked).map_err(DependencyError::Extract)
        })
        .await
        .map_err(|e| DependencyError::Extract(std::io::Error::other(e)))??;

        if version(&staged).is_none() {
            return Err(DependencyError::Install(
                "downloaded Deno failed its --version check".into(),
            ));
        }
        super::swap_in_directory(&staging, bin_dir)
            .await
            .map_err(DependencyError::Extract)
    }
    .await;

    let _ = tokio::fs::remove_dir_all(&staging).await;
    if result.is_ok() {
        tracing::info!("Deno {DENO_VERSION} installed to {}", bin_dir.display());
    }
    result
}

fn verify(bytes: &[u8], sha256: &str) -> Result<(), DependencyError> {
    let digest: String = Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if digest == sha256 {
        Ok(())
    } else {
        Err(DependencyError::Install(format!(
            "Deno download doesn't match its checksum (got {digest})"
        )))
    }
}

/// Unpack the archive's single file, the Deno binary, to `dest`.
fn unpack(zip_bytes: &[u8], dest: &Path) -> std::io::Result<()> {
    let mut archive =
        zip::ZipArchive::new(std::io::Cursor::new(zip_bytes)).map_err(std::io::Error::other)?;
    let mut entry = archive
        .by_name(BINARY_NAME)
        .map_err(std::io::Error::other)?;
    let mut out = std::fs::File::create(dest)?;
    std::io::copy(&mut entry, &mut out)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(dest, std::fs::Permissions::from_mode(0o755))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_changed_download_is_rejected() {
        let abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        assert!(verify(b"abc", abc).is_ok());
        assert!(verify(b"abd", abc).is_err());
    }

    #[tokio::test]
    #[ignore = "downloads 40 MB"]
    async fn installs_the_pinned_release() {
        let dir = std::env::temp_dir().join(format!("tendril-deno-test-{}", std::process::id()));
        install(&super::super::build_client(), &dir).await.unwrap();
        assert_eq!(version(&path(&dir)).as_deref(), Some(DENO_VERSION));
        assert!(!dir.join(".deno-staging").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
