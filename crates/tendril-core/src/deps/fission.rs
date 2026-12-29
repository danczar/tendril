//! Stem Fission v1-Small's weights. The model's code ships inside Tendril
//! (`splitter/stem_fission.py`), so its weights are all there is to install.
//! Both are pinned together per Tendril release.

use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use super::demucs_bundle::Progress;
use crate::error::DependencyError;

/// Shown as the installed version.
pub(crate) const MODEL_VERSION: &str = "v1-Small";

/// The official weights, at a fixed revision.
const BASE_URL: &str =
    "https://huggingface.co/facebook/stem-fission/resolve/ae009a93ae9a4eeecc05568b55ce9f13056ca335";

struct Weights {
    name: &'static str,
    size: u64,
    sha256: &'static str,
}

/// `splitter/fission.py` loads these by the same names.
const WEIGHTS: [Weights; 2] = [
    Weights {
        name: "stem-fission-v1-Small-encoder-da2aaa09.pt",
        size: 1_612_655_987,
        sha256: "da2aaa09c546e89a4cb7329797e0dc8c7430befb42652e62fe184f6b71b3ceee",
    },
    Weights {
        name: "stem-fission-v1-Small-separator-967e9642.pt",
        size: 161_745_483,
        sha256: "967e9642af28005e741453542be00846cccb0dbd58bff67c0164514f60ebcef3",
    },
];

/// Folder the weights live in.
pub fn weights_dir(models_dir: &Path) -> PathBuf {
    models_dir.join("stem-fission")
}

fn partial_path(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}.part"))
}

/// Unfinished downloads. Kept so the next install resumes them; swept at
/// launch once they've gone stale.
pub fn partial_paths(models_dir: &Path) -> Vec<PathBuf> {
    let dir = weights_dir(models_dir);
    WEIGHTS.iter().map(|w| partial_path(&dir, w.name)).collect()
}

/// Whether every weights file is in place. Files are verified before they get
/// their final name, so checking the size is enough here; hashing 1.8 GB on
/// each probe would take seconds.
pub fn installed(models_dir: &Path) -> bool {
    let dir = weights_dir(models_dir);
    WEIGHTS.iter().all(|w| is_complete(&dir, w))
}

fn is_complete(dir: &Path, w: &Weights) -> bool {
    std::fs::metadata(dir.join(w.name)).is_ok_and(|m| m.len() == w.size)
}

/// Download whichever weights are missing.
pub async fn install(
    client: &reqwest::Client,
    models_dir: &Path,
    progress: Progress<'_>,
) -> Result<(), DependencyError> {
    let dir = weights_dir(models_dir);
    tokio::fs::create_dir_all(&dir)
        .await
        .map_err(DependencyError::Extract)?;

    let total: u64 = WEIGHTS.iter().map(|w| w.size).sum();
    let mut before = 0;
    for w in &WEIGHTS {
        if !is_complete(&dir, w) {
            let report = |done: u64| {
                let done = before + done;
                progress(
                    done as f32 / total as f32,
                    &format!(
                        "Downloading Stem Fission ({}/{} MB)...",
                        done / 1_000_000,
                        total / 1_000_000
                    ),
                );
            };
            download(client, &format!("{BASE_URL}/{}", w.name), &dir, w, &report).await?;
        }
        before += w.size;
    }
    Ok(())
}

/// Stream one file into its `.part`, picking up where an earlier attempt
/// stopped, then check it and move it into place.
async fn download(
    client: &reqwest::Client,
    url: &str,
    dir: &Path,
    w: &Weights,
    report: &(dyn Fn(u64) + Send + Sync),
) -> Result<(), DependencyError> {
    let partial = partial_path(dir, w.name);
    let (mut hasher, mut done) = hash_partial(&partial, w.size).await;
    report(done);

    if done < w.size {
        let mut request = client.get(url);
        if done > 0 {
            request = request.header(reqwest::header::RANGE, format!("bytes={done}-"));
        }
        let resp = request.send().await?.error_for_status()?;
        let resuming = resp.status() == reqwest::StatusCode::PARTIAL_CONTENT;
        tracing::info!("Downloading {url} from byte {done} (resuming: {resuming})");
        if !resuming {
            // The server sent the whole file, whatever was asked for.
            (hasher, done) = (Sha256::new(), 0);
        }
        let mut file = tokio::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .append(resuming)
            .truncate(!resuming)
            .open(&partial)
            .await
            .map_err(DependencyError::Extract)?;

        use futures::StreamExt;
        let mut stream = resp.bytes_stream();
        let mut reported = done;
        while let Some(chunk) = stream.next().await {
            let chunk = match chunk {
                Ok(chunk) => chunk,
                Err(e) => {
                    // Keep what arrived for the next attempt.
                    let _ = file.flush().await;
                    return Err(e.into());
                }
            };
            hasher.update(&chunk);
            file.write_all(&chunk)
                .await
                .map_err(DependencyError::Extract)?;
            done += chunk.len() as u64;
            if done - reported >= 4_000_000 {
                reported = done;
                report(done);
            }
        }
        file.flush().await.map_err(DependencyError::Extract)?;
    }

    let digest: String = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if done != w.size || digest != w.sha256 {
        // Resuming a corrupt file could never succeed, so start over.
        let _ = tokio::fs::remove_file(&partial).await;
        return Err(DependencyError::Install(format!(
            "{} didn't download correctly ({done} of {} bytes, sha256 {digest}); try again",
            w.name, w.size
        )));
    }
    let target = dir.join(w.name);
    // Windows won't rename over a leftover file of the wrong size.
    let _ = tokio::fs::remove_file(&target).await;
    tokio::fs::rename(&partial, &target)
        .await
        .map_err(DependencyError::Extract)
}

/// Hash what an earlier attempt left behind: the running hash and its length.
/// Anything unreadable or already too long counts as nothing.
async fn hash_partial(path: &Path, size: u64) -> (Sha256, u64) {
    let mut hasher = Sha256::new();
    let mut done = 0u64;
    if let Ok(mut file) = tokio::fs::File::open(path).await {
        let mut buf = vec![0u8; 1 << 20];
        loop {
            match file.read(&mut buf).await {
                Ok(0) => break,
                Ok(n) => {
                    hasher.update(&buf[..n]);
                    done += n as u64;
                }
                Err(_) => return (Sha256::new(), 0),
            }
        }
    }
    if done > size {
        return (Sha256::new(), 0);
    }
    (hasher, done)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    const BODY: &[u8] = b"0123456789";
    const FILE: Weights = Weights {
        name: "weights.pt",
        size: 10,
        // sha256 of BODY
        sha256: "84d89877f0d4041efb6bf91a16f0248f2fd573e6af05c19f96bedb9f882f7882",
    };

    /// Serves BODY once. With `ranges`, honors `Range: bytes=N-`; sends at
    /// most `limit` bytes before hanging up.
    async fn server(ranges: bool, limit: usize) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 2048];
            let n = sock.read(&mut buf).await.unwrap();
            let request = String::from_utf8_lossy(&buf[..n]).to_lowercase();
            let from: usize = request
                .split("range: bytes=")
                .nth(1)
                .filter(|_| ranges)
                .and_then(|r| r.split('-').next()?.parse().ok())
                .unwrap_or(0);
            let status = if from > 0 {
                "206 Partial Content"
            } else {
                "200 OK"
            };
            let body = &BODY[from..];
            let head = format!(
                "HTTP/1.1 {status}\r\ncontent-length: {}\r\n\r\n",
                body.len()
            );
            sock.write_all(head.as_bytes()).await.unwrap();
            sock.write_all(&body[..body.len().min(limit)])
                .await
                .unwrap();
        });
        format!("http://{addr}/weights.pt")
    }

    fn fresh_dir(label: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("tendril-fission-{label}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    async fn fetch(url: &str, dir: &Path) -> Result<(), DependencyError> {
        download(&super::super::build_client(), url, dir, &FILE, &|_| {}).await
    }

    #[tokio::test]
    async fn interrupted_download_resumes() {
        let dir = fresh_dir("resume");
        assert!(fetch(&server(true, 4).await, &dir).await.is_err());
        assert_eq!(
            std::fs::read(partial_path(&dir, FILE.name)).unwrap(),
            b"0123"
        );
        assert!(!is_complete(&dir, &FILE));

        fetch(&server(true, 100).await, &dir).await.unwrap();
        assert_eq!(std::fs::read(dir.join(FILE.name)).unwrap(), BODY);
        assert!(is_complete(&dir, &FILE));
        assert!(!partial_path(&dir, FILE.name).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn restarts_when_the_server_ignores_ranges() {
        let dir = fresh_dir("norange");
        std::fs::write(partial_path(&dir, FILE.name), b"0123").unwrap();
        fetch(&server(false, 100).await, &dir).await.unwrap();
        assert_eq!(std::fs::read(dir.join(FILE.name)).unwrap(), BODY);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn corrupt_download_is_discarded() {
        let dir = fresh_dir("corrupt");
        std::fs::write(partial_path(&dir, FILE.name), b"XXXX").unwrap();
        assert!(fetch(&server(true, 100).await, &dir).await.is_err());
        assert!(!partial_path(&dir, FILE.name).exists());
        assert!(!dir.join(FILE.name).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The Python side loads the weights by name from its own constants.
    #[test]
    fn script_loads_the_same_files() {
        let script = include_str!("../splitter/fission.py");
        for w in &WEIGHTS {
            assert!(script.contains(w.name), "{} missing", w.name);
            // Upstream names each file after its hash.
            assert!(w.name.contains(&w.sha256[..8]));
        }
    }
}
