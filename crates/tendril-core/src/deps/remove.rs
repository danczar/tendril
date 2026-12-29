//! Removes everything Tendril has downloaded: the Python environment, every
//! model, and the bundled ffmpeg, yt-dlp and Deno. Settings, output folders
//! and a system ffmpeg live elsewhere and are never touched.

use std::path::{Path, PathBuf};

use super::status::Dep;
use crate::dirs::AppDirs;

/// The folders that hold nothing but downloads, and the dependency each one's
/// problems are reported under.
fn folders(dirs: &AppDirs) -> [(PathBuf, Dep); 3] {
    [
        (dirs.demucs_dir(), Dep::Python),
        (dirs.models_dir(), Dep::StemFission),
        (dirs.bin_dir(), Dep::YtDlp),
    ]
}

/// Where a folder is moved while it's being deleted.
fn trash(folder: &Path) -> PathBuf {
    folder.with_extension("removing")
}

/// Whether there's anything to remove.
pub fn any(dirs: &AppDirs) -> bool {
    folders(dirs)
        .iter()
        .any(|(dir, _)| std::fs::read_dir(dir).is_ok_and(|mut d| d.next().is_some()))
}

/// Disk space the downloads take, in bytes. Walks every file, so call it off
/// the UI thread.
pub fn size(dirs: &AppDirs) -> u64 {
    folders(dirs).iter().map(|(dir, _)| tree_size(dir)).sum()
}

fn tree_size(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        // Doesn't follow links, so nothing is counted twice.
        .filter_map(|e| Some((e.path(), e.metadata().ok()?)))
        .map(|(path, meta)| {
            if meta.is_dir() {
                tree_size(&path)
            } else {
                meta.len()
            }
        })
        .sum()
}

/// Remove every download, returning the folders that couldn't be.
///
/// Each folder is renamed first, so stopping partway can't leave a broken
/// Python or model that still looks installed. [`finish`] deletes what such a
/// stop leaves behind.
pub fn all(dirs: &AppDirs) -> Vec<(Dep, std::io::Error)> {
    finish(dirs);
    let mut failed = Vec::new();
    for (dir, dep) in folders(dirs) {
        let trash = trash(&dir);
        match std::fs::rename(&dir, &trash) {
            Ok(()) => {
                if let Err(e) = delete(&trash) {
                    tracing::warn!("Couldn't delete {}: {e}", trash.display());
                    failed.push((dep, e));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                tracing::warn!("Couldn't remove {}: {e}", dir.display());
                failed.push((dep, e));
            }
        }
    }
    failed
}

/// Delete whatever an interrupted removal left. Best-effort.
pub fn finish(dirs: &AppDirs) {
    for (dir, _) in folders(dirs) {
        let _ = delete(&trash(&dir));
    }
}

fn delete(path: &Path) -> std::io::Result<()> {
    match std::fs::symlink_metadata(path) {
        // A folder the user linked elsewhere: drop the link, not its target.
        Ok(meta) if meta.is_symlink() => {
            std::fs::remove_file(path).or_else(|_| std::fs::remove_dir(path))
        }
        Ok(_) => std::fs::remove_dir_all(path),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_dirs(name: &str) -> AppDirs {
        let root =
            std::env::temp_dir().join(format!("tendril-remove-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        AppDirs {
            config_dir: root.clone(),
            data_dir: root.clone(),
            cache_dir: root.join("cache"),
        }
    }

    fn write(path: &Path, bytes: usize) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, vec![0u8; bytes]).unwrap();
    }

    #[test]
    fn removes_downloads_and_nothing_else() {
        let dirs = test_dirs("all");
        assert!(!any(&dirs));
        write(&dirs.python_bin(), 10);
        write(&dirs.models_dir().join("stem-fission/w.pt"), 20);
        write(&dirs.models_dir().join("hub/checkpoints/ft.th"), 30);
        write(&dirs.bin_dir().join("yt-dlp"), 40);
        let kept = [
            dirs.config_dir.join("settings.toml"),
            dirs.data_dir.join("local-outputs.json"),
            dirs.log_file(),
        ];
        for path in &kept {
            write(path, 5);
        }

        assert!(any(&dirs));
        assert_eq!(size(&dirs), 100);
        assert!(all(&dirs).is_empty());

        assert!(!any(&dirs));
        assert_eq!(size(&dirs), 0);
        assert!(kept.iter().all(|p| p.exists()));
        let left = std::fs::read_dir(&dirs.data_dir).unwrap().count();
        assert_eq!(left, 3, "only settings, the index and logs should remain");
        std::fs::remove_dir_all(&dirs.data_dir).unwrap();
    }

    #[test]
    fn an_interrupted_removal_is_finished_later() {
        let dirs = test_dirs("finish");
        write(&trash(&dirs.demucs_dir()).join("python/lib/x"), 10);
        write(&dirs.python_bin(), 10);

        finish(&dirs);
        assert!(!trash(&dirs.demucs_dir()).exists());
        assert!(dirs.python_bin().exists(), "a reinstall must be left alone");
        std::fs::remove_dir_all(&dirs.data_dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_linked_folder_loses_only_the_link() {
        let dirs = test_dirs("link");
        let elsewhere = dirs.data_dir.join("elsewhere");
        write(&elsewhere.join("w.pt"), 10);
        std::os::unix::fs::symlink(&elsewhere, dirs.models_dir()).unwrap();

        assert!(all(&dirs).is_empty());
        assert!(!dirs.models_dir().exists());
        assert!(elsewhere.join("w.pt").exists());
        std::fs::remove_dir_all(&dirs.data_dir).unwrap();
    }
}
