//! Clears intermediates left behind by runs that never got to clean up.
//!
//! A job sweeps its own temp files when it ends, but quitting or crashing
//! mid-job skips that and strands hundreds of MB per song.

use std::path::{Path, PathBuf};
use std::time::Duration;

/// Only leftovers at least this old are removed, so a second copy of Tendril
/// can't have its running job's files swept.
pub const MIN_AGE: Duration = Duration::from_secs(24 * 60 * 60);

/// The cache folders that hold nothing but per-job intermediates.
const JOB_DIRS: [&str; 3] = ["downloads", "normalized", "stems"];

/// Remove stale job intermediates and a stale partial model download.
/// Best-effort: problems are logged, never returned. Returns how many
/// entries were removed.
pub fn sweep_stale(cache_dir: &Path, models_dir: &Path, min_age: Duration) -> usize {
    let mut candidates: Vec<PathBuf> = JOB_DIRS
        .iter()
        .filter_map(|dir| std::fs::read_dir(cache_dir.join(dir)).ok())
        .flatten()
        .filter_map(|entry| Some(entry.ok()?.path()))
        .collect();
    candidates.push(crate::splitter::hybrid::partial_checkpoint_path(models_dir));

    let mut removed = 0;
    for path in candidates {
        // `symlink_metadata`, so a link is judged and removed as itself.
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        let stale = meta
            .modified()
            .ok()
            .and_then(|t| t.elapsed().ok())
            .is_some_and(|age| age >= min_age);
        if !stale {
            continue;
        }
        let result = if meta.is_dir() {
            std::fs::remove_dir_all(&path)
        } else {
            std::fs::remove_file(&path)
        };
        match result {
            Ok(()) => {
                removed += 1;
                tracing::info!("Removed leftover {}", path.display());
            }
            Err(e) => tracing::warn!("Couldn't remove leftover {}: {e}", path.display()),
        }
    }
    removed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sweeps_only_old_job_files() {
        let root = std::env::temp_dir().join(format!("tendril-sweep-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (cache, models) = (root.join("cache"), root.join("models"));
        let stems = cache.join("stems/abc/htdemucs/abc");
        for dir in [&stems, &cache.join("downloads"), &models.join("roformer")] {
            std::fs::create_dir_all(dir).unwrap();
        }
        let download = cache.join("downloads/abc.webm");
        let partial = crate::splitter::hybrid::partial_checkpoint_path(&models);
        let model = crate::splitter::hybrid::checkpoint_path(&models);
        let search_cache = cache.join("rustypipe_cache.json");
        for file in [
            &stems.join("drums.wav"),
            &download,
            &partial,
            &model,
            &search_cache,
        ] {
            std::fs::write(file, b"x").unwrap();
        }

        assert_eq!(sweep_stale(&cache, &models, MIN_AGE), 0);
        assert!(download.exists() && stems.exists() && partial.exists());

        assert_eq!(sweep_stale(&cache, &models, Duration::ZERO), 3);
        assert!(!download.exists() && !partial.exists());
        assert!(!cache.join("stems/abc").exists());
        assert!(model.exists() && search_cache.exists());
        let _ = std::fs::remove_dir_all(&root);
    }
}
