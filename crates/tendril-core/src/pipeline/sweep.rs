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

/// The BS-RoFormer model behind the "Hybrid HQ" option of Tendril 1.6 and 1.7,
/// which Stem Fission replaced. Nothing else ever used it.
const RETIRED_MODEL: &str = "roformer/model_bs_roformer_ep_317_sdr_12.9755.ckpt";

/// Delete the retired model, which is 610 MB, and its folder if that leaves
/// it empty.
pub fn remove_retired_model(models_dir: &Path) {
    let model = models_dir.join(RETIRED_MODEL);
    let _ = std::fs::remove_file(model.with_extension("ckpt.tmp"));
    if std::fs::remove_file(&model).is_ok() {
        tracing::info!("Removed the unused Hybrid HQ model {}", model.display());
    }
    if let Some(dir) = model.parent() {
        // Refuses to remove a folder that still has something in it.
        let _ = std::fs::remove_dir(dir);
    }
}

/// Remove stale job intermediates and stale partial model downloads.
/// Best-effort: problems are logged, never returned. Returns how many
/// entries were removed.
pub fn sweep_stale(cache_dir: &Path, models_dir: &Path, min_age: Duration) -> usize {
    let mut candidates: Vec<PathBuf> = JOB_DIRS
        .iter()
        .filter_map(|dir| std::fs::read_dir(cache_dir.join(dir)).ok())
        .flatten()
        .filter_map(|entry| Some(entry.ok()?.path()))
        .collect();
    candidates.extend(crate::deps::fission::partial_paths(models_dir));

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
        let weights = crate::deps::fission::weights_dir(&models);
        for dir in [&stems, &cache.join("downloads"), &weights] {
            std::fs::create_dir_all(dir).unwrap();
        }
        let download = cache.join("downloads/abc.webm");
        let partial = crate::deps::fission::partial_paths(&models).remove(0);
        let model = partial.with_extension("");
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

    #[test]
    fn retired_model_goes_but_other_files_stay() {
        let models = std::env::temp_dir().join(format!("tendril-retired-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&models);
        let retired = models.join(RETIRED_MODEL);
        let folder = retired.parent().unwrap();
        std::fs::create_dir_all(folder).unwrap();
        std::fs::write(&retired, b"x").unwrap();
        std::fs::write(folder.join("mine.ckpt"), b"x").unwrap();

        remove_retired_model(&models);
        assert!(!retired.exists());
        assert!(folder.join("mine.ckpt").exists());

        std::fs::remove_file(folder.join("mine.ckpt")).unwrap();
        remove_retired_model(&models);
        assert!(!folder.exists());
        let _ = std::fs::remove_dir_all(&models);
    }
}
