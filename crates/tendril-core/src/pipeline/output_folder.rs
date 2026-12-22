//! Which folder a job's output goes in.
//!
//! YouTube folders carry the video ID, so their names are unique. Local files
//! are named after the file alone, and two different "01 Intro.flac" must not
//! overwrite each other. A small index remembers which file each local folder
//! came from: the same file reuses its folder, a different one gets
//! "01 Intro (2)".

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::job::{JobSource, output_folder_name};

/// Name of the index file, kept in the app's data dir.
pub const INDEX_FILE: &str = "local-outputs.json";

/// Output folder → source file.
type Index = BTreeMap<String, String>;

fn load(index_file: &Path) -> Index {
    std::fs::read_to_string(index_file)
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_default()
}

fn save(index_file: &Path, index: &Index) -> std::io::Result<()> {
    let tmp = index_file.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(index)?)?;
    std::fs::rename(&tmp, index_file)
}

fn key(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

/// The folder for `source`: the one it already has, or the first free name.
/// An existing folder of unknown origin counts as taken, so nothing in it is
/// ever overwritten.
pub fn locate(output_dir: &Path, source: &JobSource, index_file: &Path) -> PathBuf {
    locate_in(output_dir, source, &load(index_file))
}

fn locate_in(output_dir: &Path, source: &JobSource, index: &Index) -> PathBuf {
    let name = output_folder_name(source.display_name(), source.video_id());
    let first = output_dir.join(&name);
    let JobSource::LocalFile { path } = source else {
        return first;
    };
    let source_key = key(path);
    let mut free = None;
    let mut candidate = first;
    for n in 2.. {
        if !candidate.exists() {
            free = Some(candidate);
            break;
        }
        if index.get(&key(&candidate)) == Some(&source_key) {
            return candidate;
        }
        candidate = output_dir.join(format!("{name} ({n})"));
    }
    free.expect("the loop only ends on a free name")
}

/// [`locate`], and remember the choice for local files.
pub fn claim(output_dir: &Path, source: &JobSource, index_file: &Path) -> PathBuf {
    let mut index = load(index_file);
    let folder = locate_in(output_dir, source, &index);
    if let JobSource::LocalFile { path } = source
        && index.insert(key(&folder), key(path)) != Some(key(path))
        && let Err(e) = save(index_file, &index)
    {
        tracing::warn!("Couldn't save {}: {e}", index_file.display());
    }
    folder
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_named_files_get_their_own_folders() {
        let root = std::env::temp_dir().join(format!("tendril-folder-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let out = root.join("out");
        std::fs::create_dir_all(&out).unwrap();
        let index = root.join(INDEX_FILE);
        let local = |p: &str| JobSource::LocalFile { path: p.into() };
        let run = |source: &JobSource| {
            let folder = claim(&out, source, &index);
            std::fs::create_dir_all(&folder).unwrap();
            folder
        };

        let (a, b) = (local("/A/01 Intro.flac"), local("/B/01 Intro.flac"));
        assert_eq!(run(&a), out.join("01 Intro"));
        assert_eq!(run(&b), out.join("01 Intro (2)"));
        // Redoing either goes back to its own folder.
        assert_eq!(run(&a), out.join("01 Intro"));
        assert_eq!(run(&b), out.join("01 Intro (2)"));
        assert_eq!(locate(&out, &b, &index), out.join("01 Intro (2)"));

        // A folder from before the index existed is left alone.
        std::fs::create_dir_all(out.join("old")).unwrap();
        assert_eq!(run(&local("/A/old.wav")), out.join("old (2)"));

        // YouTube folders are unique by ID and always reused.
        let yt = JobSource::Youtube {
            video_id: "abc".into(),
            title: "Song".into(),
        };
        assert_eq!(run(&yt), out.join("Song (abc)"));
        assert_eq!(run(&yt), out.join("Song (abc)"));
        let _ = std::fs::remove_dir_all(&root);
    }
}
