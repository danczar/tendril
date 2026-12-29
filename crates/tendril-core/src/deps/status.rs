use std::path::{Path, PathBuf};

use crate::config::ModelVariant;
use crate::dirs::AppDirs;

/// A dependency Tendril manages (or, for ffmpeg, may borrow from the system).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dep {
    Python,
    PyTorch,
    /// Stem Fission's weights. Tracked only while it's the selected model.
    StemFission,
    /// Tracked only while a Demucs model is selected.
    Demucs,
    YtDlp,
    Deno,
    Ffmpeg,
}

impl Dep {
    /// Display order in the dependency panel.
    pub const ALL: [Dep; 7] = [
        Dep::Python,
        Dep::PyTorch,
        Dep::StemFission,
        Dep::Demucs,
        Dep::YtDlp,
        Dep::Deno,
        Dep::Ffmpeg,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Dep::Python => "Python",
            Dep::PyTorch => "PyTorch",
            Dep::StemFission => "Stem Fission",
            Dep::Demucs => "demucs",
            Dep::YtDlp => "yt-dlp",
            Dep::Deno => "Deno",
            Dep::Ffmpeg => "ffmpeg",
        }
    }

    pub fn from_name(name: &str) -> Option<Dep> {
        Dep::ALL.into_iter().find(|d| d.name() == name)
    }

    /// The dependency a model runs on. Only the selected model's is shown,
    /// installed and updated.
    pub fn for_model(model: ModelVariant) -> Dep {
        match model {
            ModelVariant::StemFission => Dep::StemFission,
            ModelVariant::HtdemucsFineTuned | ModelVariant::Htdemucs => Dep::Demucs,
        }
    }

    /// Whether this is a dependency of `model`; everything but the other
    /// models' own dependencies is.
    pub fn used_by(self, model: ModelVariant) -> bool {
        !matches!(self, Dep::StemFission | Dep::Demucs) || self == Dep::for_model(model)
    }
}

/// Installation state of a dependency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DepState {
    /// Installed and managed by Tendril, at an acceptable version.
    Installed,
    /// A working system ffmpeg; never modified by Tendril.
    System,
    /// Installed, but not the version this Tendril release requires
    /// (Python, PyTorch, managed ffmpeg, a too-old demucs). Fixed by Install/Repair.
    Mismatch,
    /// Not installed.
    Missing,
}

/// Status of a single dependency for UI display.
#[derive(Debug, Clone)]
pub struct DependencyStatus {
    pub dep: Dep,
    pub state: DepState,
    /// Version found on disk.
    pub version: Option<String>,
    /// Version this Tendril release requires, for pinned deps.
    pub required_version: Option<String>,
    /// Newest upstream version, for floating deps (demucs, yt-dlp), once
    /// an update check has run.
    pub latest_version: Option<String>,
    pub update_available: bool,
    /// Where the dependency lives on disk. For ffmpeg this is the resolved
    /// binary — managed or system — so the UI shows what the pipeline runs.
    pub location: Option<PathBuf>,
    /// Why the last install/update of this dependency failed, or why an
    /// update was held back.
    pub error: Option<String>,
}

impl DependencyStatus {
    fn new(dep: Dep, state: DepState) -> Self {
        Self {
            dep,
            state,
            version: None,
            required_version: None,
            latest_version: None,
            update_available: false,
            location: None,
            error: None,
        }
    }

    pub fn name(&self) -> &'static str {
        self.dep.name()
    }

    /// Missing or at the wrong version — what Install/Repair would fix.
    pub fn needs_install(&self) -> bool {
        matches!(self.state, DepState::Missing | DepState::Mismatch)
    }
}

/// Probe every dependency's real on-disk state.
///
/// This is the single source of truth — nothing is cached between calls
/// except the yt-dlp and ffmpeg sidecar files written next to the binaries
/// they describe. Versions come from the filesystem where possible (pip's
/// `.dist-info` folders) and short `--version` subprocesses otherwise, so
/// this blocks for tens of milliseconds: call it off the UI thread.
pub fn probe_all(dirs: &AppDirs) -> Vec<DependencyStatus> {
    Dep::ALL.into_iter().map(|dep| probe(dirs, dep)).collect()
}

fn probe(dirs: &AppDirs, dep: Dep) -> DependencyStatus {
    use super::demucs_bundle as bundle;

    match dep {
        Dep::Python => {
            let bin = dirs.python_bin();
            let mut s = DependencyStatus::new(dep, DepState::Missing);
            s.required_version = Some(bundle::PYTHON_VERSION.into());
            if bin.exists() {
                s.version = bundle::python_version(&bin);
                s.state = if s.version.as_deref() == Some(bundle::PYTHON_VERSION) {
                    DepState::Installed
                } else {
                    DepState::Mismatch
                };
                s.location = Some(bin);
            }
            s
        }
        Dep::PyTorch => {
            let site = bundle::site_packages_dir(dirs);
            let mut s = DependencyStatus::new(dep, DepState::Missing);
            s.required_version = Some(bundle::TORCH_VERSION.into());
            if !dirs.python_bin().exists() {
                return s;
            }
            let torch = installed_package_version(&site, "torch");
            if let Some(v) = &torch {
                s.state = if bundle::matches_pin(v, bundle::TORCH_VERSION) {
                    DepState::Installed
                } else {
                    DepState::Mismatch
                };
                s.version = torch;
                let dir = site.join("torch");
                s.location = dir.is_dir().then_some(dir);
            }
            s
        }
        Dep::StemFission => {
            let models_dir = dirs.models_dir();
            let mut s = DependencyStatus::new(dep, DepState::Missing);
            if super::fission::installed(&models_dir) {
                s.state = DepState::Installed;
                s.version = Some(super::fission::MODEL_VERSION.into());
                s.location = Some(super::fission::weights_dir(&models_dir));
            }
            s
        }
        Dep::Demucs => {
            let site = bundle::site_packages_dir(dirs);
            let mut s = DependencyStatus::new(dep, DepState::Missing);
            if dirs.python_bin().exists()
                && let Some(v) = installed_package_version(&site, "demucs")
            {
                s.state = if super::version_compare::at_least(&v, bundle::DEMUCS_MIN_VERSION) {
                    DepState::Installed
                } else {
                    s.required_version = Some(bundle::DEMUCS_MIN_VERSION.into());
                    DepState::Mismatch
                };
                s.version = Some(v);
                let dir = site.join("demucs");
                s.location = dir.is_dir().then_some(dir);
            }
            s
        }
        Dep::YtDlp => {
            let bin = dirs.bin_dir().join(super::ytdlp_binary_name());
            let mut s = DependencyStatus::new(dep, DepState::Missing);
            if bin.exists() {
                s.state = DepState::Installed;
                s.version = super::ytdlp::installed_version(&bin);
                s.location = Some(bin);
            }
            s
        }
        Dep::Deno => {
            let bin = super::deno::path(&dirs.bin_dir());
            let mut s = DependencyStatus::new(dep, DepState::Missing);
            s.required_version = Some(super::deno::DENO_VERSION.into());
            if bin.exists() {
                s.version = super::deno::version(&bin);
                s.state = if s.version.as_deref() == Some(super::deno::DENO_VERSION) {
                    DepState::Installed
                } else {
                    DepState::Mismatch
                };
                s.location = Some(bin);
            }
            s
        }
        Dep::Ffmpeg => super::ffmpeg::status(&dirs.bin_dir()),
    }
}

/// Version of an installed pip package, read from its `.dist-info` folder
/// name (`torch-2.7.1.dist-info`, `torch-2.7.1+cu126.dist-info`). Avoids
/// starting Python — `import torch` alone takes seconds.
pub(crate) fn installed_package_version(site_packages: &Path, package: &str) -> Option<String> {
    let normalize = |s: &str| s.to_ascii_lowercase().replace(['-', '.'], "_");
    let want = normalize(package);
    std::fs::read_dir(site_packages)
        .ok()?
        .filter_map(|e| e.ok())
        .find_map(|entry| {
            let name = entry.file_name();
            let stem = name.to_str()?.strip_suffix(".dist-info")?;
            // Wheel names can't contain '-', so the first one splits
            // name from version.
            let (pkg, version) = stem.split_once('-')?;
            (normalize(pkg) == want).then(|| version.to_string())
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_versions_from_dist_info() {
        let dir = std::env::temp_dir().join(format!("tendril-distinfo-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for d in [
            "torch-2.7.1+cu126.dist-info",
            "torchaudio-2.7.1.dist-info",
            "demucs-4.1.0.dist-info",
            "huggingface_hub-0.30.0.dist-info",
            "torch",
        ] {
            std::fs::create_dir_all(dir.join(d)).unwrap();
        }

        assert_eq!(
            installed_package_version(&dir, "torch").as_deref(),
            Some("2.7.1+cu126")
        );
        assert_eq!(
            installed_package_version(&dir, "torchaudio").as_deref(),
            Some("2.7.1")
        );
        assert_eq!(
            installed_package_version(&dir, "huggingface-hub").as_deref(),
            Some("0.30.0")
        );
        assert_eq!(installed_package_version(&dir, "soundfile"), None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
