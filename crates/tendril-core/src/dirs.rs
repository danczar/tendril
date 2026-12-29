use std::path::{Path, PathBuf};

use directories::ProjectDirs;

/// Platform-appropriate directories for Tendril data.
#[derive(Clone)]
pub struct AppDirs {
    /// Config files (e.g. settings.toml).
    pub config_dir: PathBuf,
    /// Persistent data: models, downloaded binaries.
    pub data_dir: PathBuf,
    /// Cache: temporary downloads, intermediate audio files.
    pub cache_dir: PathBuf,
}

impl AppDirs {
    /// Resolve platform directories and create them if needed.
    pub fn resolve() -> std::io::Result<Self> {
        let proj = ProjectDirs::from("com", "tendril", "Tendril").ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::NotFound, "no home directory")
        })?;

        let dirs = Self {
            config_dir: proj.config_dir().to_path_buf(),
            data_dir: proj.data_dir().to_path_buf(),
            cache_dir: proj.cache_dir().to_path_buf(),
        };
        dirs.ensure_created()?;
        Ok(dirs)
    }

    fn ensure_created(&self) -> std::io::Result<()> {
        std::fs::create_dir_all(&self.config_dir)?;
        std::fs::create_dir_all(&self.data_dir)?;
        std::fs::create_dir_all(&self.cache_dir)?;
        std::fs::create_dir_all(self.log_dir())?;
        Ok(())
    }

    /// Directory where log files are written.
    pub fn log_dir(&self) -> PathBuf {
        self.data_dir.join("logs")
    }

    /// Path to the log file for the current session.
    pub fn log_file(&self) -> PathBuf {
        self.log_dir().join("tendril.log")
    }

    /// Directory where external binaries (ffmpeg, yt-dlp) are stored.
    pub fn bin_dir(&self) -> PathBuf {
        self.data_dir.join("bin")
    }

    /// Directory where the separation models are stored.
    pub fn models_dir(&self) -> PathBuf {
        self.data_dir.join("models")
    }

    /// Directory where the bundled Python environment lives.
    pub fn demucs_dir(&self) -> PathBuf {
        self.data_dir.join("demucs")
    }

    /// Path to the bundled Python binary.
    pub fn python_bin(&self) -> PathBuf {
        let demucs = self.demucs_dir();
        if cfg!(target_os = "windows") {
            demucs.join("python").join("python.exe")
        } else {
            demucs.join("python").join("bin").join("python3")
        }
    }

    /// Default output directory for separated stems.
    ///
    /// Falls back to the current working directory if no home is available
    /// — `Config::default()` calls this and can't return a Result.
    pub fn default_output_dir() -> PathBuf {
        directories::UserDirs::new()
            .map(|u| {
                u.audio_dir()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| u.home_dir().join("Music"))
            })
            .unwrap_or_else(|| PathBuf::from("."))
            .join("Tendril")
    }
}
