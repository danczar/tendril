//! Subprocess construction shared by every tool Tendril shells out to
//! (ffmpeg, ffprobe, yt-dlp, the bundled Python).

use std::ffi::OsStr;

/// `CREATE_NO_WINDOW`: the release build is a GUI-subsystem exe with no
/// console, so without this flag Windows opens a console window for every
/// console-subsystem child it spawns.
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// An async command that is killed when its handle is dropped and never
/// opens a console window on Windows.
///
/// `kill_on_drop` is what makes pipeline stages cancellable: dropping the
/// stage's future (on cancel, or when the runtime shuts down at quit) kills
/// the child instead of leaving it running and holding the GPU or a file.
pub fn command(program: impl AsRef<OsStr>) -> tokio::process::Command {
    let mut cmd = tokio::process::Command::new(program);
    cmd.kill_on_drop(true);
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);
    cmd
}

/// Blocking counterpart of [`command`] for quick synchronous probes
/// (`ffmpeg -version`). These run to completion, so only the console flag
/// applies.
pub fn std_command(program: impl AsRef<OsStr>) -> std::process::Command {
    #[allow(unused_mut)]
    let mut cmd = std::process::Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}
