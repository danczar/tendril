//! Subprocess construction shared by every tool Tendril shells out to
//! (ffmpeg, ffprobe, yt-dlp, the bundled Python).

use std::ffi::OsStr;

use tokio::io::{AsyncBufReadExt, AsyncRead, BufReader};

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
    // Python otherwise uses the Windows code page for its output, and demucs
    // crashes printing a song name that page can't represent. Other tools
    // ignore this.
    cmd.env("PYTHONUTF8", "1");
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

/// Reads a child's output line by line, whatever its encoding.
///
/// tokio's own `lines()` stops with an error at the first byte that isn't
/// UTF-8 (an accented folder name in a Windows code page, say). The reader is
/// then dropped, which closes the pipe and kills the child mid-write. Here
/// such bytes become U+FFFD and reading carries on.
pub struct LossyLines<R> {
    reader: BufReader<R>,
}

pub fn lossy_lines<R: AsyncRead + Unpin>(reader: R) -> LossyLines<R> {
    LossyLines {
        reader: BufReader::new(reader),
    }
}

impl<R: AsyncRead + Unpin> LossyLines<R> {
    /// The next line without its line ending, or `None` at the end.
    pub async fn next_line(&mut self) -> std::io::Result<Option<String>> {
        let mut buf = Vec::new();
        if self.reader.read_until(b'\n', &mut buf).await? == 0 {
            return Ok(None);
        }
        if buf.last() == Some(&b'\n') {
            buf.pop();
            if buf.last() == Some(&b'\r') {
                buf.pop();
            }
        }
        Ok(Some(String::from_utf8_lossy(&buf).into_owned()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn lines_survive_bytes_that_are_not_utf8() {
        let mut lines = lossy_lines(&b"C:\\Users\\Jos\xe9\r\nnext\n\nlast"[..]);
        let mut got = Vec::new();
        while let Some(line) = lines.next_line().await.unwrap() {
            got.push(line);
        }
        assert_eq!(got, ["C:\\Users\\Jos\u{fffd}", "next", "", "last"]);
    }
}
