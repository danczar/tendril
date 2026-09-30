// PyTorch has no Intel macOS wheels past 2.2, so the demucs environment
// Tendril manages can't be installed there.
#[cfg(all(target_os = "macos", not(target_arch = "aarch64")))]
compile_error!("Tendril supports Apple Silicon Macs only");

pub mod audio;
pub mod config;
pub mod deps;
pub mod dirs;
pub mod error;
pub mod pipeline;
pub mod process;
pub mod progress;
pub mod splitter;
pub mod youtube;
