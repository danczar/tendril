#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

slint::include_modules!();

mod bridge;
mod models;
mod state;

use anyhow::Result;

fn main() -> Result<()> {
    // Resolve directories first so logging can write to a file under data_dir.
    let dirs = tendril_core::dirs::AppDirs::resolve()?;

    init_logging(&dirs);
    tracing::info!("Starting Tendril v{}", env!("CARGO_PKG_VERSION"));

    // Off the main thread: leftovers can be many large files.
    {
        let dirs = dirs.clone();
        std::thread::spawn(move || {
            use tendril_core::pipeline::sweep;
            sweep::sweep_stale(&dirs.cache_dir, &dirs.models_dir(), sweep::MIN_AGE);
            sweep::remove_retired_model(&dirs.models_dir());
        });
    }

    let config = tendril_core::config::Config::load(&dirs.config_dir)?;

    let yt = tendril_core::youtube::search::client(&dirs.cache_dir)?;

    // Tokio runtime for async work alongside Slint's event loop
    let rt = tokio::runtime::Runtime::new()?;

    // Probes installed dependencies, then silently fetches missing
    // ffmpeg/yt-dlp/Deno and runs the daily yt-dlp update check.
    let deps = tendril_core::deps::DepsService::start(
        dirs.clone(),
        rt.handle().clone(),
        config.model_variant,
    );

    // Build shared state
    let shared = state::create_shared_state(config, dirs, yt, deps.clone());

    // Slint creates every winit window with `transparent: true`. On macOS 27
    // that leaves the titlebar and frame unpainted, so the traffic lights float
    // over whatever is behind the window. We never use window transparency.
    #[cfg(target_os = "macos")]
    slint::BackendSelector::new()
        .with_winit_window_attributes_hook(|attrs| attrs.with_transparent(false))
        .select()?;

    // Create UI
    let window = MainWindow::new()?;
    window.set_app_version(env!("CARGO_PKG_VERSION").into());

    // Set initial state from config
    {
        let state = shared.lock();
        window.set_output_dir(state.config.output_dir.display().to_string().into());
        window.set_format_index(match state.config.output_format {
            tendril_core::config::OutputFormat::Wav => 0,
            tendril_core::config::OutputFormat::Flac => 1,
            tendril_core::config::OutputFormat::Alac => 2,
            tendril_core::config::OutputFormat::Mp3 => 3,
            tendril_core::config::OutputFormat::Aac => 4,
        });
        window.set_gpu_index(match state.config.gpu_backend {
            tendril_core::config::GpuBackend::Cpu => 1,
            _ => 0,
        });
        window.set_model_index(match state.config.model_variant {
            tendril_core::config::ModelVariant::StemFission => 0,
            tendril_core::config::ModelVariant::HtdemucsFineTuned => 1,
            tendril_core::config::ModelVariant::Htdemucs => 2,
        });
        window.set_preserve_full_mix(state.config.preserve_full_mix);
        window.set_create_instrumental(state.config.create_instrumental);
        window.set_target_lufs(state.config.target_lufs.round() as i32);
    }

    // Wire callbacks
    bridge::connect_callbacks(&window, shared.clone(), rt.handle().clone());

    // Hook winit events for file drag-and-drop
    {
        use slint::winit_030::WinitWindowAccessor;
        let weak = window.as_weak();
        window.window().on_winit_window_event(move |_win, event| {
            match event {
                slint::winit_030::winit::event::WindowEvent::HoveredFile(_) => {
                    if let Some(w) = weak.upgrade() {
                        w.set_drop_hovering(true);
                    }
                }
                slint::winit_030::winit::event::WindowEvent::HoveredFileCancelled => {
                    if let Some(w) = weak.upgrade() {
                        w.set_drop_hovering(false);
                    }
                }
                slint::winit_030::winit::event::WindowEvent::DroppedFile(path) => {
                    if let Some(w) = weak.upgrade() {
                        w.set_drop_hovering(false);
                        w.invoke_file_dropped(path.to_string_lossy().to_string().into());
                    }
                }
                _ => return slint::winit_030::EventResult::Propagate,
            }
            slint::winit_030::EventResult::Propagate
        });
    }

    // Start pipeline runner (processes queued jobs in background)
    bridge::start_pipeline_runner(shared.clone(), rt.handle().clone(), window.as_weak());

    // Start progress timer (refreshes queue UI every 250ms)
    bridge::start_progress_timer(&window, shared.clone());

    // Mirror dependency state into the UI for the rest of the session.
    window.set_status_message("Checking dependencies...".into());
    bridge::start_deps_watcher(&deps, rt.handle(), window.as_weak());

    // Run the Slint event loop (blocks until window is closed)
    window.run()?;

    tracing::info!("Shutting down");
    Ok(())
}

/// Set up logging: human-readable lines to stderr (for terminal runs) plus a
/// persistent debug log file under the app data dir (for bundled `.app` runs
/// that have no console).
///
/// Levels:
/// - stderr defaults to info for both crates. Passing `debug` / `-v` / `--verbose`
///   on the command line, or setting `RUST_LOG`, raises it to debug across the
///   tendril crates (including yt-dlp and pip output).
/// - the file always captures debug-level detail regardless, so a failed
///   download leaves a complete record to inspect afterwards.
fn init_logging(dirs: &tendril_core::dirs::AppDirs) {
    use tracing_subscriber::{EnvFilter, fmt, prelude::*};

    // The UI crate's binary is named `Tendril`, so its events carry targets
    // like `Tendril::bridge` — not `tendril_ui`. Targets match by
    // case-sensitive prefix, so the bin needs its own directive or every
    // UI-side event (job failures, dep update errors) is filtered out.
    const DEBUG_DIRECTIVES: &str = "Tendril=debug,tendril_core=debug,deps=debug";

    let debug_flag = std::env::args()
        .skip(1)
        .any(|a| matches!(a.as_str(), "debug" | "-d" | "--debug" | "-v" | "--verbose"));
    let stderr_default = if debug_flag {
        DEBUG_DIRECTIVES
    } else {
        "Tendril=info,tendril_core=info"
    };

    let stderr_layer = fmt::layer().with_writer(std::io::stderr).with_filter(
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(stderr_default)),
    );

    let log_path = dirs.log_file();
    let file_layer = std::fs::File::create(&log_path).ok().map(|file| {
        let filter = EnvFilter::new(
            std::env::var("RUST_LOG").unwrap_or_else(|_| DEBUG_DIRECTIVES.to_string()),
        );
        // `Arc<File>` writes through a shared handle, so there's no per-event
        // `try_clone` that could fail (and panic) when file descriptors run out.
        fmt::layer()
            .with_ansi(false)
            .with_writer(std::sync::Arc::new(file))
            .with_filter(filter)
    });
    let logging_to_file = file_layer.is_some();

    tracing_subscriber::registry()
        .with(stderr_layer)
        .with(file_layer)
        .init();

    if logging_to_file {
        tracing::info!("Debug log: {}", log_path.display());
    } else {
        tracing::warn!("Could not open log file at {}", log_path.display());
    }
}
