use std::collections::HashMap;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use tendril_core::config::Config;
use tendril_core::deps::DepsService;
use tendril_core::dirs::AppDirs;
use tendril_core::pipeline::queue::JobQueue;
use tendril_core::youtube::search::RustyPipe;
use tendril_core::youtube::search::SearchResult;

/// Shared application state accessible from both UI callbacks and async tasks.
pub struct AppState {
    pub config: Config,
    pub dirs: AppDirs,
    pub queue: JobQueue,
    /// YouTube client, built once so its cache lives in the app cache dir.
    pub yt: RustyPipe,
    pub deps: DepsService,
    /// All search results from the last query.
    pub search_results: Vec<SearchResult>,
    /// Raw thumbnail bytes keyed by video_id (Send-safe, decoded on UI thread).
    pub thumbnail_cache: HashMap<String, Vec<u8>>,
    /// Monotonic counter that invalidates in-flight searches and thumbnail
    /// fetches. Bumped on every new search dispatch and on clear.
    pub search_generation: Arc<AtomicU64>,
}

impl AppState {
    pub fn new(config: Config, dirs: AppDirs, yt: RustyPipe, deps: DepsService) -> Self {
        Self {
            config,
            dirs,
            queue: JobQueue::new(),
            yt,
            deps,
            search_results: Vec::new(),
            thumbnail_cache: HashMap::new(),
            search_generation: Arc::new(AtomicU64::new(0)),
        }
    }
}

/// Handle to the app state shared between UI callbacks and async tasks.
///
/// `lock()` recovers from poisoning instead of propagating it: a panic in one
/// callback or task must not turn every later lock into a panic, which would
/// silently kill the pipeline runner and freeze the queue.
#[derive(Clone)]
pub struct SharedState(Arc<Mutex<AppState>>);

impl SharedState {
    pub fn lock(&self) -> MutexGuard<'_, AppState> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

pub fn create_shared_state(
    config: Config,
    dirs: AppDirs,
    yt: RustyPipe,
    deps: DepsService,
) -> SharedState {
    SharedState(Arc::new(Mutex::new(AppState::new(config, dirs, yt, deps))))
}
