//! The one dependency manager for the app.
//!
//! Every install and update runs on a single worker task, one at a time, and
//! every change is published as a [`DepsSnapshot`] on a watch channel. The UI
//! renders snapshots and sends requests; it never tracks dependency state of
//! its own. Reading the snapshot never waits on a running operation.
//!
//! Dependency changes and pipeline jobs are mutually exclusive via `gate`:
//! jobs hold it shared (see [`DepsService::job_guard`]), operations hold it
//! exclusively. tokio's `RwLock` is fair, so an operation requested while a
//! job runs starts right after that job, before the next one.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tokio::runtime::Handle;
use tokio::sync::{OwnedRwLockReadGuard, OwnedRwLockWriteGuard, RwLock, mpsc, watch};

use super::demucs_bundle::{self, DemucsUpdate};
use super::status::{Dep, DepState, DependencyStatus};
use super::{deno, ffmpeg, update_check, version_compare, ytdlp};
use crate::dirs::AppDirs;
use crate::error::DependencyError;

/// How often yt-dlp checks for a new release on its own.
const YTDLP_AUTO_UPDATE_INTERVAL: Duration = Duration::from_secs(24 * 60 * 60);

/// Small persisted state that isn't about what's installed.
const STATE_FILE: &str = "deps-state.json";

/// What the dependency manager is doing right now.
#[derive(Debug, Clone, PartialEq)]
pub enum Activity {
    Idle,
    /// An operation is queued behind a running job.
    Waiting,
    /// `progress` is 0.0 when the step can't report a fraction.
    Working {
        label: String,
        progress: f32,
    },
}

/// Everything the UI needs to draw the dependency panel.
#[derive(Debug, Clone)]
pub struct DepsSnapshot {
    pub items: Vec<DependencyStatus>,
    /// False until the first probe finishes.
    pub probed: bool,
    pub activity: Activity,
    /// An update check is in flight.
    pub checking: bool,
}

impl DepsSnapshot {
    pub fn get(&self, dep: Dep) -> Option<&DependencyStatus> {
        self.items.iter().find(|s| s.dep == dep)
    }

    fn state(&self, dep: Dep) -> DepState {
        self.get(dep).map_or(DepState::Missing, |s| s.state)
    }

    /// Whether a job can run: the Python stack at its pins, plus some
    /// working ffmpeg and yt-dlp. Deno only makes yt-dlp more reliable, so a
    /// failed Deno install doesn't block jobs.
    pub fn ready(&self) -> bool {
        [Dep::Python, Dep::PyTorch, Dep::Demucs]
            .into_iter()
            .all(|d| self.state(d) == DepState::Installed)
            && self.state(Dep::Ffmpeg) != DepState::Missing
            && self.state(Dep::YtDlp) != DepState::Missing
    }

    /// Anything missing or at the wrong version.
    pub fn needs_install(&self) -> bool {
        self.items.iter().any(DependencyStatus::needs_install)
    }

    /// Label for the panel's main button, or `None` when nothing needs doing.
    pub fn install_action(&self) -> Option<&'static str> {
        if self.items.iter().any(|s| s.state == DepState::Missing) {
            Some("Install Dependencies")
        } else if self.items.iter().any(|s| s.state == DepState::Mismatch) {
            Some("Repair Dependencies")
        } else {
            None
        }
    }

    pub fn busy(&self) -> bool {
        self.activity != Activity::Idle
    }
}

enum Op {
    /// Install everything missing or mismatched. `heavy` includes the
    /// Python/PyTorch/demucs stack; without it only ffmpeg, yt-dlp and Deno, which
    /// are small enough to fetch silently at startup.
    Install {
        heavy: bool,
    },
    Update(Dep),
    AutoUpdateYtdlp,
}

/// Mutable state behind the snapshot.
struct Shared {
    probed: Vec<DependencyStatus>,
    probed_once: bool,
    latest: HashMap<Dep, String>,
    errors: HashMap<Dep, String>,
    /// Latest versions an update already failed to reach (demucs needing a
    /// newer PyTorch). Their update arrow stays hidden until a newer one.
    held: HashMap<Dep, String>,
    activity: Activity,
    checking: bool,
}

struct Inner {
    dirs: AppDirs,
    client: reqwest::Client,
    rt: Handle,
    ops: mpsc::UnboundedSender<Op>,
    snapshot: watch::Sender<DepsSnapshot>,
    gate: Arc<RwLock<()>>,
    shared: Mutex<Shared>,
}

/// Handle to the dependency manager. Cheap to clone.
#[derive(Clone)]
pub struct DepsService {
    inner: Arc<Inner>,
}

impl DepsService {
    /// Start the worker, probe what's installed, then silently fetch any
    /// missing ffmpeg/yt-dlp/Deno and run the daily yt-dlp update check.
    pub fn start(dirs: AppDirs, rt: Handle) -> Self {
        // Superseded by live probing; nothing reads it any more.
        let _ = std::fs::remove_file(dirs.data_dir.join("versions.json"));

        let (ops, mut ops_rx) = mpsc::unbounded_channel();
        let (snapshot, _) = watch::channel(DepsSnapshot {
            items: Vec::new(),
            probed: false,
            activity: Activity::Idle,
            checking: false,
        });
        let inner = Arc::new(Inner {
            dirs,
            client: super::build_client(),
            rt: rt.clone(),
            ops,
            snapshot,
            gate: Arc::new(RwLock::new(())),
            shared: Mutex::new(Shared {
                probed: Vec::new(),
                probed_once: false,
                latest: HashMap::new(),
                errors: HashMap::new(),
                held: HashMap::new(),
                activity: Activity::Idle,
                checking: false,
            }),
        });

        let worker = inner.clone();
        rt.spawn(async move {
            worker.reprobe().await;
            while let Some(op) = ops_rx.recv().await {
                worker.run(op).await;
            }
        });

        let service = Self { inner };
        service.send(Op::Install { heavy: false });
        service.send(Op::AutoUpdateYtdlp);
        service
    }

    pub fn subscribe(&self) -> watch::Receiver<DepsSnapshot> {
        self.inner.snapshot.subscribe()
    }

    pub fn snapshot(&self) -> DepsSnapshot {
        self.inner.snapshot.borrow().clone()
    }

    /// Install or repair everything, including the Python stack.
    pub fn install(&self) {
        self.send(Op::Install { heavy: true });
    }

    /// Update a floating dependency (demucs, yt-dlp) to its latest version.
    pub fn update(&self, dep: Dep) {
        self.send(Op::Update(dep));
    }

    /// Look up the latest demucs and yt-dlp versions. Runs alongside any
    /// operation rather than queueing behind it.
    pub fn check_for_updates(&self) {
        let inner = self.inner.clone();
        {
            let mut s = inner.shared();
            if s.checking {
                return;
            }
            s.checking = true;
        }
        inner.publish();
        self.inner.rt.spawn(async move {
            let (demucs, ytdlp) = tokio::join!(
                update_check::demucs_latest(&inner.client),
                update_check::ytdlp_latest(&inner.client),
            );
            {
                let mut s = inner.shared();
                s.checking = false;
                for (dep, latest) in [(Dep::Demucs, demucs), (Dep::YtDlp, ytdlp)] {
                    if let Some(v) = latest {
                        s.latest.insert(dep, v);
                    }
                }
            }
            inner.publish();
        });
    }

    /// Held by the pipeline for the length of a job, so no dependency changes
    /// under it. Waits for any running dependency operation to finish.
    pub async fn job_guard(&self) -> OwnedRwLockReadGuard<()> {
        self.inner.gate.clone().read_owned().await
    }

    /// Whether a job can run, waiting for the first probe if it hasn't
    /// finished yet (a job queued in the first moments after launch).
    pub async fn ready(&self) -> bool {
        let mut rx = self.subscribe();
        match rx.wait_for(|s| s.probed).await {
            Ok(snap) => snap.ready(),
            Err(_) => false,
        }
    }

    fn send(&self, op: Op) {
        let _ = self.inner.ops.send(op);
    }
}

impl Inner {
    fn shared(&self) -> MutexGuard<'_, Shared> {
        self.shared.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Rebuild the snapshot from `Shared` and publish it.
    fn publish(&self) {
        let snap = {
            let s = self.shared();
            let items = s
                .probed
                .iter()
                .cloned()
                .map(|mut item| {
                    item.error = s.errors.get(&item.dep).cloned();
                    item.latest_version = s.latest.get(&item.dep).cloned();
                    item.update_available = matches!(item.dep, Dep::Demucs | Dep::YtDlp)
                        && item.state == DepState::Installed
                        && item.latest_version.as_deref().is_some_and(|latest| {
                            !version_compare::opt_version_eq(item.version.as_deref(), latest)
                                && s.held.get(&item.dep).map(String::as_str) != Some(latest)
                        });
                    item
                })
                .collect();
            DepsSnapshot {
                items,
                probed: s.probed_once,
                activity: s.activity.clone(),
                checking: s.checking,
            }
        };
        self.snapshot.send_replace(snap);
    }

    fn set_activity(&self, activity: Activity) {
        self.shared().activity = activity;
        self.publish();
    }

    fn working(&self, progress: f32, label: &str) {
        self.set_activity(Activity::Working {
            label: label.to_string(),
            progress,
        });
    }

    fn record(&self, dep: Dep, result: Result<(), DependencyError>) -> bool {
        match result {
            Ok(()) => true,
            Err(e) => {
                tracing::error!("{} install/update failed: {e}", dep.name());
                self.shared().errors.insert(dep, e.to_string());
                false
            }
        }
    }

    async fn reprobe(&self) -> Vec<DependencyStatus> {
        let dirs = self.dirs.clone();
        let items = tokio::task::spawn_blocking(move || super::status::probe_all(&dirs))
            .await
            .unwrap_or_default();
        {
            let mut s = self.shared();
            s.probed = items.clone();
            s.probed_once = true;
        }
        self.publish();
        items
    }

    /// Take the gate exclusively, showing "waiting" while a job holds it.
    async fn exclusive(&self) -> OwnedRwLockWriteGuard<()> {
        match self.gate.clone().try_write_owned() {
            Ok(guard) => guard,
            Err(_) => {
                self.set_activity(Activity::Waiting);
                self.gate.clone().write_owned().await
            }
        }
    }

    async fn run(&self, op: Op) {
        let gate = match op {
            Op::Install { heavy } => self.install(heavy).await,
            Op::Update(dep) => self.update(dep).await,
            Op::AutoUpdateYtdlp => self.auto_update_ytdlp().await,
        };
        self.finish(gate).await;
    }

    /// Publish what's installed now, and only then let waiting jobs in. A job
    /// checks `ready()` as soon as it gets the gate, so opening it any earlier
    /// would fail that job on the status from before the operation.
    async fn finish(&self, gate: Option<OwnedRwLockWriteGuard<()>>) {
        self.reprobe().await;
        self.set_activity(Activity::Idle);
        drop(gate);
    }

    // The operations below return the gate if they took it, for `finish`.

    async fn install(&self, heavy: bool) -> Option<OwnedRwLockWriteGuard<()>> {
        let items = self.reprobe().await;
        let needs = |dep: Dep| {
            items
                .iter()
                .find(|s| s.dep == dep)
                .is_some_and(DependencyStatus::needs_install)
        };
        let python = heavy && needs(Dep::Python);
        // A new Python has no packages, so everything above it follows.
        let torch = heavy && (python || needs(Dep::PyTorch));
        let demucs = heavy && (torch || needs(Dep::Demucs));
        let ffmpeg = needs(Dep::Ffmpeg);
        let ytdlp = needs(Dep::YtDlp);
        let deno = needs(Dep::Deno);
        if !(python || torch || demucs || ffmpeg || ytdlp || deno) {
            return None;
        }

        let gate = self.exclusive().await;
        {
            let mut s = self.shared();
            for (dep, on) in [
                (Dep::Python, python),
                (Dep::PyTorch, torch),
                (Dep::Demucs, demucs),
                (Dep::Ffmpeg, ffmpeg),
                (Dep::YtDlp, ytdlp),
                (Dep::Deno, deno),
            ] {
                if on {
                    s.errors.remove(&dep);
                }
            }
        }
        let progress = |f: f32, msg: &str| self.working(f, msg);

        // The Python stack is a chain: stop at the first failure, since
        // every later step needs the one before it.
        let mut ok = true;
        if python {
            ok = self.record(
                Dep::Python,
                demucs_bundle::install_python(&self.client, &self.dirs, &progress).await,
            );
        }
        if ok && torch {
            ok = self.record(
                Dep::PyTorch,
                demucs_bundle::install_torch(&self.dirs, &progress).await,
            );
        }
        if ok && demucs {
            self.record(
                Dep::Demucs,
                demucs_bundle::install_demucs(&self.dirs, &progress).await,
            );
        }

        // The standalone tools don't depend on the Python stack.
        if ffmpeg {
            self.working(0.0, "Installing ffmpeg...");
            let result = ffmpeg::install_managed(&self.client, &self.dirs.bin_dir()).await;
            self.record(Dep::Ffmpeg, result);
        }
        if ytdlp {
            self.working(0.0, "Installing yt-dlp...");
            let result = ytdlp::install(&self.client, &self.dirs.bin_dir())
                .await
                .map(|_| ());
            self.record(Dep::YtDlp, result);
        }
        if deno {
            self.working(0.0, "Installing Deno...");
            let result = deno::install(&self.client, &self.dirs.bin_dir()).await;
            self.record(Dep::Deno, result);
        }
        Some(gate)
    }

    async fn update(&self, dep: Dep) -> Option<OwnedRwLockWriteGuard<()>> {
        match dep {
            Dep::Demucs => {
                let gate = self.exclusive().await;
                self.shared().errors.remove(&dep);
                let latest = self.shared().latest.get(&dep).cloned();
                let progress = |f: f32, msg: &str| self.working(f, msg);
                match demucs_bundle::update_demucs(&self.dirs, latest.as_deref(), &progress).await {
                    Ok(DemucsUpdate::Updated { from, to }) => {
                        tracing::info!("Updated demucs {from} -> {to}");
                    }
                    Ok(DemucsUpdate::Held(msg)) => {
                        tracing::warn!("{msg}");
                        let mut s = self.shared();
                        s.errors.insert(dep, msg);
                        if let Some(latest) = latest {
                            s.held.insert(dep, latest);
                        }
                    }
                    Err(e) => {
                        self.record(dep, Err(e));
                    }
                }
                Some(gate)
            }
            Dep::YtDlp => {
                let gate = self.exclusive().await;
                self.update_ytdlp().await;
                Some(gate)
            }
            // Pinned: changed only by Install/Repair.
            Dep::Python | Dep::PyTorch | Dep::Deno | Dep::Ffmpeg => None,
        }
    }

    async fn update_ytdlp(&self) {
        self.shared().errors.remove(&Dep::YtDlp);
        self.working(0.0, "Updating yt-dlp...");
        match ytdlp::install(&self.client, &self.dirs.bin_dir()).await {
            Ok(version) => {
                self.shared().latest.insert(Dep::YtDlp, version);
                save_ytdlp_checked(&self.dirs);
            }
            Err(e) => {
                self.record(Dep::YtDlp, Err(e));
            }
        }
    }

    /// At most once a day: if a newer yt-dlp exists, install it. YouTube
    /// changes break old yt-dlp releases, so this one keeps itself current.
    async fn auto_update_ytdlp(&self) -> Option<OwnedRwLockWriteGuard<()>> {
        let state = PersistedState::load(&self.dirs);
        let now = unix_now();
        if now.saturating_sub(state.ytdlp_checked) < YTDLP_AUTO_UPDATE_INTERVAL.as_secs() {
            return None;
        }
        let latest = update_check::ytdlp_latest(&self.client).await?;
        self.shared().latest.insert(Dep::YtDlp, latest.clone());
        self.publish();
        save_ytdlp_checked(&self.dirs);

        let installed = self
            .reprobe()
            .await
            .into_iter()
            .find(|s| s.dep == Dep::YtDlp)
            .filter(|s| s.state == DepState::Installed)
            .and_then(|s| s.version);
        // Missing yt-dlp is Install's job; an up-to-date one needs nothing.
        let installed = installed?;
        if version_compare::version_eq_normalized(&installed, &latest) {
            return None;
        }
        tracing::info!("Auto-updating yt-dlp {installed} -> {latest}");
        let gate = self.exclusive().await;
        self.update_ytdlp().await;
        Some(gate)
    }
}

#[derive(Default, Serialize, Deserialize)]
struct PersistedState {
    /// Unix seconds of the last successful yt-dlp release check.
    #[serde(default)]
    ytdlp_checked: u64,
}

impl PersistedState {
    fn load(dirs: &AppDirs) -> Self {
        std::fs::read_to_string(dirs.data_dir.join(STATE_FILE))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default()
    }

    fn save(&self, dirs: &AppDirs) {
        if let Ok(text) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(dirs.data_dir.join(STATE_FILE), text);
        }
    }
}

fn save_ytdlp_checked(dirs: &AppDirs) {
    PersistedState {
        ytdlp_checked: unix_now(),
    }
    .save(dirs);
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(dep: Dep, state: DepState) -> DependencyStatus {
        DependencyStatus {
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

    fn snapshot(states: [DepState; 6]) -> DepsSnapshot {
        DepsSnapshot {
            items: Dep::ALL
                .into_iter()
                .zip(states)
                .map(|(d, s)| item(d, s))
                .collect(),
            probed: true,
            activity: Activity::Idle,
            checking: false,
        }
    }

    /// A job let in after an install must see the new status, not the old.
    #[tokio::test]
    async fn status_is_refreshed_before_waiting_jobs_run() {
        let root = std::env::temp_dir().join(format!("tendril-gate-test-{}", std::process::id()));
        let dirs = AppDirs {
            config_dir: root.clone(),
            data_dir: root.clone(),
            cache_dir: root,
        };
        let (ops, _ops_rx) = mpsc::unbounded_channel();
        let (snapshot_tx, _) = watch::channel(DepsSnapshot {
            items: Vec::new(),
            probed: false,
            activity: Activity::Idle,
            checking: false,
        });
        let service = DepsService {
            inner: Arc::new(Inner {
                dirs,
                client: super::super::build_client(),
                rt: Handle::current(),
                ops,
                snapshot: snapshot_tx,
                gate: Arc::new(RwLock::new(())),
                shared: Mutex::new(Shared {
                    probed: Vec::new(),
                    probed_once: false,
                    latest: HashMap::new(),
                    errors: HashMap::new(),
                    held: HashMap::new(),
                    activity: Activity::Idle,
                    checking: false,
                }),
            }),
        };

        let gate = service.inner.exclusive().await;
        let job = service.clone();
        let job = tokio::spawn(async move {
            let _guard = job.job_guard().await;
            job.snapshot()
        });
        tokio::task::yield_now().await;
        service.inner.finish(Some(gate)).await;

        let seen = job.await.unwrap();
        assert!(seen.probed, "job ran before the status was refreshed");
        assert!(!seen.busy());
    }

    #[test]
    fn readiness_accepts_system_ffmpeg_but_not_a_mismatched_torch() {
        use DepState::*;
        let ok = snapshot([
            Installed, Installed, Installed, Installed, Installed, System,
        ]);
        assert!(ok.ready());
        assert_eq!(ok.install_action(), None);

        let no_deno = snapshot([Installed, Installed, Installed, Installed, Missing, System]);
        assert!(no_deno.ready());
        assert!(no_deno.needs_install());

        let bad_torch = snapshot([Installed, Mismatch, Installed, Installed, Installed, System]);
        assert!(!bad_torch.ready());
        assert_eq!(bad_torch.install_action(), Some("Repair Dependencies"));

        let fresh = snapshot([Missing, Missing, Missing, Installed, Installed, Mismatch]);
        assert_eq!(fresh.install_action(), Some("Install Dependencies"));
    }
}
