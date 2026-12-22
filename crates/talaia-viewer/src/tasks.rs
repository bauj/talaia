//! Work on threads of their own (llevant `tasks.rs`, decision 0008): the UI thread
//! does no geometry-sized work. A [`Task`] runs once, with a [`Progress`] to show and
//! cancel; a [`Latest`] worker does only the last of the jobs sent to it (what is under
//! a moving pointer). Both wake the window when they have something.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// What a task is doing, for the window to show, and its cancel flag.
#[derive(Default)]
pub struct Progress {
    step: Mutex<String>,
    cancelled: AtomicBool,
}

impl Progress {
    pub fn set_step(&self, s: impl Into<String>) {
        *self.step.lock().expect("progress") = s.into();
    }

    pub fn step(&self) -> String {
        self.step.lock().expect("progress").clone()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }

    pub fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    pub fn cancel_flag(&self) -> &AtomicBool {
        &self.cancelled
    }
}

/// Work running on a thread of its own, sending values of `T`. Dropping it cancels it.
pub struct Task<T> {
    progress: Arc<Progress>,
    started: Instant,
    rx: Receiver<T>,
}

impl<T: Send + 'static> Task<T> {
    /// Run `work` on a thread named `name`; it sends what it makes through the sender
    /// it is given, and should stop when its progress is cancelled.
    pub fn spawn(
        name: &str,
        wake: Option<egui::Context>,
        work: impl FnOnce(&Progress, &dyn Fn(T)) + Send + 'static,
    ) -> Task<T> {
        let progress = Arc::new(Progress::default());
        let (tx, rx) = channel();
        let p = progress.clone();
        std::thread::Builder::new()
            .name(format!("talaia-{name}"))
            .spawn(move || {
                let send = |v: T| {
                    let _ = tx.send(v);
                    if let Some(w) = &wake {
                        w.request_repaint();
                    }
                };
                work(&p, &send);
            })
            .expect("a thread");
        Task {
            progress,
            started: Instant::now(),
            rx,
        }
    }

    /// What the task sent since the last call.
    pub fn poll(&self) -> Vec<T> {
        self.rx.try_iter().collect()
    }

    pub fn progress(&self) -> &Arc<Progress> {
        &self.progress
    }

    pub fn started(&self) -> Instant {
        self.started
    }
}

impl<T> Drop for Task<T> {
    fn drop(&mut self) {
        self.progress.cancel();
    }
}

type Job<T> = Box<dyn FnOnce() -> T + Send>;

/// A worker that does only the latest of the jobs sent to it.
pub struct Latest<T> {
    tx: Sender<Job<T>>,
    rx: Receiver<T>,
}

impl<T: Send + 'static> Latest<T> {
    pub fn new(name: &str, wake: Option<egui::Context>) -> Latest<T> {
        let (tx, jobs) = channel::<Job<T>>();
        let (results, rx) = channel();
        std::thread::Builder::new()
            .name(format!("talaia-{name}"))
            .spawn(move || {
                while let Ok(mut job) = jobs.recv() {
                    while let Ok(next) = jobs.try_recv() {
                        job = next;
                    }
                    if results.send(job()).is_err() {
                        break;
                    }
                    if let Some(w) = &wake {
                        w.request_repaint();
                    }
                }
            })
            .expect("a thread");
        Latest { tx, rx }
    }

    pub fn send(&self, job: impl FnOnce() -> T + Send + 'static) {
        let _ = self.tx.send(Box::new(job));
    }

    /// The last result made since the last call.
    pub fn latest(&self) -> Option<T> {
        self.rx.try_iter().last()
    }
}

/// A pool for the pixel-sized work a frame waits for (composing images), apart from
/// rayon's global pool, which the tracers keep busy.
pub fn ui_pool() -> &'static rayon::ThreadPool {
    static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| {
        let n = std::thread::available_parallelism().map_or(2, |n| n.get());
        rayon::ThreadPoolBuilder::new()
            .num_threads((n / 2).max(2))
            .thread_name(|k| format!("talaia-ui-{k}"))
            .build()
            .expect("a thread pool")
    })
}
