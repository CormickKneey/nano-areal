//! Physical memory footprint of a server's process tree (macOS).
//!
//! `phys_footprint` is what Activity Monitor shows as "Memory"; on Apple
//! silicon it includes Metal buffers (IOAccelerator) the process owns, so it
//! captures model weights and KV cache in unified memory. Engines that run
//! their model in a child process (vLLM's EngineCore) are covered by summing
//! over all descendants.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

/// Current `phys_footprint` of one process, if readable.
pub fn footprint(pid: i32) -> Option<u64> {
    let mut info: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
    // SAFETY: `info` is a properly sized rusage_info_v4 for the V4 flavor.
    let rc =
        unsafe { libc::proc_pid_rusage(pid, libc::RUSAGE_INFO_V4, &mut info as *mut _ as *mut libc::rusage_info_t) };
    (rc == 0).then_some(info.ri_phys_footprint)
}

/// `pid` and all of its descendants.
pub fn process_tree(pid: i32) -> Vec<i32> {
    let mut out = vec![pid];
    let mut i = 0;
    while i < out.len() {
        let mut kids = vec![0i32; 256];
        // SAFETY: the buffer holds `kids.len()` pids; returns the count written.
        let n = unsafe {
            libc::proc_listchildpids(
                out[i],
                kids.as_mut_ptr() as *mut libc::c_void,
                (kids.len() * std::mem::size_of::<i32>()) as libc::c_int,
            )
        };
        out.extend(kids.into_iter().take(n.max(0) as usize).filter(|&k| k > 0));
        i += 1;
    }
    out
}

pub fn tree_footprint(pid: i32) -> Option<u64> {
    let tree = process_tree(pid);
    let total: u64 = tree.iter().filter_map(|&p| footprint(p)).sum();
    footprint(pid).map(|_| total)
}

/// Samples the tree footprint every `period`, keeping the maximum since the
/// last [`Sampler::take_peak`].
pub struct Sampler {
    peak: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl Sampler {
    pub fn start(pid: i32, period: Duration) -> Self {
        let peak = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let (p, s) = (peak.clone(), stop.clone());
        let handle = std::thread::spawn(move || {
            while !s.load(Ordering::Relaxed) {
                if let Some(f) = tree_footprint(pid) {
                    p.fetch_max(f, Ordering::Relaxed);
                }
                std::thread::sleep(period);
            }
        });
        Self { peak, stop, handle: Some(handle) }
    }

    pub fn take_peak(&self) -> u64 {
        self.peak.swap(0, Ordering::Relaxed)
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_own_footprint_and_children() {
        let me = std::process::id() as i32;
        assert!(footprint(me).unwrap() > 0);
        let mut child = std::process::Command::new("sleep").arg("5").spawn().unwrap();
        let tree = process_tree(me);
        assert!(tree.contains(&(child.id() as i32)), "{tree:?}");
        assert!(tree_footprint(me).unwrap() >= footprint(me).unwrap());
        child.kill().unwrap();
        child.wait().unwrap();
    }
}
