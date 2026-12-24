use std::process::{Child, Command};
use std::time::{Duration, Instant};

use archon_bench::mem::{Sampler, footprint, process_tree, tree_footprint};

const NO_SUCH_PID: i32 = i32::MAX;

struct Sleeper(Child);

impl Sleeper {
    fn spawn() -> Self {
        Self(Command::new("sleep").arg("30").spawn().expect("spawn sleep"))
    }

    fn with_child() -> Self {
        let parent = Self(Command::new("sh").args(["-c", "sleep 30 & wait"]).spawn().expect("spawn sh"));
        let deadline = Instant::now() + Duration::from_secs(10);
        while process_tree(parent.pid()).len() < 2 {
            assert!(Instant::now() < deadline, "sh never forked its sleep");
            std::thread::sleep(Duration::from_millis(5));
        }
        parent
    }

    fn pid(&self) -> i32 {
        self.0.id() as i32
    }
}

impl Drop for Sleeper {
    fn drop(&mut self) {
        for pid in process_tree(self.pid()).into_iter().rev() {
            unsafe { libc::kill(pid, libc::SIGKILL) };
        }
        let _ = self.0.wait();
    }
}

fn me() -> i32 {
    std::process::id() as i32
}

#[test]
fn footprint_of_a_live_process_is_positive() {
    assert!(footprint(me()).unwrap() > 0);
    let child = Sleeper::spawn();
    assert!(footprint(child.pid()).unwrap() > 0);
}

#[test]
fn footprint_of_a_missing_process_is_none() {
    assert_eq!(footprint(NO_SUCH_PID), None);
    assert_eq!(tree_footprint(NO_SUCH_PID), None);
}

#[test]
fn process_tree_starts_at_the_root_and_includes_children() {
    let child = Sleeper::spawn();
    let tree = process_tree(me());
    assert_eq!(tree[0], me());
    assert!(tree.contains(&child.pid()), "{tree:?}");
    assert_eq!(process_tree(child.pid()), vec![child.pid()]);
    assert_eq!(process_tree(NO_SUCH_PID), vec![NO_SUCH_PID]);
}

fn settled<T: PartialEq + std::fmt::Debug>(measure: impl Fn() -> (T, T)) {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let (whole, parts) = measure();
        if whole == parts {
            return;
        }
        assert!(Instant::now() < deadline, "{whole:?} != {parts:?}");
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn tree_footprint_sums_the_root_and_its_descendants() {
    let parent = Sleeper::with_child();
    let tree = process_tree(parent.pid());
    assert_eq!(tree.len(), 2, "{tree:?}");
    settled(|| {
        let each: u64 = tree.iter().map(|&p| footprint(p).unwrap()).sum();
        (tree_footprint(parent.pid()), Some(each))
    });
    let leaf = Sleeper::spawn();
    settled(|| (tree_footprint(leaf.pid()), footprint(leaf.pid())));
}

#[test]
fn sampler_reports_and_resets_the_peak() {
    let sampler = Sampler::start(me(), Duration::from_millis(5));
    std::thread::sleep(Duration::from_millis(60));
    assert!(sampler.take_peak() > 0);
    drop(sampler);
    let idle = Sampler::start(NO_SUCH_PID, Duration::from_millis(5));
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(idle.take_peak(), 0);
}
