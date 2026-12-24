use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use archon_core::Error;
use archon_models::checkpoint::{hub_cache_dir, hub_snapshot, resolve};

static ENV: Mutex<()> = Mutex::new(());

struct Env {
    _guard: MutexGuard<'static, ()>,
    saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
}

impl Env {
    fn set(vars: &[(&'static str, Option<&Path>)]) -> Self {
        let guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
        let saved = ["HF_HUB_CACHE", "HF_HOME", "HOME"].map(|k| (k, std::env::var_os(k))).to_vec();
        for (k, v) in vars {
            unsafe {
                match v {
                    Some(v) => std::env::set_var(k, v),
                    None => std::env::remove_var(k),
                }
            }
        }
        Self { _guard: guard, saved }
    }
}

impl Drop for Env {
    fn drop(&mut self) {
        for (k, v) in &self.saved {
            unsafe {
                match v {
                    Some(v) => std::env::set_var(k, v),
                    None => std::env::remove_var(k),
                }
            }
        }
    }
}

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("archon-models-hub").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn fake_hub(name: &str) -> PathBuf {
    let hub = scratch(name);
    let repo = hub.join("models--org--model");
    std::fs::create_dir_all(repo.join("refs")).unwrap();
    std::fs::write(repo.join("refs/main"), "abc123\n").unwrap();
    std::fs::write(repo.join("refs/v1"), "def456").unwrap();
    for commit in ["abc123", "def456", "fedcba"] {
        std::fs::create_dir_all(repo.join("snapshots").join(commit)).unwrap();
    }
    hub
}

#[test]
fn hub_cache_dir_prefers_hf_hub_cache_then_hf_home_then_home() {
    let (a, b, c) = (Path::new("/cache/a"), Path::new("/home/b"), Path::new("/users/c"));
    {
        let _env = Env::set(&[("HF_HUB_CACHE", Some(a)), ("HF_HOME", Some(b)), ("HOME", Some(c))]);
        assert_eq!(hub_cache_dir(), Some(a.to_path_buf()));
    }
    {
        let _env = Env::set(&[("HF_HUB_CACHE", None), ("HF_HOME", Some(b)), ("HOME", Some(c))]);
        assert_eq!(hub_cache_dir(), Some(b.join("hub")));
    }
    {
        let _env = Env::set(&[("HF_HUB_CACHE", None), ("HF_HOME", None), ("HOME", Some(c))]);
        assert_eq!(hub_cache_dir(), Some(c.join(".cache/huggingface/hub")));
    }
    {
        let _env = Env::set(&[("HF_HUB_CACHE", None), ("HF_HOME", None), ("HOME", None)]);
        assert_eq!(hub_cache_dir(), None);
        assert_eq!(hub_snapshot("org/model", "main"), None);
    }
}

#[test]
fn hub_snapshot_follows_refs_or_takes_a_commit() {
    let hub = fake_hub("snapshots");
    let _env = Env::set(&[("HF_HUB_CACHE", Some(&hub))]);
    let snapshots = hub.join("models--org--model/snapshots");
    assert_eq!(hub_snapshot("org/model", "main"), Some(snapshots.join("abc123")));
    assert_eq!(hub_snapshot("org/model", "v1"), Some(snapshots.join("def456")));
    assert_eq!(hub_snapshot("org/model", "fedcba"), Some(snapshots.join("fedcba")));
    assert_eq!(hub_snapshot("org/model", "missing"), None);
    assert_eq!(hub_snapshot("org/other", "main"), None);
}

#[test]
fn resolve_finds_repo_ids_in_the_hub_cache() {
    let hub = fake_hub("resolve");
    let _env = Env::set(&[("HF_HUB_CACHE", Some(&hub))]);
    let snapshots = hub.join("models--org--model/snapshots");
    assert_eq!(resolve("org/model").unwrap(), snapshots.join("abc123"));
    assert_eq!(resolve("org/model@v1").unwrap(), snapshots.join("def456"));
    assert_eq!(resolve("org/model@fedcba").unwrap(), snapshots.join("fedcba"));
    for spec in ["org/model@missing", "org/other"] {
        let err = resolve(spec).unwrap_err();
        assert!(matches!(&err, Error::Config(m) if m.contains("hub cache")), "{spec}: {err:?}");
    }
}

#[test]
fn resolve_prefers_a_local_directory_over_the_hub() {
    let hub = fake_hub("local-first");
    let _env = Env::set(&[("HF_HUB_CACHE", Some(&hub))]);
    let local = hub.join("models--org--model");
    assert_eq!(resolve(local.to_str().unwrap()).unwrap(), local);
}
