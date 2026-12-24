use std::sync::Arc;
use std::time::Duration;

use archon_engine::TokenOutput;
use archon_rl::{Buffer, BufferStats, Finish, Group, Trajectory};

fn trajectory(versions: &[u64]) -> Trajectory {
    let tokens: Vec<TokenOutput> =
        versions.iter().map(|&v| TokenOutput { id: 2, logprob: -0.5, top: vec![], policy_version: v }).collect();
    Trajectory::sampled("t".into(), "t".into(), "g".into(), vec![1], vec![], &tokens, Finish::Stop)
}

fn group(index: u64, version: u64) -> Group {
    Group { index, trajectories: vec![trajectory(&[version])] }
}

fn indices(groups: &[Group]) -> Vec<u64> {
    groups.iter().map(|g| g.index).collect()
}

fn stats(produced: u64, consumed: u64, discarded: u64) -> BufferStats {
    BufferStats { produced, consumed, discarded }
}

#[test]
fn group_head_version_is_the_oldest_member_head() {
    let g = Group { index: 0, trajectories: vec![trajectory(&[3, 5]), trajectory(&[1, 4]), trajectory(&[])] };
    assert_eq!(g.head_version(), Some(1));
    assert_eq!(Group { index: 0, trajectories: vec![trajectory(&[])] }.head_version(), None);
    assert_eq!(Group { index: 0, trajectories: vec![] }.head_version(), None);
}

#[test]
fn a_group_is_stale_when_its_head_is_outside_the_offpolicy_window() {
    let cases = [
        (3, 3, 0, false),
        (2, 3, 0, true),
        (1, 3, 2, false),
        (0, 3, 2, true),
        (4, 3, 2, true),
        (0, 0, 0, false),
        (0, u32::MAX as u64, u32::MAX as u64, false),
    ];
    for (head, version, max, stale) in cases {
        assert_eq!(group(0, head).is_stale(version, max), stale, "head {head} version {version} max {max}");
    }
    let mut mixed = group(0, 3);
    mixed.trajectories.push(trajectory(&[1]));
    assert!(mixed.is_stale(3, 1));
    assert!(!mixed.is_stale(3, 2));
    let empty = Group { index: 0, trajectories: vec![trajectory(&[])] };
    assert!(!empty.is_stale(100, 0));
}

#[tokio::test]
async fn consumption_keeps_fresh_groups_in_order_and_discards_stale_ones() {
    for max in [0u64, 2] {
        for sync in [false, true] {
            let buffer = Buffer::new();
            for v in 0..5 {
                buffer.put(group(v, v));
            }
            let fresh: Vec<u64> = (0..5).filter(|&v| v <= 3 && 3 - v <= max).collect();
            let got = if sync { buffer.take(fresh.len(), 3, max).await } else { buffer.try_take(fresh.len(), 3, max) };
            assert_eq!(indices(&got.groups), fresh);
            assert_eq!(indices(&got.discarded), (0..3 - max).collect::<Vec<_>>());
            assert_eq!(buffer.len(), 1);
            let rest = buffer.try_take(1, 3, max);
            assert_eq!((indices(&rest.groups), indices(&rest.discarded)), (vec![], vec![4]));
            assert!(buffer.is_empty());
            assert_eq!(buffer.stats(), stats(5, fresh.len() as u64, 5 - fresh.len() as u64));
        }
    }
}

#[test]
fn try_take_returns_at_most_n_without_waiting() {
    let buffer = Buffer::new();
    assert!(buffer.is_empty());
    let none = buffer.try_take(3, 0, 0);
    assert!(none.groups.is_empty() && none.discarded.is_empty());
    for i in 0..3 {
        buffer.put(group(i, 0));
    }
    assert_eq!(indices(&buffer.try_take(0, 0, 0).groups), Vec::<u64>::new());
    assert_eq!(indices(&buffer.try_take(2, 0, 0).groups), [0, 1]);
    assert_eq!(indices(&buffer.try_take(5, 0, 0).groups), [2]);
    assert_eq!(buffer.stats(), stats(3, 3, 0));
}

#[tokio::test]
async fn take_waits_for_producers() {
    let buffer = Arc::new(Buffer::new());
    let b = buffer.clone();
    let producer = tokio::spawn(async move {
        for v in 0..3 {
            tokio::time::sleep(Duration::from_millis(5)).await;
            b.put(group(v, 0));
        }
    });
    let got = buffer.take(3, 0, 0).await;
    assert_eq!(indices(&got.groups), [0, 1, 2]);
    producer.await.unwrap();
}

#[tokio::test]
async fn take_keeps_waiting_past_stale_groups() {
    let buffer = Arc::new(Buffer::new());
    let b = buffer.clone();
    let producer = tokio::spawn(async move {
        b.put(group(0, 0));
        tokio::time::sleep(Duration::from_millis(5)).await;
        b.put(group(1, 5));
    });
    let got = buffer.take(1, 5, 1).await;
    assert_eq!((indices(&got.groups), indices(&got.discarded)), (vec![1], vec![0]));
    producer.await.unwrap();
}

#[tokio::test]
async fn close_releases_waiting_takers_with_what_is_there() {
    let buffer = Arc::new(Buffer::new());
    buffer.put(group(0, 0));
    let b = buffer.clone();
    let closer = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(5)).await;
        b.close();
    });
    let got = tokio::time::timeout(Duration::from_secs(5), buffer.take(3, 0, 0)).await.expect("close wakes take");
    assert_eq!(indices(&got.groups), [0]);
    closer.await.unwrap();
    assert!(buffer.take(1, 0, 0).await.groups.is_empty());
    buffer.put(group(1, 0));
    assert_eq!(indices(&buffer.take(1, 0, 0).await.groups), [1]);
}
