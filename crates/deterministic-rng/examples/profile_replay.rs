//! Replay a fixed, bounded family of synthetic named streams.

use deterministic_rng::{DeterministicRng, ReproducibleRng, Rng as _};

const SEEDS: [u64; 4] = [0, 1, 2, 3];
const LABELS: [&str; 4] = ["alpha", "beta", "gamma", "delta"];
const BLOCKS: usize = 64;
const DRAWS: usize = 1_024;
const ORIGINAL_DRAWS: usize = SEEDS.len() * LABELS.len() * BLOCKS * DRAWS;

#[inline(never)]
fn replay_streams() -> Result<u64, Box<dyn std::error::Error>> {
    let mut digest = 0u64;
    for seed in SEEDS {
        let root = DeterministicRng::new(seed);
        for label in LABELS {
            let mut stream = root.fork(label);
            for _ in 0..BLOCKS {
                let checkpoint = stream.evidence();
                let mut restored = DeterministicRng::from_evidence(&checkpoint)?;
                for _ in 0..DRAWS {
                    let next = stream.next_u64();
                    assert_eq!(restored.next_u64(), next, "restored stream differs");
                    digest = digest.rotate_left(11).wrapping_add(next);
                }
            }
        }
    }
    Ok(digest)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let digest = replay_streams()?;
    println!(
        "{{\"workload\":\"named-stream-replay-v1\",\"draws\":{ORIGINAL_DRAWS},\"digest\":\"{digest:016x}\"}}"
    );
    Ok(())
}
