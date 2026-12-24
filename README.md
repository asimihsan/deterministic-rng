# Deterministic RNG

Deterministic RNG is a Rust crate for replayable randomness in tests,
simulations, and solvers. Give each component a stable stream name, then
save a checkpoint to resume its exact sequence later.

## Why use it?

A randomized scheduler test fails for one particular job order. If setup
and the scheduler share a stream, adding a draw during setup can hide the
bug even when you reuse the seed. Give the scheduler its own named stream
so setup draws leave its sequence unchanged. Save a checkpoint before the
draw you want to replay.

The streams use PCG64DXSM. For secrets, use your operating system's
secure random generator.

## Quick start

Add `deterministic-rng` as a Cargo dependency pinned to a Git commit. Draw from a named stream, then restore its position and confirm the next value matches.

```rust
//! Restore a random stream at a saved draw position.
use deterministic_rng::{DeterministicRng, ReproducibleRng, Rng as _};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = DeterministicRng::new(42);
    let mut worker = root.fork("scheduler");
    let _ = worker.next_u64();
    let checkpoint = worker.evidence();

    let mut replay = DeterministicRng::from_evidence(&checkpoint)?;
    assert_eq!(worker.next_u64(), replay.next_u64());
    Ok(())
}
```

To run the reproducibility tests, install [Rustup](https://rustup.rs/) and Git, then clone the repository.

```sh
cargo test --locked --all-features --test reproducibility
```

## Cargo features

The default feature set is empty. Named streams, in-memory checkpoints, and
bounded integer draws work without optional features.

| Feature | Adds |
| --- | --- |
| `serde` | Serializing and restoring replay metadata. |
| `sampling` | Shuffles, reservoir and combination sampling, and exact integer-weighted sampling. |

## License

[Mozilla Public License 2.0](LICENSE).
