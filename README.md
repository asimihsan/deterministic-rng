# Deterministic RNG

This Rust crate provides reproducible PCG64DXSM streams for simulation and solver replay. A run seed and stream identity determine each stream. The existing algorithm identifier stays stable so stored replay records remain compatible.

The `serde` feature enables serialization of replay data. The `sampling` feature enables integer sampling helpers.

```sh
cargo test --locked --all-features
```

Licensed under MPL-2.0.
