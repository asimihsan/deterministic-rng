// Copyright 2026 Asim Ihsan
//
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

//! Property laws for the deterministic RNG, run under both a `proptest` random
//! engine and a Bolero corpus/coverage engine (the same dual-harness pattern as
//! `checked-scalar` and `layout-geometry`), plus golden known-answer checks that
//! pin the on-the-wire derivation identity.
//!
//! The **seed + small stream/step genome** is the shared input: a `(seed,
//! stream_id)` pair reproduces one stream exactly, so a single genome
//! materializes the same draw sequence on every run and under either engine.
//! Free-standing law functions own the invariants; Proptest and Bolero only
//! generate operands and drive those functions.

#![expect(
    clippy::default_numeric_fallback,
    clippy::integer_division_remainder_used,
    clippy::let_underscore_untyped,
    clippy::map_with_unused_argument_over_ranges,
    clippy::missing_assert_message,
    clippy::min_ident_chars,
    clippy::unused_trait_names,
    reason = "property tests assert exact reproducibility from small genomes and \
              preserve the pre-extraction law corpus and its bounded generator idioms"
)]
#![cfg_attr(
    feature = "serde",
    expect(
        clippy::unwrap_used,
        reason = "serde replay laws fail loudly when generated evidence cannot round-trip"
    )
)]

use bolero::generator::gen_arbitrary;
use deterministic_rng::{DeterministicRng, ReproducibleRng, Rng, is_canonical_stream_id};
use proptest::prelude::{any, proptest};

/// Collects the next `count` 64-bit words from a fresh stream for `(seed,
/// stream)`.
fn draws(seed: u64, stream: &str, count: usize) -> Vec<u64> {
    let mut rng = DeterministicRng::with_stream(seed, stream);
    (0..count).map(|_| rng.next_u64()).collect()
}

fn law_same_seed_and_stream_reproduce(seed: u64, tag: u8) {
    let stream = format!("s{tag}");
    assert_eq!(draws(seed, &stream, 8), draws(seed, &stream, 8));
}

fn law_fork_does_not_disturb_parent(seed: u64, tag: u8) {
    let mut parent = DeterministicRng::new(seed);
    let mut oracle = parent.clone();
    let expected: Vec<u64> = (0..4).map(|_| oracle.next_u64()).collect();
    let _child = parent.fork(format!("child-{tag}"));
    let observed: Vec<u64> = (0..4).map(|_| parent.next_u64()).collect();
    assert_eq!(expected, observed);
}

fn law_fork_identities_are_distinct_and_reproducible(seed: u64, a: u8, b: u8) {
    let root = DeterministicRng::new(seed);
    let child_a = root.fork(format!("a{a}"));
    let child_b = root.fork(format!("b{b}-x"));
    assert_ne!(child_a.stream_id(), child_b.stream_id());
    assert!(is_canonical_stream_id(child_a.stream_id().as_str()));
    let mut one = root.fork(format!("a{a}"));
    let mut two = DeterministicRng::new(seed).fork(format!("a{a}"));
    assert_eq!(
        (0..4).map(|_| one.next_u64()).collect::<Vec<_>>(),
        (0..4).map(|_| two.next_u64()).collect::<Vec<_>>()
    );
}

fn law_advance_matches_drawing(seed: u64, steps: u16) {
    let delta = u128::from(steps);
    let mut advanced = DeterministicRng::new(seed);
    advanced.advance(delta);
    let mut drawn = DeterministicRng::new(seed);
    for _ in 0..steps {
        let _ = drawn.next_u64();
    }
    assert_eq!(advanced.draws(), drawn.draws());
    assert_eq!(advanced.draws(), delta);
    assert_eq!(advanced.next_u64(), drawn.next_u64());
}

fn law_u64_choice_is_bounded(seed: u64, upper: u64) {
    let mut rng = DeterministicRng::new(seed);
    match rng.choose_u64_below(upper) {
        None => assert_eq!(upper, 0),
        Some(value) => assert!(value < upper),
    }
}

fn law_index_choice_is_bounded(seed: u64, len: usize) {
    let mut rng = DeterministicRng::new(seed);
    match rng.choose_index(len) {
        None => assert_eq!(len, 0),
        Some(index) => assert!(index < len),
    }
}

#[cfg(feature = "serde")]
fn law_serde_round_trip_preserves_replay(seed: u64, tag: u8, warmup: u8) {
    let mut rng = DeterministicRng::with_stream(seed, format!("s{tag}"));
    for _ in 0..warmup {
        let _ = rng.next_u64();
    }
    let json = serde_json::to_string(&rng).unwrap();
    let mut restored: DeterministicRng = serde_json::from_str(&json).unwrap();
    assert_eq!(rng.seed(), restored.seed());
    assert_eq!(rng.stream_id(), restored.stream_id());
    assert_eq!(rng.draws(), restored.draws());
    let mut original = rng;
    assert_eq!(
        (0..4).map(|_| original.next_u64()).collect::<Vec<_>>(),
        (0..4).map(|_| restored.next_u64()).collect::<Vec<_>>()
    );
}

// ---------------------------------------------------------------------------
// proptest engine (random inputs on every `cargo test`).
// ---------------------------------------------------------------------------

proptest! {
    /// Reproducibility: the same `(seed, stream_id)` yields the same sequence.
    #[test]
    fn same_seed_and_stream_reproduce_the_sequence(seed in any::<u64>(), tag in any::<u8>()) {
        law_same_seed_and_stream_reproduce(seed, tag);
    }

    /// Forking never consumes the parent's stream position.
    #[test]
    fn fork_does_not_disturb_the_parent(seed in any::<u64>(), tag in any::<u8>()) {
        law_fork_does_not_disturb_parent(seed, tag);
    }

    /// Distinct fork identities produce distinct canonical stream IDs, and a
    /// re-derived fork reproduces the same stream.
    #[test]
    fn forks_have_distinct_reproducible_identities(seed in any::<u64>(), a in any::<u8>(), b in any::<u8>()) {
        law_fork_identities_are_distinct_and_reproducible(seed, a, b);
    }

    /// `advance(n)` lands on the same generator state as drawing `n` words.
    #[test]
    fn advance_matches_drawing(seed in any::<u64>(), steps in 0_u16..512) {
        law_advance_matches_drawing(seed, steps);
    }

    /// `choose_u64_below` stays in range, and `0` yields `None`.
    #[test]
    fn choose_u64_below_is_in_range(seed in any::<u64>(), upper in any::<u64>()) {
        law_u64_choice_is_bounded(seed, upper);
    }

    /// `choose_index` stays within `0..len`, and `0` yields `None`.
    #[test]
    fn choose_index_is_in_range(seed in any::<u64>(), len in 0_usize..4096) {
        law_index_choice_is_bounded(seed, len);
    }

    /// Serializing then deserializing a stream preserves its identity and its
    /// future draws (replay from the captured position).
    #[cfg(feature = "serde")]
    #[test]
    fn serde_round_trip_preserves_replay(seed in any::<u64>(), tag in any::<u8>(), warmup in 0_u8..16) {
        law_serde_round_trip_preserves_replay(seed, tag, warmup);
    }
}

// ---------------------------------------------------------------------------
// Bolero engine (corpus/coverage-guided over the same genomes).
// ---------------------------------------------------------------------------

#[test]
fn same_seed_reproduces_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<(u64, u8)>())
        .for_each(|&(seed, tag)| law_same_seed_and_stream_reproduce(seed, tag));
}

#[test]
fn advance_matches_drawing_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<(u64, u16)>())
        .for_each(|&(seed, raw)| law_advance_matches_drawing(seed, raw % 512));
}

#[test]
fn choose_u64_below_in_range_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<(u64, u64)>())
        .for_each(|&(seed, upper)| law_u64_choice_is_bounded(seed, upper));
}

#[test]
#[cfg(feature = "serde")]
fn serde_round_trip_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<(u64, u8)>())
        .for_each(|&(seed, tag)| law_serde_round_trip_preserves_replay(seed, tag, 0));
}
