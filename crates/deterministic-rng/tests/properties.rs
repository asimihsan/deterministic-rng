// Copyright 2026 Asim Ihsan
//
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

//! Property-based tests for the v2 replay contract: stream-identity
//! injectivity and canonicality, serde round-trips, and draw-position
//! consistency over arbitrary inputs rather than hand-picked cases.

#![allow(
    clippy::expect_used,
    clippy::missing_assert_message,
    reason = "Integration tests should fail loudly when deterministic RNG setup breaks."
)]
#[cfg(feature = "serde")]
use deterministic_rng::Rng as _;
use deterministic_rng::{
    DeterministicRng, FORK_STREAM_ID_PREFIX, ReproducibleRng as _, is_canonical_stream_id,
};
use proptest::prelude::*;

fn law_caller_stream_ids_stay_canonical_and_outside_the_fork_namespace(seed: u64, stream: &str) {
    let rng = DeterministicRng::with_stream(seed, stream);
    assert!(is_canonical_stream_id(rng.stream_id().as_str()));
    assert!(
        !rng.stream_id().as_str().starts_with(FORK_STREAM_ID_PREFIX),
        "caller IDs must never enter the reserved fork namespace"
    );
}

fn law_distinct_fork_paths_produce_distinct_identities(
    seed: u64,
    left: &[String],
    right: &[String],
) {
    let root = DeterministicRng::with_stream(seed, "base");
    let left_rng = left
        .iter()
        .fold(root.clone(), |rng, child| rng.fork(child.as_str()));
    let right_rng = right
        .iter()
        .fold(root, |rng, child| rng.fork(child.as_str()));
    assert_ne!(left_rng.stream_id(), right_rng.stream_id());
}

#[cfg(feature = "serde")]
fn law_fork_identities_round_trip_through_replay_metadata(
    seed: u64,
    parent: &str,
    child: &str,
    draws_before: u128,
) {
    let mut rng = DeterministicRng::with_stream(seed, parent).fork(child);
    assert!(is_canonical_stream_id(rng.stream_id().as_str()));
    rng.advance(draws_before);
    let encoded = serde_json::to_string(&rng).expect("serialize replay metadata");
    let mut replayed: DeterministicRng =
        serde_json::from_str(&encoded).expect("replay metadata must round-trip");
    assert_eq!(replayed.stream_id(), rng.stream_id());
    assert_eq!(replayed.next_u64(), rng.next_u64());
}

#[cfg(feature = "serde")]
fn law_draw_position_wraps_and_replays_consistently(seed: u64, delta: u128, extra_draws: usize) {
    let mut rng = DeterministicRng::with_stream(seed, "property:draws");
    rng.advance(delta);
    for _draw in 0..extra_draws {
        let _word = rng.next_u64();
    }
    let expected = delta.wrapping_add(u128::try_from(extra_draws).expect("small count"));
    assert_eq!(rng.draws(), expected);
    let encoded = serde_json::to_string(&rng).expect("serialize replay metadata");
    let mut replayed: DeterministicRng =
        serde_json::from_str(&encoded).expect("replay metadata must round-trip");
    assert_eq!(replayed.next_u64(), rng.next_u64());
}

fn law_bounded_choice_respects_its_bound(seed: u64, bound: u64) {
    let mut rng = DeterministicRng::with_stream(seed, "property:bounded");
    let choice = rng
        .choose_u64_below(bound)
        .expect("non-zero bound always yields a choice");
    assert!(choice < bound);
}

proptest! {
    /// Every caller-provided stream ID canonicalizes to an identity that is
    /// accepted by deserialization validation and never enters the reserved
    /// fork namespace, so no caller string can collide with a fork.
    #[test]
    fn caller_stream_ids_stay_canonical_and_outside_the_fork_namespace(
        seed in any::<u64>(),
        stream in ".*",
    ) {
        law_caller_stream_ids_stay_canonical_and_outside_the_fork_namespace(seed, &stream);
    }

    /// Distinct fork paths (up to depth 3, arbitrary segment strings) always
    /// produce distinct stream identities.
    #[test]
    fn distinct_fork_paths_produce_distinct_identities(
        seed in any::<u64>(),
        left in prop::collection::vec(".*", 1..=3),
        right in prop::collection::vec(".*", 1..=3),
    ) {
        prop_assume!(left != right);
        law_distinct_fork_paths_produce_distinct_identities(seed, &left, &right);
    }

    /// Fork-derived identities are themselves canonical and survive the
    /// serialize -> deserialize replay boundary with identical output.
    #[cfg(feature = "serde")]
    #[test]
    fn fork_identities_round_trip_through_replay_metadata(
        seed in any::<u64>(),
        parent in ".*",
        child in ".*",
        draws_before in 0_u128..64,
    ) {
        law_fork_identities_round_trip_through_replay_metadata(
            seed,
            &parent,
            &child,
            draws_before,
        );
    }

    /// The draw position is the wrapping sum of advances and single draws,
    /// and replay after arbitrary advances lands on the same next word.
    #[cfg(feature = "serde")]
    #[test]
    fn draw_position_wraps_and_replays_consistently(
        seed in any::<u64>(),
        delta in any::<u128>(),
        extra_draws in 0_usize..8,
    ) {
        law_draw_position_wraps_and_replays_consistently(seed, delta, extra_draws);
    }

    /// Bounded choice stays strictly below its bound for every non-zero
    /// bound (the unbiased rejection sampler's core contract).
    #[test]
    fn bounded_choice_respects_its_bound(
        seed in any::<u64>(),
        bound in 1_u64..,
    ) {
        law_bounded_choice_respects_its_bound(seed, bound);
    }
}
