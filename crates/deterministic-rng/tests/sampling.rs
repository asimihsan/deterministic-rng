// Copyright 2026 Asim Ihsan
//
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

//! Behavior tests for deterministic sampling helpers.

#![allow(
    clippy::expect_used,
    reason = "Integration tests should fail loudly when deterministic RNG setup breaks."
)]
#![cfg(feature = "sampling")]

use std::collections::BTreeSet;

use deterministic_rng::{
    CombinationSampleExt as _, DeterministicRng, ReproducibleRng as _, Reservoir,
    ReservoirSampleExt as _,
};

fn collect_combinations(
    items: &[u8],
    max_combo_len: usize,
    max_per_len: usize,
    stream: &str,
) -> Vec<Vec<u8>> {
    let mut rng = DeterministicRng::with_stream(7, stream);
    items
        .all_singles_then_sampled_combinations(max_combo_len, max_per_len, &mut rng)
        .map(|combination| combination.into_iter().copied().collect())
        .collect()
}

#[test]
fn small_input_enumeration_is_exhaustive_when_the_reservoir_is_large_enough() {
    let combinations = collect_combinations(&[1, 2, 3], 3, 16, "sampling:exhaustive");

    let observed: BTreeSet<Vec<u8>> = combinations.iter().cloned().collect();
    let expected: BTreeSet<Vec<u8>> = [
        vec![1_u8],
        vec![2],
        vec![3],
        vec![1, 2],
        vec![1, 3],
        vec![2, 3],
        vec![1, 2, 3],
    ]
    .into_iter()
    .collect();
    assert_eq!(
        observed, expected,
        "a large reservoir must visit every combination of every length"
    );
    assert_eq!(
        observed.len(),
        combinations.len(),
        "no combination may be yielded twice"
    );
}

#[test]
fn size_hint_brackets_the_remaining_yield_at_every_step() {
    for (max_combo_len, max_per_len) in [(0_usize, 0_usize), (3, 0), (3, 2), (5, 16), (2, 1)] {
        let items = [1_u8, 2, 3, 4, 5];
        let total = {
            let mut rng = DeterministicRng::with_stream(7, "sampling:size-hint");
            items
                .all_singles_then_sampled_combinations(max_combo_len, max_per_len, &mut rng)
                .count()
        };
        let mut rng = DeterministicRng::with_stream(7, "sampling:size-hint");
        let mut stream =
            items.all_singles_then_sampled_combinations(max_combo_len, max_per_len, &mut rng);
        let mut remaining = total;
        loop {
            let (lower, upper_bound) = stream.size_hint();
            assert!(
                lower <= remaining,
                "size-hint lower bound {lower} must not exceed the {remaining} rows actually left"
            );
            let upper = upper_bound.expect("bounded sampling always has a finite upper bound");
            assert!(
                remaining <= upper,
                "size-hint upper bound {upper} must cover the {remaining} rows actually left"
            );
            if stream.next().is_none() {
                break;
            }
            remaining = remaining.saturating_sub(1);
        }
        assert_eq!(
            remaining, 0,
            "the stream must yield exactly the rows counted by the reference pass"
        );
    }
}

#[test]
fn sampled_combinations_never_contain_duplicates() {
    for max_per_len in [1_usize, 2, 3, 8] {
        let combinations =
            collect_combinations(&[1, 2, 3, 4, 5, 6], 4, max_per_len, "sampling:duplicates");
        let unique: BTreeSet<Vec<u8>> = combinations.iter().cloned().collect();
        assert_eq!(
            unique.len(),
            combinations.len(),
            "max_per_len={max_per_len} must not yield duplicate combinations"
        );
    }
}

#[test]
fn zero_max_per_len_yields_only_singletons_without_enumeration() {
    let combinations = collect_combinations(&[1, 2, 3, 4], 4, 0, "sampling:zero-per-len");
    assert_eq!(
        combinations,
        [vec![1_u8], vec![2], vec![3], vec![4]],
        "max_per_len == 0 must terminate after the singletons"
    );

    let mut rng = DeterministicRng::with_stream(7, "sampling:zero-per-len");
    let _combinations: Vec<Vec<&u8>> = [1_u8, 2, 3, 4]
        .all_singles_then_sampled_combinations(4, 0, &mut rng)
        .collect();
    assert_eq!(
        rng.draws(),
        0,
        "max_per_len == 0 must not consume RNG words on combination enumeration"
    );
}

#[test]
fn max_combo_len_edge_cases_clamp_to_the_input_length() {
    assert_eq!(
        collect_combinations(&[1, 2, 3], 0, 8, "sampling:len-zero"),
        [vec![1_u8], vec![2], vec![3]],
        "max_combo_len == 0 yields only singletons"
    );
    assert_eq!(
        collect_combinations(&[1, 2, 3], 1, 8, "sampling:len-one"),
        [vec![1_u8], vec![2], vec![3]],
        "max_combo_len == 1 yields only singletons"
    );

    let oversized = collect_combinations(&[1, 2], 100, 16, "sampling:len-clamped");
    assert_eq!(
        oversized,
        [vec![1_u8], vec![2], vec![1, 2]],
        "max_combo_len beyond the input length clamps to the input length"
    );

    let empty = collect_combinations(&[], 3, 8, "sampling:empty");
    assert!(empty.is_empty(), "no items yields no combinations");
}

#[test]
fn reservoir_capacity_zero_keeps_nothing_but_counts_everything() {
    let mut rng = DeterministicRng::with_stream(7, "sampling:capacity-zero");
    let mut reservoir = Reservoir::new(0);
    reservoir.extend(0_u8..100, &mut rng);
    assert_eq!(reservoir.seen(), 100);
    assert_eq!(reservoir.capacity(), 0);
    assert_eq!(reservoir.into_vec(), Vec::<u8>::new());
}

#[test]
fn reservoir_max_capacity_does_not_eagerly_allocate() {
    let reservoir = Reservoir::<u8>::new(usize::MAX);
    assert_eq!(reservoir.capacity(), usize::MAX);
    assert_eq!(reservoir.seen(), 0);
    assert_eq!(reservoir.into_vec(), Vec::<u8>::new());
}

#[test]
fn reservoir_sample_max_amount_keeps_tiny_input_without_draws() {
    let mut rng = DeterministicRng::with_stream(7, "sampling:max-amount");
    let mut visited = 0_u8;
    let sample: Vec<u8> = (0_u8..4)
        .inspect(|_| visited = visited.saturating_add(1))
        .reservoir_sample(&mut rng, usize::MAX);
    assert_eq!(sample, [0, 1, 2, 3]);
    assert_eq!(
        visited, 4,
        "the tiny iterator must be consumed exactly once"
    );
    assert_eq!(rng.draws(), 0, "no replacement decisions were needed");
}

#[test]
fn reservoir_capacity_one_keeps_exactly_one_observed_item() {
    let mut rng = DeterministicRng::with_stream(7, "sampling:capacity-one");
    let mut reservoir = Reservoir::new(1);
    let population: Vec<u8> = (0_u8..50).collect();
    reservoir.extend(population.iter().copied(), &mut rng);
    assert_eq!(reservoir.seen(), 50);
    let kept = reservoir.into_vec();
    assert_eq!(kept.len(), 1);
    assert!(population.contains(&kept[0]));
}

#[test]
fn reservoir_sample_amount_zero_does_not_consume_the_iterator() {
    let mut rng = DeterministicRng::with_stream(7, "sampling:amount-zero");
    let mut visited = 0_u64;
    let sample: Vec<u64> = (0_u64..1_000_000)
        .inspect(|_| visited += 1)
        .reservoir_sample(&mut rng, 0);
    assert_eq!(sample, Vec::<u64>::new());
    assert_eq!(visited, 0, "amount == 0 must not enumerate the input");
    assert_eq!(rng.draws(), 0);
}

#[test]
fn reservoir_sample_smaller_population_keeps_everything_in_order() {
    let mut rng = DeterministicRng::with_stream(7, "sampling:small-population");
    assert_eq!(
        (0_u8..4).reservoir_sample(&mut rng, 10),
        [0, 1, 2, 3],
        "a population smaller than the reservoir is kept whole"
    );
    assert_eq!(rng.draws(), 0, "no replacement decisions were needed");
}

#[test]
fn reservoir_sample_into_matches_and_reuses_the_existing_buffer() {
    let mut reference_rng = DeterministicRng::with_stream(7, "sampling:into");
    let expected = (0_u8..50).reservoir_sample(&mut reference_rng, 8);
    let expected_evidence = reference_rng.evidence();

    let mut output = Vec::with_capacity(32);
    output.extend([200_u8, 201, 202]);
    let pointer = output.as_ptr();
    let capacity = output.capacity();
    let mut into_rng = DeterministicRng::with_stream(7, "sampling:into");
    (0_u8..50).reservoir_sample_into(&mut into_rng, 8, &mut output);

    assert_eq!(output, expected);
    assert_eq!(into_rng.evidence(), expected_evidence);
    assert_eq!(output.capacity(), capacity);
    assert_eq!(output.as_ptr(), pointer);
}

#[test]
fn reservoir_sample_into_clears_without_consuming_zero_amount() {
    let mut output = vec![200_u8, 201, 202];
    let pointer = output.as_ptr();
    let capacity = output.capacity();
    let mut visited = 0_u8;
    let mut rng = DeterministicRng::with_stream(7, "sampling:into-zero");
    (0_u8..50)
        .inspect(|_| visited = visited.saturating_add(1))
        .reservoir_sample_into(&mut rng, 0, &mut output);

    assert_eq!(output, Vec::<u8>::new());
    assert_eq!(visited, 0);
    assert_eq!(rng.draws(), 0);
    assert_eq!(output.capacity(), capacity);
    assert_eq!(output.as_ptr(), pointer);
}

#[test]
fn reservoir_sample_into_clamps_to_the_population() {
    let mut output = vec![200_u8, 201, 202];
    let mut rng = DeterministicRng::with_stream(7, "sampling:into-clamp");
    (0_u8..4).reservoir_sample_into(&mut rng, usize::MAX, &mut output);
    assert_eq!(output, [0, 1, 2, 3]);
}

#[test]
fn fixed_seed_sampled_outputs_are_deterministic_across_runs() {
    let first = collect_combinations(&[1, 2, 3, 4, 5], 3, 2, "sampling:deterministic");
    let second = collect_combinations(&[1, 2, 3, 4, 5], 3, 2, "sampling:deterministic");
    assert_eq!(first, second, "same seed and stream must reproduce exactly");

    let other_stream = collect_combinations(&[1, 2, 3, 4, 5], 3, 2, "sampling:other-stream");
    assert_ne!(
        first, other_stream,
        "a different stream should sample differently for this fixture"
    );
}
