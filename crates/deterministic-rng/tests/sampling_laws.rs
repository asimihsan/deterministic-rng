// Copyright 2026 Asim Ihsan
//
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

//! Property laws for the deterministic sampling extension (`sampling` feature),
//! run under both a `proptest` random engine and a Bolero engine. Free-standing
//! law functions own each invariant; the engines only generate operands.

#![cfg(feature = "sampling")]
#![expect(
    clippy::unwrap_used,
    clippy::arithmetic_side_effects,
    clippy::as_conversions,
    clippy::get_unwrap,
    clippy::integer_division_remainder_used,
    clippy::min_ident_chars,
    clippy::missing_assert_message,
    clippy::unused_trait_names,
    reason = "property tests assert exact reproducibility from small genomes and \
              intentionally exercise concise generated operands and bounded arithmetic"
)]

use std::collections::BTreeSet;

use bolero::generator::gen_arbitrary;
use deterministic_rng::{
    CombinationSampleExt, DeterministicRng, ReproducibleRng, Reservoir, ReservoirSampleExt,
    ShuffleRngExt,
};
use proptest::collection::vec;
use proptest::prelude::{any, proptest};

/// A small, distinct-item input: `0..len`.
fn distinct_items(len: usize) -> Vec<u32> {
    (0..u32::try_from(len).unwrap()).collect()
}

fn law_reservoir_is_bounded_subset(seed: u64, len: usize, capacity: usize) {
    let items = distinct_items(len);
    let mut rng = DeterministicRng::new(seed);
    let mut reservoir = Reservoir::new(capacity);
    reservoir.extend(items.iter().copied(), &mut rng);
    assert_eq!(reservoir.seen(), len as u64);
    let sample = reservoir.into_vec();
    assert!(sample.len() <= capacity);
    assert!(sample.len() <= len);
    let unique: BTreeSet<u32> = sample.iter().copied().collect();
    assert_eq!(unique.len(), sample.len());
    let source: BTreeSet<u32> = items.iter().copied().collect();
    assert!(unique.is_subset(&source));
}

fn law_reservoir_sample_is_reproducible(seed: u64, len: usize, amount: usize) {
    let items = distinct_items(len);
    let one = items
        .iter()
        .copied()
        .reservoir_sample(&mut DeterministicRng::new(seed), amount);
    let two = items
        .iter()
        .copied()
        .reservoir_sample(&mut DeterministicRng::new(seed), amount);
    assert_eq!(one, two);
    assert_eq!(one.len(), amount.min(len));
}

fn law_reservoir_sample_into_matches_existing_sampler(
    seed: u64,
    len: usize,
    amount: usize,
    prefix_len: usize,
) {
    let items = distinct_items(len);
    let mut reference_rng = DeterministicRng::new(seed);
    let expected = items
        .iter()
        .copied()
        .reservoir_sample(&mut reference_rng, amount);
    let expected_evidence = reference_rng.evidence();

    let mut output = Vec::with_capacity(amount.saturating_add(prefix_len).saturating_add(2));
    output.extend(std::iter::repeat_n(u32::MAX, prefix_len));
    let capacity = output.capacity();
    let mut into_rng = DeterministicRng::new(seed);
    items
        .iter()
        .copied()
        .reservoir_sample_into(&mut into_rng, amount, &mut output);

    assert_eq!(output, expected);
    assert_eq!(into_rng.evidence(), expected_evidence);
    assert_eq!(output.len(), amount.min(len));
    assert_eq!(output.capacity(), capacity);
}

fn law_reservoir_sample_into_zero_amount_clears_without_consumption(
    seed: u64,
    len: usize,
    prefix_len: usize,
) {
    let mut output = vec![u32::MAX; prefix_len];
    let capacity = output.capacity();
    let mut visited = 0_usize;
    let mut rng = DeterministicRng::new(seed);
    (0..u32::try_from(len).unwrap())
        .inspect(|_| visited = visited.saturating_add(1))
        .reservoir_sample_into(&mut rng, 0, &mut output);

    assert_eq!(output, Vec::<u32>::new());
    assert_eq!(output.capacity(), capacity);
    assert_eq!(visited, 0);
    assert_eq!(rng.draws(), 0);
}

fn law_shuffle_is_reproducible_permutation(seed: u64, data: &[u16]) {
    let mut one = data.to_vec();
    let mut two = data.to_vec();
    one.shuffle_with_rng(&mut DeterministicRng::new(seed));
    two.shuffle_with_rng(&mut DeterministicRng::new(seed));
    assert_eq!(one, two);
    let mut sorted_input = data.to_vec();
    let mut sorted_output = one;
    sorted_input.sort_unstable();
    sorted_output.sort_unstable();
    assert_eq!(sorted_input, sorted_output);
}

fn law_combinations_respect_bounds(
    seed: u64,
    len: usize,
    max_combo_len: usize,
    max_per_len: usize,
) {
    let items = distinct_items(len);
    let mut rng = DeterministicRng::new(seed);
    let combos: Vec<Vec<&u32>> = items
        .all_singles_then_sampled_combinations(max_combo_len, max_per_len, &mut rng)
        .collect();
    for (index, item) in items.iter().enumerate() {
        let combo = combos.get(index).unwrap();
        assert_eq!(combo.len(), 1);
        assert_eq!(combo.first().copied(), Some(item));
    }
    let mut per_len = [0_usize; 8];
    for combo in &combos {
        let l = combo.len();
        assert!(l >= 1);
        assert!(l <= max_combo_len.max(1));
        if let Some(slot) = per_len.get_mut(l) {
            *slot += 1;
        }
    }
    if max_per_len == 0 {
        assert_eq!(combos.len(), len);
    }
    for (l, count) in per_len.iter().enumerate() {
        if l >= 2 {
            assert!(*count <= max_per_len);
        }
    }
}

proptest! {
    /// A reservoir keeps at most `capacity` items, all drawn from the input,
    /// and records every observation.
    #[test]
    fn reservoir_is_a_bounded_subset(seed in any::<u64>(), len in 0_usize..64, capacity in 0_usize..16) {
        law_reservoir_is_bounded_subset(seed, len, capacity);
    }

    /// Reservoir sampling is reproducible for a fixed seed.
    #[test]
    fn reservoir_sample_is_reproducible(seed in any::<u64>(), len in 0_usize..64, amount in 0_usize..16) {
        law_reservoir_sample_is_reproducible(seed, len, amount);
    }

    /// Reusing a destination is exactly equivalent to the allocating sampler,
    /// including the final deterministic RNG evidence.
    #[test]
    fn reservoir_sample_into_matches_existing_sampler(
        seed in any::<u64>(),
        len in 0_usize..64,
        amount in 0_usize..16,
        prefix_len in 0_usize..8,
    ) {
        law_reservoir_sample_into_matches_existing_sampler(seed, len, amount, prefix_len);
    }

    /// Zero amount clears old output without consuming either input or RNG.
    #[test]
    fn reservoir_sample_into_zero_amount_clears_without_consumption(
        seed in any::<u64>(),
        len in 0_usize..64,
        prefix_len in 0_usize..8,
    ) {
        law_reservoir_sample_into_zero_amount_clears_without_consumption(seed, len, prefix_len);
    }

    /// Shuffling is a reproducible permutation: same multiset, same order for a
    /// fixed seed.
    #[test]
    fn shuffle_is_a_reproducible_permutation(seed in any::<u64>(), data in vec(any::<u16>(), 0..32)) {
        law_shuffle_is_reproducible_permutation(seed, &data);
    }

    /// The combination iterator yields the singletons first (in order), keeps
    /// every combination length within bounds, and respects the per-length cap.
    #[test]
    fn combinations_respect_bounds(
        seed in any::<u64>(),
        len in 0_usize..7,
        max_combo_len in 0_usize..4,
        max_per_len in 0_usize..4,
    ) {
        law_combinations_respect_bounds(seed, len, max_combo_len, max_per_len);
    }
}

// ---------------------------------------------------------------------------
// Bolero engine.
// ---------------------------------------------------------------------------

#[test]
fn reservoir_bounded_subset_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<(u64, u8, u8)>())
        .for_each(|&(seed, raw_len, raw_cap)| {
            let len = usize::from(raw_len % 64);
            let capacity = usize::from(raw_cap % 16);
            law_reservoir_is_bounded_subset(seed, len, capacity);
        });
}

#[test]
fn shuffle_permutation_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<(u64, [u16; 8])>())
        .for_each(|&(seed, data)| law_shuffle_is_reproducible_permutation(seed, &data));
}

#[test]
fn reservoir_sample_into_matches_existing_sampler_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<(u64, u8, u8, u8)>())
        .for_each(|&(seed, raw_len, raw_amount, raw_prefix)| {
            law_reservoir_sample_into_matches_existing_sampler(
                seed,
                usize::from(raw_len % 64),
                usize::from(raw_amount % 16),
                usize::from(raw_prefix % 8),
            );
        });
}
