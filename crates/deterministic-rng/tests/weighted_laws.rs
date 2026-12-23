// Copyright 2026 Asim Ihsan
//
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

//! Free-standing laws for exact successive weighted sampling, driven by both
//! Proptest and Bolero.

#![cfg(feature = "sampling")]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::expect_used,
    clippy::integer_division_remainder_used,
    clippy::missing_assert_message,
    reason = "The independent small-domain oracle and laws use explicit checked-domain setup."
)]

use std::collections::BTreeSet;

use bolero::generator::gen_arbitrary;
use deterministic_rng::{
    DeterministicRng, ReproducibleRng, WeightedSampleExt as _, WeightedSamplingError,
};
use proptest::collection::vec;
use proptest::prelude::{any, proptest};

fn positive_count(weights: &[u128]) -> usize {
    weights.iter().filter(|&&weight| weight > 0).count()
}

fn small_weights(raw: &[u8]) -> Vec<u128> {
    raw.iter().map(|&weight| u128::from(weight)).collect()
}

fn law_result_cardinality_unique_positive(seed: u64, weights: &[u128], raw_amount: u8) {
    let support = positive_count(weights);
    let amount = usize::from(raw_amount).min(support);
    let mut rng = DeterministicRng::new(seed);
    let result = weights
        .sample_weighted_indices_without_replacement(amount, &mut rng)
        .expect("amount is no larger than positive support");
    assert_eq!(result.len(), amount);
    let unique: BTreeSet<usize> = result.iter().copied().collect();
    assert_eq!(unique.len(), result.len());
    assert!(result.iter().all(|&index| weights[index] > 0));
}

fn law_zero_amount_is_draw_free(seed: u64, weights: &[u128]) {
    let mut rng = DeterministicRng::new(seed);
    let result = weights.sample_weighted_indices_without_replacement(0, &mut rng);
    assert_eq!(result, Ok(Vec::new()));
    assert_eq!(rng.draws(), 0);
}

fn law_insufficient_support_is_preflighted(seed: u64, weights: &[u128]) {
    let support = positive_count(weights);
    let requested = support.saturating_add(1);
    let mut rng = DeterministicRng::new(seed);
    let error = weights
        .sample_weighted_indices_without_replacement(requested, &mut rng)
        .expect_err("the request exceeds positive support");
    assert_eq!(
        error,
        WeightedSamplingError::InsufficientPositiveWeights {
            requested,
            available: support,
        }
    );
    assert_eq!(rng.draws(), 0);
}

fn law_overflow_is_preflighted(seed: u64) {
    let weights = [u128::MAX, 1];
    let mut rng = DeterministicRng::new(seed);
    let error = weights
        .sample_weighted_indices_without_replacement(1, &mut rng)
        .expect_err("the checked total must reject overflow before drawing");
    assert_eq!(
        error,
        WeightedSamplingError::TotalWeightOverflow {
            index: 1,
            accumulated: u128::MAX,
            weight: 1,
        }
    );
    assert_eq!(rng.draws(), 0);
}

fn linear_subtractive_oracle<R>(weights: &[u128], amount: usize, rng: &mut R) -> Vec<usize>
where
    R: ReproducibleRng + ?Sized,
{
    let mut remaining = weights.to_vec();
    let mut total = weights.iter().copied().sum::<u128>();
    let mut result = Vec::with_capacity(amount);
    for _ in 0..amount {
        let mut ticket = rng
            .choose_u128_below(total)
            .expect("the oracle receives positive remaining weight");
        let mut selected = None;
        for (index, weight) in remaining.iter().copied().enumerate() {
            if ticket < weight {
                selected = Some(index);
                break;
            }
            ticket -= weight;
        }
        let index = selected.expect("the subtractive intervals cover every ticket");
        total -= remaining[index];
        remaining[index] = 0;
        result.push(index);
    }
    result
}

fn law_matches_linear_oracle_and_draw_accounting(seed: u64, weights: &[u128], raw_amount: u8) {
    let support = positive_count(weights);
    if support == 0 {
        return;
    }
    let amount = usize::from(raw_amount).min(support);
    let mut observed_rng = DeterministicRng::new(seed);
    let mut oracle_rng = DeterministicRng::new(seed);
    let observed = weights
        .sample_weighted_indices_without_replacement(amount, &mut observed_rng)
        .expect("amount is no larger than positive support");
    let expected = linear_subtractive_oracle(weights, amount, &mut oracle_rng);
    assert_eq!(observed, expected);
    assert_eq!(observed_rng.draws(), oracle_rng.draws());
}

fn boundary_weights(boundary: u8, tail: u64) -> Vec<u128> {
    match boundary.checked_rem(4).expect("positive boundary count") {
        0 => vec![u128::from(u64::MAX)],
        1 => vec![u128::from(u64::MAX), 1],
        2 => vec![u128::from(u64::MAX), 2],
        _ => {
            let tail_weight = u128::from(tail).saturating_add(1);
            vec![u128::MAX - tail_weight, tail_weight]
        }
    }
}

fn law_wide_boundaries_match_linear_oracle(seed: u64, boundary: u8, tail: u64) {
    let weights = boundary_weights(boundary, tail);
    let amount = positive_count(&weights);
    let mut observed_rng = DeterministicRng::new(seed);
    let mut oracle_rng = DeterministicRng::new(seed);
    let observed = weights
        .sample_weighted_indices_without_replacement(amount, &mut observed_rng)
        .expect("boundary fixtures have representable positive totals");
    let expected = linear_subtractive_oracle(&weights, amount, &mut oracle_rng);
    assert_eq!(observed, expected);
    assert_eq!(observed_rng.draws(), oracle_rng.draws());
}

fn law_prefix_then_resume_matches_one_shot(
    seed: u64,
    weights: &[u128],
    raw_amount: u8,
    raw_prefix: u8,
) {
    let support = positive_count(weights);
    let amount = usize::from(raw_amount).min(support);
    let prefix_amount = usize::from(raw_prefix).min(amount);
    let mut one_shot_rng = DeterministicRng::new(seed);
    let one_shot = weights
        .sample_weighted_indices_without_replacement(amount, &mut one_shot_rng)
        .expect("amount is no larger than positive support");

    let mut resumed_rng = DeterministicRng::new(seed);
    let mut resumed = weights
        .sample_weighted_indices_without_replacement(prefix_amount, &mut resumed_rng)
        .expect("prefix is no larger than positive support");
    let mut remaining = weights.to_vec();
    for &index in &resumed {
        remaining[index] = 0;
    }
    let mut suffix = remaining
        .sample_weighted_indices_without_replacement(amount - prefix_amount, &mut resumed_rng)
        .expect("remaining support covers the suffix");
    resumed.append(&mut suffix);

    assert_eq!(one_shot, resumed);
    assert_eq!(one_shot_rng.draws(), resumed_rng.draws());
}

proptest! {
    #[test]
    fn result_cardinality_unique_positive(
        seed in any::<u64>(),
        raw_weights in vec(0_u8..16, 0..9),
        raw_amount in any::<u8>(),
    ) {
        let weights = small_weights(&raw_weights);
        law_result_cardinality_unique_positive(seed, &weights, raw_amount);
    }

    #[test]
    fn zero_amount_is_draw_free(
        seed in any::<u64>(),
        weights in vec(any::<u128>(), 0..9),
    ) {
        law_zero_amount_is_draw_free(seed, &weights);
    }

    #[test]
    fn insufficient_support_is_preflighted(
        seed in any::<u64>(),
        raw_weights in vec(0_u8..16, 0..9),
    ) {
        let weights = small_weights(&raw_weights);
        law_insufficient_support_is_preflighted(seed, &weights);
    }

    #[test]
    fn overflow_is_preflighted(seed in any::<u64>()) {
        law_overflow_is_preflighted(seed);
    }

    #[test]
    fn matches_linear_oracle_and_draw_accounting(
        seed in any::<u64>(),
        raw_weights in vec(0_u8..16, 1..9),
        raw_amount in any::<u8>(),
    ) {
        let weights = small_weights(&raw_weights);
        law_matches_linear_oracle_and_draw_accounting(seed, &weights, raw_amount);
    }

    #[test]
    fn wide_boundaries_match_linear_oracle(
        seed in any::<u64>(),
        boundary in any::<u8>(),
        tail in any::<u64>(),
    ) {
        law_wide_boundaries_match_linear_oracle(seed, boundary, tail);
    }

    #[test]
    fn prefix_then_resume_matches_one_shot(
        seed in any::<u64>(),
        raw_weights in vec(0_u8..16, 0..9),
        raw_amount in any::<u8>(),
        raw_prefix in any::<u8>(),
    ) {
        let weights = small_weights(&raw_weights);
        law_prefix_then_resume_matches_one_shot(seed, &weights, raw_amount, raw_prefix);
    }
}

#[test]
fn result_cardinality_unique_positive_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<(u64, [u8; 8], u8)>())
        .for_each(|&(seed, raw_weights, raw_amount)| {
            let weights = small_weights(&raw_weights);
            law_result_cardinality_unique_positive(seed, &weights, raw_amount);
        });
}

#[test]
fn zero_amount_is_draw_free_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<(u64, [u128; 4])>())
        .for_each(|&(seed, weights)| law_zero_amount_is_draw_free(seed, &weights));
}

#[test]
fn insufficient_support_is_preflighted_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<(u64, [u8; 8])>())
        .for_each(|&(seed, raw_weights)| {
            let weights = small_weights(&raw_weights);
            law_insufficient_support_is_preflighted(seed, &weights);
        });
}

#[test]
fn overflow_is_preflighted_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<u64>())
        .for_each(|&seed| law_overflow_is_preflighted(seed));
}

#[test]
fn matches_linear_oracle_and_draw_accounting_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<(u64, [u8; 8], u8)>())
        .for_each(|&(seed, raw_weights, raw_amount)| {
            let weights = small_weights(&raw_weights);
            law_matches_linear_oracle_and_draw_accounting(seed, &weights, raw_amount);
        });
}

#[test]
fn wide_boundaries_match_linear_oracle_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<(u64, u8, u64)>())
        .for_each(|&(seed, boundary, tail)| {
            law_wide_boundaries_match_linear_oracle(seed, boundary, tail);
        });
}

#[test]
fn prefix_then_resume_matches_one_shot_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<(u64, [u8; 8], u8, u8)>())
        .for_each(|&(seed, raw_weights, raw_amount, raw_prefix)| {
            let weights = small_weights(&raw_weights);
            law_prefix_then_resume_matches_one_shot(seed, &weights, raw_amount, raw_prefix);
        });
}
