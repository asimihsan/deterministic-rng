// Copyright 2026 Asim Ihsan
//
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

//! Free-standing laws for exact bounded draws, exercised by two generators.

#![allow(
    clippy::expect_used,
    clippy::missing_assert_message,
    reason = "Integration laws use explicit setup and oracle expectations."
)]

use bolero::generator::gen_arbitrary;
use deterministic_rng::{DeterministicRng, ReproducibleRng as _};
use proptest::prelude::{any, proptest};
use rand_core::Rng;

const FIRST_WIDE_BOUND: u128 = 1_u128 << u64::BITS;

fn law_zero_bound_is_draw_free(seed: u64) {
    let mut rng = DeterministicRng::with_stream(seed, "law:bounded:zero");
    assert_eq!(rng.choose_u128_below(0), None);
    assert_eq!(rng.draws(), 0);
}

fn law_wide_choice_is_bounded(seed: u64, bound: u128) {
    let mut rng = DeterministicRng::with_stream(seed, "law:bounded:range");
    let choice = rng.choose_u128_below(bound);
    match choice {
        Some(value) => assert!(value < bound),
        None => assert_eq!(bound, 0),
    }
}

fn law_small_bound_replays_the_u64_algorithm(seed: u64, bound: u64) {
    let mut wide = DeterministicRng::with_stream(seed, "law:bounded:small");
    let mut legacy = DeterministicRng::with_stream(seed, "law:bounded:small");
    let observed = wide.choose_u128_below(u128::from(bound));
    let expected = legacy.choose_u64_below(bound).map(u128::from);
    assert_eq!(observed, expected);
    assert_eq!(wide.draws(), legacy.draws());
}

fn law_first_wide_bound_is_one_raw_word(seed: u64) {
    let mut wide = DeterministicRng::with_stream(seed, "law:bounded:first-wide");
    let mut raw = DeterministicRng::with_stream(seed, "law:bounded:first-wide");
    assert_eq!(
        wide.choose_u128_below(FIRST_WIDE_BOUND),
        Some(u128::from(raw.next_u64()))
    );
    assert_eq!(wide.draws(), 1);
}

fn normalize_large_bound(raw: u128) -> u128 {
    let span = u128::MAX - FIRST_WIDE_BOUND;
    let offset = raw.checked_rem(span).expect("positive wide-bound span");
    FIRST_WIDE_BOUND + 1 + offset
}

fn oracle_rejection_threshold(bound: u128) -> u128 {
    let max_remainder = u128::MAX.checked_rem(bound).expect("non-zero bound");
    (max_remainder + 1)
        .checked_rem(bound)
        .expect("non-zero bound")
}

fn oracle_large_choice<R>(rng: &mut R, bound: u128) -> u128
where
    R: Rng + ?Sized,
{
    let threshold = oracle_rejection_threshold(bound);
    loop {
        let low = u128::from(rng.next_u64());
        let high = u128::from(rng.next_u64());
        let candidate = (high << u64::BITS) | low;
        if candidate >= threshold {
            return candidate.checked_rem(bound).expect("non-zero bound");
        }
    }
}

fn law_large_bound_uses_low_then_high_and_rejects_without_bias(seed: u64, raw_bound: u128) {
    let bound = normalize_large_bound(raw_bound);
    let mut observed_rng = DeterministicRng::with_stream(seed, "law:bounded:large");
    let mut oracle_rng = DeterministicRng::with_stream(seed, "law:bounded:large");
    let observed = observed_rng
        .choose_u128_below(bound)
        .expect("large bound is non-zero");
    let expected = oracle_large_choice(&mut oracle_rng, bound);
    assert_eq!(observed, expected);
    assert_eq!(observed_rng.draws(), oracle_rng.draws());
    assert_eq!(observed_rng.draws() & 1, 0);
}

proptest! {
    #[test]
    fn zero_bound_is_draw_free(seed in any::<u64>()) {
        law_zero_bound_is_draw_free(seed);
    }

    #[test]
    fn wide_choice_is_bounded(seed in any::<u64>(), bound in any::<u128>()) {
        law_wide_choice_is_bounded(seed, bound);
    }

    #[test]
    fn small_bound_replays_the_u64_algorithm(seed in any::<u64>(), bound in any::<u64>()) {
        law_small_bound_replays_the_u64_algorithm(seed, bound);
    }

    #[test]
    fn first_wide_bound_is_one_raw_word(seed in any::<u64>()) {
        law_first_wide_bound_is_one_raw_word(seed);
    }

    #[test]
    fn large_bound_uses_low_then_high_and_rejects_without_bias(
        seed in any::<u64>(),
        raw_bound in any::<u128>(),
    ) {
        law_large_bound_uses_low_then_high_and_rejects_without_bias(seed, raw_bound);
    }
}

#[test]
fn zero_bound_is_draw_free_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<u64>())
        .for_each(|&seed| law_zero_bound_is_draw_free(seed));
}

#[test]
fn wide_choice_is_bounded_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<(u64, u128)>())
        .for_each(|&(seed, bound)| law_wide_choice_is_bounded(seed, bound));
}

#[test]
fn small_bound_replays_the_u64_algorithm_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<(u64, u64)>())
        .for_each(|&(seed, bound)| law_small_bound_replays_the_u64_algorithm(seed, bound));
}

#[test]
fn first_wide_bound_is_one_raw_word_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<u64>())
        .for_each(|&seed| law_first_wide_bound_is_one_raw_word(seed));
}

#[test]
fn large_bound_uses_low_then_high_and_rejects_without_bias_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<(u64, u128)>())
        .for_each(|&(seed, raw_bound)| {
            law_large_bound_uses_low_then_high_and_rejects_without_bias(seed, raw_bound);
        });
}
