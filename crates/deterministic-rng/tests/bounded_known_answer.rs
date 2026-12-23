// Copyright 2026 Asim Ihsan
//
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

//! Known-answer vectors for wide bounded draws.

use deterministic_rng::{DeterministicRng, ReproducibleRng as _};

#[test]
fn zero_bound_is_a_draw_free_none() {
    let mut rng = DeterministicRng::with_stream(42, "kat:bounded-zero");
    assert_eq!(rng.choose_u128_below(0), None);
    assert_eq!(rng.draws(), 0);
}

#[test]
fn small_bound_preserves_the_legacy_stream() {
    let mut rng = DeterministicRng::with_stream(42, "kat:bounded-small");
    assert_eq!(rng.choose_u128_below(17), Some(3));
    assert_eq!(rng.draws(), 1);
}

#[test]
fn first_wide_bound_returns_one_raw_word() {
    let mut rng = DeterministicRng::with_stream(42, "kat:bounded-first-wide");
    assert_eq!(
        rng.choose_u128_below(1_u128 << 64),
        Some(2_252_573_710_852_014_010)
    );
    assert_eq!(rng.draws(), 1);
}

#[test]
fn larger_bound_composes_two_words() {
    let mut rng = DeterministicRng::with_stream(42, "kat:bounded-large");
    assert_eq!(
        rng.choose_u128_below((1_u128 << 127) + 1),
        Some(18_421_380_137_487_335_831_754_327_610_836_282_536)
    );
    assert_eq!(rng.draws(), 2);
}

#[test]
fn larger_bound_rejects_the_first_candidate() {
    // For this stream the first candidate is below the rejection threshold;
    // the second attempt is therefore the pinned result.
    let mut rng = DeterministicRng::with_stream(2, "kat:bounded-reject");
    let bound = 269_807_465_303_166_774_000_386_963_908_286_536_292_u128;
    assert_eq!(
        rng.choose_u128_below(bound),
        Some(107_580_208_292_557_499_005_352_448_974_462_893_781)
    );
    assert_eq!(rng.draws(), 4);
}
