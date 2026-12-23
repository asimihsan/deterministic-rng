// Copyright 2026 Asim Ihsan
//
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

//! Known-answer vectors for exact successive weighted sampling.

#![cfg(feature = "sampling")]
#![allow(
    clippy::expect_used,
    reason = "Known-answer tests should fail loudly when the contract changes."
)]

use deterministic_rng::{
    DeterministicRng, ReproducibleRng as _, WeightedSampleExt as _, WeightedSamplingWorkspace,
};

#[test]
fn successive_weighted_selection_has_a_stable_order_and_draw_position() {
    let weights = [1_u128, 2, 3, 4];
    let mut rng = DeterministicRng::with_stream(42, "kat:weighted-order");
    let result = weights
        .sample_weighted_indices_without_replacement(3, &mut rng)
        .expect("the fixture has four positive weights");
    assert_eq!(result, [3, 1, 2]);
    assert_eq!(rng.draws(), 3);
}

#[test]
fn warmed_workspace_preserves_the_exact_order_and_draw_position() {
    let weights = [1_u128, 2, 3, 4];
    let mut workspace = WeightedSamplingWorkspace::with_capacity(weights.len());
    let mut rng = DeterministicRng::with_stream(42, "kat:weighted-order");
    let selected = weights
        .sample_weighted_indices_without_replacement_with_workspace(3, &mut rng, &mut workspace)
        .expect("the fixture has four positive weights");
    assert_eq!(selected, [3, 1, 2]);
    assert_eq!(workspace.output(), [3, 1, 2]);
    assert_eq!(rng.draws(), 3);
}

#[test]
fn the_slice_extension_is_available_through_vec_array_and_slice_coercions() {
    let array = [1_u128, 2, 3];
    let vector = Vec::from([1_u128, 2, 3]);
    let slice: &[u128] = &array;
    let mut array_rng = DeterministicRng::new(42);
    let mut vector_rng = DeterministicRng::new(42);
    let mut slice_rng = DeterministicRng::new(42);
    let array_result = array
        .sample_weighted_indices_without_replacement(2, &mut array_rng)
        .expect("array coercion uses the slice implementation");
    let vector_result = vector
        .sample_weighted_indices_without_replacement(2, &mut vector_rng)
        .expect("vector deref coercion uses the slice implementation");
    let slice_result = slice
        .sample_weighted_indices_without_replacement(2, &mut slice_rng)
        .expect("slice uses the slice implementation");
    assert_eq!(array_result, vector_result);
    assert_eq!(array_result, slice_result);
    assert_eq!(array, [1, 2, 3], "the immutable receiver is unchanged");
    assert_eq!(vector, [1, 2, 3], "the immutable receiver is unchanged");
}

#[test]
fn wide_total_boundaries_have_stable_orders_and_draw_positions() {
    let fixtures = [
        Vec::from([u128::from(u64::MAX)]),
        Vec::from([u128::from(u64::MAX), 1]),
        Vec::from([u128::from(u64::MAX), 2]),
        Vec::from([u128::MAX - 7, 7]),
    ];
    let mut observed = Vec::new();
    for (fixture_index, weights) in fixtures.iter().enumerate() {
        let mut rng = DeterministicRng::with_stream(42, "kat:weighted-wide-boundaries");
        let selected = weights
            .sample_weighted_indices_without_replacement(weights.len(), &mut rng)
            .expect("each boundary total is representable");
        observed.push((fixture_index, selected, rng.draws()));
    }
    assert_eq!(
        observed,
        [
            (0, Vec::from([0]), 1),
            (1, Vec::from([0, 1]), 2),
            (2, Vec::from([0, 1]), 3),
            (3, Vec::from([0, 1]), 3),
        ]
    );
}

#[test]
fn a_sole_positive_weight_still_consumes_its_bounded_draw() {
    let weights = [0_u128, 1, 0];
    let mut rng = DeterministicRng::with_stream(42, "kat:weighted-sole-positive");
    assert_eq!(
        weights
            .sample_weighted_indices_without_replacement(1, &mut rng)
            .expect("the only positive item is selectable"),
        [1]
    );
    assert_eq!(rng.draws(), 1);
}

#[test]
fn amount_zero_is_a_draw_free_no_op_even_for_extreme_weights() {
    let weights = [u128::MAX, 0, u128::MAX];
    let mut rng = DeterministicRng::with_stream(42, "kat:weighted-zero");
    assert_eq!(
        weights.sample_weighted_indices_without_replacement(0, &mut rng),
        Ok(Vec::new())
    );
    assert_eq!(rng.draws(), 0);
}

#[test]
fn checked_errors_retain_their_operands() {
    let mut overflow_rng = DeterministicRng::with_stream(42, "kat:weighted-overflow");
    assert_eq!(
        [u128::MAX, 1]
            .sample_weighted_indices_without_replacement(1, &mut overflow_rng)
            .expect_err("the total overflows u128"),
        deterministic_rng::WeightedSamplingError::TotalWeightOverflow {
            index: 1,
            accumulated: u128::MAX,
            weight: 1,
        }
    );
    assert_eq!(overflow_rng.draws(), 0);

    let mut support_rng = DeterministicRng::with_stream(42, "kat:weighted-support");
    assert_eq!(
        [0_u128, 2, 0]
            .sample_weighted_indices_without_replacement(2, &mut support_rng)
            .expect_err("only one positive item exists"),
        deterministic_rng::WeightedSamplingError::InsufficientPositiveWeights {
            requested: 2,
            available: 1,
        }
    );
    assert_eq!(support_rng.draws(), 0);
}
