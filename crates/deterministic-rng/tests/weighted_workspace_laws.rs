// Copyright 2026 Asim Ihsan
//
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

//! Free-standing laws for reusable weighted-sampling workspaces.

#![cfg(feature = "sampling")]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::expect_used,
    clippy::integer_division_remainder_used,
    clippy::missing_assert_message,
    clippy::panic_in_result_fn,
    reason = "The laws use bounded generated fixtures and explicit invariant assertions."
)]

use bolero::generator::gen_arbitrary;
use deterministic_rng::{
    DeterministicRng, ReproducibleRng as _, WeightedSampleExt as _, WeightedSamplingError,
    WeightedSamplingWorkspace,
};
use proptest::collection::vec;
use proptest::prelude::{any, proptest};

fn small_weights(raw: &[u8]) -> Vec<u128> {
    raw.iter().map(|&weight| u128::from(weight)).collect()
}

fn boundary_weights(tag: u8, tail: u64) -> Vec<u128> {
    match tag % 5 {
        0 => vec![u128::MAX],
        1 => vec![u128::MAX, 1],
        2 => vec![u128::MAX, 0],
        3 => vec![u128::MAX - 7, 7],
        _ => vec![u128::MAX >> 1, u128::MAX >> 1, u128::from(tail)],
    }
}

fn history_weights(tag: u8) -> &'static [u128] {
    match tag % 4 {
        0 => &[1, 2, 3, 4],
        1 => &[0, 5, 0, 2],
        2 => &[u128::MAX, 1],
        _ => &[u128::MAX - 7, 7],
    }
}

fn warm_workspace(workspace: &mut WeightedSamplingWorkspace, history: &[u8]) {
    for (index, &tag) in history.iter().enumerate() {
        let weights = history_weights(tag);
        let amount = usize::from(tag % 5);
        let seed = u64::try_from(index).expect("the generated history is small");
        let mut rng = DeterministicRng::new(seed);
        drop(
            weights.sample_weighted_indices_without_replacement_with_workspace(
                amount, &mut rng, workspace,
            ),
        );
    }
}

fn workspace_result(
    weights: &[u128],
    amount: usize,
    seed: u64,
    workspace: &mut WeightedSamplingWorkspace,
) -> Result<Vec<usize>, WeightedSamplingError> {
    let mut rng = DeterministicRng::new(seed);
    let result = weights
        .sample_weighted_indices_without_replacement_with_workspace(amount, &mut rng, workspace)
        .map(<[usize]>::to_vec);
    match result {
        Ok(selected) => {
            assert_eq!(workspace.output(), selected.as_slice());
            Ok(selected)
        }
        Err(error) => {
            assert_eq!(workspace.output(), []);
            Err(error)
        }
    }
}

fn law_allocating_matches_fresh_and_warmed(
    seed: u64,
    weights: &[u128],
    amount: usize,
    history: &[u8],
) {
    let mut allocating_rng = DeterministicRng::new(seed);
    let allocating =
        weights.sample_weighted_indices_without_replacement(amount, &mut allocating_rng);
    let allocating_evidence = allocating_rng.evidence();

    let mut fresh_workspace = WeightedSamplingWorkspace::new();
    let mut fresh_rng = DeterministicRng::new(seed);
    let fresh = weights.sample_weighted_indices_without_replacement_with_workspace(
        amount,
        &mut fresh_rng,
        &mut fresh_workspace,
    );
    let fresh_owned = fresh.map(<[usize]>::to_vec);
    assert_eq!(fresh_owned, allocating);
    assert_eq!(fresh_rng.evidence(), allocating_evidence);
    if fresh_owned.is_err() {
        assert_eq!(fresh_workspace.output(), []);
    }

    let mut warmed_workspace = WeightedSamplingWorkspace::new();
    warm_workspace(&mut warmed_workspace, history);
    let mut warmed_rng = DeterministicRng::new(seed);
    let warmed = weights.sample_weighted_indices_without_replacement_with_workspace(
        amount,
        &mut warmed_rng,
        &mut warmed_workspace,
    );
    let warmed_owned = warmed.map(<[usize]>::to_vec);
    assert_eq!(warmed_owned, allocating);
    assert_eq!(warmed_rng.evidence(), allocating_evidence);
    if warmed_owned.is_err() {
        assert_eq!(warmed_workspace.output(), []);
    }
}

fn law_warmed_history_does_not_change_next_result(seed: u64, history: &[u8]) {
    let weights = [3_u128, 1, 7, 2, 5];
    let amount = 4;
    let mut first_workspace = WeightedSamplingWorkspace::new();
    warm_workspace(&mut first_workspace, history);
    let mut warm_rng = DeterministicRng::new(seed.wrapping_add(1));
    let _: &[usize] = [9_u128, 8, 7, 6, 5]
        .sample_weighted_indices_without_replacement_with_workspace(
            1,
            &mut warm_rng,
            &mut first_workspace,
        )
        .expect("the same-shape warm fixture is valid");
    let first = workspace_result(&weights, amount, seed, &mut first_workspace);
    let mut second_workspace = WeightedSamplingWorkspace::new();
    let second = workspace_result(&weights, amount, seed, &mut second_workspace);
    assert_eq!(first, second);
}

fn law_zero_clears_warmed_output_without_draw(seed: u64, history: &[u8]) {
    let mut workspace = WeightedSamplingWorkspace::new();
    warm_workspace(&mut workspace, history);
    let mut rng = DeterministicRng::new(seed);
    let _: &[usize] = [1_u128, 2, 3]
        .sample_weighted_indices_without_replacement_with_workspace(3, &mut rng, &mut workspace)
        .expect("the warm output fixture is valid");
    let before = rng.evidence();
    let zero = [u128::MAX, 0, u128::MAX]
        .sample_weighted_indices_without_replacement_with_workspace(0, &mut rng, &mut workspace)
        .expect("zero amount is always valid");
    assert_eq!(zero, []);
    assert_eq!(workspace.output(), []);
    assert_eq!(rng.evidence(), before);
}

fn law_errors_clear_warmed_output(seed: u64, history: &[u8]) {
    for (weights, amount, expected) in [
        (
            &[u128::MAX, 1][..],
            1,
            WeightedSamplingError::TotalWeightOverflow {
                index: 1,
                accumulated: u128::MAX,
                weight: 1,
            },
        ),
        (
            &[0_u128, 2, 0][..],
            2,
            WeightedSamplingError::InsufficientPositiveWeights {
                requested: 2,
                available: 1,
            },
        ),
    ] {
        let mut workspace = WeightedSamplingWorkspace::new();
        warm_workspace(&mut workspace, history);
        let mut rng = DeterministicRng::new(seed);
        let error = weights
            .sample_weighted_indices_without_replacement_with_workspace(
                amount,
                &mut rng,
                &mut workspace,
            )
            .expect_err("the generated checked error fixture must fail");
        assert_eq!(error, expected);
        assert_eq!(workspace.output(), []);
        assert_eq!(rng.draws(), 0);
    }
}

fn law_warmed_output_reuses_its_slice_capacity(seed: u64) {
    let weights = [1_u128, 2, 3, 4, 5];
    let mut workspace = WeightedSamplingWorkspace::with_capacity(weights.len());
    let mut rng = DeterministicRng::new(seed);
    let first_pointer = {
        let first = weights
            .sample_weighted_indices_without_replacement_with_workspace(4, &mut rng, &mut workspace)
            .expect("the fixture has enough positive weights");
        first.as_ptr()
    };
    let (second_pointer, second_owned) = {
        let second = weights
            .sample_weighted_indices_without_replacement_with_workspace(2, &mut rng, &mut workspace)
            .expect("the warmed workspace remains valid");
        (second.as_ptr(), second.to_vec())
    };
    assert_eq!(second_pointer, first_pointer);
    assert_eq!(workspace.output(), second_owned.as_slice());
}

proptest! {
    #[test]
    fn allocating_equals_fresh_and_warmed(
        seed in any::<u64>(),
        raw_weights in vec(0_u8..16, 0..9),
        raw_amount in any::<u8>(),
        history in vec(any::<u8>(), 0..12),
    ) {
        let weights = small_weights(&raw_weights);
        law_allocating_matches_fresh_and_warmed(seed, &weights, usize::from(raw_amount), &history);
    }

    #[test]
    fn extreme_boundaries_match_allocating(
        seed in any::<u64>(),
        tag in any::<u8>(),
        tail in any::<u64>(),
        history in vec(any::<u8>(), 0..12),
    ) {
        let weights = boundary_weights(tag, tail);
        law_allocating_matches_fresh_and_warmed(seed, &weights, usize::from(tag), &history);
    }

    #[test]
    fn arbitrary_warm_history_does_not_change_next_result(
        seed in any::<u64>(),
        history in vec(any::<u8>(), 0..12),
    ) {
        law_warmed_history_does_not_change_next_result(seed, &history);
    }

    #[test]
    fn zero_clears_warmed_output_without_draw(
        seed in any::<u64>(),
        history in vec(any::<u8>(), 0..12),
    ) {
        law_zero_clears_warmed_output_without_draw(seed, &history);
    }

    #[test]
    fn errors_clear_warmed_output(
        seed in any::<u64>(),
        history in vec(any::<u8>(), 0..12),
    ) {
        law_errors_clear_warmed_output(seed, &history);
    }

    #[test]
    fn warmed_output_reuses_its_slice_capacity(seed in any::<u64>()) {
        law_warmed_output_reuses_its_slice_capacity(seed);
    }
}

#[test]
fn allocating_equals_fresh_and_warmed_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<(u64, [u8; 8], u8, [u8; 8])>())
        .for_each(|&(seed, raw_weights, raw_amount, history)| {
            let weights = small_weights(&raw_weights);
            law_allocating_matches_fresh_and_warmed(
                seed,
                &weights,
                usize::from(raw_amount),
                &history,
            );
        });
}

#[test]
fn extreme_boundaries_match_allocating_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<(u64, u8, u64, [u8; 8])>())
        .for_each(|&(seed, tag, tail, history)| {
            let weights = boundary_weights(tag, tail);
            law_allocating_matches_fresh_and_warmed(seed, &weights, usize::from(tag), &history);
        });
}

#[test]
fn arbitrary_warm_history_does_not_change_next_result_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<(u64, [u8; 8])>())
        .for_each(|&(seed, history)| {
            law_warmed_history_does_not_change_next_result(seed, &history);
        });
}

#[test]
fn zero_clears_warmed_output_without_draw_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<(u64, [u8; 8])>())
        .for_each(|&(seed, history)| law_zero_clears_warmed_output_without_draw(seed, &history));
}

#[test]
fn errors_clear_warmed_output_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<(u64, [u8; 8])>())
        .for_each(|&(seed, history)| law_errors_clear_warmed_output(seed, &history));
}

#[test]
fn warmed_output_reuses_its_slice_capacity_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<u64>())
        .for_each(|&seed| law_warmed_output_reuses_its_slice_capacity(seed));
}
