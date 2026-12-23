// Copyright 2026 Asim Ihsan
//
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

//! Feature-independent replay-evidence laws driven by Proptest and Bolero.

#![expect(
    clippy::expect_used,
    clippy::missing_assert_message,
    clippy::unused_trait_names,
    reason = "property laws use direct equality assertions over generated replay genomes"
)]

use bolero::generator::gen_arbitrary;
use deterministic_rng::{
    DeterministicRng, ReplayEvidenceError, ReproducibleRng, Rng, RngAlgorithm, RngEvidence,
    RngStreamId,
};
use proptest::prelude::{any, proptest};

fn law_evidence_reconstructs_exact_replay_point(seed: u64, tag: u8, warmup: u8) {
    let mut original = DeterministicRng::with_stream(seed, format!("parent-{tag}"))
        .fork(format!("child-{tag}"))
        .fork("nested");
    original.advance(u128::from(warmup));
    let evidence = original.evidence();
    let mut replayed = DeterministicRng::from_evidence(&evidence)
        .expect("evidence produced by a deterministic stream must replay");
    assert_eq!(replayed.evidence(), evidence);
    let expected: Vec<u64> = std::iter::repeat_with(|| original.next_u64())
        .take(4)
        .collect();
    let observed: Vec<u64> = std::iter::repeat_with(|| replayed.next_u64())
        .take(4)
        .collect();
    assert_eq!(observed, expected);
}

fn law_reported_stream_id_reconstructs_exact_stream(seed: u64, parent_tag: u8, child_tag: u8) {
    let mut original = DeterministicRng::with_stream(seed, format!("fork:{parent_tag}"))
        .fork(format!("user:{child_tag}"));
    let reported_stream_id = original.stream_id().clone();
    let mut reconstructed = DeterministicRng::from_stream_id(seed, reported_stream_id.clone())
        .expect("a reported stream identity must reconstruct");
    assert_eq!(reconstructed.stream_id(), &reported_stream_id);
    assert_eq!(reconstructed.evidence(), original.evidence());
    let expected: Vec<u64> = std::iter::repeat_with(|| original.next_u64())
        .take(4)
        .collect();
    let observed: Vec<u64> = std::iter::repeat_with(|| reconstructed.next_u64())
        .take(4)
        .collect();
    assert_eq!(observed, expected);
}

fn law_forged_fork_evidence_is_rejected(seed: u64, tag: u8) {
    let evidence = RngEvidence {
        algorithm: RngAlgorithm::Pcg64DxsmBlake3V2,
        seed,
        stream_id: RngStreamId::from(format!("fork:{tag}")),
        draws: u128::from(tag),
    };
    assert!(matches!(
        DeterministicRng::from_evidence(&evidence),
        Err(ReplayEvidenceError::NonCanonicalStreamId(stream_id))
            if stream_id == evidence.stream_id
    ));
    assert!(matches!(
        DeterministicRng::from_stream_id(seed, evidence.stream_id.clone()),
        Err(ReplayEvidenceError::NonCanonicalStreamId(stream_id))
            if stream_id == evidence.stream_id
    ));
}

proptest! {
    #[test]
    fn evidence_reconstructs_exact_replay_point(
        seed in any::<u64>(),
        tag in any::<u8>(),
        warmup in any::<u8>(),
    ) {
        law_evidence_reconstructs_exact_replay_point(seed, tag, warmup);
    }

    #[test]
    fn reported_stream_id_reconstructs_exact_stream(
        seed in any::<u64>(),
        parent_tag in any::<u8>(),
        child_tag in any::<u8>(),
    ) {
        law_reported_stream_id_reconstructs_exact_stream(seed, parent_tag, child_tag);
    }

    #[test]
    fn forged_fork_evidence_is_rejected(seed in any::<u64>(), tag in any::<u8>()) {
        law_forged_fork_evidence_is_rejected(seed, tag);
    }
}

#[test]
fn evidence_replay_law_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<(u64, u8, u8)>())
        .for_each(|&(seed, tag, warmup)| {
            law_evidence_reconstructs_exact_replay_point(seed, tag, warmup);
        });
}

#[test]
fn reported_stream_id_replay_law_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<(u64, u8, u8)>())
        .for_each(|&(seed, parent_tag, child_tag)| {
            law_reported_stream_id_reconstructs_exact_stream(seed, parent_tag, child_tag);
        });
}

#[test]
fn forged_evidence_law_bolero() {
    bolero::check!()
        .with_generator(gen_arbitrary::<(u64, u8)>())
        .for_each(|&(seed, tag)| law_forged_fork_evidence_is_rejected(seed, tag));
}
