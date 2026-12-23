// Copyright 2026 Asim Ihsan
//
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

#![allow(
    clippy::expect_used,
    reason = "Integration tests should fail loudly when deterministic RNG setup breaks."
)]

//! Reproducibility tests for the dedicated RNG crate.

use deterministic_rng::{
    DeterministicRng, Pcg64DxsmInitParameters, ReproducibleRng, Rng as _, RngAlgorithm,
    RngStreamId, RngStreamLabel,
};
#[cfg(feature = "serde")]
use serde_json::json;

#[test]
fn blake3_derivation_maps_seed_and_stream_to_pcg_parameters() {
    let stream = RngStreamId::from("selector:route-relax");

    assert_eq!(
        deterministic_rng::derive_pcg64dxsm_state(42, &stream),
        Pcg64DxsmInitParameters {
            state_seed: 233_776_173_034_105_706_250_793_942_833_154_306_225,
            stream_selector: 153_285_902_934_941_929_753_369_629_352_224_345_748,
        },
        "seed and stream derivation is a versioned public contract"
    );
}

#[test]
#[cfg(feature = "serde")]
fn generator_replays_from_serialized_seed_stream_and_draw_count() {
    let mut original = DeterministicRng::with_stream(42, "selector:route-relax");
    let _prefix = draw_words(&mut original, 4);

    let serialized = serde_json::to_string(&original).expect("RNG should serialize");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&serialized)
            .expect("serialized RNG should be JSON"),
        json!({
            "algorithm": "constraint-solver-pcg64dxsm-blake3-v2",
            "seed": "42",
            "stream_id": "selector:route-relax",
            "draws": "4",
        }),
        "replay metadata serializes wide integers as decimal strings"
    );
    let mut replayed: DeterministicRng =
        serde_json::from_str(&serialized).expect("RNG should deserialize");

    assert_eq!(
        original.next_u64(),
        replayed.next_u64(),
        "serialized draw count should restore the replay point"
    );
}

#[test]
#[cfg(feature = "serde")]
fn deserialization_accepts_legacy_numeric_seed_and_draws() {
    let legacy = json!({
        "algorithm": "constraint-solver-pcg64dxsm-blake3-v2",
        "seed": 42_u64,
        "stream_id": "selector:route-relax",
        "draws": 4_u128,
    });
    let mut replayed: DeterministicRng =
        serde_json::from_value(legacy).expect("legacy numeric form should deserialize");

    let mut reference = DeterministicRng::with_stream(42, "selector:route-relax");
    reference.advance(4);
    assert_eq!(replayed.next_u64(), reference.next_u64());
}

#[test]
#[cfg(feature = "serde")]
fn deserialization_rejects_forged_fork_stream_ids() {
    let forged = json!({
        "algorithm": "constraint-solver-pcg64dxsm-blake3-v2",
        "seed": "42",
        "stream_id": "fork:junk",
        "draws": "0",
    });
    let error = serde_json::from_value::<DeterministicRng>(forged)
        .expect_err("malformed fork encoding should be rejected");
    assert!(error.to_string().contains("reserved fork prefix"));

    let genuine = json!({
        "algorithm": "constraint-solver-pcg64dxsm-blake3-v2",
        "seed": "42",
        "stream_id": "fork:4:root>1:a",
        "draws": "0",
    });
    let mut replayed = serde_json::from_value::<DeterministicRng>(genuine)
        .expect("well-formed fork encoding should deserialize");
    let mut forked = DeterministicRng::new(42).fork("a");
    assert_eq!(replayed.next_u64(), forked.next_u64());
}

#[test]
#[cfg(feature = "serde")]
fn deserialization_rejects_adversarially_deep_fork_nesting_without_overflow() {
    // Each wrap is a canonical fork header around the previous segment; the
    // innermost segment is malformed, so validation must walk the full
    // parent chain and reject. With the former recursive validator this
    // depth overflowed the stack instead of returning a serde error. The
    // string is built outside-in from precomputed lengths to stay O(n).
    const DEPTH: usize = 100_000;
    const CORE: &str = "fork:junk";
    let mut lengths = Vec::with_capacity(DEPTH);
    let mut inner_len = CORE.len();
    for _level in 0..DEPTH {
        lengths.push(inner_len);
        inner_len = "fork:".len() + inner_len.to_string().len() + 1 + inner_len + ">0:".len();
    }
    let mut stream_id = String::with_capacity(inner_len);
    for wrapped_len in lengths.iter().rev() {
        stream_id.push_str("fork:");
        stream_id.push_str(&wrapped_len.to_string());
        stream_id.push(':');
    }
    stream_id.push_str(CORE);
    for _level in 0..DEPTH {
        stream_id.push_str(">0:");
    }
    let forged = json!({
        "algorithm": "constraint-solver-pcg64dxsm-blake3-v2",
        "seed": "42",
        "stream_id": stream_id,
        "draws": "0",
    });
    let error = serde_json::from_value::<DeterministicRng>(forged)
        .expect_err("deeply nested forged fork encoding must be rejected");
    assert!(error.to_string().contains("reserved fork prefix"));
}

#[test]
#[cfg(feature = "serde")]
fn deserialization_rejects_non_canonical_decimal_strings() {
    for (field, value) in [
        ("seed", "+42"),
        ("seed", "0042"),
        ("seed", " 42"),
        ("draws", "+4"),
        ("draws", "004"),
        ("draws", "4 "),
    ] {
        let mut forged = json!({
            "algorithm": "constraint-solver-pcg64dxsm-blake3-v2",
            "seed": "42",
            "stream_id": "selector:route-relax",
            "draws": "4",
        });
        if let Some(slot) = forged.get_mut(field) {
            *slot = serde_json::Value::String(value.to_owned());
        }
        let error = serde_json::from_value::<DeterministicRng>(forged).expect_err(
            "non-canonical decimal strings must be rejected so the string \
             form stays round-trip-exact",
        );
        assert!(
            error.to_string().contains("not a canonical decimal"),
            "unexpected error for {field}={value:?}: {error}"
        );
    }

    let zero = json!({
        "algorithm": "constraint-solver-pcg64dxsm-blake3-v2",
        "seed": "0",
        "stream_id": "selector:route-relax",
        "draws": "0",
    });
    serde_json::from_value::<DeterministicRng>(zero)
        .expect("the exact string \"0\" is canonical and must deserialize");
}

#[test]
fn fork_identities_are_unforgeable() {
    let root = DeterministicRng::new(42);

    let direct = root.fork("1:a>b");
    let nested = root.fork("a").fork("b");
    assert_ne!(
        direct.stream_id(),
        nested.stream_id(),
        "length-prefixed fork segments must keep distinct paths distinct"
    );

    let root_alias = root.fork("root");
    assert_ne!(
        root_alias.stream_id(),
        root.stream_id(),
        "forking the root stream ID must not alias the root itself"
    );

    let forged = DeterministicRng::with_stream(42, "fork:4:root>1:a");
    let real = root.fork("a");
    assert_eq!(real.stream_id().as_str(), "fork:4:root>1:a");
    assert_eq!(
        forged.stream_id().as_str(),
        "user:fork:4:root>1:a",
        "caller-provided reserved-prefix IDs are escaped"
    );
    assert_ne!(forged.stream_id(), real.stream_id());

    let escaped_escape = DeterministicRng::with_stream(42, "user:custom");
    assert_eq!(
        escaped_escape.stream_id().as_str(),
        "user:user:custom",
        "the escape prefix itself is escaped to keep canonicalization injective"
    );
}

#[test]
fn evidence_uses_generator_and_derivation_label() {
    let mut rng = DeterministicRng::with_stream(7, RngStreamLabel::from("selector:bounded"));
    let _word = rng.next_u64();

    assert_eq!(rng.algorithm(), RngAlgorithm::Pcg64DxsmBlake3V2);
    let evidence = rng.evidence();
    assert_eq!(evidence.algorithm, RngAlgorithm::Pcg64DxsmBlake3V2);
    assert_eq!(evidence.seed, 7);
    assert_eq!(evidence.stream_id.as_str(), "selector:bounded");
    assert_eq!(evidence.draws, 1);
    #[cfg(feature = "serde")]
    assert_eq!(
        serde_json::to_value(evidence).expect("RNG evidence should serialize"),
        json!({
            "algorithm": "constraint-solver-pcg64dxsm-blake3-v2",
            "seed": "7",
            "stream_id": "selector:bounded",
            "draws": "1",
        })
    );
}

#[test]
fn advance_matches_replayed_draws() {
    let mut replayed = DeterministicRng::with_stream(42, "selector:route-relax");
    let mut advanced = DeterministicRng::with_stream(42, "selector:route-relax");

    let _prefix = draw_words(&mut replayed, 6);
    advanced.advance(6);

    assert_eq!(replayed.next_u64(), advanced.next_u64());
    assert_eq!(advanced.draws(), 7);
}

#[test]
fn draws_position_wraps_with_the_generator_period() {
    let mut wrapped = DeterministicRng::with_stream(42, "selector:route-relax");
    wrapped.advance(u128::MAX);
    assert_eq!(wrapped.draws(), u128::MAX);

    #[cfg_attr(
        not(feature = "serde"),
        expect(
            unused_variables,
            reason = "the exact final word is additionally replay-checked when serde is enabled"
        )
    )]
    let final_word = wrapped.next_u64();
    assert_eq!(
        wrapped.draws(),
        0,
        "draws is the stream position modulo 2^128, matching the PCG64DXSM period"
    );

    let mut fresh = DeterministicRng::with_stream(42, "selector:route-relax");
    assert_eq!(
        wrapped, fresh,
        "equal positions must mean equal replay states"
    );
    assert_eq!(
        wrapped.next_u64(),
        fresh.next_u64(),
        "a wrapped stream continues exactly like a fresh stream"
    );

    #[cfg(feature = "serde")]
    {
        let mut penultimate = DeterministicRng::with_stream(42, "selector:route-relax");
        penultimate.advance(u128::MAX);
        let serialized = serde_json::to_string(&penultimate).expect("RNG should serialize");
        let mut replayed: DeterministicRng =
            serde_json::from_str(&serialized).expect("RNG should deserialize");
        assert_eq!(
            replayed.next_u64(),
            final_word,
            "replay at position u128::MAX must restore the exact state"
        );
    }
}

#[test]
fn choose_index_reports_empty_bounds_and_stays_inside_non_empty_bounds() {
    let mut rng = DeterministicRng::with_stream(7, "selector:bounded");

    assert_eq!(rng.choose_index(0), None);
    for upper in [1_usize, 2, 3, 17, 1024] {
        let chosen = rng
            .choose_index(upper)
            .expect("positive upper bound should choose an index");
        assert!(chosen < upper);
    }
}

fn draw_words(rng: &mut impl ReproducibleRng, count: usize) -> Vec<u64> {
    std::iter::repeat_with(|| rng.next_u64())
        .take(count)
        .collect()
}
