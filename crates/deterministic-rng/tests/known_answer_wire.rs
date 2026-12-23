// Copyright 2026 Asim Ihsan
//
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

//! Property-engine-free known-answer tests for the replay wire contract.
//!
//! These vectors deliberately exercise the decimal representation at a wide
//! `u128` position. They are separate from the property-law suites so the
//! exact wire shape and one replay point remain stable on native and WASI
//! targets.

#![cfg(feature = "serde")]
#![allow(
    clippy::assertions_on_result_states,
    clippy::expect_used,
    reason = "Known-answer tests should fail loudly when the wire contract breaks."
)]

use deterministic_rng::{
    DeterministicRng, ReproducibleRng as _, Rng as _, RngAlgorithm, RngEvidence,
    is_canonical_stream_id,
};
use serde_json::{Value, json};

const SEED: u64 = 81_985_529_216_486_895;
const STREAM: &str = "wire:large-position";
const LARGE_POSITION: u128 = u128::MAX - 9;

#[test]
fn algorithm_tag_is_frozen() {
    let json = serde_json::to_string(&RngAlgorithm::Pcg64DxsmBlake3V2)
        .expect("algorithm tag should serialize");
    assert_eq!(json, "\"constraint-solver-pcg64dxsm-blake3-v2\"");
    assert_eq!(
        RngAlgorithm::Pcg64DxsmBlake3V2.label(),
        "constraint-solver-pcg64dxsm-blake3-v2"
    );
}

#[test]
fn root_evidence_json_shape_is_frozen() {
    let mut rng = DeterministicRng::new(42);
    let _first = rng.next_u64();
    let _second = rng.next_u64();
    let json = serde_json::to_string(&rng.evidence()).expect("evidence should serialize");
    assert_eq!(
        json,
        r#"{"algorithm":"constraint-solver-pcg64dxsm-blake3-v2","seed":"42","stream_id":"root","draws":"2"}"#
    );
}

#[test]
fn decimal_metadata_accepts_string_and_legacy_number() {
    let mut rng = DeterministicRng::new(7);
    rng.advance(u128::from(u64::MAX).wrapping_add(5));
    let json = serde_json::to_string(&rng).expect("RNG should serialize");
    let restored: DeterministicRng = serde_json::from_str(&json).expect("RNG should replay");
    assert_eq!(rng.draws(), restored.draws());

    let legacy = r#"{"algorithm":"constraint-solver-pcg64dxsm-blake3-v2","seed":42,"stream_id":"root","draws":2}"#;
    let from_legacy: DeterministicRng =
        serde_json::from_str(legacy).expect("legacy numeric metadata should replay");
    assert_eq!(from_legacy.seed(), 42);
    assert_eq!(from_legacy.draws(), 2);
}

#[test]
fn reserved_prefixes_are_escaped_and_forged_evidence_is_rejected() {
    let rng = DeterministicRng::with_stream(1, "fork:4:root>5:child");
    assert!(rng.stream_id().as_str().starts_with("user:fork:"));
    assert!(is_canonical_stream_id(rng.stream_id().as_str()));

    let forged = r#"{"algorithm":"constraint-solver-pcg64dxsm-blake3-v2","seed":"1","stream_id":"fork:99:root>5:child","draws":"0"}"#;
    assert!(serde_json::from_str::<DeterministicRng>(forged).is_err());
    assert!(serde_json::from_str::<RngEvidence>(forged).is_err());
}

#[test]
fn replay_wire_uses_decimal_strings_for_wide_positions() {
    let mut rng = DeterministicRng::with_stream(SEED, STREAM);
    rng.advance(LARGE_POSITION);

    let wire = serde_json::to_value(&rng).expect("RNG wire should serialize");
    assert_eq!(
        wire,
        json!({
            "algorithm": "constraint-solver-pcg64dxsm-blake3-v2",
            "seed": "81985529216486895",
            "stream_id": STREAM,
            "draws": "340282366920938463463374607431768211446",
        }),
        "wide replay positions must retain their exact decimal wire shape"
    );
    assert!(wire["seed"].is_string());
    assert!(wire["draws"].is_string());
}

#[test]
fn wide_position_wire_replays_the_next_word() {
    let mut original = DeterministicRng::with_stream(SEED, STREAM);
    original.advance(LARGE_POSITION);
    let wire = serde_json::to_value(&original).expect("RNG wire should serialize");
    let expected = original.next_u64();
    assert_eq!(expected, 4_165_365_667_534_565_588);

    let mut replayed: DeterministicRng =
        serde_json::from_value(wire).expect("RNG wire should deserialize");
    assert_eq!(
        replayed.next_u64(),
        expected,
        "deserializing a wide position must restore the exact next word"
    );
    assert_eq!(replayed.draws(), LARGE_POSITION.wrapping_add(1));
}

#[test]
fn evidence_wire_has_the_same_decimal_replay_shape() {
    let mut rng = DeterministicRng::with_stream(SEED, STREAM);
    rng.advance(LARGE_POSITION);
    let wire = serde_json::to_value(rng.evidence()).expect("evidence should serialize");

    assert_eq!(
        wire,
        json!({
            "algorithm": "constraint-solver-pcg64dxsm-blake3-v2",
            "seed": "81985529216486895",
            "stream_id": STREAM,
            "draws": "340282366920938463463374607431768211446",
        })
    );
    assert!(matches!(wire, Value::Object(_)));
}

#[test]
fn evidence_reconstructs_the_wide_replay_point() {
    let mut original = DeterministicRng::with_stream(SEED, STREAM);
    original.advance(LARGE_POSITION);
    let evidence = original.evidence();
    let expected = original.next_u64();

    let mut replayed = DeterministicRng::from_evidence(&evidence)
        .expect("valid evidence should reconstruct a replay point");
    assert_eq!(replayed.next_u64(), expected);
}
