// Copyright 2026 Asim Ihsan
//
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

//! Known-answer tests freezing the `constraint-solver-pcg64dxsm-blake3-v2`
//! output sequence.
//!
//! Every vector below was generated once by running the v2 implementation and
//! is hard-coded on purpose: these tests exist to detect drift in the
//! versioned output contract, for example from a `rand_pcg` or `rand_core`
//! dependency update or an accidental derivation change. If any vector moves,
//! the algorithm label must be bumped and every downstream golden re-pinned.

#![allow(
    clippy::expect_used,
    reason = "Integration tests should fail loudly when deterministic RNG setup breaks."
)]
#[cfg(feature = "sampling")]
use deterministic_rng::{CombinationSampleExt as _, ReservoirSampleExt as _};
use deterministic_rng::{
    DeterministicRng, Pcg64DxsmInitParameters, ReproducibleRng as _, Rng as _, RngStreamId,
    derive_pcg64dxsm_state,
};

const KAT_SEED: u64 = 42;

#[test]
fn derivation_parameters_are_frozen() {
    assert_eq!(
        derive_pcg64dxsm_state(KAT_SEED, &RngStreamId::from("root")),
        Pcg64DxsmInitParameters {
            state_seed: 213_161_750_143_170_079_818_878_473_584_560_540_808,
            stream_selector: 167_957_952_050_549_938_181_752_737_870_802_829_994,
        }
    );
}

#[test]
fn root_stream_draws_are_frozen() {
    let mut rng = DeterministicRng::new(KAT_SEED);
    let observed: Vec<u64> = std::iter::repeat_with(|| rng.next_u64()).take(4).collect();
    assert_eq!(
        observed,
        [
            10_840_046_920_960_553_135,
            8_049_463_794_526_983_736,
            3_291_227_248_084_952_667,
            11_986_663_045_547_582_876,
        ]
    );
}

#[test]
fn fork_identity_and_draw_are_frozen() {
    let child = DeterministicRng::new(KAT_SEED).fork("child");
    assert_eq!(child.stream_id().as_str(), "fork:4:root>5:child");
    let mut child_rng = child;
    assert_eq!(child_rng.next_u64(), 3_494_647_018_818_582_701);
}

#[test]
fn next_bool_sequence_is_frozen() {
    let mut rng = DeterministicRng::with_stream(KAT_SEED, "kat:bool");
    let booleans: Vec<bool> = std::iter::repeat_with(|| rng.next_bool())
        .take(16)
        .collect();
    assert_eq!(
        booleans,
        [
            true, true, false, false, true, true, false, false, false, false, true, false, true,
            true, false, false,
        ],
        "the deterministic boolean sequence is a frozen public contract"
    );
    assert_eq!(rng.draws(), 16, "each next_bool consumes one 64-bit word");
}

#[test]
fn choose_index_sequence_is_frozen() {
    let upper_exclusive = 17;
    let mut rng = DeterministicRng::with_stream(KAT_SEED, "kat:index");
    let indices: Vec<usize> = std::iter::repeat_with(|| {
        rng.choose_index(upper_exclusive)
            .expect("upper bound is non-zero")
    })
    .take(16)
    .collect();
    let expected = [3, 10, 3, 13, 4, 0, 13, 5, 7, 2, 12, 1, 6, 12, 10, 16].to_vec();
    assert_eq!(
        indices, expected,
        "the deterministic index sequence is a frozen public contract"
    );
    assert_eq!(
        rng.draws(),
        16,
        "each portable index choice consumes one word for this pinned sequence"
    );
}

#[test]
fn eight_consecutive_u64_words_are_frozen() {
    let mut rng = DeterministicRng::with_stream(KAT_SEED, "kat:words");
    let words: Vec<u64> = std::iter::repeat_with(|| rng.next_u64()).take(8).collect();
    assert_eq!(
        words,
        [
            17_183_557_923_902_303_976,
            6_892_115_720_277_357_894,
            7_084_813_772_932_484_829,
            11_810_525_349_589_208_342,
            12_204_844_720_053_662_285,
            14_874_140_409_270_111_357,
            6_889_550_817_939_677_465,
            4_616_934_076_729_626_561,
        ],
        "the v2 64-bit word sequence is a frozen public contract"
    );
    assert_eq!(rng.draws(), 8);
}

#[test]
fn u32_truncation_takes_the_low_word_half() {
    let mut rng = DeterministicRng::with_stream(KAT_SEED, "kat:words");
    let halves: Vec<u32> = std::iter::repeat_with(|| rng.next_u32()).take(4).collect();
    assert_eq!(
        halves,
        [2_945_167_080, 1_241_806_150, 3_949_956_829, 151_178_518],
        "next_u32 is the low 32 bits of the frozen next_u64 sequence"
    );
    assert_eq!(rng.draws(), 4, "each next_u32 consumes one 64-bit word");
}

#[test]
fn fill_bytes_prefixes_are_frozen_for_boundary_lengths() {
    let expectations: [(usize, &str, u128); 6] = [
        (0, "", 0),
        (1, "2a", 1),
        (7, "2a501239c0c78f", 1),
        (8, "2a501239c0c78f19", 1),
        (9, "2a501239c0c78f1925", 2),
        (17, "2a501239c0c78f1925b4b51ee49f0929a7", 3),
    ];
    for (length, expected_hex, expected_draws) in expectations {
        let mut rng = DeterministicRng::with_stream(KAT_SEED, "kat:fill");
        let mut buffer = vec![0_u8; length];
        rng.fill_bytes(&mut buffer);
        let hex: String = buffer.iter().fold(String::new(), |mut acc, byte| {
            use std::fmt::Write as _;
            write!(acc, "{byte:02x}").expect("writing to a String cannot fail");
            acc
        });
        assert_eq!(hex, expected_hex, "fill_bytes({length}) bytes are frozen");
        assert_eq!(
            rng.draws(),
            expected_draws,
            "fill_bytes({length}) word consumption is frozen"
        );
    }
}

#[test]
fn bounded_choice_sequence_with_rejection_is_frozen() {
    let mut rng = DeterministicRng::with_stream(KAT_SEED, "kat:bounded");
    let upper_exclusive = (u64::MAX >> 1_u32).wrapping_add(2);
    let values: Vec<u64> = std::iter::repeat_with(|| {
        rng.choose_u64_below(upper_exclusive)
            .expect("upper bound is non-zero")
    })
    .take(8)
    .collect();
    assert_eq!(
        values,
        [
            1_932_645_749_806_502_713,
            3_738_100_755_594_178_084,
            6_804_947_103_028_856_718,
            3_735_409_598_198_949_994,
            6_421_661_387_332_582_088,
            6_426_236_207_586_832_428,
            6_965_221_699_771_631_507,
            6_921_414_227_758_224_996,
        ],
        "the bounded-choice output sequence is frozen"
    );
    assert_eq!(
        rng.draws(),
        21,
        "the frozen sequence must exercise rejection (more draws than choices)"
    );
}

#[test]
fn canonical_root_and_fork_stream_ids_are_frozen() {
    let root = DeterministicRng::new(KAT_SEED);
    let child = root.fork("a");
    let grandchild = child.fork("b");

    assert_eq!(root.stream_id().as_str(), "root");
    assert_eq!(child.stream_id().as_str(), "fork:4:root>1:a");
    assert_eq!(
        grandchild.stream_id().as_str(),
        "fork:15:fork:4:root>1:a>1:b",
        "the v2 nested fork encoding is a frozen public contract"
    );
}

#[test]
#[cfg(feature = "sampling")]
fn deterministic_sampling_outputs_are_frozen() {
    let mut combination_rng = DeterministicRng::with_stream(KAT_SEED, "kat:sampling");
    let items = [1_u8, 2, 3, 4, 5];
    let combinations: Vec<Vec<u8>> = items
        .all_singles_then_sampled_combinations(3, 2, &mut combination_rng)
        .map(|combination| combination.into_iter().copied().collect())
        .collect();
    assert_eq!(
        combinations,
        [
            vec![1_u8],
            vec![2],
            vec![3],
            vec![4],
            vec![5],
            vec![4, 5],
            vec![1, 2],
            vec![1, 3, 4],
            vec![1, 3, 5],
        ],
        "sampled combination output is frozen"
    );

    let mut reservoir_rng = DeterministicRng::with_stream(KAT_SEED, "kat:reservoir");
    assert_eq!(
        (0_u8..10).reservoir_sample(&mut reservoir_rng, 3),
        [5, 8, 2],
        "reservoir sample output is frozen"
    );
}
