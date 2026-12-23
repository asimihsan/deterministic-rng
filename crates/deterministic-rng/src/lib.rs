// Copyright 2026 Asim Ihsan
//
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

//! Deterministic PCG64DXSM random streams reproducible by `(seed, stream_id)`.
//!
//! This crate intentionally exposes a small, purpose-built API instead of the
//! full `rand` facade. Streams are reproducible by `(seed, stream_id)`, support
//! jump-ahead through PCG64DXSM, and serialize by replay metadata rather than
//! leaking generator internals into public replay reports.
//!
//! # Cargo features
//!
//! - `serde` adds replay-metadata serialization for streams and evidence.
//! - `sampling` adds reservoir, combination, shuffle, and exact weighted
//!   sampling helpers.
//! - The default feature set is empty.
//!
//! # Not cryptographically secure
//!
//! This crate is designed for reproducible search and simulation, not secrets,
//! tokens, or adversarial security. Seeds and replay evidence intentionally
//! reproduce the stream; use an operating-system CSPRNG for security-sensitive
//! randomness.

mod bounded;
#[cfg(feature = "serde")]
pub mod decimal_serde;
mod evidence;
#[cfg(feature = "sampling")]
mod sampling;
mod stream_id;
#[cfg(feature = "sampling")]
mod weighted;
#[cfg(feature = "sampling")]
mod weighted_workspace;

use std::{convert::Infallible, fmt};

pub use rand_core::Rng;
use rand_core::{TryRng, utils};
use rand_pcg::Pcg64Dxsm;
#[cfg(feature = "serde")]
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error as _};

use evidence::validate_replay_evidence;
pub use evidence::{ReplayEvidenceError, RngEvidence};
#[cfg(feature = "sampling")]
pub use sampling::{
    CombinationSampleExt, Reservoir, ReservoirSampleExt, SampledCombinations, ShuffleRngExt,
    all_singles_then_sampled_combinations,
};
pub use stream_id::{
    FORK_STREAM_ID_PREFIX, RngStreamId, RngStreamLabel, USER_STREAM_ID_ESCAPE_PREFIX,
    canonicalize_caller_stream_id, is_canonical_stream_id, nested_stream_id,
};
#[cfg(feature = "sampling")]
pub use weighted::{WeightedSampleExt, WeightedSamplingError};
#[cfg(feature = "sampling")]
pub use weighted_workspace::WeightedSamplingWorkspace;

const ROOT_STREAM_ID: &str = "root";
const DERIVATION_CONTEXT: &str =
    "constraint-solver-rng PCG64DXSM BLAKE3 seed stream derivation v2 2026-07-15";
const DERIVATION_VERSION: &str = "constraint-solver-pcg64dxsm-blake3-v2";

/// Versioned deterministic RNG algorithm for reproducible streams.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "kebab-case"))]
#[non_exhaustive]
pub enum RngAlgorithm {
    /// PCG CM DXSM 128/64 with BLAKE3 seed and stream derivation, v2 fork
    /// encoding, wrapping draw positions, and decimal-string replay metadata.
    #[cfg_attr(
        feature = "serde",
        serde(rename = "constraint-solver-pcg64dxsm-blake3-v2")
    )]
    Pcg64DxsmBlake3V2,
}

impl RngAlgorithm {
    /// Stable evidence label for serialized run records and diagnostics.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Pcg64DxsmBlake3V2 => DERIVATION_VERSION,
        }
    }
}

/// PCG64DXSM constructor parameters derived from
/// `(seed, stream_id)`.
///
/// These are the inputs handed to the PCG constructor, not the generator's
/// live internal state: `Pcg64Dxsm::new` mixes `state_seed` with the stream
/// increment during initialization and ignores the highest bit of
/// `stream_selector` (the increment is forced odd), so reading back internal
/// state would not return these values.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct Pcg64DxsmInitParameters {
    /// Seed parameter for the PCG state (constructor input, not post-init
    /// state).
    pub state_seed: u128,
    /// Stream-selector parameter; the PCG constructor discards its highest
    /// bit.
    pub stream_selector: u128,
}

/// Derives the PCG64DXSM constructor parameters for `(seed, stream_id)`.
///
/// This is a public, versioned derivation contract. The key material is:
/// `DERIVATION_VERSION || 0 || seed_le || stream_len_le || stream_id`, expanded
/// with BLAKE3 derive-key mode under the `DERIVATION_CONTEXT`. `seed_le` is the
/// 8-byte little-endian run seed and `stream_len_le` is an 8-byte
/// little-endian `u64` holding the UTF-8 byte length of `stream_id`. The
/// first 16 bytes of the derived output become `state_seed` and the final 16
/// bytes become `stream_selector`, both interpreted as little-endian `u128`
/// values. Both values are constructor seed parameters (see
/// [`Pcg64DxsmInitParameters`]), and the PCG constructor ignores the highest
/// bit of `stream_selector`.
#[must_use]
#[expect(
    clippy::little_endian_bytes,
    reason = "the derivation contract explicitly uses little-endian seed and length fields"
)]
pub fn derive_pcg64dxsm_state(seed: u64, stream_id: &RngStreamId) -> Pcg64DxsmInitParameters {
    let mut hasher = blake3::Hasher::new_derive_key(DERIVATION_CONTEXT);
    hasher.update(DERIVATION_VERSION.as_bytes());
    hasher.update(&[0]);
    hasher.update(&seed.to_le_bytes());
    let stream_len = u64::try_from(stream_id.as_str().len()).unwrap_or(u64::MAX);
    hasher.update(&stream_len.to_le_bytes());
    hasher.update(stream_id.as_str().as_bytes());

    let derived = *hasher.finalize().as_bytes();
    Pcg64DxsmInitParameters {
        state_seed: read_u128_le(&derived, 0),
        stream_selector: read_u128_le(&derived, 16),
    }
}

/// Deterministic RNG contract.
///
/// Implementations must produce the same sequence for the same algorithm,
/// seed, and stream ID. Forking a stream must not consume parent state; this
/// lets future worker-local streams stay reproducible independent of scheduling
/// order.
pub trait ReproducibleRng: Rng {
    /// Returns the versioned RNG algorithm.
    fn algorithm(&self) -> RngAlgorithm;

    /// Returns the caller-provided run seed.
    fn seed(&self) -> u64;

    /// Returns the stable stream ID.
    fn stream_id(&self) -> &RngStreamId;

    /// Returns the stream position: 64-bit words generated or skipped,
    /// modulo 2^128.
    ///
    /// PCG64DXSM has period 2^128, so the position wraps exactly with the
    /// generator: equal positions imply equal generator states for the same
    /// `(seed, stream_id)`.
    fn draws(&self) -> u128;

    /// Creates an independent deterministic child stream.
    #[must_use]
    fn fork(&self, stream_label: impl Into<RngStreamLabel>) -> Self
    where
        Self: Sized;

    /// Advances the stream as if `delta` 64-bit words had been generated.
    fn advance(&mut self, delta: u128);

    /// Returns serializable RNG evidence for this stream at its current
    /// position.
    #[must_use]
    fn evidence(&self) -> RngEvidence {
        RngEvidence {
            algorithm: self.algorithm(),
            seed: self.seed(),
            stream_id: self.stream_id().clone(),
            draws: self.draws(),
        }
    }

    /// Returns a deterministic boolean.
    fn next_bool(&mut self) -> bool {
        self.next_u64() & 1 == 1
    }

    /// Chooses an index in `0..upper_exclusive`.
    ///
    /// Returns `None` when there is no valid index.
    fn choose_index(&mut self, upper_exclusive: usize) -> Option<usize> {
        let upper = u64::try_from(upper_exclusive).ok()?;
        let chosen = self.choose_u64_below(upper)?;
        usize::try_from(chosen).ok()
    }

    /// Chooses an unbiased value in `0..upper_exclusive`.
    ///
    /// Returns `None` when there is no valid value. Uses rejection sampling to
    /// discard the biased top of the `u64` range before reducing modulo
    /// `upper_exclusive`.
    fn choose_u64_below(&mut self, upper_exclusive: u64) -> Option<u64> {
        // `checked_rem` returns `None` only for a zero divisor, which doubles as
        // the "no valid value" guard and keeps the reduction arithmetic total.
        let threshold = upper_exclusive
            .wrapping_neg()
            .checked_rem(upper_exclusive)?;
        loop {
            let candidate = self.next_u64();
            if candidate >= threshold {
                return candidate.checked_rem(upper_exclusive);
            }
        }
    }

    /// Chooses an unbiased value in `0..upper_exclusive` using exact integer
    /// arithmetic across the full `u128` range.
    ///
    /// A zero bound returns `None` without consuming a word. Bounds through
    /// `u64::MAX` use [`Self::choose_u64_below`] exactly. The bound `2^64`
    /// consumes one raw word; larger bounds compose a low word followed by a
    /// high word for each rejection-sampling attempt.
    fn choose_u128_below(&mut self, upper_exclusive: u128) -> Option<u128> {
        bounded::choose_u128_below(self, upper_exclusive)
    }
}

/// Deterministic PCG64DXSM stream reproducible by `(seed, stream_id)`.
pub struct DeterministicRng {
    seed: u64,
    stream_id: RngStreamId,
    draws: u128,
    rng: Pcg64Dxsm,
}

impl DeterministicRng {
    /// Creates the root deterministic stream for `seed`.
    ///
    /// The root stream uses the conventional stream ID `"root"`. Forks from
    /// the root use the same v2 fork encoding as every other stream.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self::with_stream(seed, ROOT_STREAM_ID)
    }

    /// Creates a deterministic stream for `seed` and `stream`.
    ///
    /// Caller-provided stream labels are canonicalized: labels starting with the
    /// reserved prefixes [`FORK_STREAM_ID_PREFIX`] or
    /// [`USER_STREAM_ID_ESCAPE_PREFIX`] are escaped with `user:` so they can
    /// never collide with fork-derived identities. The escaped identity is
    /// what [`ReproducibleRng::stream_id`] and serialized evidence report.
    #[must_use]
    pub fn with_stream(seed: u64, stream: impl Into<RngStreamLabel>) -> Self {
        Self::from_canonical_stream(
            seed,
            stream_id::canonicalize_caller_stream_id(stream.into()),
        )
    }

    /// Creates a deterministic stream from an already-canonical identity.
    ///
    /// This is the inverse boundary of [`ReproducibleRng::stream_id`]. Raw
    /// caller labels belong at [`Self::with_stream`] instead.
    ///
    /// # Errors
    ///
    /// Returns an error when `stream_id` is not canonical.
    pub fn from_stream_id(seed: u64, stream_id: RngStreamId) -> Result<Self, ReplayEvidenceError> {
        if !is_canonical_stream_id(stream_id.as_str()) {
            return Err(ReplayEvidenceError::NonCanonicalStreamId(stream_id));
        }
        Ok(Self::from_canonical_stream(seed, stream_id))
    }

    /// Reconstructs the exact replay point identified by `evidence`.
    ///
    /// Unlike [`Self::with_stream`], this method accepts an already-canonical
    /// identity, so genuine fork streams are replayed rather than escaped as
    /// caller-provided IDs.
    ///
    /// # Errors
    ///
    /// Returns an error when the algorithm is unsupported or the stream
    /// identity is not canonical.
    pub fn from_evidence(evidence: &RngEvidence) -> Result<Self, ReplayEvidenceError> {
        validate_replay_evidence(evidence)?;
        let mut rng = Self::from_stream_id(evidence.seed, evidence.stream_id.clone())?;
        rng.advance(evidence.draws);
        Ok(rng)
    }

    /// Creates a stream from an already-canonical stream identity.
    fn from_canonical_stream(seed: u64, stream_id: RngStreamId) -> Self {
        let Pcg64DxsmInitParameters {
            state_seed,
            stream_selector,
        } = derive_pcg64dxsm_state(seed, &stream_id);
        Self {
            seed,
            stream_id,
            draws: 0,
            rng: Pcg64Dxsm::new(state_seed, stream_selector),
        }
    }
}

impl Clone for DeterministicRng {
    fn clone(&self) -> Self {
        Self {
            seed: self.seed,
            stream_id: self.stream_id.clone(),
            draws: self.draws,
            rng: self.rng.clone(),
        }
    }
}

impl fmt::Debug for DeterministicRng {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeterministicRng")
            .field("seed", &self.seed)
            .field("stream_id", &self.stream_id)
            .field("draws", &self.draws)
            .finish_non_exhaustive()
    }
}

impl PartialEq for DeterministicRng {
    fn eq(&self, other: &Self) -> bool {
        self.seed == other.seed && self.stream_id == other.stream_id && self.draws == other.draws
    }
}

impl Eq for DeterministicRng {}

#[cfg(feature = "serde")]
#[derive(Serialize)]
struct DeterministicRngSerialize<'stream> {
    algorithm: RngAlgorithm,
    #[serde(with = "decimal_serde::u64_decimal")]
    seed: u64,
    stream_id: &'stream RngStreamId,
    #[serde(with = "decimal_serde::u128_decimal")]
    draws: u128,
}

#[cfg(feature = "serde")]
impl Serialize for DeterministicRng {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        DeterministicRngSerialize {
            algorithm: self.algorithm(),
            seed: self.seed,
            stream_id: &self.stream_id,
            draws: self.draws,
        }
        .serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> Deserialize<'de> for DeterministicRng {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let evidence = RngEvidence::deserialize(deserializer)?;
        Self::from_evidence(&evidence).map_err(D::Error::custom)
    }
}

impl TryFrom<&RngEvidence> for DeterministicRng {
    type Error = ReplayEvidenceError;

    fn try_from(evidence: &RngEvidence) -> Result<Self, Self::Error> {
        Self::from_evidence(evidence)
    }
}

impl TryRng for DeterministicRng {
    type Error = Infallible;

    #[expect(
        clippy::little_endian_bytes,
        reason = "truncation to the low 32 bits is the little-endian byte prefix by contract"
    )]
    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        let word = self.try_next_u64()?.to_le_bytes();
        Ok(u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
    }

    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        let next = self.rng.next_u64();
        self.draws = self.draws.wrapping_add(1);
        Ok(next)
    }

    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Self::Error> {
        utils::fill_bytes_via_next_word(dst, || self.try_next_u64())
    }
}

impl ReproducibleRng for DeterministicRng {
    fn algorithm(&self) -> RngAlgorithm {
        RngAlgorithm::Pcg64DxsmBlake3V2
    }

    fn seed(&self) -> u64 {
        self.seed
    }

    fn stream_id(&self) -> &RngStreamId {
        &self.stream_id
    }

    fn draws(&self) -> u128 {
        self.draws
    }

    fn fork(&self, stream_label: impl Into<RngStreamLabel>) -> Self {
        let child_stream_label = stream_label.into();
        Self::from_canonical_stream(
            self.seed,
            stream_id::nested_stream_id(&self.stream_id, &child_stream_label),
        )
    }

    /// Advances the stream position modulo 2^128, matching the PCG64DXSM
    /// period so replayed and advanced streams always agree.
    fn advance(&mut self, delta: u128) {
        self.rng.advance(delta);
        self.draws = self.draws.wrapping_add(delta);
    }
}

#[expect(
    clippy::little_endian_bytes,
    reason = "BLAKE3 output is split into little-endian PCG parameters by contract"
)]
fn read_u128_le(bytes: &[u8; 32], offset: usize) -> u128 {
    let mut value = [0_u8; 16];
    value.copy_from_slice(&bytes[offset..offset.saturating_add(16)]);
    u128::from_le_bytes(value)
}
