// Copyright 2026 Asim Ihsan
//
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

//! Replay evidence and its validation boundary.

use std::fmt;

#[cfg(feature = "serde")]
use crate::decimal_serde;
use crate::{RngAlgorithm, RngStreamId, stream_id};
#[cfg(feature = "serde")]
use serde::{Deserialize, Deserializer, Serialize, de::Error as _};

/// Evidence for the deterministic stream that drove a decision.
///
/// The `draws` field records the stream position (64-bit words generated or
/// skipped, modulo 2^128) at the moment the evidence was captured, so evidence
/// identifies a replay point and not just a stream. The evidence implements
/// serde serialization when the `serde` feature is enabled.
#[derive(Clone, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct RngEvidence {
    /// Versioned RNG algorithm.
    pub algorithm: RngAlgorithm,
    /// Caller-provided run seed, serialized as a decimal string.
    #[cfg_attr(feature = "serde", serde(with = "decimal_serde::u64_decimal"))]
    pub seed: u64,
    /// Stable stream ID used to derive this stream.
    pub stream_id: RngStreamId,
    /// Stream position when the evidence was captured, serialized as a
    /// decimal string.
    #[cfg_attr(feature = "serde", serde(with = "decimal_serde::u128_decimal"))]
    pub draws: u128,
}

/// Failure to reconstruct a deterministic stream from replay evidence.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ReplayEvidenceError {
    /// The evidence names an algorithm this crate cannot replay.
    UnsupportedAlgorithm(RngAlgorithm),
    /// The evidence contains a forged or malformed canonical stream identity.
    NonCanonicalStreamId(RngStreamId),
}

impl fmt::Display for ReplayEvidenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedAlgorithm(algorithm) => write!(
                f,
                "unsupported deterministic RNG algorithm: {}",
                algorithm.label()
            ),
            Self::NonCanonicalStreamId(stream_id) => write!(
                f,
                "stream ID uses the reserved fork prefix without a valid fork encoding: {stream_id}"
            ),
        }
    }
}

impl std::error::Error for ReplayEvidenceError {}

#[cfg(feature = "serde")]
#[derive(Deserialize)]
struct RngEvidenceDeserialize {
    algorithm: RngAlgorithm,
    #[serde(with = "decimal_serde::u64_decimal")]
    seed: u64,
    stream_id: RngStreamId,
    #[serde(with = "decimal_serde::u128_decimal")]
    draws: u128,
}

#[cfg(feature = "serde")]
impl<'de> Deserialize<'de> for RngEvidence {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let decoded = RngEvidenceDeserialize::deserialize(deserializer)?;
        let evidence = Self {
            algorithm: decoded.algorithm,
            seed: decoded.seed,
            stream_id: decoded.stream_id,
            draws: decoded.draws,
        };
        validate_replay_evidence(&evidence).map_err(D::Error::custom)?;
        Ok(evidence)
    }
}

#[expect(
    clippy::redundant_pub_crate,
    reason = "the private evidence module exposes validation only to its parent module"
)]
pub(crate) fn validate_replay_evidence(evidence: &RngEvidence) -> Result<(), ReplayEvidenceError> {
    if evidence.algorithm != RngAlgorithm::Pcg64DxsmBlake3V2 {
        return Err(ReplayEvidenceError::UnsupportedAlgorithm(
            evidence.algorithm,
        ));
    }
    if !stream_id::is_canonical_stream_id(evidence.stream_id.as_str()) {
        return Err(ReplayEvidenceError::NonCanonicalStreamId(
            evidence.stream_id.clone(),
        ));
    }
    Ok(())
}
