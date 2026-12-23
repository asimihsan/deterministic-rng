// Copyright 2026 Asim Ihsan
//
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

//! Decimal-string serialization for wide replay-metadata integers.
//!
//! JSON numbers lose precision beyond 2^53 in JavaScript consumers, and wasm
//! parity is a real deployment target for replay evidence. These adapters
//! serialize `u64` and `u128` replay metadata as decimal strings while the
//! deserializers accept both the legacy number form and the string form.

use std::fmt;

use serde::de::Visitor;

/// Returns whether `text` is exactly the canonical decimal rendering of an
/// unsigned integer: ASCII digits only, no sign, no leading zeros except the
/// exact string `"0"`. Keeps string deserialization round-trip-exact.
fn is_strict_decimal(text: &str) -> bool {
    !text.is_empty()
        && text.bytes().all(|byte| byte.is_ascii_digit())
        && (text == "0" || !text.starts_with('0'))
}

struct DecimalU64Visitor;

impl Visitor<'_> for DecimalU64Visitor {
    type Value = u64;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a u64 as a decimal string or a legacy JSON number")
    }

    fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(v)
    }

    fn visit_u128<E>(self, v: u128) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        u64::try_from(v).map_err(E::custom)
    }

    fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        u64::try_from(v).map_err(E::custom)
    }

    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        if !is_strict_decimal(v) {
            return Err(E::custom(format!("not a canonical decimal u64: {v:?}")));
        }
        v.parse::<u64>().map_err(E::custom)
    }
}

struct DecimalU128Visitor;

impl Visitor<'_> for DecimalU128Visitor {
    type Value = u128;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a u128 as a decimal string or a legacy JSON number")
    }

    fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(u128::from(v))
    }

    fn visit_u128<E>(self, v: u128) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(v)
    }

    fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        u128::try_from(v).map_err(E::custom)
    }

    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        if !is_strict_decimal(v) {
            return Err(E::custom(format!("not a canonical decimal u128: {v:?}")));
        }
        v.parse::<u128>().map_err(E::custom)
    }
}

/// Serde adapter for `u64` values as decimal strings.
///
/// Use with `#[serde(with = "deterministic_rng::decimal_serde::u64_decimal")]`.
pub mod u64_decimal {
    use serde::{Deserializer, Serializer};

    /// Serializes `value` as a decimal string.
    ///
    /// # Errors
    ///
    /// Propagates any error the underlying serializer reports.
    pub fn serialize<S>(value: &u64, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.collect_str(value)
    }

    /// Deserializes a decimal string or a legacy JSON number.
    ///
    /// # Errors
    ///
    /// Returns an error when the input is neither a canonical decimal string
    /// nor an integer representable as `u64`, or when the underlying
    /// deserializer fails.
    pub fn deserialize<'de, D>(deserializer: D) -> Result<u64, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(super::DecimalU64Visitor)
    }
}

/// Serde adapter for `u128` values as decimal strings.
///
/// Use with `#[serde(with = "deterministic_rng::decimal_serde::u128_decimal")]`.
pub mod u128_decimal {
    use serde::{Deserializer, Serializer};

    /// Serializes `value` as a decimal string.
    ///
    /// # Errors
    ///
    /// Propagates any error the underlying serializer reports.
    pub fn serialize<S>(value: &u128, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.collect_str(value)
    }

    /// Deserializes a decimal string or a legacy JSON number.
    ///
    /// # Errors
    ///
    /// Returns an error when the input is neither a canonical decimal string
    /// nor an integer representable as `u128`, or when the underlying
    /// deserializer fails.
    pub fn deserialize<'de, D>(deserializer: D) -> Result<u128, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(super::DecimalU128Visitor)
    }
}
