// Copyright 2026 Asim Ihsan
//
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

//! Stream identifiers and the unforgeable v2 fork encoding.
//!
//! Fork-derived stream identities use the reserved prefix `fork:` with
//! length-prefixed parent and child segments:
//! `fork:{parent_len}:{parent}>{child_len}:{child}`. Byte lengths make the
//! encoding unambiguous, so distinct fork paths always produce distinct
//! identities. Caller-provided stream labels are canonicalized on construction:
//! any label that starts with a reserved prefix (`fork:` or `user:`) is escaped
//! with `user:`, which keeps [`DeterministicRng::with_stream`]
//! infallible while guaranteeing that no caller string can collide with a
//! fork-derived identity.
//!
//! [`DeterministicRng::with_stream`]: crate::DeterministicRng::with_stream

use std::{
    borrow::{Borrow, Cow},
    fmt,
};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Reserved prefix marking fork-derived stream identities.
pub const FORK_STREAM_ID_PREFIX: &str = "fork:";

/// Reserved prefix escaping caller-provided IDs that would look reserved.
pub const USER_STREAM_ID_ESCAPE_PREFIX: &str = "user:";

/// Caller-chosen label used to create a root or child stream.
///
/// This is deliberately distinct from [`RngStreamId`]: a label is raw input
/// that may need escaping, while an ID is the canonical identity reported by a
/// stream and accepted at replay boundaries.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct RngStreamLabel(String);

impl RngStreamLabel {
    /// Creates a label from a stable string.
    #[must_use]
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// Returns the stable string backing this label.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<&str> for RngStreamLabel {
    fn from(value: &str) -> Self {
        Self::new(value)
    }
}

impl From<String> for RngStreamLabel {
    fn from(value: String) -> Self {
        Self::new(value)
    }
}

impl From<Cow<'_, str>> for RngStreamLabel {
    fn from(value: Cow<'_, str>) -> Self {
        Self::new(value.into_owned())
    }
}

/// Stable identifier for a deterministic RNG stream.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct RngStreamId(String);

impl RngStreamId {
    /// Creates an identifier from a stable string.
    #[must_use]
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// Returns the stable string backing this identifier.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<&str> for RngStreamId {
    fn from(value: &str) -> Self {
        Self::new(value)
    }
}

impl From<String> for RngStreamId {
    fn from(value: String) -> Self {
        Self::new(value)
    }
}

impl From<Cow<'_, str>> for RngStreamId {
    fn from(value: Cow<'_, str>) -> Self {
        Self::new(value.into_owned())
    }
}

impl AsRef<str> for RngStreamId {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl Borrow<str> for RngStreamId {
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for RngStreamId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Escapes caller-provided stream IDs that start with a reserved prefix.
///
/// IDs beginning with `fork:` or `user:` gain one `user:` escape prefix. The
/// mapping is injective over caller strings and its image never starts with a
/// bare `fork:`, so caller-provided identities can never collide with
/// fork-derived identities.
#[must_use]
pub fn canonicalize_caller_stream_id(raw: RngStreamLabel) -> RngStreamId {
    if raw.as_str().starts_with(FORK_STREAM_ID_PREFIX)
        || raw.as_str().starts_with(USER_STREAM_ID_ESCAPE_PREFIX)
    {
        RngStreamId::from(format!("{USER_STREAM_ID_ESCAPE_PREFIX}{}", raw.as_str()))
    } else {
        RngStreamId::from(raw.0)
    }
}

/// Builds the unforgeable v2 fork identity for `parent` and `child`.
///
/// The parent is the forking stream's full canonical identity (no root
/// special case) and the child is embedded verbatim; explicit byte lengths
/// keep the encoding unambiguous for arbitrary child strings.
#[must_use]
pub fn nested_stream_id(parent: &RngStreamId, child: &RngStreamLabel) -> RngStreamId {
    let parent_text = parent.as_str();
    let child_text = child.as_str();
    RngStreamId::from(format!(
        "{FORK_STREAM_ID_PREFIX}{}:{parent_text}>{}:{child_text}",
        parent_text.len(),
        child_text.len()
    ))
}

/// Returns whether `text` is a valid canonical stream identity.
///
/// Strings that do not start with `fork:` are always canonical (caller IDs
/// are escaped before storage, so stored non-fork IDs are trusted). Strings
/// starting with `fork:` must parse exactly as the v2 fork encoding with
/// canonical decimal lengths and a canonical parent segment at every nesting
/// level. Validation walks the parent chain iteratively (each parent is a
/// strict substring of its wrapper), so adversarially deep nesting in
/// untrusted replay metadata is rejected with bounded stack instead of a
/// stack-overflow abort.
#[must_use]
pub fn is_canonical_stream_id(text: &str) -> bool {
    let mut current = text;
    loop {
        let Some(body) = current.strip_prefix(FORK_STREAM_ID_PREFIX) else {
            return true;
        };
        let Some((parent_len_text, after_parent_len)) = body.split_once(':') else {
            return false;
        };
        let Some(parent_len) = parse_canonical_length(parent_len_text) else {
            return false;
        };
        let Some((parent_text, after_parent)) = after_parent_len.split_at_checked(parent_len)
        else {
            return false;
        };
        let Some(child_section) = after_parent.strip_prefix('>') else {
            return false;
        };
        let Some((child_len_text, child_text)) = child_section.split_once(':') else {
            return false;
        };
        if parse_canonical_length(child_len_text) != Some(child_text.len()) {
            return false;
        }
        current = parent_text;
    }
}

/// Parses a byte length that round-trips to the same decimal text.
///
/// Rejecting redundant forms such as `04` keeps exactly one accepted encoding
/// per fork path.
fn parse_canonical_length(text: &str) -> Option<usize> {
    if text.is_empty()
        || !text.bytes().all(|byte| byte.is_ascii_digit())
        || (text.len() > 1 && text.starts_with('0'))
    {
        return None;
    }
    text.parse::<usize>().ok()
}
