// Copyright 2026 Asim Ihsan
//
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

//! Exact bounded draws wider than the generator's native word.

use crate::ReproducibleRng;

const WORD_BITS: u32 = u64::BITS;
const FIRST_WIDE_BOUND: u128 = 1_u128 << WORD_BITS;

/// Chooses an unbiased value below `upper_exclusive`.
#[expect(
    clippy::redundant_pub_crate,
    reason = "the helper is intentionally reachable only from the crate root trait"
)]
pub(crate) fn choose_u128_below<R>(rng: &mut R, upper_exclusive: u128) -> Option<u128>
where
    R: ReproducibleRng + ?Sized,
{
    if upper_exclusive == 0 {
        return None;
    }

    if let Ok(small_bound) = u64::try_from(upper_exclusive) {
        return rng.choose_u64_below(small_bound).map(u128::from);
    }

    if upper_exclusive == FIRST_WIDE_BOUND {
        return Some(u128::from(rng.next_u64()));
    }

    let threshold = upper_exclusive
        .wrapping_neg()
        .checked_rem(upper_exclusive)?;
    loop {
        // The low word is intentionally drawn first. This is part of the
        // replay contract for wide choices, not merely an implementation
        // detail.
        let low = u128::from(rng.next_u64());
        let high = u128::from(rng.next_u64());
        let candidate = (high << WORD_BITS) | low;
        if candidate >= threshold {
            return candidate.checked_rem(upper_exclusive);
        }
    }
}
