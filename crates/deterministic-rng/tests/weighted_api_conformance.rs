// Copyright 2026 Asim Ihsan
//
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

//! Compile conformance for the sealed weighted-sampling extension surface.

#![cfg(feature = "sampling")]

use deterministic_rng::WeightedSampleExt;

fn accepts_the_authoritative_surface<T: WeightedSampleExt + ?Sized>() {}

#[test]
fn only_the_slice_authority_is_in_the_public_conformance_surface() {
    accepts_the_authoritative_surface::<[u128]>();
}
