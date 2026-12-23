// Copyright 2026 Asim Ihsan
//
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

//! Sampling helpers built on deterministic RNG streams.

use crate::ReproducibleRng;

/// Builds an iterator over all singleton items followed by sampled combinations.
///
/// Singleton combinations are yielded in input order. For each length from `2`
/// through `max_combo_len`, the iterator visits every combination of that
/// length, keeps a bounded Algorithm R reservoir of `max_per_len` combinations,
/// shuffles that reservoir, and then yields it before moving to the next
/// length. The iterator stores only the current reservoir, not the full
/// generated combination stream.
///
/// # Cost
///
/// Memory stays bounded by `max_per_len`, but **time does not**: sampling one
/// length still enumerates every `C(items.len(), len)` combination of that
/// length, which grows exponentially with `items.len()`. Budget
/// `max_combo_len` against the input size accordingly. As a guard,
/// `max_per_len == 0` skips combination enumeration entirely and yields only
/// the singletons.
#[must_use]
pub fn all_singles_then_sampled_combinations<'items, 'rng, T, R>(
    items: &'items [T],
    max_combo_len: usize,
    max_per_len: usize,
    rng: &'rng mut R,
) -> SampledCombinations<'items, 'rng, T, R>
where
    R: ReproducibleRng + ?Sized,
{
    SampledCombinations {
        items,
        max_combo_len: max_combo_len.min(items.len()),
        max_per_len,
        rng,
        single_index: 0,
        next_len: 2,
        pending: Vec::new().into_iter(),
    }
}

/// Slice extension methods for deterministic combination sampling.
pub trait CombinationSampleExt<T> {
    /// Builds an iterator over all singleton items followed by sampled combinations.
    ///
    /// See [`all_singles_then_sampled_combinations`] for the bounded-memory
    /// sampling contract.
    fn all_singles_then_sampled_combinations<'items, 'rng, R>(
        &'items self,
        max_combo_len: usize,
        max_per_len: usize,
        rng: &'rng mut R,
    ) -> SampledCombinations<'items, 'rng, T, R>
    where
        R: ReproducibleRng + ?Sized;
}

impl<T> CombinationSampleExt<T> for [T] {
    fn all_singles_then_sampled_combinations<'items, 'rng, R>(
        &'items self,
        max_combo_len: usize,
        max_per_len: usize,
        rng: &'rng mut R,
    ) -> SampledCombinations<'items, 'rng, T, R>
    where
        R: ReproducibleRng + ?Sized,
    {
        all_singles_then_sampled_combinations(self, max_combo_len, max_per_len, rng)
    }
}

/// Iterator returned by [`all_singles_then_sampled_combinations`].
pub struct SampledCombinations<'items, 'rng, T, R>
where
    R: ReproducibleRng + ?Sized,
{
    items: &'items [T],
    max_combo_len: usize,
    max_per_len: usize,
    rng: &'rng mut R,
    single_index: usize,
    next_len: usize,
    pending: std::vec::IntoIter<Vec<&'items T>>,
}

impl<'items, T, R> Iterator for SampledCombinations<'items, '_, T, R>
where
    R: ReproducibleRng + ?Sized,
{
    type Item = Vec<&'items T>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(item) = self.next_singleton() {
            return Some(item);
        }
        loop {
            if let Some(item) = self.pending.next() {
                return Some(item);
            }
            if self.next_len > self.max_combo_len || self.max_per_len == 0 {
                return None;
            }
            let len = self.next_len;
            self.next_len = self.next_len.saturating_add(1);
            self.pending = SliceCombinations::new(self.items, len)
                .reservoir_sample_shuffled(self.rng, self.max_per_len)
                .into_iter();
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let flushed = self
            .items
            .len()
            .saturating_sub(self.single_index)
            .saturating_add(self.pending.len());
        if self.max_per_len == 0 || self.next_len > self.max_combo_len {
            return (flushed, Some(flushed));
        }
        // Each unvisited length yields between one combination (the lengths
        // are capped at the item count, so every length has at least one) and
        // a full reservoir of `max_per_len`.
        let remaining_lengths = self
            .max_combo_len
            .saturating_sub(self.next_len)
            .saturating_add(1);
        let lower = flushed.saturating_add(remaining_lengths);
        let upper = self
            .max_per_len
            .checked_mul(remaining_lengths)
            .and_then(|sampled| flushed.checked_add(sampled));
        (lower, upper)
    }
}

impl<'items, T, R> SampledCombinations<'items, '_, T, R>
where
    R: ReproducibleRng + ?Sized,
{
    fn next_singleton(&mut self) -> Option<Vec<&'items T>> {
        let item = self.items.get(self.single_index)?;
        self.single_index = self.single_index.saturating_add(1);
        Some(vec![item])
    }
}

/// Incremental reservoir sampler using Algorithm R.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Reservoir<T> {
    capacity: usize,
    seen: u64,
    items: Vec<T>,
}

impl<T> Reservoir<T> {
    /// Creates an empty reservoir with space for at most `capacity` items.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            seen: 0,
            items: Vec::new(),
        }
    }

    fn from_buffer(capacity: usize, mut items: Vec<T>) -> Self {
        items.clear();
        Self {
            capacity,
            seen: 0,
            items,
        }
    }

    /// Observes one item and keeps it with Algorithm R probability.
    ///
    /// # Panics
    ///
    /// Panics after observing `u64::MAX` items: a saturated counter would
    /// silently skew Algorithm R acceptance probabilities, so overflow fails
    /// loudly instead.
    pub fn push<R>(&mut self, item: T, rng: &mut R)
    where
        R: ReproducibleRng + ?Sized,
    {
        assert!(
            self.seen < u64::MAX,
            "Reservoir observed more than u64::MAX items; Algorithm R uniformity would break"
        );
        self.seen = self.seen.wrapping_add(1);
        if self.capacity == 0 {
            return;
        }
        if self.items.len() < self.capacity {
            self.items.push(item);
            return;
        }
        if let Some(candidate_slot) = rng.choose_u64_below(self.seen)
            && let Ok(slot) = usize::try_from(candidate_slot)
            && slot < self.capacity
        {
            self.items[slot] = item;
        }
    }

    /// Observes every item from `items`.
    pub fn extend<R, I>(&mut self, items: I, rng: &mut R)
    where
        R: ReproducibleRng + ?Sized,
        I: IntoIterator<Item = T>,
    {
        for item in items {
            self.push(item, rng);
        }
    }

    /// Returns the number of items observed.
    #[must_use]
    pub const fn seen(&self) -> u64 {
        self.seen
    }

    /// Returns the maximum number of retained items.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns the retained sample.
    #[must_use]
    pub fn into_vec(self) -> Vec<T> {
        self.items
    }
}

/// In-place deterministic shuffle using unbiased Fisher-Yates swaps.
pub trait ShuffleRngExt<T> {
    /// Shuffles this slice using the supplied RNG.
    fn shuffle_with_rng<R>(&mut self, rng: &mut R)
    where
        R: ReproducibleRng + ?Sized;
}

impl<T> ShuffleRngExt<T> for [T] {
    fn shuffle_with_rng<R>(&mut self, rng: &mut R)
    where
        R: ReproducibleRng + ?Sized,
    {
        for index in (1..self.len()).rev() {
            if let Some(chosen) = rng.choose_index(index.saturating_add(1)) {
                self.swap(index, chosen);
            }
        }
    }
}

/// Iterator extension methods for deterministic reservoir sampling.
pub trait ReservoirSampleExt: Iterator + Sized {
    /// Returns up to `amount` items sampled uniformly without replacement.
    ///
    /// When `amount == 0` the iterator is not consumed at all: an empty
    /// sample never needs to enumerate a potentially exponential input
    /// stream.
    fn reservoir_sample<R>(self, rng: &mut R, amount: usize) -> Vec<Self::Item>
    where
        R: ReproducibleRng + ?Sized,
    {
        let mut sample = Vec::new();
        self.reservoir_sample_into(rng, amount, &mut sample);
        sample
    }

    /// Replaces `output` with up to `amount` items sampled uniformly without
    /// replacement, reusing its allocation when possible.
    ///
    /// Existing contents are cleared before sampling, including when
    /// `amount == 0`. In that zero-amount case the iterator is not consumed and
    /// the RNG is not advanced. The sampling state is shared with
    /// [`Self::reservoir_sample`], so this method has identical output and RNG
    /// consumption for the same iterator, amount, and stream.
    fn reservoir_sample_into<R>(self, rng: &mut R, amount: usize, output: &mut Vec<Self::Item>)
    where
        R: ReproducibleRng + ?Sized,
    {
        output.clear();
        if amount == 0 {
            return;
        }
        let buffer = std::mem::take(output);
        let mut reservoir = Reservoir::from_buffer(amount, buffer);
        reservoir.extend(self, rng);
        *output = reservoir.into_vec();
    }

    /// Returns a reservoir sample with a deterministic shuffled output order.
    fn reservoir_sample_shuffled<R>(self, rng: &mut R, amount: usize) -> Vec<Self::Item>
    where
        R: ReproducibleRng + ?Sized,
    {
        let mut sample = self.reservoir_sample(rng, amount);
        sample.shuffle_with_rng(rng);
        sample
    }
}

impl<I: Iterator> ReservoirSampleExt for I {}

struct SliceCombinations<'items, T> {
    items: &'items [T],
    indices: Vec<usize>,
    done: bool,
}

impl<'items, T> SliceCombinations<'items, T> {
    fn new(items: &'items [T], len: usize) -> Self {
        Self {
            items,
            indices: (0..len).collect(),
            done: len == 0 || len > items.len(),
        }
    }

    fn advance(&mut self) {
        let item_count = self.items.len();
        let len = self.indices.len();
        for position in (0..len).rev() {
            if self.indices[position] != position + item_count - len {
                self.indices[position] = self.indices[position].saturating_add(1);
                for next_position in position.saturating_add(1)..len {
                    self.indices[next_position] =
                        self.indices[next_position.saturating_sub(1)].saturating_add(1);
                }
                return;
            }
        }
        self.done = true;
    }
}

impl<'items, T> Iterator for SliceCombinations<'items, T> {
    type Item = Vec<&'items T>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let combination = self
            .indices
            .iter()
            .map(|index| &self.items[*index])
            .collect();
        self.advance();
        Some(combination)
    }
}
