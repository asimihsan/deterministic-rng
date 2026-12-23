// Copyright 2026 Asim Ihsan
//
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

//! Caller-owned storage for exact successive weighted sampling.

use std::fmt;

use crate::weighted::WeightedSamplingError;

/// Reusable storage for [`crate::WeightedSampleExt`] weighted index sampling.
///
/// This type is intentionally distinct from [`crate::Reservoir`]: its private
/// buffers hold copied `u128` weights, Fenwick nodes, and selected indices for
/// exact successive probability-proportional-to-weight sampling. Create one
/// per independently executing sampler, warm it with a representative input,
/// and pass it to the workspace operation on subsequent calls.
///
/// The workspace owns the output as well as the algorithm scratch. Each call
/// replaces that output, so the returned slice is borrowed from this workspace
/// and remains valid until the next mutable borrow of it.
#[derive(Default)]
pub struct WeightedSamplingWorkspace {
    values: Vec<u128>,
    nodes: Vec<u128>,
    output: Vec<usize>,
    search_step: usize,
}

impl fmt::Debug for WeightedSamplingWorkspace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WeightedSamplingWorkspace")
            .field("values_len", &self.values.len())
            .field("values_capacity", &self.values.capacity())
            .field("nodes_len", &self.nodes.len())
            .field("nodes_capacity", &self.nodes.capacity())
            .field("output_len", &self.output.len())
            .field("output_capacity", &self.output.capacity())
            .finish_non_exhaustive()
    }
}

impl WeightedSamplingWorkspace {
    /// Creates an empty workspace with no preallocated storage.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            values: Vec::new(),
            nodes: Vec::new(),
            output: Vec::new(),
            search_step: 0,
        }
    }

    /// Creates a workspace sized for an input of approximately `capacity`.
    ///
    /// This is a capacity hint, not a validity bound. A later call with a
    /// larger input grows the private buffers as needed.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            values: Vec::with_capacity(capacity),
            nodes: Vec::with_capacity(capacity.saturating_add(1)),
            output: Vec::with_capacity(capacity),
            search_step: 0,
        }
    }

    /// Returns the most recent output, or an empty slice after an error or
    /// zero-amount call.
    #[must_use]
    pub fn output(&self) -> &[usize] {
        &self.output
    }

    pub(crate) fn clear_output(&mut self) {
        self.output.clear();
    }

    pub(crate) fn reserve_output(&mut self, amount: usize) {
        self.output.reserve(amount);
    }

    pub(crate) fn take_output(&mut self) -> Vec<usize> {
        std::mem::take(&mut self.output)
    }

    pub(crate) fn prepare(&mut self, weights: &[u128], total_weight: u128) {
        self.values.clear();
        self.values.extend_from_slice(weights);
        self.nodes.clear();
        self.nodes.resize(weights.len().saturating_add(1), 0);
        for (index, &weight) in weights.iter().enumerate() {
            self.nodes[index.saturating_add(1)] = weight;
        }
        for index in 1..self.nodes.len() {
            let parent = index.saturating_add(index.isolate_lowest_one());
            if parent < self.nodes.len() {
                debug_assert!(
                    self.nodes[parent].checked_add(self.nodes[index]).is_some(),
                    "a Fenwick subset sum cannot exceed the checked total"
                );
                self.nodes[parent] = self.nodes[parent].saturating_add(self.nodes[index]);
            }
        }
        self.search_step = highest_power_of_two_at_most(weights.len());
        debug_assert_eq!(
            self.prefix_sum(weights.len()),
            Some(total_weight),
            "Fenwick construction must preserve the checked total"
        );
    }

    pub(crate) fn find_by_ticket(
        &self,
        selection: usize,
        ticket: u128,
        remaining_total_weight: u128,
    ) -> Result<(usize, u128, u128), WeightedSamplingError> {
        let mut index = 0_usize;
        let mut prefix_weight = 0_u128;
        let mut step = self.search_step;
        while step > 0 {
            let next = index.saturating_add(step);
            if next < self.nodes.len() {
                let candidate_prefix =
                    prefix_weight.checked_add(self.nodes[next]).ok_or_else(|| {
                        self.invariant(
                            selection,
                            ticket,
                            remaining_total_weight,
                            prefix_weight,
                            next,
                        )
                    })?;
                if candidate_prefix <= ticket {
                    index = next;
                    prefix_weight = candidate_prefix;
                }
            }
            step >>= 1_usize;
        }
        let item_index = index;
        let item_weight = self.values.get(item_index).copied().unwrap_or(0);
        Ok((item_index, item_weight, prefix_weight))
    }

    pub(crate) fn remove(
        &mut self,
        index: usize,
        weight: u128,
        selection: usize,
        ticket: u128,
        remaining_total_weight: u128,
        prefix_weight: u128,
    ) -> Result<(), WeightedSamplingError> {
        self.values[index] = 0;
        let mut node = index.saturating_add(1);
        while node < self.nodes.len() {
            self.nodes[node] = self.nodes[node].checked_sub(weight).ok_or_else(|| {
                self.invariant(
                    selection,
                    ticket,
                    remaining_total_weight,
                    prefix_weight,
                    index,
                )
            })?;
            node = node.saturating_add(node.isolate_lowest_one());
        }
        Ok(())
    }

    pub(crate) fn push(&mut self, index: usize) {
        self.output.push(index);
    }

    pub(crate) fn invariant(
        &self,
        selection: usize,
        ticket: u128,
        remaining_total_weight: u128,
        prefix_weight: u128,
        item_index: usize,
    ) -> WeightedSamplingError {
        WeightedSamplingError::TicketTreeInvariantViolated {
            selection,
            ticket,
            remaining_total_weight,
            prefix_weight,
            item_index,
            item_weight: self.values.get(item_index).copied().unwrap_or(0),
        }
    }

    fn prefix_sum(&self, count: usize) -> Option<u128> {
        let mut index = count;
        let mut total = 0_u128;
        while index > 0 {
            total = total.checked_add(self.nodes[index])?;
            index &= index.saturating_sub(1);
        }
        Some(total)
    }
}

fn highest_power_of_two_at_most(value: usize) -> usize {
    let mut power = 1_usize;
    while let Some(next) = power.checked_mul(2) {
        if next > value {
            break;
        }
        power = next;
    }
    power
}

#[cfg(test)]
mod tests {
    use super::WeightedSamplingWorkspace;

    #[test]
    fn debug_reports_storage_shape_without_copied_sampling_values() {
        let sentinel = u128::MAX;
        let workspace = WeightedSamplingWorkspace {
            values: vec![sentinel],
            nodes: vec![sentinel],
            output: vec![usize::MAX],
            search_step: usize::MAX,
        };

        let rendered = format!("{workspace:?}");
        assert!(rendered.contains("values_len: 1"));
        assert!(rendered.contains("nodes_len: 1"));
        assert!(rendered.contains("output_len: 1"));
        assert!(!rendered.contains(&sentinel.to_string()));
        assert!(!rendered.contains(&usize::MAX.to_string()));
    }
}
