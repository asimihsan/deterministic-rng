// Copyright 2026 Asim Ihsan
//
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// SPDX-License-Identifier: MPL-2.0

//! Exact successive probability-proportional-to-weight sampling.

use std::{error::Error, fmt};

use crate::{ReproducibleRng, WeightedSamplingWorkspace};

mod sealed {
    pub trait Sealed {}

    impl Sealed for [u128] {}
}

/// A failure while preparing or executing weighted sampling.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum WeightedSamplingError {
    /// The checked sum of weights overflowed at `index`.
    TotalWeightOverflow {
        /// The input index whose weight could not be added.
        index: usize,
        /// The sum before adding `weight`.
        accumulated: u128,
        /// The weight that would overflow the sum.
        weight: u128,
    },
    /// The request needs more positive-weight items than the input contains.
    InsufficientPositiveWeights {
        /// The requested number of distinct items.
        requested: usize,
        /// The number of input items with positive weight.
        available: usize,
    },
    /// A bounded ticket could not be resolved by the copied sum tree.
    TicketTreeInvariantViolated {
        /// The zero-based selection number at which the invariant failed.
        selection: usize,
        /// The ticket drawn from the remaining weighted interval.
        ticket: u128,
        /// The remaining total passed to the bounded draw.
        remaining_total_weight: u128,
        /// The cumulative weight before the candidate item.
        prefix_weight: u128,
        /// The candidate zero-based input index, or the input length if absent.
        item_index: usize,
        /// The copied candidate weight.
        item_weight: u128,
    },
}

impl fmt::Display for WeightedSamplingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TotalWeightOverflow {
                index,
                accumulated,
                weight,
            } => write!(
                f,
                "weight total overflow at index {index}: accumulated {accumulated}, weight {weight}"
            ),
            Self::InsufficientPositiveWeights {
                requested,
                available,
            } => write!(
                f,
                "requested {requested} positive-weight items, but only {available} are available"
            ),
            Self::TicketTreeInvariantViolated {
                selection,
                ticket,
                remaining_total_weight,
                prefix_weight,
                item_index,
                item_weight,
            } => write!(
                f,
                "weighted ticket/tree invariant failed at selection {selection}: ticket {ticket}, remaining total {remaining_total_weight}, prefix {prefix_weight}, item index {item_index}, item weight {item_weight}"
            ),
        }
    }
}

impl Error for WeightedSamplingError {}

/// Samples distinct indices according to successive PPS (the Plackett--Luce
/// distribution) using exact integer weights.
///
/// This trait is sealed. The crate's `[u128]` implementation is the only
/// implementation, so the allocating and workspace facades cannot diverge by
/// acquiring an external algorithm. Callers extend arrays, vectors, and
/// slices through their normal coercion to `[u128]`.
///
/// ```compile_fail
/// use deterministic_rng::{
///     ReproducibleRng, WeightedSampleExt, WeightedSamplingError,
///     WeightedSamplingWorkspace,
/// };
///
/// struct ExternalPolicy;
/// impl WeightedSampleExt for ExternalPolicy {
///     fn sample_weighted_indices_without_replacement<R>(
///         &self,
///         _amount: usize,
///         _rng: &mut R,
///     ) -> Result<Vec<usize>, WeightedSamplingError>
///     where
///         R: ReproducibleRng + ?Sized,
///     {
///         todo!()
///     }
///
///     fn sample_weighted_indices_without_replacement_with_workspace<'workspace, R>(
///         &self,
///         _amount: usize,
///         _rng: &mut R,
///         _workspace: &'workspace mut WeightedSamplingWorkspace,
///     ) -> Result<&'workspace [usize], WeightedSamplingError>
///     where
///         R: ReproducibleRng + ?Sized,
///     {
///         todo!()
///     }
/// }
/// ```
pub trait WeightedSampleExt: sealed::Sealed {
    /// Returns `amount` indices in selection order, with probability
    /// proportional to each remaining item's weight at every draw.
    ///
    /// This is ordered successive probability-proportional-to-weight sampling,
    /// also called a size-biased permutation or the Plackett--Luce
    /// distribution. It does not make final inclusion probabilities
    /// proportional to weights. For weights `(1, 2, 3)` and `amount == 2`, the
    /// unordered pairs have probabilities `3/20`, `4/15`, and `7/12` for
    /// `{0, 1}`, `{0, 2}`, and `{1, 2}` respectively.
    ///
    /// `amount == 0` returns an empty result without inspecting the weights or
    /// consuming a draw. For a positive amount, the complete checked weight
    /// total and positive support are validated before the first draw. The
    /// receiver is immutable and remains unchanged. The implementation copies
    /// the weights into an internal Fenwick sum tree, builds it in `O(n)`, and
    /// samples in `O(amount * log(n))` time using only integer arithmetic.
    ///
    /// Both public facades share one private exact algorithmic authority. The
    /// allocating facade gives that authority a fresh
    /// [`WeightedSamplingWorkspace`] and moves its output into the returned
    /// `Vec`; the workspace facade returns a borrow of its caller-owned output.
    /// Neither facade is a second implementation of the sampling algorithm.
    ///
    /// # Errors
    ///
    /// Returns [`WeightedSamplingError::TotalWeightOverflow`] when the checked
    /// total cannot be represented, [`WeightedSamplingError::InsufficientPositiveWeights`]
    /// when the request cannot be fulfilled, or
    /// [`WeightedSamplingError::TicketTreeInvariantViolated`] if an internal
    /// ticket cannot be resolved by the copied tree.
    fn sample_weighted_indices_without_replacement<R>(
        &self,
        amount: usize,
        rng: &mut R,
    ) -> Result<Vec<usize>, WeightedSamplingError>
    where
        R: ReproducibleRng + ?Sized;

    /// Replaces the workspace output with an exact successive PPS sample.
    ///
    /// The output is cleared before any validation. Every error therefore
    /// leaves it empty, including checked overflow and insufficient support.
    /// An amount of zero clears stale output without inspecting weights or
    /// consuming RNG. Warmed values, Fenwick nodes, and output capacity are
    /// reused on later calls. The returned slice is borrowed from `workspace`
    /// and is invalidated by the next mutable borrow of that workspace.
    ///
    /// # Errors
    ///
    /// Returns the same checked errors, with the same operands and RNG
    /// consumption, as [`Self::sample_weighted_indices_without_replacement`].
    fn sample_weighted_indices_without_replacement_with_workspace<'workspace, R>(
        &self,
        amount: usize,
        rng: &mut R,
        workspace: &'workspace mut WeightedSamplingWorkspace,
    ) -> Result<&'workspace [usize], WeightedSamplingError>
    where
        R: ReproducibleRng + ?Sized;
}

impl WeightedSampleExt for [u128] {
    fn sample_weighted_indices_without_replacement<R>(
        &self,
        amount: usize,
        rng: &mut R,
    ) -> Result<Vec<usize>, WeightedSamplingError>
    where
        R: ReproducibleRng + ?Sized,
    {
        let mut workspace = WeightedSamplingWorkspace::new();
        sample_into_workspace(self, amount, rng, &mut workspace)?;
        Ok(workspace.take_output())
    }

    fn sample_weighted_indices_without_replacement_with_workspace<'workspace, R>(
        &self,
        amount: usize,
        rng: &mut R,
        workspace: &'workspace mut WeightedSamplingWorkspace,
    ) -> Result<&'workspace [usize], WeightedSamplingError>
    where
        R: ReproducibleRng + ?Sized,
    {
        sample_into_workspace(self, amount, rng, workspace)?;
        Ok(workspace.output())
    }
}

fn sample_into_workspace<R>(
    weights: &[u128],
    amount: usize,
    rng: &mut R,
    workspace: &mut WeightedSamplingWorkspace,
) -> Result<(), WeightedSamplingError>
where
    R: ReproducibleRng + ?Sized,
{
    workspace.clear_output();
    if amount == 0 {
        return Ok(());
    }

    let (total_weight, positive_count) = preflight(weights)?;
    if amount > positive_count {
        return Err(WeightedSamplingError::InsufficientPositiveWeights {
            requested: amount,
            available: positive_count,
        });
    }

    workspace.reserve_output(amount);
    workspace.prepare(weights, total_weight);
    let mut remaining_total_weight = total_weight;
    for selection in 0..amount {
        let Some(ticket) = rng.choose_u128_below(remaining_total_weight) else {
            let error = workspace.invariant(selection, 0, remaining_total_weight, 0, weights.len());
            return Err(clear_on_error(workspace, error));
        };
        let (index, weight, prefix_weight) =
            match workspace.find_by_ticket(selection, ticket, remaining_total_weight) {
                Ok(found) => found,
                Err(error) => return Err(clear_on_error(workspace, error)),
            };
        if weight == 0 {
            let error = workspace.invariant(
                selection,
                ticket,
                remaining_total_weight,
                prefix_weight,
                index,
            );
            return Err(clear_on_error(workspace, error));
        }
        if let Err(error) = workspace.remove(
            index,
            weight,
            selection,
            ticket,
            remaining_total_weight,
            prefix_weight,
        ) {
            return Err(clear_on_error(workspace, error));
        }
        let Some(total) = remaining_total_weight.checked_sub(weight) else {
            let error = workspace.invariant(
                selection,
                ticket,
                remaining_total_weight,
                prefix_weight,
                index,
            );
            return Err(clear_on_error(workspace, error));
        };
        remaining_total_weight = total;
        workspace.push(index);
    }
    Ok(())
}

fn clear_on_error(
    workspace: &mut WeightedSamplingWorkspace,
    error: WeightedSamplingError,
) -> WeightedSamplingError {
    workspace.clear_output();
    error
}

fn preflight(weights: &[u128]) -> Result<(u128, usize), WeightedSamplingError> {
    let mut total = 0_u128;
    let mut positive_count = 0_usize;
    for (index, &weight) in weights.iter().enumerate() {
        total = total
            .checked_add(weight)
            .ok_or(WeightedSamplingError::TotalWeightOverflow {
                index,
                accumulated: total,
                weight,
            })?;
        positive_count = positive_count.saturating_add(usize::from(weight > 0));
    }
    Ok((total, positive_count))
}

#[cfg(test)]
#[expect(
    clippy::expect_used,
    reason = "The unit fixture is constructed to be valid and should fail loudly if it is not."
)]
mod tests {
    use super::*;
    use crate::DeterministicRng;

    #[test]
    fn taking_workspace_output_transfers_the_warmed_allocation() {
        let weights = [1_u128, 2, 3, 4];
        let mut workspace = WeightedSamplingWorkspace::with_capacity(weights.len());
        let mut rng = DeterministicRng::with_stream(42, "kat:weighted-order");
        sample_into_workspace(&weights, 3, &mut rng, &mut workspace)
            .expect("the fixture has enough positive weights");
        let workspace_pointer = workspace.output().as_ptr();
        let output = workspace.take_output();
        assert_eq!(output.as_ptr(), workspace_pointer);
        assert_eq!(output, [3, 1, 2]);
        assert_eq!(rng.draws(), 3);
    }
}
