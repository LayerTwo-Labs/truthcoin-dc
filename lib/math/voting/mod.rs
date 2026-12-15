pub mod constants;
pub mod oracle;

use crate::state::decisions::DecisionId;
use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Debug, Clone, thiserror::Error)]
pub enum VotingMathError {
    #[error("Matrix dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: String, actual: String },

    #[error("Empty vote matrix provided")]
    EmptyMatrix,

    #[error("Invalid reputation values: {reason}")]
    InvalidReputation { reason: String },

    #[error(
        "Invalid reputation value: {value} (must be finite and in [0.0, 1.0])"
    )]
    InvalidReputationValue { value: f64 },

    #[error("Numerical computation error: {reason}")]
    NumericalError { reason: String },

    #[error("Convergence failed after {iterations} iterations")]
    ConvergenceFailure { iterations: usize },
}

#[derive(Debug, Clone)]
pub struct SparseVoteMatrix {
    entries: HashMap<(usize, usize), f64>,
    voter_indices: HashMap<crate::types::Address, usize>,
    decision_indices: HashMap<DecisionId, usize>,
    voters: Vec<crate::types::Address>,
    decisions: Vec<DecisionId>,
    num_voters: usize,
    num_decisions: usize,
    /// set of decision indices with votes
    row_entries: Vec<HashSet<usize>>,
    /// set of voter indices with votes
    col_entries: Vec<HashSet<usize>>,
}

impl SparseVoteMatrix {
    pub fn new(
        voters: Vec<crate::types::Address>,
        decisions: Vec<DecisionId>,
    ) -> Self {
        let num_voters = voters.len();
        let num_decisions = decisions.len();

        let voter_indices: HashMap<_, _> = voters
            .iter()
            .enumerate()
            .map(|(i, &addr)| (addr, i))
            .collect();

        let decision_indices: HashMap<_, _> = decisions
            .iter()
            .enumerate()
            .map(|(j, &decision_id)| (decision_id, j))
            .collect();

        Self {
            entries: HashMap::new(),
            voter_indices,
            decision_indices,
            voters,
            decisions,
            num_voters,
            num_decisions,
            row_entries: vec![HashSet::new(); num_voters],
            col_entries: vec![HashSet::new(); num_decisions],
        }
    }

    pub fn set_vote(
        &mut self,
        voter_address: crate::types::Address,
        decision_id: DecisionId,
        value: f64,
    ) -> Result<(), VotingMathError> {
        let voter_idx =
            *self.voter_indices.get(&voter_address).ok_or_else(|| {
                VotingMathError::InvalidReputation {
                    reason: format!(
                        "Voter {voter_address:?} not found in matrix"
                    ),
                }
            })?;

        let decision_idx = *self
            .decision_indices
            .get(&decision_id)
            .ok_or_else(|| VotingMathError::InvalidReputation {
                reason: format!("Decision {decision_id:?} not found in matrix"),
            })?;

        self.entries.insert((voter_idx, decision_idx), value);
        self.row_entries[voter_idx].insert(decision_idx);
        self.col_entries[decision_idx].insert(voter_idx);

        Ok(())
    }

    pub fn get_vote(
        &self,
        voter_address: crate::types::Address,
        decision_id: DecisionId,
    ) -> Option<f64> {
        let voter_idx = *self.voter_indices.get(&voter_address)?;
        let decision_idx = *self.decision_indices.get(&decision_id)?;
        self.entries.get(&(voter_idx, decision_idx)).copied()
    }

    pub fn dimensions(&self) -> (usize, usize) {
        (self.num_voters, self.num_decisions)
    }

    pub fn num_votes(&self) -> usize {
        self.entries.len()
    }

    /// Get all votes by a specific voter. O(k) where k = votes by a voter.
    pub fn get_voter_votes(
        &self,
        voter_address: crate::types::Address,
    ) -> HashMap<DecisionId, f64> {
        let mut votes = HashMap::new();

        if let Some(&voter_idx) = self.voter_indices.get(&voter_address) {
            for &decision_idx in &self.row_entries[voter_idx] {
                if let Some(&value) =
                    self.entries.get(&(voter_idx, decision_idx))
                {
                    let decision_id = self.decisions[decision_idx];
                    votes.insert(decision_id, value);
                }
            }
        }

        votes
    }

    pub fn get_decision_votes(
        &self,
        decision_id: DecisionId,
    ) -> HashMap<crate::types::Address, f64> {
        let mut votes = HashMap::new();

        if let Some(&decision_idx) = self.decision_indices.get(&decision_id) {
            // Use column index for O(k) lookup instead of O(M) full scan
            for &voter_idx in &self.col_entries[decision_idx] {
                if let Some(&value) =
                    self.entries.get(&(voter_idx, decision_idx))
                {
                    // Vec index lookup is O(1) and bounds-checked
                    let voter_id = self.voters[voter_idx];
                    votes.insert(voter_id, value);
                }
            }
        }

        votes
    }

    /// Returns a slice of all voters. Avoids cloning.
    pub fn get_voters(&self) -> &[crate::types::Address] {
        &self.voters
    }

    /// Returns a slice of all decisions. Avoids cloning.
    pub fn get_decisions(&self) -> &[DecisionId] {
        &self.decisions
    }
}

#[derive(Debug, Clone)]
pub struct VotingWeightVector {
    reputations: HashMap<crate::types::Address, f64>,
    total_weight: Option<f64>,
}

impl VotingWeightVector {
    pub fn new() -> Self {
        Self {
            reputations: HashMap::new(),
            total_weight: None,
        }
    }

    pub fn set_reputation(
        &mut self,
        voter_address: crate::types::Address,
        voting_weight: f64,
    ) {
        self.reputations
            .insert(voter_address, voting_weight.clamp(0.0, 1.0));
        self.total_weight = None;
    }

    pub fn get_reputation(&self, voter_address: crate::types::Address) -> f64 {
        self.reputations.get(&voter_address).copied().unwrap_or(0.0)
    }

    pub fn total_weight(&mut self) -> f64 {
        if let Some(weight) = self.total_weight {
            return weight;
        }

        let weight: f64 = self.reputations.values().sum();
        self.total_weight = Some(weight);
        weight
    }

    pub fn len(&self) -> usize {
        self.reputations.len()
    }

    pub fn is_empty(&self) -> bool {
        self.reputations.is_empty()
    }

    pub fn from_reputation_map(
        reputations: &BTreeMap<crate::types::Address, f64>,
    ) -> Self {
        let mut weight_vector = Self::new();
        for (&address, &rep) in reputations {
            if rep > 0.0 {
                weight_vector.set_reputation(address, rep);
            }
        }
        weight_vector
    }
}

impl Default for VotingWeightVector {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone)]
pub struct CategoricalResult {
    /// `Some(i)` with `i < option_count` indicates a single real option won.
    /// `Some(option_count)` indicates "Inconclusive" won the plurality.
    /// `None` occurs when the top options tied or no votes were cast.
    pub winning_option: Option<u16>,
    /// The top options tied, so the decision changes no reputation
    pub tied: bool,
}

/// How one decision was settled
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecisionTrace {
    /// Reputation-weighted mean of the votes on the 0 to 1 scale, before
    /// it is caught to 0, 0.5 or 1
    pub weighted_mean: f64,
    /// Share of reputation that voted the outcome
    pub certainty: f64,
    /// Both sides voted and the reputation before the period sat between
    /// them
    pub deadlocked: bool,
}

/// How the reputation of one voter was made, in shares of all reputation
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoterTrace {
    /// Score on the first principal component
    pub first_score: f64,
    /// Reputation from the scores alone
    pub raw_reputation: f64,
    /// Raw reputation blended with the reputation before the period
    pub smooth_reputation: f64,
}

/// Values between the votes and the result. Display only.
#[derive(Debug, Clone, Default)]
pub struct ConsensusTrace {
    /// Decisions that the principal component saw
    pub decisions: HashMap<DecisionId, DecisionTrace>,
    pub voters: BTreeMap<crate::types::Address, VoterTrace>,
}

#[derive(Debug, Clone)]
pub struct DetailedConsensusResult {
    pub outcomes: HashMap<DecisionId, Option<f64>>,
    pub first_loading: Vec<f64>,
    pub certainty: f64,
    pub updated_reputations: BTreeMap<crate::types::Address, f64>,
    /// Per-decision plurality result. See [`CategoricalResult::winning_option`]
    /// for the meaning of the inner `Option<u16>`.
    pub categorical_winners: HashMap<DecisionId, Option<u16>>,
    pub trace: ConsensusTrace,
}

pub fn calculate_consensus(
    vote_matrix: &SparseVoteMatrix,
    reputation_vector: &VotingWeightVector,
    scaled_decisions: &HashSet<DecisionId>,
    categorical_decisions: &HashMap<DecisionId, u16>,
    reveal_heights: &HashMap<crate::types::Address, u32>,
) -> Result<DetailedConsensusResult, VotingMathError> {
    oracle::run_consensus(
        vote_matrix,
        reputation_vector,
        scaled_decisions,
        categorical_decisions,
        reveal_heights,
    )
}

#[cfg(test)]
mod tests;
