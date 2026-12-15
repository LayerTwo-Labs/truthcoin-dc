//! Consensus over a made-up voting period

use std::collections::{BTreeMap, HashMap, HashSet};

use super::{
    ResolvedVotes, RevealedVote, reputation_after_consensus, resolve_votes,
    to_consensus_scale,
};
use crate::{
    math::voting::{
        DecisionTrace, VoterTrace, constants::BITCOIN_HIVEMIND_NEUTRAL_VALUE,
    },
    state::{
        Error,
        decisions::{Decision, DecisionId},
    },
    types::{Address, Votecoin, decision::DecisionType},
};

/// Most voters, and most decisions, a scenario may hold
pub const MAX_SCENARIO_SIDE: usize = 256;

#[derive(Clone, Debug)]
pub struct ScenarioVoter {
    pub reputation: Votecoin,
    /// Block that the ballot was revealed in
    pub reveal_height: u32,
}

#[derive(Clone, Debug)]
pub struct Scenario {
    pub voters: Vec<ScenarioVoter>,
    pub decisions: Vec<DecisionType>,
    /// One row per voter and one value per decision, in real units. A voter
    /// with no value in its row revealed no ballot.
    pub votes: Vec<Vec<Option<f64>>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SimulatedDecision {
    /// In real units
    pub outcome: f64,
    pub categorical_winner: Option<u16>,
    pub had_votes: bool,
    /// None for a categorical decision and for a period without votes
    pub trace: Option<DecisionTrace>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Simulation {
    pub decisions: Vec<SimulatedDecision>,
    /// Reputation of each voter after the period
    pub reputations: Vec<Votecoin>,
    pub first_loading: Vec<f64>,
    pub certainty: f64,
    /// One per voter. Empty when no reputation was scored.
    pub voter_traces: Vec<VoterTrace>,
}

fn invalid(reason: impl Into<String>) -> Error {
    Error::InvalidVoteValue {
        reason: reason.into(),
    }
}

fn voter_address(index: usize) -> Address {
    let mut bytes = [0u8; 20];
    bytes[..8].copy_from_slice(&(index as u64).to_be_bytes());
    Address(bytes)
}

/// Resolve `scenario` as a block would resolve a period that holds it
pub fn simulate(scenario: &Scenario) -> Result<Simulation, Error> {
    let Scenario {
        voters,
        decisions,
        votes,
    } = scenario;
    if voters.is_empty() || decisions.is_empty() {
        return Err(invalid("a scenario needs a voter and a decision"));
    }
    if voters.len() > MAX_SCENARIO_SIDE || decisions.len() > MAX_SCENARIO_SIDE {
        return Err(invalid(format!(
            "a scenario holds at most {MAX_SCENARIO_SIDE} voters and \
             {MAX_SCENARIO_SIDE} decisions"
        )));
    }
    if votes.len() != voters.len()
        || votes.iter().any(|row| row.len() != decisions.len())
    {
        return Err(invalid(
            "votes need one row per voter, one value per decision",
        ));
    }
    if voters.iter().any(|voter| voter.reputation.is_zero()) {
        return Err(invalid("every voter needs reputation"));
    }
    let total: u64 = voters.iter().map(|voter| voter.reputation.0).sum();
    if total != Votecoin::TOTAL.0 {
        return Err(Error::VotecoinTotalViolation { total });
    }

    let decision_ids: Vec<DecisionId> = (0..decisions.len())
        .map(|j| DecisionId::new(true, 1, j as u32))
        .collect::<Result<_, _>>()?;
    let decisions: Vec<Decision> = decisions
        .iter()
        .map(|decision_type| {
            Decision::new(
                [0; 20],
                decision_type.clone(),
                String::new(),
                String::new(),
                None,
                None,
                Vec::new(),
            )
        })
        .collect::<Result<_, _>>()?;

    let mut scaled = HashSet::new();
    let mut categorical = HashMap::new();
    for (decision_id, decision) in decision_ids.iter().zip(&decisions) {
        if decision.is_scaled() {
            scaled.insert(*decision_id);
        } else if let Some(n) = decision.option_count() {
            categorical.insert(*decision_id, n as u16);
        }
    }

    let unit_reputations: BTreeMap<Address, Votecoin> = voters
        .iter()
        .enumerate()
        .map(|(i, voter)| (voter_address(i), voter.reputation))
        .collect();

    let mut revealed = Vec::new();
    for (i, row) in votes.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            let Some(value) = *value else { continue };
            revealed.push(RevealedVote {
                voter: voter_address(i),
                decision_id: decision_ids[j],
                value: decisions[j].validate_and_normalize(value)?,
                height: voters[i].reveal_height,
            });
        }
    }

    // A period without votes resolves every decision to the default and
    // moves no reputation
    let ResolvedVotes { outcomes, math } = if revealed.is_empty() {
        ResolvedVotes {
            outcomes: Vec::new(),
            math: None,
        }
    } else {
        resolve_votes(
            &decision_ids,
            &to_consensus_scale(&unit_reputations),
            &scaled,
            &categorical,
            &revealed,
        )?
    };

    let trace = math
        .as_ref()
        .map(|math| math.trace.clone())
        .unwrap_or_default();
    let outcomes: HashMap<DecisionId, (Option<f64>, Option<Option<u16>>)> =
        outcomes
            .into_iter()
            .map(|(decision_id, outcome, winner)| {
                (decision_id, (outcome, winner))
            })
            .collect();
    let simulated = decision_ids
        .iter()
        .zip(&decisions)
        .map(|(decision_id, decision)| {
            let (outcome, winner) =
                outcomes.get(decision_id).copied().unwrap_or((None, None));
            SimulatedDecision {
                outcome: decision.denormalize_value(
                    outcome.unwrap_or(BITCOIN_HIVEMIND_NEUTRAL_VALUE),
                ),
                categorical_winner: winner.flatten(),
                had_votes: outcome.is_some(),
                trace: trace.decisions.get(decision_id).copied(),
            }
        })
        .collect();

    let (updates, first_loading, certainty) = match math {
        Some(math) => {
            (math.updated_reputations, math.first_loading, math.certainty)
        }
        None => (BTreeMap::new(), Vec::new(), 0.0),
    };
    let (post, _) = reputation_after_consensus(&unit_reputations, &updates)?;
    let reputations = (0..voters.len())
        .map(|i| post.get(&voter_address(i)).copied().unwrap_or_default())
        .collect();

    let voter_traces = (0..voters.len())
        .filter_map(|i| trace.voters.get(&voter_address(i)).copied())
        .collect();

    Ok(Simulation {
        decisions: simulated,
        reputations,
        first_loading,
        certainty,
        voter_traces,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn voters(units: &[u64]) -> Vec<ScenarioVoter> {
        units
            .iter()
            .map(|&units| ScenarioVoter {
                reputation: Votecoin(units),
                reveal_height: 1,
            })
            .collect()
    }

    fn binary(
        units: &[u64],
        votes: &[&[Option<f64>]],
    ) -> Result<Simulation, Error> {
        simulate(&Scenario {
            voters: voters(units),
            decisions: vec![DecisionType::Binary; votes[0].len()],
            votes: votes.iter().map(|row| row.to_vec()).collect(),
        })
    }

    #[test]
    fn trace_shows_a_split_inside_the_unresolved_band() {
        let sim =
            binary(&[540_000, 460_000], &[&[YES, NO, YES], &[NO, YES, NO]])
                .unwrap();
        let trace = sim.decisions[0].trace.unwrap();
        assert!((trace.weighted_mean - 0.54).abs() < 1e-9);
        assert_eq!(sim.decisions[0].outcome, 0.5);
        assert_eq!(sim.voter_traces.len(), 2);
    }

    #[test]
    fn trace_is_empty_without_votes() {
        let sim = binary(&[600_000, 400_000], &[&[None], &[None]]).unwrap();
        assert_eq!(sim.decisions[0].trace, None);
        assert!(sim.voter_traces.is_empty());
    }

    const YES: Option<f64> = Some(1.0);
    const NO: Option<f64> = Some(0.0);

    #[test]
    fn unanimous_votes_move_no_reputation() {
        let units = [400_000, 300_000, 300_000];
        let sim =
            binary(&units, &[&[YES, NO], &[YES, NO], &[YES, NO]]).unwrap();
        assert_eq!(sim.decisions[0].outcome, 1.0);
        assert_eq!(sim.decisions[1].outcome, 0.0);
        assert_eq!(sim.reputations, units.map(Votecoin));
    }

    #[test]
    fn a_dissenter_loses_reputation_to_the_majority() {
        let sim = binary(
            &[400_000, 300_000, 300_000],
            &[
                &[YES, NO, YES, NO],
                &[YES, NO, YES, NO],
                &[NO, YES, NO, YES],
            ],
        )
        .unwrap();
        assert_eq!(sim.decisions[0].outcome, 1.0);
        assert!(sim.reputations[2] < Votecoin(300_000));
        assert!(sim.reputations[0] > Votecoin(400_000));
        let total: u64 = sim.reputations.iter().map(|units| units.0).sum();
        assert_eq!(total, Votecoin::TOTAL.0);
    }

    #[test]
    fn scaled_outcome_is_in_real_units() {
        let sim = simulate(&Scenario {
            voters: voters(&[500_000, 500_000]),
            decisions: vec![DecisionType::Scaled {
                min: 0.0,
                max: 538.0,
                increment: 1.0,
            }],
            votes: vec![vec![Some(270.0)], vec![Some(270.0)]],
        })
        .unwrap();
        // The outcome is rounded on the 0 to 1 scale
        assert!((sim.decisions[0].outcome - 270.0).abs() < 1e-4);
    }

    #[test]
    fn categorical_plurality_wins() {
        let sim = simulate(&Scenario {
            voters: voters(&[400_000, 350_000, 250_000]),
            decisions: vec![DecisionType::Category {
                options: vec!["a".into(), "b".into(), "c".into()],
            }],
            votes: vec![vec![Some(2.0)], vec![Some(2.0)], vec![Some(0.0)]],
        })
        .unwrap();
        assert_eq!(sim.decisions[0].categorical_winner, Some(2));
    }

    #[test]
    fn no_votes_resolve_to_the_default() {
        let units = [600_000, 400_000];
        let sim = binary(&units, &[&[None], &[None]]).unwrap();
        assert_eq!(sim.decisions[0].outcome, 0.5);
        assert!(!sim.decisions[0].had_votes);
        assert_eq!(sim.reputations, units.map(Votecoin));
    }

    #[test]
    fn rejects_a_wrong_reputation_total() {
        let err = binary(&[1, 2], &[&[YES], &[YES]]).unwrap_err();
        assert!(matches!(err, Error::VotecoinTotalViolation { total: 3 }));
    }

    #[test]
    fn rejects_a_vote_off_the_grid() {
        assert!(binary(&[500_000, 500_000], &[&[Some(0.3)], &[YES]]).is_err());
    }

    /// The simulator and the block path share their steps: the same inputs
    /// through those steps give the simulator's answer
    #[test]
    fn matches_the_shared_steps() {
        let units = [500_000u64, 300_000, 200_000];
        let rows: [&[Option<f64>]; 3] =
            [&[YES, NO, YES], &[YES, YES, None], &[NO, NO, YES]];
        let sim = binary(&units, &rows).unwrap();

        let ids: Vec<DecisionId> = (0..3)
            .map(|j| DecisionId::new(true, 1, j).unwrap())
            .collect();
        let pre: BTreeMap<Address, Votecoin> = units
            .iter()
            .enumerate()
            .map(|(i, &units)| (voter_address(i), Votecoin(units)))
            .collect();
        let mut votes = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                if let Some(value) = *value {
                    votes.push(RevealedVote {
                        voter: voter_address(i),
                        decision_id: ids[j],
                        value,
                        height: 1,
                    });
                }
            }
        }
        let resolved = resolve_votes(
            &ids,
            &to_consensus_scale(&pre),
            &HashSet::new(),
            &HashMap::new(),
            &votes,
        )
        .unwrap();
        let math = resolved.math.unwrap();
        let (post, _) =
            reputation_after_consensus(&pre, &math.updated_reputations)
                .unwrap();

        for (j, id) in ids.iter().enumerate() {
            assert_eq!(Some(sim.decisions[j].outcome), math.outcomes[id]);
        }
        assert_eq!(sim.certainty, math.certainty);
        assert_eq!(sim.first_loading, math.first_loading);
        for (i, units) in sim.reputations.iter().enumerate() {
            assert_eq!(*units, post[&voter_address(i)]);
        }
    }
}
