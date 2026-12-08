//! Ballots and reputation transfers

use sneed::RwTxn;

use crate::{
    state::{Error, State},
    types::{Address, FilledTransaction, Votecoin},
};

use super::StateUpdate;

pub(super) fn apply_submit_ballot(
    state: &State,
    rwtxn: &mut RwTxn,
    filled_tx: &FilledTransaction,
) -> Result<(), Error> {
    let ballot =
        filled_tx
            .submit_ballot()
            .ok_or_else(|| Error::InvalidTransaction {
                reason: "Not a ballot submission transaction".to_string(),
            })?;
    state.voting().databases().put_sealed_ballot(
        rwtxn,
        crate::state::voting::types::VotingPeriodId::new(ballot.voting_period),
        ballot.voter,
        &crate::state::voting::types::SealedBallot {
            commitment: ballot.commitment,
            revealed: false,
        },
    )
}

pub(super) fn revert_submit_ballot(
    state: &State,
    rwtxn: &mut RwTxn,
    filled_tx: &FilledTransaction,
) -> Result<(), Error> {
    let ballot =
        filled_tx
            .submit_ballot()
            .ok_or_else(|| Error::InvalidTransaction {
                reason: "Not a ballot submission transaction".to_string(),
            })?;
    state.voting().databases().delete_sealed_ballot(
        rwtxn,
        crate::state::voting::types::VotingPeriodId::new(ballot.voting_period),
        ballot.voter,
    )
}

pub(super) fn set_ballot_revealed(
    state: &State,
    rwtxn: &mut RwTxn,
    ballot: &crate::types::RevealBallot,
    revealed: bool,
) -> Result<(), Error> {
    state.voting().databases().put_sealed_ballot(
        rwtxn,
        crate::state::voting::types::VotingPeriodId::new(ballot.voting_period),
        ballot.voter,
        &crate::state::voting::types::SealedBallot {
            commitment: ballot.commitment(),
            revealed,
        },
    )
}

pub(super) fn apply_reveal_ballot(
    state: &State,
    rwtxn: &mut RwTxn,
    filled_tx: &FilledTransaction,
    state_update: &mut StateUpdate,
    height: u32,
) -> Result<(), Error> {
    use crate::state::{
        decisions::DecisionId,
        voting::types::{Vote, VotingPeriodId},
    };

    let ballot_data =
        filled_tx
            .reveal_ballot()
            .ok_or_else(|| Error::InvalidTransaction {
                reason: "Not a ballot reveal transaction".to_string(),
            })?;

    let voter_address = ballot_data.voter;

    let timestamp =
        state.try_get_mainchain_timestamp(rwtxn)?.ok_or_else(|| {
            Error::InvalidTransaction {
                reason: "No mainchain timestamp available".to_string(),
            }
        })?;

    let mut expected_voting_period: Option<u32> = None;

    for vote_item in &ballot_data.votes {
        let decision_id = DecisionId::from_bytes(vote_item.decision_id_bytes)?;

        let voting_period = decision_id.voting_period();

        if let Some(expected) = expected_voting_period {
            if voting_period != expected {
                return Err(Error::InvalidTransaction {
                    reason: format!(
                        "Ballot period mismatch: decision {} requires period {} but ballot expects period {}",
                        const_hex::encode(vote_item.decision_id_bytes),
                        voting_period,
                        expected
                    ),
                });
            }
        } else {
            expected_voting_period = Some(voting_period);

            if ballot_data.voting_period != voting_period {
                return Err(Error::InvalidTransaction {
                    reason: format!(
                        "Ballot period mismatch: decisions require period {} but transaction specifies period {}",
                        voting_period, ballot_data.voting_period
                    ),
                });
            }
        }

        let period_id = VotingPeriodId::new(voting_period);

        let decision = state
            .decisions()
            .get_decision_entry(rwtxn, decision_id)?
            .and_then(|e| e.decision)
            .ok_or_else(|| Error::InvalidTransaction {
                reason: format!(
                    "Decision {} has no decision claimed",
                    decision_id.to_hex()
                ),
            })?;

        let vote_value = crate::validation::VoteValidator::convert_vote_value(
            vote_item.vote_value,
            &decision,
        );

        let vote = Vote::new(
            voter_address,
            period_id,
            decision_id,
            vote_value,
            timestamp,
            height,
            filled_tx.txid().0,
        );

        state_update.add_vote_submission(vote);
    }

    set_ballot_revealed(state, rwtxn, &ballot_data, true)
}

pub(super) fn revert_reveal_ballot(
    state: &State,
    rwtxn: &mut RwTxn,
    filled_tx: &FilledTransaction,
) -> Result<(), Error> {
    use crate::state::{decisions::DecisionId, voting::types::VotingPeriodId};

    let ballot_data =
        filled_tx
            .reveal_ballot()
            .ok_or_else(|| Error::InvalidTransaction {
                reason: "Not a ballot reveal transaction".to_string(),
            })?;

    let voter_address = ballot_data.voter;

    for vote_item in &ballot_data.votes {
        let decision_id = DecisionId::from_bytes(vote_item.decision_id_bytes)?;

        let voting_period = decision_id.voting_period();
        let period_id = VotingPeriodId::new(voting_period);

        state.voting().databases().delete_vote(
            rwtxn,
            period_id,
            voter_address,
            decision_id,
        )?;
    }

    set_ballot_revealed(state, rwtxn, &ballot_data, false)
}

pub(super) fn apply_transfer_reputation(
    state: &State,
    rwtxn: &mut RwTxn,
    filled_tx: &FilledTransaction,
    height: u32,
) -> Result<(), Error> {
    let transfer = filled_tx.transfer_reputation().ok_or_else(|| {
        Error::InvalidTransaction {
            reason: "Not a reputation transfer transaction".to_string(),
        }
    })?;
    move_reputation(
        state,
        rwtxn,
        transfer.sender,
        transfer.dest,
        transfer.amount,
        height,
    )
}

pub(super) fn move_reputation(
    state: &State,
    rwtxn: &mut RwTxn,
    sender_address: Address,
    dest: Address,
    amount: Votecoin,
    height: u32,
) -> Result<(), Error> {
    let sender_rep =
        state.reputation().get_reputation(rwtxn, &sender_address)?;
    let receiver_rep = state.reputation().get_reputation(rwtxn, &dest)?;
    let (sender_after, receiver_after) =
        crate::validation::VoteValidator::balances_after_transfer(
            sender_rep,
            receiver_rep,
            amount,
        )?;

    let undo_entry = crate::state::undo::ReputationTransferUndoEntry {
        sender: sender_address,
        sender_pre_reputation: sender_rep,
        receiver: dest,
        receiver_pre_reputation: receiver_rep,
    };

    let mut undo_data = state
        .reputation_transfer_undo
        .try_get(rwtxn, &height)?
        .unwrap_or_else(|| crate::state::undo::ReputationTransferUndoData {
            entries: Vec::new(),
        });
    undo_data.entries.push(undo_entry);
    state
        .reputation_transfer_undo
        .put(rwtxn, &height, &undo_data)?;

    state
        .reputation()
        .set_reputation(rwtxn, &sender_address, sender_after)?;
    state
        .reputation()
        .set_reputation(rwtxn, &dest, receiver_after)?;

    Ok(())
}
