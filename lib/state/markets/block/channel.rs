//! Share sends

use sneed::RoTxn;

use crate::{
    state::{Error, State, markets::MarketId},
    types::FilledTransaction,
};

use super::StateUpdate;

pub(super) fn share_count(shares: u64) -> Result<i64, Error> {
    i64::try_from(shares).map_err(|_| Error::InvalidTransaction {
        reason: format!("Invalid share amount {shares}"),
    })
}

/// Move the shares of a `SendShares` and credit its step fee, checking the
/// sender's balance against the block so far
pub(super) fn apply_send_shares(
    state: &State,
    rotxn: &RoTxn,
    filled_tx: &FilledTransaction,
    state_update: &mut StateUpdate,
) -> Result<(), Error> {
    let send =
        filled_tx
            .send_shares()
            .ok_or_else(|| Error::InvalidTransaction {
                reason: "Not a send shares transaction".to_string(),
            })?;
    let shares = share_count(send.shares)?;

    let account = state
        .markets()
        .get_user_share_account(rotxn, &send.sender)?;
    let owned = state_update.effective_position(
        account.as_ref(),
        send.sender,
        send.market_id,
        send.outcome_index,
    )?;
    if owned < shares {
        return Err(Error::InvalidTransaction {
            reason: format!(
                "Insufficient shares: trying to send {shares} but only own \
                 {owned} of outcome {}",
                send.outcome_index
            ),
        });
    }

    state_update.add_share_account_change(
        send.sender,
        send.market_id,
        send.outcome_index,
        -shares,
    );
    state_update.add_share_account_change(
        send.dest,
        send.market_id,
        send.outcome_index,
        shares,
    );
    state_update
        .fee_credits
        .push((send.market_id, send.step_fee_sats));
    Ok(())
}

/// Check a `SendShares` as a block holding nothing else would apply it
pub(crate) fn check_send_shares(
    state: &State,
    rotxn: &RoTxn,
    filled_tx: &FilledTransaction,
) -> Result<(), Error> {
    apply_send_shares(state, rotxn, filled_tx, &mut StateUpdate::new())
}

pub(crate) fn existing_market(
    state: &State,
    rotxn: &RoTxn,
    market_id: &MarketId,
) -> Result<crate::state::Market, Error> {
    state
        .markets()
        .get_market(rotxn, market_id)?
        .ok_or_else(|| Error::InvalidTransaction {
            reason: format!("Market {market_id:?} does not exist"),
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::state::markets::block::pools::revert_consolidation;
    use crate::state::markets::block::trade::TradeSimulation;
    use crate::state::markets::block::{
        StateUpdate, disconnect_end, disconnect_tx,
    };
    use crate::types::{
        Address, FilledTransaction, GetValue as _, Output, OutputContent,
        TxData,
        state::{MarketUtxoChanges, MarketUtxoReason},
    };
    use sneed::RoTxn;
    use std::collections::HashSet;

    use crate::state::markets::block::test_util::{
        TradingFixture, bitcoin_input, funded_trading_fixture, position,
        send_shares, trading_fixture,
    };

    /// Each send moves shares and one step fee, and rolls back
    #[test]
    fn send_shares_round_trips() -> anyhow::Result<()> {
        let TradingFixture {
            env, state, market, ..
        } = trading_fixture();
        let mut rwtxn = env.write_txn()?;
        let mut diff = funded_trading_fixture(&mut rwtxn, &state, &market)?;
        let initial_utxos = state.get_utxos(&rwtxn)?;
        let sender = Address::ALL_ZEROS;
        let dest = Address([9; 20]);
        let step_fee = market.step_fee_sats;
        let send = send_shares(&market, 500, sender, dest);

        crate::validation::MarketValidator::validate_send_shares(
            &state, &rwtxn, &send,
        )?;
        let miner_fee = crate::validation::miner_fee(&send)?;
        assert_eq!(miner_fee.to_sat(), 1_000 - step_fee);
        let sends = std::slice::from_ref(&send);
        crate::validation::validate_fees(miner_fee, sends, &HashSet::new())?;
        assert!(
            crate::validation::validate_fees(
                miner_fee + bitcoin::Amount::from_sat(1),
                sends,
                &HashSet::new(),
            )
            .is_err()
        );

        let mut undos = Vec::new();
        for height in 1..=2 {
            let mut update = StateUpdate::new();
            apply_send_shares(&state, &rwtxn, &send, &mut update)?;
            let mut changes = MarketUtxoChanges::default();
            undos.push(
                update
                    .apply_all_changes(
                        &state,
                        &mut rwtxn,
                        &mut diff,
                        &mut changes,
                        height,
                    )?
                    .unwrap(),
            );
            let sent = 500 * i64::from(height);
            assert_eq!(
                position(&state, &rwtxn, &sender, &market)?,
                20_000 - sent
            );
            assert_eq!(position(&state, &rwtxn, &dest, &market)?, sent);
            let fee_outputs: Vec<u64> = changes
                .creates
                .iter()
                .filter(|utxo| utxo.reason == MarketUtxoReason::AuthorFee)
                .map(|utxo| utxo.output.get_value().to_sat())
                .collect();
            assert_eq!(fee_outputs, vec![step_fee * u64::from(height)]);
            assert!(
                changes
                    .creates
                    .iter()
                    .chain(&changes.deletes)
                    .all(|utxo| utxo.reason != MarketUtxoReason::Treasury)
            );
        }
        state.markets().verify_share_invariant(&rwtxn, &market.id)?;

        let data_only = crate::types::Transaction {
            data: send.transaction.data.clone(),
            ..Default::default()
        };
        for (height, undo) in [(2, &undos[1]), (1, &undos[0])] {
            revert_consolidation(&state, &mut rwtxn, &mut diff, undo)?;
            let mut deltas = Vec::new();
            disconnect_tx(
                &state,
                &mut rwtxn,
                &mut diff,
                &data_only,
                &mut deltas,
            )?;
            disconnect_end(
                &state,
                &mut rwtxn,
                height,
                &HashSet::new(),
                deltas,
            )?;
        }
        assert_eq!(position(&state, &rwtxn, &sender, &market)?, 20_000);
        assert_eq!(position(&state, &rwtxn, &dest, &market)?, 0);
        assert_eq!(state.get_utxos(&rwtxn)?, initial_utxos);
        Ok(())
    }

    /// A send that breaks any validity condition is rejected
    #[test]
    fn send_shares_rejections() -> anyhow::Result<()> {
        use crate::state::markets::MarketState;

        let TradingFixture {
            env,
            state,
            mut market,
            ..
        } = trading_fixture();
        let mut rwtxn = env.write_txn()?;
        funded_trading_fixture(&mut rwtxn, &state, &market)?;
        let sender = Address::ALL_ZEROS;
        let dest = Address([9; 20]);
        let valid = send_shares(&market, 500, sender, dest);
        let validate = |rotxn: &RoTxn, tx: &FilledTransaction| {
            crate::validation::MarketValidator::validate_send_shares(
                &state, rotxn, tx,
            )
        };
        validate(&rwtxn, &valid)?;

        let with_data = |edit: &dyn Fn(&mut TxData)| {
            let mut tx = valid.clone();
            edit(tx.transaction.data.as_mut().unwrap());
            tx
        };
        let wrong_fee = with_data(&|data| {
            if let TxData::SendShares { step_fee_sats, .. } = data {
                *step_fee_sats += 1;
            }
        });
        let too_many = with_data(&|data| {
            if let TxData::SendShares { shares, .. } = data {
                *shares = 20_001;
            }
        });
        let zero = with_data(&|data| {
            if let TxData::SendShares { shares, .. } = data {
                *shares = 0;
            }
        });
        let to_self = with_data(&|data| {
            if let TxData::SendShares { dest, .. } = data {
                *dest = sender;
            }
        });
        let bad_outcome = with_data(&|data| {
            if let TxData::SendShares { outcome_index, .. } = data {
                *outcome_index = 2;
            }
        });
        let mut unproven = valid.clone();
        unproven.spent_utxos[0].address = dest;
        let mut underpaid = valid.clone();
        let floor = crate::validation::min_tx_fee(&valid.transaction, false)?
            .to_sat()
            + market.step_fee_sats;
        underpaid.spent_utxos[0] = bitcoin_input(floor - 1);
        for invalid in [
            wrong_fee,
            too_many,
            zero,
            to_self,
            bad_outcome,
            unproven,
            underpaid,
        ] {
            assert!(validate(&rwtxn, &invalid).is_err());
        }

        market.market_state = MarketState::Settled;
        state.markets().update_market(&mut rwtxn, &market)?;
        assert!(validate(&rwtxn, &valid).is_err());
        Ok(())
    }

    /// The same shares cannot be sent twice in one block
    #[test]
    fn double_send_rejected() -> anyhow::Result<()> {
        let TradingFixture {
            env,
            state,
            archive,
            market,
            ..
        } = trading_fixture();
        let mut rwtxn = env.write_txn()?;
        funded_trading_fixture(&mut rwtxn, &state, &market)?;
        let send =
            send_shares(&market, 15_000, Address::ALL_ZEROS, Address([9; 20]));

        let mut update = StateUpdate::new();
        apply_send_shares(&state, &rwtxn, &send, &mut update)?;
        assert!(apply_send_shares(&state, &rwtxn, &send, &mut update).is_err());

        let mut simulation = TradeSimulation::default();
        simulation.apply(&state, &archive, &rwtxn, &send)?;
        assert!(simulation.apply(&state, &archive, &rwtxn, &send).is_err());
        Ok(())
    }

    /// A buyer's coins pay the seller, whose actor proof sends the shares
    #[test]
    fn sale_in_one_tx() -> anyhow::Result<()> {
        let TradingFixture {
            env, state, market, ..
        } = trading_fixture();
        let mut rwtxn = env.write_txn()?;
        funded_trading_fixture(&mut rwtxn, &state, &market)?;
        let seller = Address::ALL_ZEROS;
        let buyer = Address([9; 20]);
        let mut sale = send_shares(&market, 500, seller, buyer);
        sale.spent_utxos[0] = Output {
            address: buyer,
            content: OutputContent::Value(bitcoin::Amount::from_sat(5_000)),
        };
        sale.transaction.outputs = vec![Output {
            address: seller,
            content: OutputContent::Value(bitcoin::Amount::from_sat(4_000)),
        }]
        .into();
        let validate = |tx: &FilledTransaction| {
            crate::validation::MarketValidator::validate_send_shares(
                &state, &rwtxn, tx,
            )
        };
        assert!(validate(&sale).is_err());

        sale.actor_address = Some(seller);
        validate(&sale)?;
        assert_eq!(
            crate::validation::miner_fee(&sale)?.to_sat(),
            1_000 - market.step_fee_sats
        );
        Ok(())
    }
}
