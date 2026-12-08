//! Share sends and channel transactions

use std::collections::{BTreeMap, btree_map};

use sneed::{RoTxn, RwTxn};

use crate::{
    state::{
        Error, State,
        channels::{
            self, Channel, ChannelUndoEntry, CloseAction, Ending,
            SettledPayout, Signatures, check_opening,
        },
        markets::{MarketId, MarketState, utxos::UtxoManager},
    },
    types::{
        AccumulatorDiff, Address, FilledTransaction, OutPoint, TxData,
        channel::{ChannelId, SignedChannelState},
        state::MarketUtxoReason,
    },
};

use super::{ChannelOp, StateUpdate, TradeShareDelta, revert_delete_utxo};

/// Record the settlement payouts that went to channels, so each channel can
/// find them when it pays out
pub(super) fn record_channel_settlements(
    state: &State,
    rwtxn: &mut RwTxn,
    summary: &crate::state::markets::MarketPayoutSummary,
    height: u32,
    before: &mut Vec<(ChannelId, Channel)>,
) -> Result<(), Error> {
    let mut paid: BTreeMap<ChannelId, Option<Channel>> = BTreeMap::new();
    for (sequence, payout) in (0u32..).zip(&summary.payouts) {
        if payout.payout_sats == 0 {
            continue;
        }
        let id = ChannelId(payout.address.0);
        let channel = match paid.entry(id) {
            btree_map::Entry::Occupied(entry) => entry.into_mut(),
            btree_map::Entry::Vacant(entry) => {
                let channel = state
                    .channels
                    .try_get(rwtxn, &id)?
                    .filter(|channel| channel.market_id == payout.market_id);
                before.extend(channel.clone().map(|channel| (id, channel)));
                entry.insert(channel)
            }
        };
        let Some(channel) = channel else {
            continue;
        };
        channel.settled.push(SettledPayout {
            outcome_index: payout.outcome_index,
            outpoint: super::super::payouts::generate_share_payout_outpoint(
                &payout.market_id,
                &payout.address,
                height,
                sequence,
            ),
            sats: payout.payout_sats,
        });
    }
    for (id, channel) in &paid {
        if let Some(channel) = channel {
            state.channels.put(rwtxn, id, channel)?;
        }
    }
    Ok(())
}

/// Revert the records and the outputs of a block's channel transactions,
/// last first. Returns their share moves, negated.
pub(super) fn revert_channel_txs(
    state: &State,
    rwtxn: &mut RwTxn,
    accumulator_diff: &mut AccumulatorDiff,
    height: u32,
    entries: Vec<ChannelUndoEntry>,
) -> Result<Vec<TradeShareDelta>, Error> {
    let market_utxos = state
        .market_utxos
        .try_get(rwtxn, &height)?
        .unwrap_or_default();
    for paid in market_utxos
        .creates
        .iter()
        .filter(|utxo| utxo.reason == MarketUtxoReason::ChannelPayout)
    {
        revert_delete_utxo(state, rwtxn, accumulator_diff, &paid.outpoint)?;
    }
    for held in market_utxos
        .deletes
        .iter()
        .filter(|utxo| utxo.reason == MarketUtxoReason::ChannelFunds)
    {
        state.insert_utxo(
            rwtxn,
            &held.outpoint,
            &held.output,
            accumulator_diff,
        )?;
    }
    let mut share_deltas = Vec::new();
    for entry in entries.into_iter().rev() {
        match &entry.before {
            Some(channel) => {
                state.channels.put(rwtxn, &entry.channel_id, channel)?;
            }
            None => {
                state.channels.delete(rwtxn, &entry.channel_id)?;
            }
        }
        share_deltas.extend(entry.share_reverts);
    }
    Ok(share_deltas)
}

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
    let dest_channel = ChannelId(send.dest.0);
    if state.try_get_channel(rotxn, &dest_channel)?.is_some()
        || state_update
            .channel_ops
            .iter()
            .any(|op| op.channel_id == dest_channel)
    {
        return Err(Error::InvalidTransaction {
            reason: "Cannot send shares to a channel".to_string(),
        });
    }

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

/// Check a `ChannelOpen` as a block holding nothing else would apply it
pub(crate) fn check_channel_open(
    state: &State,
    rotxn: &RoTxn,
    filled_tx: &FilledTransaction,
) -> Result<(), Error> {
    apply_channel_open(state, rotxn, filled_tx, &mut StateUpdate::new())
}

/// Check the end of a channel as a block holding nothing else would
/// apply it
pub(crate) fn check_channel_end(
    state: &State,
    rotxn: &RoTxn,
    id: ChannelId,
    channel: Channel,
    ending: &Ending,
) -> Result<(), Error> {
    end_channel(state, rotxn, id, channel, ending, &mut StateUpdate::new())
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

/// Move shares between a channel and a party, in the block so far
pub(super) fn move_channel_shares(
    state_update: &mut StateUpdate,
    share_reverts: &mut Vec<TradeShareDelta>,
    from: Address,
    to: Address,
    market_id: MarketId,
    outcome_index: u32,
    shares: i64,
) {
    for (address, shares) in [(from, -shares), (to, shares)] {
        state_update.add_share_account_change(
            address,
            market_id,
            outcome_index,
            shares,
        );
        share_reverts.push(TradeShareDelta {
            address,
            market_id,
            outcome_index,
            share_delta: -shares,
        });
    }
}

/// Open a channel: move each party's opening shares to the channel's address,
/// checking them against the block so far
pub(super) fn apply_channel_open(
    state: &State,
    rotxn: &RoTxn,
    filled_tx: &FilledTransaction,
    state_update: &mut StateUpdate,
) -> Result<(), Error> {
    let Some(TxData::ChannelOpen {
        market_id,
        parties,
        opening,
        window,
    }) = &filled_tx.transaction.data
    else {
        return Err(Error::InvalidTransaction {
            reason: "Not a channel open".to_string(),
        });
    };
    let market = existing_market(state, rotxn, market_id)?;
    let id = filled_tx.transaction.channel_id().ok_or_else(|| {
        Error::InvalidTransaction {
            reason: "A channel open needs an input".to_string(),
        }
    })?;
    let opened = check_opening(
        id,
        parties,
        opening,
        *window,
        market.shares().len(),
        market.step_fee_sats,
        filled_tx.transaction.outputs.as_slice(),
    )?;
    let mut put_in = Vec::new();
    for (party, balance) in parties.iter().zip(opening) {
        let account = state.markets().get_user_share_account(rotxn, party)?;
        for (outcome_index, count) in (0u32..).zip(&balance.shares) {
            let shares = share_count(*count)?;
            if shares == 0 {
                continue;
            }
            let effective = state_update.effective_position(
                account.as_ref(),
                *party,
                *market_id,
                outcome_index,
            )?;
            if effective < shares {
                return Err(Error::InvalidTransaction {
                    reason: format!(
                        "Insufficient shares: {party} opens a channel with \
                         {shares} but owns {effective} of outcome \
                         {outcome_index}"
                    ),
                });
            }
            put_in.push((*party, outcome_index, shares));
        }
    }
    let mut share_reverts = Vec::new();
    for (party, outcome_index, shares) in put_in {
        move_channel_shares(
            state_update,
            &mut share_reverts,
            party,
            id.address(),
            *market_id,
            outcome_index,
            shares,
        );
    }
    state_update.channel_ops.push(ChannelOp {
        channel_id: id,
        before: None,
        after: Some(Channel {
            market_id: *market_id,
            parties: *parties,
            window: *window,
            step_fee_sats: market.step_fee_sats,
            reserve_sats: opened.reserve_sats,
            opening: opening.clone(),
            funding: OutPoint::Regular {
                txid: filled_tx.txid(),
                vout: opened.funding_vout,
            },
            settled: Vec::new(),
            pending: None,
        }),
        payout: None,
        share_reverts,
    });
    Ok(())
}

/// End a channel: return its shares while the market trades, and credit its
/// fee to the market
pub(super) fn end_channel(
    state: &State,
    rotxn: &RoTxn,
    id: ChannelId,
    channel: Channel,
    ending: &Ending,
    state_update: &mut StateUpdate,
) -> Result<(), Error> {
    let market = existing_market(state, rotxn, &channel.market_id)?;
    let payout =
        channel.payout(ending, market.state() != MarketState::Trading)?;
    let mut share_reverts = Vec::new();
    for (party, shares) in channel.parties.iter().zip(&payout.shares) {
        for (outcome_index, count) in (0u32..).zip(shares) {
            let shares = share_count(*count)?;
            if shares == 0 {
                continue;
            }
            move_channel_shares(
                state_update,
                &mut share_reverts,
                id.address(),
                *party,
                channel.market_id,
                outcome_index,
                shares,
            );
        }
    }
    if payout.fee_sats > 0 {
        state_update
            .fee_credits
            .push((channel.market_id, payout.fee_sats));
    }
    state_update.channel_ops.push(ChannelOp {
        channel_id: id,
        before: Some(channel),
        after: None,
        payout: Some(payout),
        share_reverts,
    });
    Ok(())
}

/// Apply a `ChannelClose` that validation accepted, signature included
pub(super) fn apply_channel_close(
    state: &State,
    rotxn: &RoTxn,
    id: ChannelId,
    closer: Address,
    signed: Option<&SignedChannelState>,
    state_update: &mut StateUpdate,
    height: u32,
) -> Result<(), Error> {
    let channel = state.get_channel(rotxn, &id)?;
    let closer = channel
        .party(closer)
        .ok_or(channels::Error::CloserNotAParty)?;
    match channel.close_with(id, closer, signed, height, Signatures::Trusted)? {
        CloseAction::Pend(pending) => {
            state_update.channel_ops.push(ChannelOp {
                channel_id: id,
                after: Some(Channel {
                    pending: Some(pending),
                    ..channel.clone()
                }),
                before: Some(channel),
                payout: None,
                share_reverts: Vec::new(),
            });
            Ok(())
        }
        CloseAction::PayOut(ending) => {
            end_channel(state, rotxn, id, channel, &ending, state_update)
        }
    }
}

/// Apply a `ChannelPunish` that validation accepted, signatures included
pub(super) fn apply_channel_punish(
    state: &State,
    rotxn: &RoTxn,
    id: ChannelId,
    first: Option<&SignedChannelState>,
    second: &SignedChannelState,
    state_update: &mut StateUpdate,
) -> Result<(), Error> {
    let channel = state.get_channel(rotxn, &id)?;
    let guilty = channel.punish_with(id, first, second, Signatures::Trusted)?;
    end_channel(
        state,
        rotxn,
        id,
        channel,
        &Ending::Guilt { guilty },
        state_update,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::markets::block::market::apply_market_creation;
    use crate::state::markets::block::pools::revert_consolidation;
    use crate::state::markets::block::trade::{TradeSimulation, apply_trade};
    use crate::state::markets::block::{
        ConnectContext, StateUpdate, TradeApplyResult, connect_end,
        connect_txs, disconnect_begin, disconnect_end, disconnect_tx,
    };
    use crate::{
        state::{
            Error, State,
            channels::{Party, payout_outpoint},
            markets::utxos::UtxoManager,
        },
        types::{
            AccumulatorDiff, Address, FilledTransaction, GetValue as _,
            OutPoint, OutPointKey, Output, OutputContent, ShareDelta,
            Transaction, TxData,
            channel::ChannelId,
            state::{MarketUtxo, MarketUtxoChanges, MarketUtxoReason},
        },
    };
    use sneed::{RoTxn, RwTxn};
    use std::collections::{HashMap, HashSet};

    use crate::state::markets::block::test_util::{
        TradingFixture, bitcoin_input, filled_tx, funded_trading_fixture,
        position, send_shares, trading_fixture,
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

    const CHANNEL_SATS: u64 = 15_000;
    const CHANNEL_SHARES: u64 = 15_000;
    const CHANNEL_WINDOW: u32 = 6;

    fn party(party: u8) -> Address {
        crate::state::channels::test_util::address(party + 1)
    }

    fn value_output(address: Address, sats: u64) -> Output {
        Output {
            address,
            content: OutputContent::Value(bitcoin::Amount::from_sat(sats)),
        }
    }

    /// A transaction that spends one coin of `payer`, named by `seed`
    fn channel_tx(
        seed: u8,
        payer: Address,
        input_sats: u64,
        outputs: Vec<Output>,
        actor: Option<Address>,
        data: TxData,
    ) -> FilledTransaction {
        FilledTransaction {
            transaction: Transaction {
                inputs: vec![(
                    OutPoint::Regular {
                        txid: crate::types::Txid([seed; 32]),
                        vout: 0,
                    },
                    [seed; 32],
                )]
                .into(),
                outputs: outputs.into(),
                data: Some(data),
                ..Default::default()
            },
            spent_utxos: vec![value_output(payer, input_sats)],
            actor_address: actor,
        }
    }

    fn channel_opening() -> [crate::types::channel::ChannelBalance; 2] {
        use crate::types::channel::ChannelBalance;
        [
            ChannelBalance {
                sats: 2_000,
                shares: vec![0, CHANNEL_SHARES],
            },
            ChannelBalance {
                sats: CHANNEL_SATS - 2_000,
                shares: vec![0, 0],
            },
        ]
    }

    fn open_tx(market: &crate::state::Market) -> FilledTransaction {
        open_tx_spending(0x20, market)
    }

    /// Party 1 funds the channel with the coin named by `seed`; party 0
    /// releases its shares as the actor
    fn open_tx_spending(
        seed: u8,
        market: &crate::state::Market,
    ) -> FilledTransaction {
        let data = TxData::ChannelOpen {
            market_id: market.id,
            parties: [party(0), party(1)],
            opening: channel_opening(),
            window: CHANNEL_WINDOW,
        };
        let mut tx = channel_tx(
            seed,
            party(1),
            CHANNEL_SATS + 1_000,
            Vec::new(),
            Some(party(0)),
            data,
        );
        let id = tx.transaction.channel_id().unwrap();
        tx.transaction.outputs =
            vec![value_output(id.address(), CHANNEL_SATS)].into();
        tx
    }

    /// State `number`, in which party 0 has sold 1,000 shares for 750 sats
    /// and party 1 bears the fee, signed by `signer`
    fn signed_state(
        id: ChannelId,
        signer: u8,
        number: u64,
        r#type: crate::types::channel::ChannelStateType,
    ) -> Box<crate::types::channel::SignedChannelState> {
        signed_split(id, signer, number, r#type, 2_750)
    }

    /// State `number`, in which party 0 holds `first_sats` after selling
    /// 1,000 shares and party 1 bears the fee, signed by `signer`
    fn signed_split(
        id: ChannelId,
        signer: u8,
        number: u64,
        r#type: crate::types::channel::ChannelStateType,
        first_sats: u64,
    ) -> Box<crate::types::channel::SignedChannelState> {
        use crate::types::channel::{ChannelBalance, ChannelState};

        Box::new(crate::state::channels::test_util::sign(
            signer + 1,
            ChannelState {
                channel_id: id,
                number,
                r#type,
                balances: [
                    ChannelBalance {
                        sats: first_sats,
                        shares: vec![0, CHANNEL_SHARES - 1_000],
                    },
                    ChannelBalance {
                        sats: CHANNEL_SATS - first_sats - 10 * (number - 1),
                        shares: vec![0, 1_000],
                    },
                ],
            },
        ))
    }

    fn punish_tx(
        seed: u8,
        id: ChannelId,
        first: Option<Box<crate::types::channel::SignedChannelState>>,
        second: Box<crate::types::channel::SignedChannelState>,
    ) -> FilledTransaction {
        channel_tx(
            seed,
            Address([7; 20]),
            1_000,
            Vec::new(),
            None,
            TxData::ChannelPunish {
                channel_id: id,
                first,
                second,
            },
        )
    }

    fn close_tx(
        seed: u8,
        id: ChannelId,
        closer: u8,
        state: Option<Box<crate::types::channel::SignedChannelState>>,
    ) -> FilledTransaction {
        channel_tx(
            seed,
            party(closer),
            1_000,
            Vec::new(),
            None,
            TxData::ChannelClose {
                channel_id: id,
                closer: party(closer),
                state,
            },
        )
    }

    /// A trading market in which party 0 owns the shares the channel opens
    /// with
    fn channel_fixture()
    -> anyhow::Result<(TradingFixture, ChannelId, AccumulatorDiff)> {
        let fixture = trading_fixture();
        let mut rwtxn = fixture.env.write_txn()?;
        let leaves = funded_trading_fixture(
            &mut rwtxn,
            &fixture.state,
            &fixture.market,
        )?;
        let markets = fixture.state.markets();
        let shares = CHANNEL_SHARES as i64;
        markets.remove_shares_from_account(
            &mut rwtxn,
            &Address::ALL_ZEROS,
            &fixture.market.id,
            1,
            shares,
            0,
        )?;
        markets.add_shares_to_account(
            &mut rwtxn,
            &party(0),
            fixture.market.id,
            1,
            shares,
            0,
        )?;
        rwtxn.commit()?;
        let id = open_tx(&fixture.market).transaction.channel_id().unwrap();
        Ok((fixture, id, leaves))
    }

    fn validate_channel_tx(
        fixture: &TradingFixture,
        rotxn: &RoTxn,
        tx: &FilledTransaction,
        height: u32,
    ) -> Result<Option<bitcoin::Amount>, Error> {
        crate::validation::validate_market_transaction(
            &fixture.state,
            rotxn,
            tx,
            &fixture.archive,
            Some(height),
        )
    }

    /// Validate and connect a block of transactions at `height`, with the
    /// UTXO writes that block connection makes around the market code
    fn connect_channel_block(
        fixture: &TradingFixture,
        rwtxn: &mut RwTxn,
        txs: &[FilledTransaction],
        height: u32,
    ) -> anyhow::Result<AccumulatorDiff> {
        use crate::types::{InPoint, SpentOutput};

        let state = &fixture.state;
        for tx in txs {
            validate_channel_tx(fixture, rwtxn, tx, height)?;
        }
        let ctxt = ConnectContext {
            height,
            mainchain_timestamp: 0,
            genesis_ts: 0,
            current_period: 0,
        };
        let market_txs =
            connect_txs(state, rwtxn, &ctxt, txs, bitcoin::Amount::ZERO)?;
        let mut diff = AccumulatorDiff::default();
        for tx in txs {
            let txid = tx.txid();
            for ((vin, (outpoint, _)), output) in (0u32..)
                .zip(tx.transaction.inputs.iter())
                .zip(&tx.spent_utxos)
            {
                state.stxos.put(
                    rwtxn,
                    &OutPointKey::from(outpoint),
                    &SpentOutput {
                        output: output.clone(),
                        inpoint: InPoint::Regular { txid, vin },
                    },
                )?;
            }
            for (outpoint, output) in tx.transaction.outputs_by_outpoint() {
                state.insert_utxo(rwtxn, &outpoint, &output, &mut diff)?;
            }
        }
        connect_end(state, rwtxn, &mut diff, ctxt, market_txs)?;
        state.height.put(rwtxn, &(), &height)?;
        Ok(diff)
    }

    /// Disconnect the block that `connect_channel_block` connected at
    /// `height`
    fn disconnect_channel_block(
        fixture: &TradingFixture,
        rwtxn: &mut RwTxn,
        txs: &[FilledTransaction],
        height: u32,
        previous_height: u32,
    ) -> anyhow::Result<()> {
        let state = &fixture.state;
        let mut diff = AccumulatorDiff::default();
        let (skipped, mut deltas) =
            disconnect_begin(state, rwtxn, &mut diff, height)?;
        for tx in txs.iter().rev() {
            disconnect_tx(
                state,
                rwtxn,
                &mut diff,
                &tx.transaction,
                &mut deltas,
            )?;
            for (outpoint, _) in tx.transaction.outputs_by_outpoint() {
                state.delete_utxo(rwtxn, &outpoint, &mut diff)?;
            }
            for (outpoint, _) in tx.transaction.inputs.iter() {
                state.stxos.delete(rwtxn, &OutPointKey::from(outpoint))?;
            }
        }
        disconnect_end(state, rwtxn, height, &skipped, deltas)?;
        state.height.put(rwtxn, &(), &previous_height)?;
        Ok(())
    }

    fn roots_after(
        leaves: &AccumulatorDiff,
        diffs: &[AccumulatorDiff],
    ) -> anyhow::Result<Vec<crate::types::UtreexoNodeHash>> {
        let mut accumulator = crate::types::Accumulator::default();
        for diff in std::iter::once(leaves).chain(diffs) {
            accumulator.apply_diff(diff.clone())?;
        }
        Ok(accumulator.get_roots())
    }

    fn utxo_sats(
        state: &State,
        rotxn: &RoTxn,
        outpoint: &OutPoint,
    ) -> anyhow::Result<Option<u64>> {
        Ok(state
            .utxos
            .try_get(rotxn, &OutPointKey::from(outpoint))?
            .map(|output| output.get_value().to_sat()))
    }

    fn fee_pool_sats(
        state: &State,
        rotxn: &RoTxn,
        market: &crate::state::Market,
    ) -> anyhow::Result<u64> {
        let Some(outpoint) = state
            .markets()
            .get_market_funds_utxo(rotxn, &market.id, true)?
        else {
            return Ok(0);
        };
        Ok(utxo_sats(state, rotxn, &outpoint)?.unwrap_or(0))
    }

    /// An open and a close at state 3 pay two step fees and roll back
    #[test]
    fn channel_round_trips() -> anyhow::Result<()> {
        use crate::types::channel::ChannelStateType;

        let (fixture, id, _) = channel_fixture()?;
        let market = &fixture.market;
        let open = open_tx(market);
        let funding = OutPoint::Regular {
            txid: open.txid(),
            vout: 0,
        };
        assert_round_trip(&[(1, vec![open.clone()])], &|state, rotxn, id| {
            let channel = state.try_get_channel(rotxn, &id)?.unwrap();
            assert_eq!(channel.funding, funding);
            assert_eq!(channel.reserve_sats, 1_000);
            assert_eq!(channel.step_fee_sats, market.step_fee_sats);
            assert_eq!(position(state, rotxn, &party(0), market)?, 0);
            assert_eq!(
                position(state, rotxn, &id.address(), market)?,
                CHANNEL_SHARES as i64
            );
            Ok(())
        })?;

        let close = close_tx(
            0x21,
            id,
            1,
            Some(signed_state(id, 0, 3, ChannelStateType::Close)),
        );
        let blocks = [(1, vec![open]), (2, vec![close])];
        assert_round_trip(&blocks, &|state, rotxn, id| {
            assert!(state.try_get_channel(rotxn, &id)?.is_none());
            assert_eq!(position(state, rotxn, &party(0), market)?, 14_000);
            assert_eq!(position(state, rotxn, &party(1), market)?, 1_000);
            assert_eq!(position(state, rotxn, &id.address(), market)?, 0);
            assert_eq!(utxo_sats(state, rotxn, &funding)?, None);
            assert_eq!(
                utxo_sats(state, rotxn, &payout_outpoint(&id, Party::Zero))?,
                Some(2_750)
            );
            assert_eq!(
                utxo_sats(state, rotxn, &payout_outpoint(&id, Party::One))?,
                Some(CHANNEL_SATS - 2_750 - 20)
            );
            assert_eq!(fee_pool_sats(state, rotxn, market)?, 20);
            let changes = state.market_utxos.try_get(rotxn, &2)?.unwrap();
            let reasons = |utxos: &[MarketUtxo], reason| {
                utxos.iter().filter(|utxo| utxo.reason == reason).count()
            };
            assert_eq!(
                reasons(&changes.deletes, MarketUtxoReason::ChannelFunds),
                1
            );
            assert_eq!(
                reasons(&changes.creates, MarketUtxoReason::ChannelPayout),
                2
            );
            Ok(())
        })
    }

    fn one(tx: &FilledTransaction) -> &[FilledTransaction] {
        std::slice::from_ref(tx)
    }

    /// A market over one decision, with the decision that settles it
    struct SettlingMarket {
        market: crate::state::Market,
        decision_id: crate::state::decisions::DecisionId,
        decision: crate::state::decisions::Decision,
    }

    /// Add a market in which party 0 holds the shares of outcome 1 that
    /// `channels` openings take
    fn settling_market(
        state: &State,
        rwtxn: &mut RwTxn,
        channels: u64,
    ) -> anyhow::Result<SettlingMarket> {
        use crate::state::MarketBuilder;
        use crate::state::decisions::{Decision, DecisionId, DecisionType};
        use crate::state::markets::{
            DimensionSpec, generate_market_treasury_address,
        };

        let held = (channels * CHANNEL_SHARES) as i64;
        let decision_id = DecisionId::new(false, 0, 0)?;
        let decision = Decision::new(
            Address::ALL_ZEROS.0,
            DecisionType::Binary,
            "Settles".to_string(),
            "Desc".to_string(),
            None,
            None,
            vec![],
        )?;
        let mut market =
            MarketBuilder::new("Settles".to_string(), Address::ALL_ZEROS)
                .with_dimensions(vec![DimensionSpec::Single(decision_id)])
                .build(
                    0,
                    None,
                    &HashMap::from([(decision_id, decision.clone())]),
                )?;
        market.liquidity_base_sats = 10_000;
        market.shares = ndarray::Array1::from(vec![5_000, held]);
        state.markets().add_market(rwtxn, &market)?;
        state.markets().add_shares_to_account(
            rwtxn,
            &Address::ALL_ZEROS,
            market.id,
            0,
            5_000,
            0,
        )?;
        state.markets().add_shares_to_account(
            rwtxn,
            &party(0),
            market.id,
            1,
            held,
            0,
        )?;
        let treasury = OutPoint::Regular {
            txid: crate::types::Txid([0x31; 32]),
            vout: 0,
        };
        state.insert_utxo(
            rwtxn,
            &treasury,
            &Output {
                address: generate_market_treasury_address(&market.id),
                content: OutputContent::MarketFunds {
                    market_id: market.id.0,
                    amount: bitcoin::Amount::from_sat(
                        10_000 + channels * CHANNEL_SHARES,
                    ),
                    is_fee: false,
                },
            },
            &mut AccumulatorDiff::default(),
        )?;
        state
            .markets()
            .set_market_funds_utxo(rwtxn, &market.id, false, &treasury)?;
        Ok(SettlingMarket {
            market,
            decision_id,
            decision,
        })
    }

    /// Resolve the decision at outcome 1, so the next block settles the
    /// market
    fn resolve(
        state: &State,
        rwtxn: &mut RwTxn,
        settling: &SettlingMarket,
    ) -> anyhow::Result<()> {
        let decisions = state.decisions();
        let decision_id = settling.decision_id;
        decisions.claim_decision(
            rwtxn,
            decision_id,
            settling.decision.clone(),
            crate::types::Txid([0x30; 32]),
            Some(0),
        )?;
        decisions.transition_decision_to_voting(rwtxn, decision_id, 1)?;
        decisions.transition_decision_to_revealing(rwtxn, decision_id, 1)?;
        decisions.transition_decision_to_resolved(
            rwtxn,
            decision_id,
            1,
            1.0,
        )?;
        Ok(())
    }

    /// Channels open at settlement split or forfeit their payouts
    #[test]
    fn settles_while_open() -> anyhow::Result<()> {
        use crate::types::channel::ChannelStateType;

        let (fixture, _, _) = channel_fixture()?;
        let TradingFixture { env, state, .. } = &fixture;
        let mut rwtxn = env.write_txn()?;
        let settling = settling_market(state, &mut rwtxn, 2)?;
        let market = &settling.market;
        let first = open_tx(market);
        let id = first.transaction.channel_id().unwrap();
        let second = open_tx_spending(0x40, market);
        let second_id = second.transaction.channel_id().unwrap();
        connect_channel_block(&fixture, &mut rwtxn, &[first, second], 1)?;
        resolve(state, &mut rwtxn, &settling)?;

        connect_channel_block(&fixture, &mut rwtxn, &[], 2)?;
        let channel = state.try_get_channel(&rwtxn, &id)?.unwrap();
        assert_eq!(position(state, &rwtxn, &id.address(), market)?, 0);
        let [paid] = *channel.settled.as_slice() else {
            anyhow::bail!("expected one payout: {:?}", channel.settled);
        };
        assert_eq!(paid.outcome_index, 1);
        assert_eq!(utxo_sats(state, &rwtxn, &paid.outpoint)?, Some(paid.sats));
        let OutPoint::Payout { vout: sequence, .. } = paid.outpoint else {
            anyhow::bail!("expected a payout outpoint: {:?}", paid.outpoint);
        };
        assert_eq!(sequence, 1);
        let other = state.try_get_channel(&rwtxn, &second_id)?.unwrap();
        assert_eq!(other.settled.len(), 1);
        let undo = state.channel_undo.try_get(&rwtxn, &2)?.unwrap();
        assert_eq!(undo.settled.len(), 2);

        let close = close_tx(
            0x21,
            id,
            1,
            Some(signed_state(id, 0, 3, ChannelStateType::Close)),
        );
        let [other_paid] = *other.settled.as_slice() else {
            anyhow::bail!("expected one payout: {:?}", other.settled);
        };
        let punish = punish_tx(
            0x22,
            second_id,
            Some(signed_split(
                second_id,
                1,
                2,
                ChannelStateType::Update,
                2_750,
            )),
            signed_split(second_id, 1, 2, ChannelStateType::Update, 2_800),
        );
        let settled_block = [close.clone(), punish];
        connect_channel_block(&fixture, &mut rwtxn, &settled_block, 3)?;
        assert!(state.try_get_channel(&rwtxn, &second_id)?.is_none());
        assert_eq!(
            utxo_sats(
                state,
                &rwtxn,
                &payout_outpoint(&second_id, Party::Zero)
            )?,
            Some(CHANNEL_SATS - 1_000 + other_paid.sats)
        );
        assert_eq!(
            utxo_sats(state, &rwtxn, &payout_outpoint(&second_id, Party::One))?,
            None
        );
        assert_eq!(utxo_sats(state, &rwtxn, &other_paid.outpoint)?, None);
        let first_part = paid.sats * 14_000 / 15_000;
        assert_eq!(
            utxo_sats(state, &rwtxn, &payout_outpoint(&id, Party::Zero))?,
            Some(2_750 + first_part)
        );
        assert_eq!(
            utxo_sats(state, &rwtxn, &payout_outpoint(&id, Party::One))?,
            Some(CHANNEL_SATS - 2_750 - 20 + paid.sats - first_part)
        );
        assert_eq!(utxo_sats(state, &rwtxn, &paid.outpoint)?, None);
        assert_eq!(utxo_sats(state, &rwtxn, &channel.funding)?, None);
        assert_eq!(position(state, &rwtxn, &party(1), market)?, 0);
        assert_eq!(fee_pool_sats(state, &rwtxn, market)?, 0);

        disconnect_channel_block(&fixture, &mut rwtxn, &settled_block, 3, 2)?;
        assert_eq!(state.try_get_channel(&rwtxn, &id)?, Some(channel));
        assert_eq!(state.try_get_channel(&rwtxn, &second_id)?, Some(other));
        assert_eq!(
            utxo_sats(state, &rwtxn, &other_paid.outpoint)?,
            Some(other_paid.sats)
        );
        assert_eq!(utxo_sats(state, &rwtxn, &paid.outpoint)?, Some(paid.sats));
        disconnect_channel_block(&fixture, &mut rwtxn, &[], 2, 1)?;
        let reverted = state.try_get_channel(&rwtxn, &id)?.unwrap();
        assert!(reverted.settled.is_empty());
        assert_eq!(
            position(state, &rwtxn, &id.address(), market)?,
            CHANNEL_SHARES as i64
        );
        Ok(())
    }

    /// A close, a punishment, a post and an opening in the block that
    /// settles their market apply before the settlement and roll back
    /// with it
    #[test]
    fn settling_block_txs() -> anyhow::Result<()> {
        use crate::types::channel::ChannelStateType::{Close, Update};

        let (fixture, _, _) = channel_fixture()?;
        let TradingFixture { env, state, .. } = &fixture;
        let mut rwtxn = env.write_txn()?;
        let settling = settling_market(state, &mut rwtxn, 4)?;
        let market = &settling.market;
        let opens =
            [0x40, 0x41, 0x42, 0x43].map(|seed| open_tx_spending(seed, market));
        let [closed, punished, posted, late] = opens
            .each_ref()
            .map(|open| open.transaction.channel_id().unwrap());
        let [first, second, third, late_open] = opens;
        connect_channel_block(
            &fixture,
            &mut rwtxn,
            &[first, second, third],
            1,
        )?;
        resolve(state, &mut rwtxn, &settling)?;
        let before = state.get_utxos(&rwtxn)?;
        let open_channels = |rotxn: &RoTxn| state.get_channels(rotxn, None);
        let channels_before = open_channels(&rwtxn)?;

        let block = [
            close_tx(0x21, closed, 1, Some(signed_state(closed, 0, 3, Close))),
            punish_tx(
                0x22,
                punished,
                Some(signed_split(punished, 1, 2, Update, 2_750)),
                signed_split(punished, 1, 2, Update, 2_800),
            ),
            close_tx(0x23, posted, 1, None),
            late_open,
        ];
        let connect = |rwtxn: &mut RwTxn| -> anyhow::Result<_> {
            connect_channel_block(&fixture, rwtxn, &block, 2)?;
            Ok((state.get_utxos(rwtxn)?, open_channels(rwtxn)?))
        };
        let connected = connect(&mut rwtxn)?;

        for gone in [closed, punished] {
            assert!(state.try_get_channel(&rwtxn, &gone)?.is_none());
        }
        assert_eq!(
            utxo_sats(state, &rwtxn, &payout_outpoint(&closed, Party::Zero))?,
            Some(2_750)
        );
        assert_eq!(
            utxo_sats(state, &rwtxn, &payout_outpoint(&punished, Party::Zero))?,
            Some(CHANNEL_SATS - 1_000)
        );
        for (settled, pending) in [(posted, true), (late, false)] {
            let channel = state.try_get_channel(&rwtxn, &settled)?.unwrap();
            assert_eq!(channel.settled.len(), 1);
            assert_eq!(channel.pending.is_some(), pending);
            assert_eq!(position(state, &rwtxn, &settled.address(), market)?, 0);
        }
        let undo = state.channel_undo.try_get(&rwtxn, &2)?.unwrap();
        assert_eq!((undo.txs.len(), undo.settled.len()), (4, 2));

        disconnect_channel_block(&fixture, &mut rwtxn, &block, 2, 1)?;
        assert_eq!(state.get_utxos(&rwtxn)?, before);
        assert_eq!(open_channels(&rwtxn)?, channels_before);
        assert_eq!(
            position(state, &rwtxn, &party(0), market)?,
            CHANNEL_SHARES as i64
        );
        assert_eq!(connect(&mut rwtxn)?, connected);
        Ok(())
    }

    /// Shares that open a channel cannot also be sent in the same block
    #[test]
    fn open_spends_shares() -> anyhow::Result<()> {
        let (fixture, _, _) = channel_fixture()?;
        let TradingFixture {
            env,
            state,
            archive,
            market,
            ..
        } = &fixture;
        let rotxn = env.read_txn()?;
        let open = open_tx(market);
        let send = send_shares(market, 1, party(0), Address([9; 20]));

        let mut update = StateUpdate::new();
        apply_channel_open(state, &rotxn, &open, &mut update)?;
        assert!(apply_send_shares(state, &rotxn, &send, &mut update).is_err());

        let mut update = StateUpdate::new();
        apply_send_shares(state, &rotxn, &send, &mut update)?;
        assert!(apply_channel_open(state, &rotxn, &open, &mut update).is_err());

        let mut simulation = TradeSimulation::default();
        simulation.apply(state, archive, &rotxn, &open)?;
        assert!(simulation.apply(state, archive, &rotxn, &send).is_err());
        Ok(())
    }

    /// Shares cannot be sent to a channel that opens in the same block
    #[test]
    fn send_to_new_channel() -> anyhow::Result<()> {
        let (fixture, id, _) = channel_fixture()?;
        let TradingFixture {
            env,
            state,
            archive,
            market,
            ..
        } = &fixture;
        let rotxn = env.read_txn()?;
        let open = open_tx(market);
        let send = send_shares(market, 1, Address::ALL_ZEROS, id.address());

        let mut update = StateUpdate::new();
        apply_send_shares(state, &rotxn, &send, &mut update)?;
        let mut update = StateUpdate::new();
        apply_channel_open(state, &rotxn, &open, &mut update)?;
        assert!(apply_send_shares(state, &rotxn, &send, &mut update).is_err());

        let mut simulation = TradeSimulation::default();
        simulation.apply(state, archive, &rotxn, &open)?;
        assert!(simulation.apply(state, archive, &rotxn, &send).is_err());
        Ok(())
    }

    /// An opening that fails on its second outcome moves no shares
    #[test]
    fn failed_open_moves_nothing() -> anyhow::Result<()> {
        let (fixture, _, _) = channel_fixture()?;
        let TradingFixture {
            env, state, market, ..
        } = &fixture;
        let mut rwtxn = env.write_txn()?;
        state.markets().add_shares_to_account(
            &mut rwtxn,
            &party(0),
            market.id,
            0,
            5,
            0,
        )?;
        let mut open = open_tx(market);
        if let Some(TxData::ChannelOpen { opening, .. }) =
            &mut open.transaction.data
        {
            opening[0].shares = vec![5, CHANNEL_SHARES + 1];
        }
        let mut update = StateUpdate::new();
        assert!(apply_channel_open(state, &rwtxn, &open, &mut update).is_err());
        assert!(update.share_account_changes.is_empty());
        assert!(update.channel_ops.is_empty());
        Ok(())
    }

    /// Openings, closes and sends that break a channel rule are refused
    #[test]
    fn channel_rejections() -> anyhow::Result<()> {
        let (fixture, id, _) = channel_fixture()?;
        let TradingFixture {
            env, state, market, ..
        } = &fixture;
        let mut rwtxn = env.write_txn()?;
        let open = open_tx(market);
        let invalid = |rotxn: &RoTxn, tx: &FilledTransaction| {
            validate_channel_tx(&fixture, rotxn, tx, 1).is_err()
        };

        let mut unproven = open.clone();
        unproven.actor_address = None;
        assert!(invalid(&rwtxn, &unproven));
        state.markets().remove_shares_from_account(
            &mut rwtxn,
            &party(0),
            &market.id,
            1,
            1,
            0,
        )?;
        assert!(invalid(&rwtxn, &open));
        state.markets().add_shares_to_account(
            &mut rwtxn,
            &party(0),
            market.id,
            1,
            1,
            0,
        )?;
        assert!(invalid(&rwtxn, &close_tx(0x21, id, 1, None)));

        connect_channel_block(&fixture, &mut rwtxn, one(&open), 1)?;
        assert!(invalid(&rwtxn, &open));
        let mut stranger = close_tx(0x22, id, 1, None);
        if let Some(TxData::ChannelClose { closer, .. }) =
            &mut stranger.transaction.data
        {
            *closer = Address([7; 20]);
        }
        assert!(invalid(&rwtxn, &stranger));
        let mut unproven = close_tx(0x23, id, 1, None);
        unproven.spent_utxos[0].address = party(0);
        assert!(invalid(&rwtxn, &unproven));
        assert!(invalid(
            &rwtxn,
            &send_shares(market, 1, Address::ALL_ZEROS, id.address())
        ));
        Ok(())
    }

    /// Connect `blocks`, check the state with `check`, disconnect them all
    /// and compare the UTXO set, the channel and the shares with the start,
    /// then connect again and compare the roots
    fn assert_round_trip(
        blocks: &[(u32, Vec<FilledTransaction>)],
        check: &dyn Fn(&State, &RoTxn, ChannelId) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        let (fixture, id, leaves) = channel_fixture()?;
        let TradingFixture {
            env, state, market, ..
        } = &fixture;
        let mut rwtxn = env.write_txn()?;
        let holders = [party(0), party(1), id.address()];
        let snapshot = |rotxn: &RoTxn| -> anyhow::Result<_> {
            let mut shares = Vec::new();
            for holder in &holders {
                shares.push(position(state, rotxn, holder, market)?);
            }
            Ok((
                state.get_utxos(rotxn)?,
                shares,
                fee_pool_sats(state, rotxn, market)?,
            ))
        };
        let initial = snapshot(&rwtxn)?;
        let run = |rwtxn: &mut RwTxn| -> anyhow::Result<_> {
            let mut diffs = Vec::new();
            for (height, txs) in blocks {
                diffs.push(connect_channel_block(
                    &fixture, rwtxn, txs, *height,
                )?);
            }
            roots_after(&leaves, &diffs)
        };
        let roots = run(&mut rwtxn)?;
        check(state, &rwtxn, id)?;
        state.markets().verify_share_invariant(&rwtxn, &market.id)?;
        for (index, (height, txs)) in blocks.iter().enumerate().rev() {
            let previous =
                index.checked_sub(1).map_or(0, |index| blocks[index].0);
            disconnect_channel_block(
                &fixture, &mut rwtxn, txs, *height, previous,
            )?;
            assert!(state.channel_undo.try_get(&rwtxn, height)?.is_none());
        }
        assert!(state.try_get_channel(&rwtxn, &id)?.is_none());
        assert_eq!(snapshot(&rwtxn)?, initial);
        assert_eq!(run(&mut rwtxn)?, roots);
        Ok(())
    }

    fn opened() -> anyhow::Result<(FilledTransaction, ChannelId)> {
        let (fixture, id, _) = channel_fixture()?;
        Ok((open_tx(&fixture.market), id))
    }

    /// A post paid out after its window rolls back and replays
    #[test]
    fn lone_close_round_trips() -> anyhow::Result<()> {
        use crate::types::channel::ChannelStateType::Update;

        let (open, id) = opened()?;
        let post = close_tx(0x21, id, 1, Some(signed_state(id, 0, 2, Update)));
        let blocks = [
            (1, vec![open]),
            (2, vec![post]),
            (2 + CHANNEL_WINDOW, vec![close_tx(0x22, id, 1, None)]),
        ];
        assert_round_trip(&blocks, &|state, rotxn, id| {
            assert!(state.try_get_channel(rotxn, &id)?.is_none());
            assert_eq!(
                utxo_sats(state, rotxn, &payout_outpoint(&id, Party::One))?,
                Some(CHANNEL_SATS - 2_750 - 10)
            );
            Ok(())
        })
    }

    /// A post, its replacement and its acceptance roll back and replay
    #[test]
    fn replaced_post_round_trips() -> anyhow::Result<()> {
        use crate::types::channel::ChannelStateType::Update;

        let (open, id) = opened()?;
        let blocks = [
            (1, vec![open]),
            (
                2,
                vec![close_tx(
                    0x21,
                    id,
                    1,
                    Some(signed_state(id, 0, 2, Update)),
                )],
            ),
            (
                3,
                vec![close_tx(
                    0x22,
                    id,
                    0,
                    Some(signed_state(id, 1, 3, Update)),
                )],
            ),
            (4, vec![close_tx(0x23, id, 1, None)]),
        ];
        assert_round_trip(&blocks, &|state, rotxn, id| {
            assert!(state.try_get_channel(rotxn, &id)?.is_none());
            assert_eq!(
                utxo_sats(state, rotxn, &payout_outpoint(&id, Party::Zero))?,
                Some(2_750)
            );
            assert_eq!(
                utxo_sats(state, rotxn, &payout_outpoint(&id, Party::One))?,
                Some(CHANNEL_SATS - 2_750 - 20)
            );
            Ok(())
        })
    }

    /// A stale post and its punishment roll back and replay
    #[test]
    fn stale_post_round_trips() -> anyhow::Result<()> {
        use crate::types::channel::ChannelStateType::Update;

        let (open, id) = opened()?;
        let blocks = [
            (1, vec![open]),
            (2, vec![close_tx(0x21, id, 1, None)]),
            (
                3,
                vec![punish_tx(0x22, id, None, signed_state(id, 1, 3, Update))],
            ),
        ];
        assert_round_trip(&blocks, &|state, rotxn, id| {
            assert_eq!(
                utxo_sats(state, rotxn, &payout_outpoint(&id, Party::Zero))?,
                Some(CHANNEL_SATS - 1_000)
            );
            Ok(())
        })
    }

    /// Shares that open a channel cannot also be sold in the same block
    #[test]
    fn open_blocks_sell() -> anyhow::Result<()> {
        let (fixture, _, _) = channel_fixture()?;
        let TradingFixture {
            env,
            state,
            archive,
            market,
            tip,
            ..
        } = &fixture;
        let rotxn = env.read_txn()?;
        let open = open_tx(market);
        let sell = channel_tx(
            0x21,
            party(0),
            100_000,
            Vec::new(),
            None,
            TxData::Trade {
                market_id: market.id,
                deltas: vec![ShareDelta {
                    outcome_index: 1,
                    shares: -1,
                }],
                trader: party(0),
                max_cost: i64::MAX,
                tx_pow_nonce: None,
                prev_block_hash: *tip,
            },
        );

        let mut update = StateUpdate::new();
        apply_channel_open(state, &rotxn, &open, &mut update)?;
        assert!(apply_trade(state, &rotxn, &sell, &mut update).is_err());

        let mut update = StateUpdate::new();
        assert!(matches!(
            apply_trade(state, &rotxn, &sell, &mut update)?,
            TradeApplyResult::Applied
        ));
        assert!(apply_channel_open(state, &rotxn, &open, &mut update).is_err());

        let mut simulation = TradeSimulation::default();
        simulation.apply(state, archive, &rotxn, &open)?;
        assert!(simulation.apply(state, archive, &rotxn, &sell).is_err());
        Ok(())
    }

    /// A created market stores its step fee, and a channel copies it
    #[test]
    fn step_fee_reaches_channel() -> anyhow::Result<()> {
        use crate::state::decisions::{Decision, DecisionId, DecisionType};
        use crate::state::markets::DimensionSpec;

        const STEP_FEE: u64 = 250;

        let (fixture, _, _) = channel_fixture()?;
        let TradingFixture { env, state, .. } = &fixture;
        let mut rwtxn = env.write_txn()?;
        let decision_id = DecisionId::new(false, 0, 0)?;
        state.decisions().claim_decision(
            &mut rwtxn,
            decision_id,
            Decision::new(
                Address::ALL_ZEROS.0,
                DecisionType::Binary,
                "Fee".to_string(),
                "Desc".to_string(),
                None,
                None,
                vec![],
            )?,
            crate::types::Txid([0x30; 32]),
            Some(0),
        )?;
        let create = |step_fee_sats| {
            filled_tx(
                TxData::CreateMarket {
                    title: format!("Fee {step_fee_sats:?}"),
                    description: String::new(),
                    dimension_specs: vec![DimensionSpec::Single(decision_id)],
                    new_claims: Vec::new(),
                    trading_fee: None,
                    step_fee_sats,
                    tx_pow_hash_selector: None,
                    tx_pow_ordering: None,
                    tx_pow_difficulty: None,
                },
                100_000,
            )
        };
        let mut created = |step_fee_sats| -> anyhow::Result<_> {
            let mut update = StateUpdate::new();
            apply_market_creation(
                state,
                &mut rwtxn,
                &create(step_fee_sats),
                &mut update,
                1,
            )?;
            let [creation] = update.market_creations.as_slice() else {
                anyhow::bail!("expected one market");
            };
            Ok(creation.market.clone())
        };
        assert_eq!(
            created(None)?.step_fee_sats,
            crate::state::markets::DEFAULT_STEP_FEE_SATS
        );
        let mut market = created(Some(STEP_FEE))?;
        assert_eq!(market.step_fee_sats, STEP_FEE);

        market.liquidity_base_sats = 10_000;
        market.shares = ndarray::Array1::from(vec![0, CHANNEL_SHARES as i64]);
        state.markets().add_market(&mut rwtxn, &market)?;
        state.markets().add_shares_to_account(
            &mut rwtxn,
            &party(0),
            market.id,
            1,
            CHANNEL_SHARES as i64,
            0,
        )?;
        let open = open_tx(&market);
        let id = open.transaction.channel_id().unwrap();
        connect_channel_block(&fixture, &mut rwtxn, one(&open), 1)?;
        let channel = state.try_get_channel(&rwtxn, &id)?.unwrap();
        assert_eq!(channel.step_fee_sats, STEP_FEE);
        assert_eq!(channel.fee(3), Ok(2 * STEP_FEE));
        Ok(())
    }
}
