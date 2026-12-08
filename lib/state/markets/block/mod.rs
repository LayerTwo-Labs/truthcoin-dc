//! Market effects of connecting and disconnecting a block

use std::collections::{BTreeMap, HashMap, HashSet};

use sneed::{RoTxn, RwTxn};

use crate::{
    state::{
        Error, State,
        channels::{
            Channel, ChannelUndoData, ChannelUndoEntry, Party, Payout,
            payout_outpoint,
        },
        markets::{MarketId, utxos::UtxoManager},
    },
    types::{
        AccumulatorDiff, Address, Body, FilledTransaction, GetValue as _,
        MerkleRoot, OutPoint, OutPointKey, Output, OutputContent, Transaction,
        TxData,
        channel::ChannelId,
        state::{MarketUtxo, MarketUtxoChanges, MarketUtxoReason},
    },
};

use channel::{
    apply_channel_close, apply_channel_open, apply_channel_punish,
    apply_send_shares, record_channel_settlements, revert_channel_txs,
    share_count,
};
pub(crate) use channel::{
    check_channel_end, check_channel_open, check_send_shares, existing_market,
};
pub use market::compute_market_tags;
use market::{
    apply_amplify_beta, apply_decision_claim, apply_market_creation,
    revert_amplify_beta, revert_create_market, revert_decision_claim,
};
use pools::{
    consolidate_listing_fees, pay_out_listing_pool, revert_consensus,
    revert_consolidation, revert_listing_pools, revert_settlement,
};
pub(in crate::state) use trade::TradeShareDelta;
pub use trade::TradeSimulation;
use trade::{apply_trade, revert_trade_market_state};
use voting::{
    apply_reveal_ballot, apply_submit_ballot, apply_transfer_reputation,
    move_reputation, revert_reveal_ballot, revert_submit_ballot,
};

mod channel;
mod market;
mod pools;
#[cfg(test)]
mod test_util;
mod trade;
mod voting;

#[derive(Default)]
struct StateUpdate {
    market_updates: Vec<MarketStateUpdate>,
    market_creations: Vec<MarketCreation>,
    share_account_changes: HashMap<(Address, MarketId), HashMap<u32, i64>>,
    vote_submissions: Vec<VoteSubmission>,
    pending_trade_settlements: Vec<PendingTradeSettlement>,
    /// Listing fee outputs of the block's claims, with their periods
    listing_fee_outputs: Vec<(u32, OutPoint)>,
    fee_credits: Vec<(MarketId, u64)>,
    channel_ops: Vec<ChannelOp>,
}

/// What one channel transaction does to its channel
struct ChannelOp {
    channel_id: ChannelId,
    before: Option<Channel>,
    after: Option<Channel>,
    payout: Option<Payout>,
    share_reverts: Vec<TradeShareDelta>,
}

struct MarketStateUpdate {
    market_id: MarketId,
    legs: Vec<TradeLeg>,
}

/// One outcome a trade moves, with its share of the trade's volume
struct TradeLeg {
    outcome_index: usize,
    shares: i64,
    volume_sats: u64,
}

struct MarketCreation {
    market: crate::state::Market,
}

struct VoteSubmission {
    vote: crate::state::voting::types::Vote,
}

/// The money of a trade or an `AmplifyBeta` deposit, settled when the block
/// consolidates its market's treasury
pub struct PendingTradeSettlement {
    pub market_id: MarketId,
    pub trader_address: Address,
    pub input_value_sats: u64,
    pub buy_cost_sats: u64,
    pub sell_gross_sats: u64,
    pub fee_sats: u64,
    pub miner_fee_sats: u64,
    pub transaction_id: [u8; 32],
    pub is_amplify: bool,
}

pub enum TradeApplyResult {
    Applied,
    Skipped { reason: String },
}

impl StateUpdate {
    fn new() -> Self {
        Self::default()
    }

    fn record_listing_fees(&mut self, filled_tx: &FilledTransaction) {
        let txid = filled_tx.txid();
        self.listing_fee_outputs.extend(
            filled_tx.transaction.outputs.iter().enumerate().filter_map(
                |(vout, output)| match output.content {
                    OutputContent::ListingFees { period, .. } => Some((
                        period,
                        OutPoint::Regular {
                            txid,
                            vout: vout as u32,
                        },
                    )),
                    OutputContent::Value(_)
                    | OutputContent::Withdrawal { .. }
                    | OutputContent::MarketFunds { .. } => None,
                },
            ),
        );
    }

    fn verify_internal_consistency(&self) -> Result<(), Error> {
        let mut created_market_ids = std::collections::HashSet::new();
        for creation in &self.market_creations {
            if !created_market_ids.insert(creation.market.id) {
                return Err(Error::InvalidTransaction {
                    reason: format!(
                        "Duplicate market creation for ID: {:?}",
                        creation.market.id
                    ),
                });
            }
        }

        for update in &self.market_updates {
            if created_market_ids.contains(&update.market_id) {
                return Err(Error::InvalidTransaction {
                    reason: format!(
                        "Market {:?} cannot be both created and updated in same block",
                        update.market_id
                    ),
                });
            }
        }

        Ok(())
    }

    fn validate_all_changes(
        &self,
        state: &State,
        rotxn: &RoTxn,
    ) -> Result<(), Error> {
        self.verify_internal_consistency()?;

        for update in &self.market_updates {
            if state
                .markets()
                .get_market(rotxn, &update.market_id)?
                .is_none()
            {
                return Err(Error::InvalidTransaction {
                    reason: format!(
                        "Market {:?} does not exist",
                        update.market_id
                    ),
                });
            }
        }

        for creation in &self.market_creations {
            if state
                .markets()
                .get_market(rotxn, &creation.market.id)?
                .is_some()
            {
                return Err(Error::InvalidTransaction {
                    reason: format!(
                        "Market {:?} already exists",
                        creation.market.id
                    ),
                });
            }

            crate::validation::MarketValidator::validate_market_shares(
                creation.market.shares(),
            )?;
        }

        Ok(())
    }

    fn apply_all_changes(
        &self,
        state: &State,
        rwtxn: &mut RwTxn,
        accumulator_diff: &mut AccumulatorDiff,
        market_utxos: &mut MarketUtxoChanges,
        height: u32,
    ) -> Result<Option<crate::state::undo::ConsolidationUndoData>, Error> {
        for creation in &self.market_creations {
            state
                .markets()
                .add_market(rwtxn, &creation.market)
                .map_err(|_| Error::InvalidTransaction {
                    reason: "Failed to store market in database".to_string(),
                })?;
        }

        let mut legs_by_market: HashMap<MarketId, Vec<&TradeLeg>> =
            HashMap::new();
        for update in &self.market_updates {
            legs_by_market
                .entry(update.market_id)
                .or_default()
                .extend(&update.legs);
        }

        for (market_id, legs) in legs_by_market {
            let mut market = state
                .markets()
                .get_market(rwtxn, &market_id)?
                .ok_or_else(|| Error::InvalidTransaction {
                    reason: format!("Market {market_id:?} not found"),
                })?;

            let mut new_shares = market.shares().clone();

            for leg in legs {
                new_shares[leg.outcome_index] += leg.shares;
                market
                    .update_trading_volume(leg.outcome_index, leg.volume_sats)
                    .map_err(|e| Error::InvalidTransaction {
                        reason: format!("Failed to update volume: {e:?}"),
                    })?;
            }

            market
                .update_state(height, None, Some(new_shares), None)
                .map_err(|e| Error::InvalidTransaction {
                    reason: format!("Failed to update market state: {e:?}"),
                })?;

            state.markets().update_market(rwtxn, &market)?;
            state.clear_mempool_shares(rwtxn, &market_id)?;
        }

        let mut amplify_by_market: std::collections::HashMap<MarketId, u64> =
            std::collections::HashMap::new();
        for settlement in &self.pending_trade_settlements {
            if settlement.is_amplify {
                *amplify_by_market.entry(settlement.market_id).or_default() +=
                    settlement.buy_cost_sats;
            }
        }
        for (market_id, amount) in amplify_by_market {
            let mut market = state
                .markets()
                .get_market(rwtxn, &market_id)?
                .ok_or_else(|| Error::InvalidTransaction {
                    reason: format!("Market {market_id:?} not found"),
                })?;
            market.liquidity_base_sats = market
                .liquidity_base_sats
                .checked_add(amount)
                .ok_or_else(|| Error::InvalidTransaction {
                    reason: format!(
                        "Liquidity base overflow for market {market_id:?}"
                    ),
                })?;
            state.markets().update_market(rwtxn, &market)?;
        }

        for ((address, market_id), outcome_changes) in
            &self.share_account_changes
        {
            for (&outcome_index, &share_delta) in outcome_changes {
                if share_delta != 0 {
                    if share_delta > 0 {
                        state.markets().add_shares_to_account(
                            rwtxn,
                            address,
                            *market_id,
                            outcome_index,
                            share_delta,
                            height,
                        )?;
                    } else {
                        state.markets().remove_shares_from_account(
                            rwtxn,
                            address,
                            market_id,
                            outcome_index,
                            -share_delta,
                            height,
                        )?;
                    }
                }
            }
        }

        {
            let traded_markets: std::collections::HashSet<_> = self
                .share_account_changes
                .keys()
                .map(|(_, market_id)| *market_id)
                .collect();
            for market_id in &traded_markets {
                state.markets().verify_share_invariant(rwtxn, market_id)?;
            }
        }

        tracing::debug!(
            "apply_all_changes: Applying {} vote submissions",
            self.vote_submissions.len()
        );

        for submission in &self.vote_submissions {
            state
                .voting()
                .databases()
                .put_vote(rwtxn, &submission.vote)?;
        }

        let consolidation_undo = Self::consolidate_market_utxos(
            state,
            rwtxn,
            accumulator_diff,
            market_utxos,
            height,
            &self.pending_trade_settlements,
            &self.fee_credits,
        )?;

        Ok(consolidation_undo)
    }

    /// Write the channel records of the block and move the sats of each
    /// channel that ends
    fn apply_channel_ops(
        &mut self,
        state: &State,
        rwtxn: &mut RwTxn,
        accumulator_diff: &mut AccumulatorDiff,
        market_utxos: &mut MarketUtxoChanges,
    ) -> Result<Vec<ChannelUndoEntry>, Error> {
        let ops = std::mem::take(&mut self.channel_ops);
        let mut undo_entries = Vec::with_capacity(ops.len());
        for op in ops {
            match &op.after {
                Some(channel) => {
                    state.channels.put(rwtxn, &op.channel_id, channel)?;
                }
                None => {
                    state.channels.delete(rwtxn, &op.channel_id)?;
                }
            }
            if let (Some(channel), Some(payout)) = (&op.before, &op.payout) {
                let held = std::iter::once(&channel.funding)
                    .chain(channel.settled.iter().map(|paid| &paid.outpoint));
                for outpoint in held {
                    let deleted = state.delete_market_utxo(
                        rwtxn,
                        accumulator_diff,
                        market_utxos,
                        outpoint,
                        MarketUtxoReason::ChannelFunds,
                    )?;
                    if !deleted {
                        return Err(crate::state::error::NoUtxo {
                            outpoint: *outpoint,
                        }
                        .into());
                    }
                }
                for ((party, address), sats) in Party::BOTH
                    .into_iter()
                    .zip(&channel.parties)
                    .zip(payout.sats)
                {
                    if sats == 0 {
                        continue;
                    }
                    let outpoint = payout_outpoint(&op.channel_id, party);
                    state.insert_market_utxo(
                        rwtxn,
                        accumulator_diff,
                        market_utxos,
                        MarketUtxo {
                            outpoint,
                            output: Output {
                                address: *address,
                                content: OutputContent::Value(
                                    bitcoin::Amount::from_sat(sats),
                                ),
                            },
                            reason: MarketUtxoReason::ChannelPayout,
                        },
                    )?;
                }
            }
            undo_entries.push(ChannelUndoEntry {
                channel_id: op.channel_id,
                before: op.before,
                share_reverts: op.share_reverts,
            });
        }
        Ok(undo_entries)
    }

    pub fn generate_trade_change_outpoint(
        market_id: &MarketId,
        trader_address: &Address,
        transaction_id: [u8; 32],
    ) -> OutPoint {
        use blake3::Hasher;

        let mut hasher = Hasher::new();
        hasher.update(b"TRADE_CHANGE");
        hasher.update(&market_id.0);
        hasher.update(&trader_address.0);
        hasher.update(&transaction_id);

        let hash = hasher.finalize();
        let merkle_root = MerkleRoot::from(*hash.as_bytes());

        OutPoint::Payout {
            hash: merkle_root,
            vout: 0,
        }
    }

    fn consolidate_market_utxos(
        state: &State,
        rwtxn: &mut RwTxn,
        accumulator_diff: &mut AccumulatorDiff,
        market_utxos: &mut MarketUtxoChanges,
        height: u32,
        pending_trade_settlements: &[PendingTradeSettlement],
        fee_credits: &[(MarketId, u64)],
    ) -> Result<Option<crate::state::undo::ConsolidationUndoData>, Error> {
        use crate::state::markets::{
            generate_market_author_fee_address,
            generate_market_treasury_address,
        };
        use crate::types::{OutPoint, Output};
        use std::collections::BTreeSet;

        // Accumulator insertion order must match on every node.
        let markets_to_consolidate: BTreeSet<[u8; 6]> =
            pending_trade_settlements
                .iter()
                .map(|settlement| settlement.market_id.0)
                .chain(fee_credits.iter().map(|(market_id, _)| market_id.0))
                .collect();

        if markets_to_consolidate.is_empty() {
            return Ok(None);
        }

        let mut undo_entries = Vec::new();

        for market_id_bytes in &markets_to_consolidate {
            let market_id = MarketId::new(*market_id_bytes);

            let mut treasury_total = 0u64;
            let mut treasury_utxos_to_consume = Vec::new();
            let mut fee_total = 0u64;
            let mut fee_utxos_to_consume = Vec::new();

            let settlements: Vec<&PendingTradeSettlement> =
                pending_trade_settlements
                    .iter()
                    .filter(|settlement| settlement.market_id == market_id)
                    .collect();
            let moves_treasury = !settlements.is_empty();

            let old_treasury_pointer = state
                .markets()
                .get_market_funds_utxo(rwtxn, &market_id, false)?;
            let old_fee_pointer = state
                .markets()
                .get_market_funds_utxo(rwtxn, &market_id, true)?;
            // Capture old treasury UTXOs with their filled outputs
            let mut old_treasury_utxos_with_outputs = Vec::new();
            let mut old_fee_utxos_with_outputs = Vec::new();

            if moves_treasury
                && let Some(existing_outpoint) = old_treasury_pointer
                && let Some(utxo) = state
                    .utxos
                    .try_get(rwtxn, &OutPointKey::from(&existing_outpoint))?
            {
                treasury_total += utxo.get_value().to_sat();
                old_treasury_utxos_with_outputs.push((existing_outpoint, utxo));
                treasury_utxos_to_consume.push(existing_outpoint);
            }

            if let Some(existing_outpoint) = old_fee_pointer
                && let Some(utxo) = state
                    .utxos
                    .try_get(rwtxn, &OutPointKey::from(&existing_outpoint))?
            {
                fee_total += utxo.get_value().to_sat();
                old_fee_utxos_with_outputs.push((existing_outpoint, utxo));
                fee_utxos_to_consume.push(existing_outpoint);
            }

            let mut total_sell_gross = 0u64;
            for settlement in &settlements {
                treasury_total += settlement.buy_cost_sats;
                total_sell_gross += settlement.sell_gross_sats;
                fee_total += settlement.fee_sats;
            }
            fee_total = fee_credits
                .iter()
                .filter(|(credited, _)| *credited == market_id)
                .try_fold(fee_total, |total, (_, fee_sats)| {
                    total.checked_add(*fee_sats)
                })
                .ok_or_else(|| Error::InvalidTransaction {
                    reason: format!(
                        "Fee credit overflow for market {market_id:?}"
                    ),
                })?;

            let remaining_treasury = treasury_total
                .checked_sub(total_sell_gross)
                .ok_or_else(|| Error::InvalidTransaction {
                    reason: format!(
                        "Treasury underflow: sell gross {total_sell_gross} \
                         exceeds treasury {treasury_total} for market \
                         {market_id:?}",
                    ),
                })?;

            let mut new_treasury_utxo = None;
            let mut new_fee_utxo = None;
            let mut trade_change_utxos = Vec::new();

            for outpoint in &treasury_utxos_to_consume {
                state.delete_market_utxo(
                    rwtxn,
                    accumulator_diff,
                    market_utxos,
                    outpoint,
                    MarketUtxoReason::Treasury,
                )?;
            }
            if moves_treasury {
                state
                    .markets()
                    .clear_market_funds_utxo(rwtxn, &market_id, false)?;
            }

            for settlement in &settlements {
                let change = settlement
                    .input_value_sats
                    .checked_add(settlement.sell_gross_sats)
                    .and_then(|v| v.checked_sub(settlement.miner_fee_sats))
                    .and_then(|v| v.checked_sub(settlement.buy_cost_sats))
                    .and_then(|v| v.checked_sub(settlement.fee_sats))
                    .ok_or_else(|| Error::InvalidTransaction {
                        reason: format!(
                            "Trade change underflow: input {} + sell {} < \
                             miner fee {} + buy {} + market fee {}",
                            settlement.input_value_sats,
                            settlement.sell_gross_sats,
                            settlement.miner_fee_sats,
                            settlement.buy_cost_sats,
                            settlement.fee_sats,
                        ),
                    })?;
                if change > 0 {
                    let change_outpoint = Self::generate_trade_change_outpoint(
                        &market_id,
                        &settlement.trader_address,
                        settlement.transaction_id,
                    );
                    let change_output = Output {
                        address: settlement.trader_address,
                        content: OutputContent::Value(
                            bitcoin::Amount::from_sat(change),
                        ),
                    };
                    state.insert_market_utxo(
                        rwtxn,
                        accumulator_diff,
                        market_utxos,
                        MarketUtxo {
                            outpoint: change_outpoint,
                            output: change_output,
                            reason: MarketUtxoReason::TradeChange,
                        },
                    )?;
                    trade_change_utxos.push(change_outpoint);
                }
            }

            if remaining_treasury > 0 {
                let treasury_address =
                    generate_market_treasury_address(&market_id);
                let new_outpoint = OutPoint::MarketFunds {
                    market_id: *market_id_bytes,
                    block_height: height,
                    is_fee: false,
                };
                let new_output = Output {
                    address: treasury_address,
                    content: OutputContent::MarketFunds {
                        market_id: *market_id_bytes,
                        amount: bitcoin::Amount::from_sat(remaining_treasury),
                        is_fee: false,
                    },
                };
                state.insert_market_utxo(
                    rwtxn,
                    accumulator_diff,
                    market_utxos,
                    MarketUtxo {
                        outpoint: new_outpoint,
                        output: new_output,
                        reason: MarketUtxoReason::Treasury,
                    },
                )?;
                state.markets().set_market_funds_utxo(
                    rwtxn,
                    &market_id,
                    false,
                    &new_outpoint,
                )?;
                new_treasury_utxo = Some(new_outpoint);
            }

            if fee_total > 0 {
                for outpoint in &fee_utxos_to_consume {
                    state.delete_market_utxo(
                        rwtxn,
                        accumulator_diff,
                        market_utxos,
                        outpoint,
                        MarketUtxoReason::AuthorFee,
                    )?;
                }
                state
                    .markets()
                    .clear_market_funds_utxo(rwtxn, &market_id, true)?;

                let fee_address =
                    generate_market_author_fee_address(&market_id);
                let new_outpoint = OutPoint::MarketFunds {
                    market_id: *market_id_bytes,
                    block_height: height,
                    is_fee: true,
                };
                let new_output = Output {
                    address: fee_address,
                    content: OutputContent::MarketFunds {
                        market_id: *market_id_bytes,
                        amount: bitcoin::Amount::from_sat(fee_total),
                        is_fee: true,
                    },
                };
                state.insert_market_utxo(
                    rwtxn,
                    accumulator_diff,
                    market_utxos,
                    MarketUtxo {
                        outpoint: new_outpoint,
                        output: new_output,
                        reason: MarketUtxoReason::AuthorFee,
                    },
                )?;
                state.markets().set_market_funds_utxo(
                    rwtxn,
                    &market_id,
                    true,
                    &new_outpoint,
                )?;
                new_fee_utxo = Some(new_outpoint);
            }

            undo_entries.push(crate::state::undo::ConsolidationUndoEntry {
                market_id,
                old_treasury_utxos: old_treasury_utxos_with_outputs,
                old_fee_utxos: old_fee_utxos_with_outputs,
                old_treasury_pointer,
                old_fee_pointer,
                new_treasury_utxo,
                new_fee_utxo,
                trade_change_utxos,
            });
        }

        Ok(Some(crate::state::undo::ConsolidationUndoData {
            entries: undo_entries,
        }))
    }

    fn add_market_update(&mut self, update: MarketStateUpdate) {
        self.market_updates.push(update);
    }
    fn add_share_account_change(
        &mut self,
        address: Address,
        market_id: MarketId,
        outcome: u32,
        delta: i64,
    ) {
        *self
            .share_account_changes
            .entry((address, market_id))
            .or_default()
            .entry(outcome)
            .or_insert(0) += delta;
    }

    /// The shares an address holds of an outcome in the block so far
    fn effective_position(
        &self,
        account: Option<&crate::state::ShareAccount>,
        address: Address,
        market_id: MarketId,
        outcome: u32,
    ) -> Result<i64, Error> {
        let owned = account
            .map_or(0, |account| account.get_position(&market_id, outcome));
        let pending = self
            .share_account_changes
            .get(&(address, market_id))
            .and_then(|outcomes| outcomes.get(&outcome))
            .copied()
            .unwrap_or(0);
        owned
            .checked_add(pending)
            .ok_or_else(|| Error::InvalidTransaction {
                reason: "Share position overflow".to_string(),
            })
    }

    fn add_market_creation(&mut self, creation: MarketCreation) {
        self.market_creations.push(creation);
    }
    fn add_vote_submission(&mut self, vote: crate::state::voting::types::Vote) {
        self.vote_submissions.push(VoteSubmission { vote });
    }

    fn add_pending_trade_settlement(
        &mut self,
        settlement: PendingTradeSettlement,
    ) {
        self.pending_trade_settlements.push(settlement);
    }
}

/// Market data of a block that `connect_begin` reads before the coinbase
pub(in crate::state) struct ConnectContext {
    height: u32,
    mainchain_timestamp: u64,
    genesis_ts: u64,
    current_period: u32,
}

/// Start to connect the market effects of a block, before the coinbase
pub(in crate::state) fn connect_begin(
    state: &State,
    rwtxn: &mut RwTxn,
    body: &Body,
    height: u32,
    mainchain_timestamp: u64,
) -> Result<ConnectContext, Error> {
    if height == 0 {
        state
            .genesis_timestamp
            .put(rwtxn, &(), &mainchain_timestamp)?;
        let allocation = crate::state::reputation::genesis_allocation(
            state.genesis_reputation_to_miner,
            body,
        )?;
        for (address, reputation) in &allocation {
            state
                .reputation()
                .set_reputation(rwtxn, address, *reputation)?;
        }
        tracing::info!(
            "Genesis block: Initialized reputation for {} addresses",
            allocation.len()
        );
    }
    let genesis_ts = state.try_get_genesis_timestamp(rwtxn)?.unwrap_or(0);
    let prev_highest_minted = state
        .decisions()
        .get_highest_minted_period(rwtxn)?
        .unwrap_or(0);
    state.decisions().snapshot_period_pricing(rwtxn, height)?;
    state
        .minting_undo
        .put(rwtxn, &height, &prev_highest_minted)?;
    let current_period =
        crate::state::voting::period_calculator::get_current_period(
            mainchain_timestamp,
            Some(height),
            genesis_ts,
            state.decisions().get_config(),
        )?;
    let voting_needing_reveal = state
        .decisions()
        .get_voting_decisions_needing_reveal(rwtxn, current_period)?;
    for decision_id in voting_needing_reveal {
        state.decisions().transition_decision_to_revealing(
            rwtxn,
            decision_id,
            height,
        )?;
    }
    crate::validation::validate_coinbase_outputs(
        body.coinbase.outputs.as_slice(),
    )?;
    Ok(ConnectContext {
        height,
        mainchain_timestamp,
        genesis_ts,
        current_period,
    })
}

/// Market changes of the transactions of a block, and the indices of the
/// trades that the block skips
pub(in crate::state) struct ConnectTxs {
    state_update: StateUpdate,
    pub skipped_tx_indices: HashSet<usize>,
}

/// Apply the market data of each transaction. A trade that fails its price
/// limit is skipped: it changes no UTXO and no market.
pub(in crate::state) fn connect_txs(
    state: &State,
    rwtxn: &mut RwTxn,
    ctxt: &ConnectContext,
    filled_txs: &[FilledTransaction],
    coinbase_value: bitcoin::Amount,
) -> Result<ConnectTxs, Error> {
    let height = ctxt.height;
    let mut state_update = StateUpdate::new();
    let mut skipped_tx_indices: HashSet<usize> = HashSet::new();
    for (idx, filled_tx) in filled_txs.iter().enumerate() {
        match &filled_tx.transaction.data {
            Some(TxData::Trade { .. }) => {
                match apply_trade(state, rwtxn, filled_tx, &mut state_update)? {
                    TradeApplyResult::Applied => {}
                    TradeApplyResult::Skipped { reason } => {
                        tracing::info!(
                            "Trade tx {} skipped due to slippage: {}",
                            filled_tx.txid(),
                            reason
                        );
                        skipped_tx_indices.insert(idx);
                    }
                }
            }
            Some(TxData::CreateMarket { .. }) => {
                apply_market_creation(
                    state,
                    rwtxn,
                    filled_tx,
                    &mut state_update,
                    height,
                )?;
                state_update.record_listing_fees(filled_tx);
            }
            Some(TxData::ClaimDecision(_)) => {
                apply_decision_claim(state, rwtxn, filled_tx, height)?;
                state_update.record_listing_fees(filled_tx);
            }
            Some(TxData::SubmitBallot { .. }) => {
                apply_submit_ballot(state, rwtxn, filled_tx)?;
            }
            Some(TxData::RevealBallot { .. }) => {
                apply_reveal_ballot(
                    state,
                    rwtxn,
                    filled_tx,
                    &mut state_update,
                    height,
                )?;
            }
            Some(TxData::TransferReputation { .. }) => {
                apply_transfer_reputation(state, rwtxn, filled_tx, height)?;
            }
            Some(TxData::AmplifyBeta { .. }) => {
                apply_amplify_beta(filled_tx, &mut state_update)?;
            }
            Some(TxData::TakeOffer { offer, buyer }) => {
                move_reputation(
                    state,
                    rwtxn,
                    offer.offer.seller,
                    *buyer,
                    offer.offer.amount,
                    height,
                )?;
                state.closed_offers.put(rwtxn, &offer.id(), &height)?;
            }
            Some(TxData::CancelOffer { offer }) => {
                state.closed_offers.put(rwtxn, &offer.id(), &height)?;
            }
            Some(TxData::SendShares { .. }) => {
                apply_send_shares(state, rwtxn, filled_tx, &mut state_update)?;
            }
            Some(TxData::ChannelOpen { .. }) => {
                apply_channel_open(state, rwtxn, filled_tx, &mut state_update)?;
            }
            Some(TxData::ChannelClose {
                channel_id,
                closer,
                state: signed,
            }) => {
                apply_channel_close(
                    state,
                    rwtxn,
                    *channel_id,
                    *closer,
                    signed.as_deref(),
                    &mut state_update,
                    height,
                )?;
            }
            Some(TxData::ChannelPunish {
                channel_id,
                first,
                second,
            }) => {
                apply_channel_punish(
                    state,
                    rwtxn,
                    *channel_id,
                    first.as_deref(),
                    second,
                    &mut state_update,
                )?;
            }
            None => {}
        }
    }
    state_update.validate_all_changes(state, rwtxn)?;
    crate::validation::validate_fees(
        coinbase_value,
        filled_txs,
        &skipped_tx_indices,
    )?;
    Ok(ConnectTxs {
        state_update,
        skipped_tx_indices,
    })
}

/// Cancel the accumulator changes of a skipped transaction
pub(in crate::state) fn unapply_skipped_tx_diff(
    accumulator_diff: &mut AccumulatorDiff,
    transaction: &Transaction,
) {
    let txid = transaction.txid();
    for (vout, output) in transaction.outputs.iter().enumerate() {
        let outpoint = OutPoint::Regular {
            txid,
            vout: vout as u32,
        };
        accumulator_diff
            .remove(crate::types::PointedOutputRef { outpoint, output }.into());
    }
    for (_, utxo_hash) in &transaction.inputs {
        accumulator_diff.insert(utxo_hash.into());
    }
}

/// Finish the market effects of a block, after the transaction UTXOs
pub(in crate::state) fn connect_end(
    state: &State,
    rwtxn: &mut RwTxn,
    accumulator_diff: &mut AccumulatorDiff,
    ctxt: ConnectContext,
    txs: ConnectTxs,
) -> Result<(), Error> {
    let ConnectContext {
        height,
        mainchain_timestamp,
        genesis_ts,
        current_period,
    } = ctxt;
    let ConnectTxs {
        mut state_update,
        skipped_tx_indices,
    } = txs;
    let mut market_utxos = MarketUtxoChanges::default();
    let mut channel_undo = ChannelUndoData {
        txs: state_update.apply_channel_ops(
            state,
            rwtxn,
            accumulator_diff,
            &mut market_utxos,
        )?,
        settled: Vec::new(),
    };
    if let Some(consolidation_undo) = state_update.apply_all_changes(
        state,
        rwtxn,
        accumulator_diff,
        &mut market_utxos,
        height,
    )? {
        state
            .consolidation_undo
            .put(rwtxn, &height, &consolidation_undo)?;
    }
    let mut listing_pool_undo = crate::state::undo::ListingPoolUndoData {
        consolidations: consolidate_listing_fees(
            state,
            rwtxn,
            accumulator_diff,
            &mut market_utxos,
            height,
            &state_update.listing_fee_outputs,
        )?,
        payouts: Vec::new(),
    };
    if height == 0 {
        state.decisions().mint_genesis(
            rwtxn,
            mainchain_timestamp,
            height,
            genesis_ts,
        )?;
    } else {
        state.decisions().process_block_pricing(
            rwtxn,
            height,
            mainchain_timestamp,
            genesis_ts,
        )?;
    }
    // Transition Claimed → Voting after transaction application, so a claim
    // in the block that opens a period votes alongside the rest of it.
    let claimed_needing_voting = state
        .decisions()
        .get_claimed_decisions_needing_voting(rwtxn, current_period)?;
    for decision_id in claimed_needing_voting {
        state.decisions().transition_decision_to_voting(
            rwtxn,
            decision_id,
            height,
        )?;
    }
    // Resolve Revealing → Resolved (grouped by period, ascending order).
    // Runs after transaction application so reveals in this block
    // count toward the closing period's consensus.
    let voting_ready = state
        .decisions()
        .get_revealing_decisions_needing_resolution(
            rwtxn,
            mainchain_timestamp,
            Some(height),
            genesis_ts,
        )?;
    let mut periods_to_resolve: BTreeMap<
        u32,
        Vec<crate::state::decisions::DecisionId>,
    > = BTreeMap::new();
    for decision_id in voting_ready {
        periods_to_resolve
            .entry(decision_id.voting_period())
            .or_default()
            .push(decision_id);
    }
    let mut consensus_undo_entries = Vec::new();
    for (vp_num, decision_ids) in &periods_to_resolve {
        let (start, end) =
            crate::state::voting::period_calculator::calculate_period_boundaries(
                *vp_num,
                state.decisions().get_config(),
                genesis_ts,
            );
        let period = crate::state::voting::types::VotingPeriod {
            id: crate::state::voting::types::VotingPeriodId::new(*vp_num),
            start_timestamp: start,
            end_timestamp: end,
            status: crate::state::voting::types::VotingPeriodStatus::Closed,
            decision_ids: decision_ids.clone(),
        };
        tracing::info!(
            "Protocol: Processing closed period {} at block height {} (period ended at timestamp {})",
            period.id.0,
            height,
            period.end_timestamp
        );
        if let Some(undo_entry) = state.voting().calculate_and_store_consensus(
            rwtxn,
            &period,
            state,
            mainchain_timestamp,
            height,
            state.decisions(),
        )? {
            consensus_undo_entries.push(undo_entry);
        }
        if let Some(decision_period) = vp_num.checked_sub(1)
            && let Some(payout) = pay_out_listing_pool(
                state,
                rwtxn,
                accumulator_diff,
                &mut market_utxos,
                decision_period,
                height,
            )?
        {
            listing_pool_undo.payouts.push(payout);
        }
    }
    if !listing_pool_undo.consolidations.is_empty()
        || !listing_pool_undo.payouts.is_empty()
    {
        state
            .listing_pool_undo
            .put(rwtxn, &height, &listing_pool_undo)?;
    }
    if !consensus_undo_entries.is_empty() {
        let undo_data = crate::state::undo::ConsensusUndoData {
            entries: consensus_undo_entries,
        };
        state.consensus_undo.put(rwtxn, &height, &undo_data)?;
    }
    {
        let (payout_results, settlement_undo_entries) =
            state.markets().transition_and_payout_resolved_markets(
                rwtxn,
                accumulator_diff,
                &mut market_utxos,
                state,
                state.decisions(),
                height,
            )?;
        for (market_id, summary) in &payout_results {
            record_channel_settlements(
                state,
                rwtxn,
                summary,
                height,
                &mut channel_undo.settled,
            )?;
            let refund_sats = summary
                .creator_refund
                .as_ref()
                .map(|r| r.amount_sats)
                .unwrap_or(0);
            tracing::info!(
                "Protocol: Market {} auto-settled with {} sats treasury + {} sats fees distributed to {} shareholders ({} sats refunded to creator)",
                market_id,
                summary.treasury_distributed,
                summary.total_fees_distributed,
                summary.shareholder_count,
                refund_sats,
            );
        }
        if !settlement_undo_entries.is_empty() {
            let undo_data = crate::state::undo::SettlementUndoData {
                entries: settlement_undo_entries,
            };
            state.settlement_undo.put(rwtxn, &height, &undo_data)?;
        }
    }
    if !channel_undo.txs.is_empty() || !channel_undo.settled.is_empty() {
        state.channel_undo.put(rwtxn, &height, &channel_undo)?;
    }
    if !market_utxos.is_empty() {
        state.market_utxos.put(rwtxn, &height, &market_utxos)?;
    }
    if !skipped_tx_indices.is_empty() {
        let mut indices: Vec<u32> =
            skipped_tx_indices.iter().map(|i| *i as u32).collect();
        indices.sort_unstable();
        state
            .skipped_tx_indices_undo
            .put(rwtxn, &height, &indices)?;
    }
    if let Some(prev_timestamp) =
        state.mainchain_timestamp.try_get(rwtxn, &())?
    {
        state
            .mainchain_timestamp_undo
            .put(rwtxn, &height, &prev_timestamp)?;
    }
    state
        .mainchain_timestamp
        .put(rwtxn, &(), &mainchain_timestamp)?;
    Ok(())
}

/// Start to disconnect the market effects of the tip, before its
/// transactions. Returns the indices of the trades that the tip skipped, and
/// the share moves that undo its channel transactions.
pub(in crate::state) fn disconnect_begin(
    state: &State,
    rwtxn: &mut RwTxn,
    accumulator_diff: &mut AccumulatorDiff,
    height: u32,
) -> Result<(HashSet<u32>, Vec<TradeShareDelta>), Error> {
    let channel_undo = state.channel_undo.try_get(rwtxn, &height)?;
    for (id, channel) in channel_undo.iter().flat_map(|undo| &undo.settled) {
        state.channels.put(rwtxn, id, channel)?;
    }
    // Settlement runs last in connect, so it reverts first here
    if let Some(settlement_undo) =
        state.settlement_undo.try_get(rwtxn, &height)?
    {
        revert_settlement(
            state,
            rwtxn,
            accumulator_diff,
            &settlement_undo,
            height,
        )?;
        state.settlement_undo.delete(rwtxn, &height)?;
    }
    if let Some(listing_pool_undo) =
        state.listing_pool_undo.try_get(rwtxn, &height)?
    {
        revert_listing_pools(
            state,
            rwtxn,
            accumulator_diff,
            &listing_pool_undo,
        )?;
        state.listing_pool_undo.delete(rwtxn, &height)?;
    }
    if let Some(consensus_undo) =
        state.consensus_undo.try_get(rwtxn, &height)?
    {
        revert_consensus(state, rwtxn, &consensus_undo)?;
        state.consensus_undo.delete(rwtxn, &height)?;
    }
    if let Some(consolidation_undo) =
        state.consolidation_undo.try_get(rwtxn, &height)?
    {
        revert_consolidation(
            state,
            rwtxn,
            accumulator_diff,
            &consolidation_undo,
        )?;
        state.consolidation_undo.delete(rwtxn, &height)?;
    }
    let channel_share_deltas = match channel_undo {
        Some(channel_undo) => revert_channel_txs(
            state,
            rwtxn,
            accumulator_diff,
            height,
            channel_undo.txs,
        )?,
        None => Vec::new(),
    };
    state.market_utxos.delete(rwtxn, &height)?;
    let skipped_tx_indices = state
        .skipped_tx_indices_undo
        .try_get(rwtxn, &height)?
        .unwrap_or_default()
        .into_iter()
        .collect();
    Ok((skipped_tx_indices, channel_share_deltas))
}

/// Revert the market data of a transaction, before its UTXOs revert
pub(in crate::state) fn disconnect_tx(
    state: &State,
    rwtxn: &mut RwTxn,
    accumulator_diff: &mut AccumulatorDiff,
    tx: &Transaction,
    trade_share_deltas: &mut Vec<TradeShareDelta>,
) -> Result<(), Error> {
    let Some(data) = &tx.data else {
        return Ok(());
    };
    let filled_tx = state.fill_transaction_from_stxos(rwtxn, tx.clone())?;
    match data {
        TxData::ClaimDecision(_) => {
            let () = revert_decision_claim(state, rwtxn, &filled_tx)?;
        }
        TxData::CreateMarket { .. } => {
            let () = revert_create_market(state, rwtxn, &filled_tx)?;
        }
        TxData::Trade { .. } => {
            trade_share_deltas.extend(revert_trade_market_state(
                state,
                rwtxn,
                accumulator_diff,
                &filled_tx,
            )?);
        }
        TxData::SubmitBallot { .. } => {
            let () = revert_submit_ballot(state, rwtxn, &filled_tx)?;
        }
        TxData::RevealBallot { .. } => {
            let () = revert_reveal_ballot(state, rwtxn, &filled_tx)?;
        }
        TxData::TransferReputation { .. } => {}
        TxData::AmplifyBeta { .. } => {
            let () = revert_amplify_beta(state, rwtxn, &filled_tx)?;
        }
        TxData::TakeOffer { offer, .. } => {
            state.closed_offers.delete(rwtxn, &offer.id())?;
        }
        TxData::CancelOffer { offer } => {
            state.closed_offers.delete(rwtxn, &offer.id())?;
        }
        TxData::SendShares {
            market_id,
            outcome_index,
            shares,
            sender,
            dest,
            step_fee_sats: _,
        } => {
            let shares = share_count(*shares)?;
            trade_share_deltas.extend([
                TradeShareDelta {
                    address: *sender,
                    market_id: *market_id,
                    outcome_index: *outcome_index,
                    share_delta: shares,
                },
                TradeShareDelta {
                    address: *dest,
                    market_id: *market_id,
                    outcome_index: *outcome_index,
                    share_delta: -shares,
                },
            ]);
        }
        TxData::ChannelOpen { .. }
        | TxData::ChannelClose { .. }
        | TxData::ChannelPunish { .. } => {}
    }
    Ok(())
}

/// Finish the market effects of disconnecting the tip, after its UTXOs
pub(in crate::state) fn disconnect_end(
    state: &State,
    rwtxn: &mut RwTxn,
    height: u32,
    skipped_tx_indices: &HashSet<u32>,
    trade_share_deltas: Vec<TradeShareDelta>,
) -> Result<(), Error> {
    if !skipped_tx_indices.is_empty() {
        state.skipped_tx_indices_undo.delete(rwtxn, &height)?;
    }
    state.channel_undo.delete(rwtxn, &height)?;
    let mut batched: HashMap<(Address, MarketId), HashMap<u32, i64>> =
        HashMap::new();
    for delta in &trade_share_deltas {
        batched
            .entry((delta.address, delta.market_id))
            .or_default()
            .entry(delta.outcome_index)
            .and_modify(|v| *v += delta.share_delta)
            .or_insert(delta.share_delta);
    }
    for ((address, market_id), outcome_changes) in &batched {
        for (&outcome_index, &net_delta) in outcome_changes {
            if net_delta > 0 {
                state.markets().add_shares_to_account(
                    rwtxn,
                    address,
                    *market_id,
                    outcome_index,
                    net_delta,
                    height,
                )?;
            } else if net_delta < 0 {
                state.markets().remove_shares_from_account(
                    rwtxn,
                    address,
                    market_id,
                    outcome_index,
                    -net_delta,
                    height,
                )?;
            }
        }
    }
    if let Some(rep_undo) =
        state.reputation_transfer_undo.try_get(rwtxn, &height)?
    {
        for entry in rep_undo.entries.iter().rev() {
            state.reputation().set_reputation(
                rwtxn,
                &entry.sender,
                entry.sender_pre_reputation,
            )?;
            state.reputation().set_reputation(
                rwtxn,
                &entry.receiver,
                entry.receiver_pre_reputation,
            )?;
        }
        state.reputation_transfer_undo.delete(rwtxn, &height)?;
    }
    // Roll back decision states (Claimed → Voting transitions)
    if height > 0 {
        state
            .decisions()
            .rollback_decision_states_to_height(rwtxn, height - 1)?;
        tracing::info!(
            "Rolled back decision states to height {} during reorg",
            height - 1
        );
    }
    if let Some(prev_highest) = state.minting_undo.try_get(rwtxn, &height)? {
        state
            .decisions()
            .delete_periods_above(rwtxn, prev_highest)?;
        state.minting_undo.delete(rwtxn, &height)?;
    }
    state
        .decisions()
        .restore_period_pricing_undo(rwtxn, height)?;
    match state.mainchain_timestamp_undo.try_get(rwtxn, &height)? {
        Some(prev_timestamp) => {
            state.mainchain_timestamp.put(rwtxn, &(), &prev_timestamp)?;
            state.mainchain_timestamp_undo.delete(rwtxn, &height)?;
        }
        None => {
            state.mainchain_timestamp.delete(rwtxn, &())?;
        }
    }
    Ok(())
}

fn revert_delete_utxo(
    state: &State,
    rwtxn: &mut RwTxn,
    accumulator_diff: &mut AccumulatorDiff,
    outpoint: &OutPoint,
) -> Result<(), Error> {
    let deleted = state.delete_utxo(rwtxn, outpoint, accumulator_diff)?;
    if !deleted {
        tracing::trace!(
            "UTXO not found during revert \
             (expected for zero-value outputs): {outpoint:?}"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        state::{State, markets::utxos::UtxoManager},
        types::{
            AccumulatorDiff, Address, OutPoint, Output, OutputContent,
            state::{MarketUtxo, MarketUtxoChanges, MarketUtxoReason},
        },
    };
    use sneed::RwTxn;
    use std::collections::HashMap;

    use crate::state::markets::block::pools::revert_settlement;

    use crate::state::markets::block::test_util::{
        ensure_changes_match, trading_fixture, utxo, utxo_set,
    };

    /// A trade's change leaves out the miner fee stored with its settlement
    #[test]
    fn settlement_miner_fee() -> anyhow::Result<()> {
        let fixture = trading_fixture();
        let state = &fixture.state;
        let market_id = fixture.market.id;
        let buyer = Address([2; 20]);
        let mut rwtxn = fixture.env.write_txn()?;
        StateUpdate::consolidate_market_utxos(
            state,
            &mut rwtxn,
            &mut AccumulatorDiff::default(),
            &mut MarketUtxoChanges::default(),
            1,
            &[PendingTradeSettlement {
                market_id,
                trader_address: buyer,
                input_value_sats: 50_000,
                buy_cost_sats: 2_000,
                sell_gross_sats: 0,
                fee_sats: 20,
                miner_fee_sats: 2_500,
                transaction_id: [4; 32],
                is_amplify: false,
            }],
            &[],
        )?;
        let change = StateUpdate::generate_trade_change_outpoint(
            &market_id, &buyer, [4; 32],
        );
        anyhow::ensure!(
            utxo(state, &rwtxn, &change) == Some(50_000 - 2_000 - 20 - 2_500)
        );
        Ok(())
    }

    /// Consolidation records every UTXO write it makes.
    #[test]
    fn consolidation_records_writes() -> anyhow::Result<()> {
        use crate::state::markets::{
            generate_market_author_fee_address,
            generate_market_treasury_address,
        };

        const HEIGHT: u32 = 1;

        let fixture = trading_fixture();
        let state = &fixture.state;
        let market_id = fixture.market.id;
        let seller = Address([1; 20]);
        let buyer = Address([2; 20]);
        let mut rwtxn = fixture.env.write_txn()?;
        for is_fee in [false, true] {
            let outpoint = OutPoint::MarketFunds {
                market_id: market_id.0,
                block_height: 0,
                is_fee,
            };
            let address = if is_fee {
                generate_market_author_fee_address(&market_id)
            } else {
                generate_market_treasury_address(&market_id)
            };
            let output = Output {
                address,
                content: OutputContent::MarketFunds {
                    market_id: market_id.0,
                    amount: bitcoin::Amount::from_sat(10_000),
                    is_fee,
                },
            };
            state.insert_utxo(
                &mut rwtxn,
                &outpoint,
                &output,
                &mut AccumulatorDiff::default(),
            )?;
            state.markets().set_market_funds_utxo(
                &mut rwtxn, &market_id, is_fee, &outpoint,
            )?;
        }
        let before = utxo_set(state, &rwtxn)?;

        let mut changes = MarketUtxoChanges::default();
        StateUpdate::consolidate_market_utxos(
            state,
            &mut rwtxn,
            &mut AccumulatorDiff::default(),
            &mut changes,
            HEIGHT,
            &[
                PendingTradeSettlement {
                    market_id,
                    trader_address: seller,
                    input_value_sats: 1_500,
                    buy_cost_sats: 0,
                    sell_gross_sats: 3_030,
                    fee_sats: 30,
                    miner_fee_sats: 1_000,
                    transaction_id: [3; 32],
                    is_amplify: false,
                },
                PendingTradeSettlement {
                    market_id,
                    trader_address: buyer,
                    input_value_sats: 50_000,
                    buy_cost_sats: 2_000,
                    sell_gross_sats: 0,
                    fee_sats: 20,
                    miner_fee_sats: 1_000,
                    transaction_id: [4; 32],
                    is_amplify: false,
                },
            ],
            &[],
        )?;
        let after = utxo_set(state, &rwtxn)?;
        ensure_changes_match(&before, &after, &changes)?;

        let reasons = |utxos: &[MarketUtxo]| {
            utxos.iter().map(|utxo| utxo.reason).collect::<Vec<_>>()
        };
        anyhow::ensure!(
            reasons(&changes.creates)
                == [
                    MarketUtxoReason::TradeChange,
                    MarketUtxoReason::TradeChange,
                    MarketUtxoReason::Treasury,
                    MarketUtxoReason::AuthorFee,
                ],
            "creates: {:?}",
            reasons(&changes.creates)
        );
        anyhow::ensure!(
            reasons(&changes.deletes)
                == [MarketUtxoReason::Treasury, MarketUtxoReason::AuthorFee],
            "deletes: {:?}",
            reasons(&changes.deletes)
        );
        Ok(())
    }

    /// Settlement adds Utreexo leaves, so the order of the settled markets is
    /// consensus. A rollback puts the markets back in the trading index in
    /// the reverse order, and the replay of the same block must reach the
    /// same roots.
    #[test]
    fn replay_keeps_roots() -> anyhow::Result<()> {
        use crate::archive::Archive;
        use crate::state::MarketBuilder;
        use crate::state::decisions::{Decision, DecisionId, DecisionType};
        use crate::state::markets::{
            DimensionSpec, generate_market_treasury_address,
        };
        use crate::state::undo::SettlementUndoData;
        use crate::types::{Accumulator, Output, Txid, UtreexoNodeHash};

        const HEIGHT: u32 = 3;

        let dir = tempfile::tempdir()?;
        let mut opts = heed::EnvOpenOptions::new();
        opts.map_size(64 * 1024 * 1024)
            .max_dbs(State::NUM_DBS + Archive::NUM_DBS);
        let env = unsafe { sneed::Env::open(&opts, dir.path()) }?;
        let state = State::new(&env, Default::default(), true)?;
        let mut rwtxn = env.write_txn()?;

        // Leaves of the two treasury outputs that settlement spends
        let mut treasury_leaves = AccumulatorDiff::default();
        for index in 0..2u8 {
            let decision_id = DecisionId::new(false, 0, index.into())?;
            let decision = Decision::new(
                Address::ALL_ZEROS.0,
                DecisionType::Binary,
                format!("Header {index}"),
                "Desc".to_string(),
                None,
                None,
                vec![],
            )?;
            let decisions = state.decisions();
            decisions.claim_decision(
                &mut rwtxn,
                decision_id,
                decision.clone(),
                Txid([index; 32]),
                Some(0),
            )?;
            decisions.transition_decision_to_voting(
                &mut rwtxn,
                decision_id,
                1,
            )?;
            decisions.transition_decision_to_revealing(
                &mut rwtxn,
                decision_id,
                2,
            )?;
            decisions.transition_decision_to_resolved(
                &mut rwtxn,
                decision_id,
                2,
                1.0,
            )?;
            let market = MarketBuilder::new(
                format!("Market {index}"),
                Address::ALL_ZEROS,
            )
            .with_dimensions(vec![DimensionSpec::Single(decision_id)])
            .build(
                0,
                None,
                &HashMap::from([(decision_id, decision)]),
            )?;
            state.markets().add_market(&mut rwtxn, &market)?;
            let treasury = OutPoint::Regular {
                txid: Txid([0x10 + index; 32]),
                vout: 0,
            };
            let treasury_output = Output {
                address: generate_market_treasury_address(&market.id),
                content: OutputContent::MarketFunds {
                    market_id: market.id.0,
                    amount: bitcoin::Amount::from_sat(10_000),
                    is_fee: false,
                },
            };
            state.insert_utxo(
                &mut rwtxn,
                &treasury,
                &treasury_output,
                &mut treasury_leaves,
            )?;
            state.markets().set_market_funds_utxo(
                &mut rwtxn, &market.id, false, &treasury,
            )?;
            state.markets().add_shares_to_account(
                &mut rwtxn,
                &Address([index + 1; 20]),
                market.id,
                0,
                1_000,
                0,
            )?;
        }

        let settle = |rwtxn: &mut RwTxn| -> anyhow::Result<(
            Vec<UtreexoNodeHash>,
            SettlementUndoData,
        )> {
            let mut diff = AccumulatorDiff::default();
            let mut changes = MarketUtxoChanges::default();
            let before = utxo_set(&state, rwtxn)?;
            let (_, entries) =
                state.markets().transition_and_payout_resolved_markets(
                    rwtxn,
                    &mut diff,
                    &mut changes,
                    &state,
                    state.decisions(),
                    HEIGHT,
                )?;
            anyhow::ensure!(entries.len() == 2, "both markets must settle");
            ensure_changes_match(&before, &utxo_set(&state, rwtxn)?, &changes)?;
            anyhow::ensure!(
                changes.deletes.len() == 2
                    && changes.deletes.iter().all(|utxo| {
                        utxo.reason == MarketUtxoReason::Treasury
                    }),
                "settlement must record both treasury deletes: {:?}",
                changes.deletes
            );
            let mut accumulator = Accumulator::default();
            accumulator.apply_diff(treasury_leaves.clone())?;
            accumulator.apply_diff(diff)?;
            Ok((accumulator.get_roots(), SettlementUndoData { entries }))
        };

        let initial_outputs = state.get_utxos(&rwtxn)?;
        let total_value = |outputs: &HashMap<OutPoint, Output>| -> u64 {
            outputs
                .values()
                .map(|output| output.get_value().to_sat())
                .sum()
        };
        let initial_value = total_value(&initial_outputs);
        let (roots, undo) = settle(&mut rwtxn)?;
        let settled_outputs = state.get_utxos(&rwtxn)?;
        assert_eq!(total_value(&settled_outputs), initial_value);

        let mut repeated_changes = MarketUtxoChanges::default();
        let (repeated_payouts, repeated_undo) =
            state.markets().transition_and_payout_resolved_markets(
                &mut rwtxn,
                &mut AccumulatorDiff::default(),
                &mut repeated_changes,
                &state,
                state.decisions(),
                HEIGHT + 1,
            )?;
        assert!(repeated_payouts.is_empty());
        assert!(repeated_undo.is_empty());
        assert!(repeated_changes.is_empty());
        assert_eq!(state.get_utxos(&rwtxn)?, settled_outputs);
        revert_settlement(
            &state,
            &mut rwtxn,
            &mut AccumulatorDiff::default(),
            &undo,
            HEIGHT,
        )?;
        assert_eq!(state.get_utxos(&rwtxn)?, initial_outputs);
        let (replayed_roots, _) = settle(&mut rwtxn)?;
        assert_eq!(state.get_utxos(&rwtxn)?, settled_outputs);
        anyhow::ensure!(
            replayed_roots == roots,
            "the replay reached other roots: {replayed_roots:?} != {roots:?}"
        );
        Ok(())
    }
}
