//! Trades against the market maker, and their simulation for a block under construction

use serde::{Deserialize, Serialize};
use sneed::{RoTxn, RwTxn};

use crate::{
    math::trading,
    state::{
        Error, State,
        markets::{MarketId, utxos::UtxoManager},
    },
    types::{AccumulatorDiff, Address, FilledTransaction, TxData},
};

use super::{
    MarketStateUpdate, PendingTradeSettlement, StateUpdate, TradeApplyResult,
    TradeLeg,
    channel::{apply_channel_open, apply_send_shares},
    market::{apply_amplify_beta, market_beta, running_market_state},
};

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub(in crate::state) struct TradeShareDelta {
    pub(super) address: Address,
    pub(super) market_id: MarketId,
    pub(super) outcome_index: u32,
    pub(super) share_delta: i64,
}

/// A trade's legs, its volume split across them in proportion to the shares
/// each moves, the remainder to the first leg
pub(super) fn trade_legs(
    deltas: &[crate::types::ShareDelta],
    gross_sats: u64,
) -> Vec<TradeLeg> {
    let total_shares: u128 = deltas
        .iter()
        .map(|delta| u128::from(delta.shares.unsigned_abs()))
        .sum();
    let mut legs: Vec<TradeLeg> = deltas
        .iter()
        .map(|delta| TradeLeg {
            outcome_index: delta.outcome_index as usize,
            shares: delta.shares,
            volume_sats: (u128::from(gross_sats)
                * u128::from(delta.shares.unsigned_abs())
                / total_shares.max(1)) as u64,
        })
        .collect();
    let assigned: u64 = legs.iter().map(|leg| leg.volume_sats).sum();
    if let Some(first) = legs.first_mut() {
        first.volume_sats += gross_sats - assigned;
    }
    legs
}

pub(super) fn revert_trade_market_state(
    state: &State,
    rwtxn: &mut RwTxn,
    accumulator_diff: &mut AccumulatorDiff,
    filled_tx: &FilledTransaction,
) -> Result<Vec<TradeShareDelta>, Error> {
    let trade = filled_tx.trade().ok_or_else(|| Error::InvalidTransaction {
        reason: "Not a trade transaction".to_string(),
    })?;
    let height = state.try_get_height(rwtxn)?.unwrap_or(0);

    let mut market = state
        .markets()
        .get_market(rwtxn, &trade.market_id)?
        .ok_or_else(|| Error::InvalidTransaction {
            reason: "Market not found during trade revert".to_string(),
        })?;

    let mut pre_trade_shares = market.shares().clone();
    for delta in &trade.deltas {
        pre_trade_shares[delta.outcome_index as usize] -= delta.shares;
    }
    let quote = trading::quote_trade(
        &pre_trade_shares,
        &trade.deltas,
        market_beta(&market),
        market.trading_fee(),
    )
    .map_err(|e| Error::InvalidTransaction {
        reason: format!("Trade quote failed during trade revert: {e}"),
    })?;
    for leg in trade_legs(&trade.deltas, quote.gross_sats()) {
        market
            .revert_trading_volume(leg.outcome_index, leg.volume_sats)
            .map_err(|e| Error::InvalidTransaction {
                reason: format!(
                    "Volume revert failed during trade revert: {e:?}"
                ),
            })?;
    }
    market
        .update_shares(pre_trade_shares, height)
        .map_err(|e| Error::InvalidTransaction {
            reason: format!("Failed to revert market shares: {e:?}"),
        })?;
    state.markets().update_market(rwtxn, &market)?;

    let change_outpoint = StateUpdate::generate_trade_change_outpoint(
        &trade.market_id,
        &trade.trader,
        filled_tx.txid().0,
    );
    if let Err(e) = state.delete_utxo(rwtxn, &change_outpoint, accumulator_diff)
    {
        tracing::trace!(
            "UTXO not found during trade revert (expected if 0 change): {e:?}"
        );
    }

    Ok(trade
        .deltas
        .iter()
        .map(|delta| TradeShareDelta {
            address: trade.trader,
            market_id: trade.market_id,
            outcome_index: delta.outcome_index,
            share_delta: -delta.shares,
        })
        .collect())
}

/// Trades and `AmplifyBeta` deposits of a block under construction, applied
/// in block order with the same rules as block connect.
#[derive(Default)]
pub struct TradeSimulation(StateUpdate);

impl TradeSimulation {
    pub fn apply(
        &mut self,
        state: &State,
        archive: &crate::archive::Archive,
        rotxn: &RoTxn,
        filled_tx: &FilledTransaction,
    ) -> Result<TradeApplyResult, Error> {
        match &filled_tx.transaction.data {
            Some(TxData::Trade { .. }) => {
                crate::validation::MarketValidator::validate_trade(
                    state, archive, rotxn, filled_tx, None,
                )?;
                apply_trade(state, rotxn, filled_tx, &mut self.0)
            }
            Some(TxData::AmplifyBeta { .. }) => {
                apply_amplify_beta(filled_tx, &mut self.0)?;
                Ok(TradeApplyResult::Applied)
            }
            Some(TxData::SendShares { .. }) => {
                apply_send_shares(state, rotxn, filled_tx, &mut self.0)?;
                Ok(TradeApplyResult::Applied)
            }
            Some(TxData::ChannelOpen { .. }) => {
                apply_channel_open(state, rotxn, filled_tx, &mut self.0)?;
                Ok(TradeApplyResult::Applied)
            }
            Some(
                TxData::ClaimDecision(_)
                | TxData::CreateMarket { .. }
                | TxData::SubmitBallot { .. }
                | TxData::RevealBallot { .. }
                | TxData::TransferReputation { .. }
                | TxData::TakeOffer { .. }
                | TxData::CancelOffer { .. }
                | TxData::ChannelClose { .. }
                | TxData::ChannelPunish { .. },
            )
            | None => Ok(TradeApplyResult::Applied),
        }
    }
}

/// Returns `TradeApplyResult::Skipped` for slippage failures (soft-fail).
pub(super) fn apply_trade(
    state: &State,
    rotxn: &RoTxn,
    filled_tx: &FilledTransaction,
    state_update: &mut StateUpdate,
) -> Result<TradeApplyResult, Error> {
    let trade = filled_tx.trade().ok_or_else(|| Error::InvalidTransaction {
        reason: "Not a trade transaction".to_string(),
    })?;

    let market = state
        .markets()
        .get_market(rotxn, &trade.market_id)?
        .ok_or_else(|| Error::InvalidTransaction {
            reason: format!("Market {:?} does not exist", trade.market_id),
        })?;

    let market_state = market.state();
    if !market_state.allows_trading() {
        return Err(Error::InvalidTransaction {
            reason: format!(
                "Cannot trade: market is in {market_state:?} state"
            ),
        });
    }

    let (effective_shares, beta) =
        running_market_state(&trade.market_id, &market, state_update);
    let quote = trading::quote_trade(
        &effective_shares,
        &trade.deltas,
        beta,
        market.trading_fee(),
    )
    .map_err(|e| Error::InvalidTransaction {
        reason: format!("Invalid trade: {e}"),
    })?;

    if trade.sells() {
        let seller_account = state
            .markets()
            .get_user_share_account(rotxn, &trade.trader)?;
        for delta in trade.deltas.iter().filter(|delta| delta.shares < 0) {
            let effective_owned = state_update.effective_position(
                seller_account.as_ref(),
                trade.trader,
                trade.market_id,
                delta.outcome_index,
            )?;
            if effective_owned < -delta.shares {
                return Err(Error::InvalidTransaction {
                    reason: format!(
                        "Insufficient shares: trying to sell {} but only \
                         own {effective_owned} in this block for outcome {}",
                        -delta.shares, delta.outcome_index
                    ),
                });
            }
        }
    }

    if quote.net_cost_sats > trade.max_cost {
        return Ok(TradeApplyResult::Skipped {
            reason: format!(
                "Trade net cost {} sats exceeds max cost {} sats",
                quote.net_cost_sats, trade.max_cost
            ),
        });
    }

    let input_value_sats = filled_tx
        .get_value_in()
        .map_err(|_| Error::InvalidTransaction {
            reason: "Failed to compute input value".to_string(),
        })?
        .to_sat();

    state_update.add_pending_trade_settlement(PendingTradeSettlement {
        market_id: trade.market_id,
        trader_address: trade.trader,
        input_value_sats,
        buy_cost_sats: quote.buy_cost_sats,
        sell_gross_sats: quote.sell_gross_sats,
        fee_sats: quote.fee_sats,
        miner_fee_sats: crate::validation::trade_miner_fee(
            &filled_tx.transaction,
            filled_tx.actor_address.is_some(),
        )
        .map_err(Error::BincodeSerialize)?
        .to_sat(),
        transaction_id: filled_tx.transaction.txid().0,
        is_amplify: false,
    });

    state_update.add_market_update(MarketStateUpdate {
        market_id: trade.market_id,
        legs: trade_legs(&trade.deltas, quote.gross_sats()),
    });

    for delta in &trade.deltas {
        state_update.add_share_account_change(
            trade.trader,
            trade.market_id,
            delta.outcome_index,
            delta.shares,
        );
    }

    Ok(TradeApplyResult::Applied)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    use crate::state::markets::block::{
        MarketStateUpdate, PendingTradeSettlement, StateUpdate,
        TradeApplyResult, TradeLeg, disconnect_end,
    };
    use crate::{
        math::trading,
        state::{
            Error,
            markets::{MarketId, utxos::UtxoManager},
        },
        types::{
            AccumulatorDiff, Address, FilledTransaction, GetValue as _,
            OutPoint, OutputContent, ShareDelta, TxData,
            state::{MarketUtxoChanges, MarketUtxoReason},
        },
    };

    use crate::state::markets::block::market::market_beta;
    use crate::state::markets::block::pools::revert_consolidation;

    use crate::state::markets::block::test_util::{
        TradingFixture, buy_cost, filled_tx, funded_trading_fixture,
        sell_one_buy_zero, trading_fixture, vector_trade,
    };

    /// A vector trade settles every leg at once; a rollback reverts them all.
    #[test]
    fn vector_trade_round_trips() -> anyhow::Result<()> {
        use crate::math::trading::TRADE_MINER_FEE_SATS;

        let TradingFixture {
            env,
            state,
            archive,
            market,
            tip,
            ..
        } = trading_fixture();
        let mut rwtxn = env.write_txn()?;
        let mut diff = funded_trading_fixture(&mut rwtxn, &state, &market)?;
        let initial_utxos = state.get_utxos(&rwtxn)?;
        let quote = trading::quote_trade(
            &market.shares,
            &sell_one_buy_zero(),
            market_beta(&market),
            market.trading_fee(),
        )?;
        assert!(quote.buy_cost_sats > 0 && quote.sell_gross_sats > 0);
        let input_sats =
            quote.net_cost_sats.max(0) as u64 + TRADE_MINER_FEE_SATS;
        let trade = vector_trade(
            &market,
            tip,
            sell_one_buy_zero(),
            quote.net_cost_sats,
            input_sats,
        );
        crate::validation::MarketValidator::validate_trade(
            &state, &archive, &rwtxn, &trade, None,
        )?;
        let mut update = StateUpdate::new();
        assert!(matches!(
            apply_trade(&state, &rwtxn, &trade, &mut update)?,
            TradeApplyResult::Applied
        ));
        assert_eq!(update.pending_trade_settlements.len(), 1);

        let mut changes = MarketUtxoChanges::default();
        let undo = update
            .apply_all_changes(&state, &mut rwtxn, &mut diff, &mut changes, 1)?
            .unwrap();
        let after = state.markets().get_market(&rwtxn, &market.id)?.unwrap();
        assert_eq!(after.shares.to_vec(), vec![1_000, 18_000]);
        assert_eq!(
            after.total_volume_sats,
            market.total_volume_sats + quote.gross_sats()
        );
        let positions = state
            .markets()
            .get_user_share_account(&rwtxn, &Address::ALL_ZEROS)?
            .unwrap()
            .positions;
        assert_eq!(positions.get(&(market.id, 0)), Some(&1_000));
        assert_eq!(positions.get(&(market.id, 1)), Some(&18_000));
        state.markets().verify_share_invariant(&rwtxn, &market.id)?;

        let created = |reason| {
            changes
                .creates
                .iter()
                .filter(|utxo| utxo.reason == reason)
                .map(|utxo| utxo.output.get_value().to_sat())
                .collect::<Vec<_>>()
        };
        let trader_change = (input_sats as i64
            - TRADE_MINER_FEE_SATS as i64
            - quote.net_cost_sats) as u64;
        assert_eq!(created(MarketUtxoReason::TradeChange), vec![trader_change]);
        assert_eq!(
            created(MarketUtxoReason::Treasury),
            vec![40_000 + quote.buy_cost_sats - quote.sell_gross_sats]
        );
        assert_eq!(created(MarketUtxoReason::AuthorFee), vec![quote.fee_sats]);

        revert_consolidation(&state, &mut rwtxn, &mut diff, &undo)?;
        let deltas =
            revert_trade_market_state(&state, &mut rwtxn, &mut diff, &trade)?;
        disconnect_end(&state, &mut rwtxn, 1, &HashSet::new(), deltas)?;
        let restored = state.markets().get_market(&rwtxn, &market.id)?.unwrap();
        assert_eq!(restored.shares, market.shares);
        assert_eq!(restored.total_volume_sats, market.total_volume_sats);
        assert_eq!(restored.outcome_volumes_sats, market.outcome_volumes_sats);
        state.markets().verify_share_invariant(&rwtxn, &market.id)?;
        assert_eq!(state.get_utxos(&rwtxn)?, initial_utxos);
        Ok(())
    }

    #[test]
    fn over_max_cost_skips_legs() -> anyhow::Result<()> {
        use crate::math::trading::TRADE_MINER_FEE_SATS;

        let TradingFixture {
            env,
            state,
            market,
            tip,
            ..
        } = trading_fixture();
        let mut rwtxn = env.write_txn()?;
        funded_trading_fixture(&mut rwtxn, &state, &market)?;
        let quote = trading::quote_trade(
            &market.shares,
            &sell_one_buy_zero(),
            market_beta(&market),
            market.trading_fee(),
        )?;
        let trade = vector_trade(
            &market,
            tip,
            sell_one_buy_zero(),
            quote.net_cost_sats - 1,
            100_000 + TRADE_MINER_FEE_SATS,
        );
        let mut update = StateUpdate::new();
        assert!(matches!(
            apply_trade(&state, &rwtxn, &trade, &mut update)?,
            TradeApplyResult::Skipped { .. }
        ));
        assert!(update.pending_trade_settlements.is_empty());
        assert!(update.market_updates.is_empty());
        assert!(update.share_account_changes.is_empty());
        Ok(())
    }

    #[test]
    fn validation_checks_every_leg() -> anyhow::Result<()> {
        use crate::math::trading::TRADE_MINER_FEE_SATS;

        let TradingFixture {
            env,
            state,
            archive,
            market,
            tip,
            ..
        } = trading_fixture();
        let mut rwtxn = env.write_txn()?;
        funded_trading_fixture(&mut rwtxn, &state, &market)?;
        state.markets().add_shares_to_account(
            &mut rwtxn,
            &Address([9; 20]),
            market.id,
            1,
            10,
            0,
        )?;
        let leg = |outcome_index, shares| ShareDelta {
            outcome_index,
            shares,
        };
        let validate = |trade: &FilledTransaction| {
            crate::validation::MarketValidator::validate_trade(
                &state, &archive, &rwtxn, trade, None,
            )
        };
        let funded = |deltas, max_cost| {
            vector_trade(&market, tip, deltas, max_cost, 1_000_000)
        };

        validate(&funded(vec![leg(0, 10), leg(1, -10)], 0))?;
        assert!(validate(&funded(vec![], 0)).is_err());
        assert!(validate(&funded(vec![leg(1, -10), leg(0, 10)], 0)).is_err());
        assert!(validate(&funded(vec![leg(0, 10), leg(0, 10)], 0)).is_err());
        assert!(validate(&funded(vec![leg(0, 0)], 0)).is_err());
        assert!(validate(&funded(vec![leg(2, 10)], 0)).is_err());
        assert!(
            validate(&funded(vec![leg(0, 10), leg(1, -20_001)], 0)).is_err()
        );
        assert!(
            validate(&vector_trade(
                &market,
                tip,
                vec![leg(0, 10)],
                5_000,
                5_000 + TRADE_MINER_FEE_SATS - 1,
            ))
            .is_err()
        );
        let mut stranger = funded(vec![leg(1, -10)], 0);
        if let Some(TxData::Trade { trader, .. }) =
            &mut stranger.transaction.data
        {
            *trader = Address([9; 20]);
        }
        assert!(validate(&stranger).is_err());
        Ok(())
    }

    #[test]
    fn trade_rejects_share_overflow() -> anyhow::Result<()> {
        let TradingFixture {
            env,
            state,
            archive,
            market,
            tip,
            ..
        } = trading_fixture();
        let trade = filled_tx(
            TxData::Trade {
                market_id: market.id,
                deltas: vec![ShareDelta {
                    outcome_index: 1,
                    shares: i64::MAX,
                }],
                trader: Address::ALL_ZEROS,
                max_cost: 0,
                tx_pow_nonce: None,
                prev_block_hash: tip,
            },
            1_000,
        );
        let rotxn = env.read_txn()?;
        crate::validation::MarketValidator::validate_trade(
            &state, &archive, &rotxn, &trade, None,
        )?;
        assert!(
            TradeSimulation::default()
                .apply(&state, &archive, &rotxn, &trade)
                .is_err()
        );
        Ok(())
    }

    /// Trading halts while votes are being revealed.
    #[test]
    fn trade_halts_on_reveal() -> anyhow::Result<()> {
        use crate::state::decisions::{Decision, DecisionType};
        use crate::types::Txid;

        let TradingFixture {
            env,
            state,
            archive,
            market,
            tip,
            ..
        } = trading_fixture();
        let decision_id = market.decision_ids[0];
        let trade = filled_tx(
            TxData::Trade {
                market_id: market.id,
                deltas: vec![ShareDelta {
                    outcome_index: 1,
                    shares: 1,
                }],
                trader: Address::ALL_ZEROS,
                max_cost: 0,
                tx_pow_nonce: None,
                prev_block_hash: tip,
            },
            1_000,
        );
        let validate = || -> anyhow::Result<_> {
            let rotxn = env.read_txn()?;
            Ok(crate::validation::MarketValidator::validate_trade(
                &state, &archive, &rotxn, &trade, None,
            ))
        };
        let mut rwtxn = env.write_txn()?;
        state.decisions().mint_genesis(&mut rwtxn, 0, 0, 0)?;
        state.decisions().claim_decision(
            &mut rwtxn,
            decision_id,
            Decision::new(
                [0; 20],
                DecisionType::Binary,
                String::new(),
                String::new(),
                None,
                None,
                vec![],
            )?,
            Txid([0; 32]),
            None,
        )?;
        state.decisions().transition_decision_to_voting(
            &mut rwtxn,
            decision_id,
            1,
        )?;
        rwtxn.commit()?;
        validate()??;

        let mut rwtxn = env.write_txn()?;
        state.decisions().transition_decision_to_revealing(
            &mut rwtxn,
            decision_id,
            2,
        )?;
        rwtxn.commit()?;
        assert!(validate()?.is_err());
        Ok(())
    }

    #[test]
    fn trade_rejects_cost_overflow() -> anyhow::Result<()> {
        let TradingFixture {
            env,
            state,
            archive,
            mut market,
            tip,
            ..
        } = trading_fixture();
        market.trading_fee = 1.0;
        market.liquidity_base_sats = 1;
        market.shares.fill(0);
        let mut rwtxn = env.write_txn()?;
        state.markets().update_market(&mut rwtxn, &market)?;
        rwtxn.commit()?;
        let trade = filled_tx(
            TxData::Trade {
                market_id: market.id,
                deltas: vec![ShareDelta {
                    outcome_index: 0,
                    shares: i64::MAX,
                }],
                trader: Address::ALL_ZEROS,
                max_cost: 0,
                tx_pow_nonce: None,
                prev_block_hash: tip,
            },
            1_000,
        );
        let rotxn = env.read_txn()?;
        crate::validation::MarketValidator::validate_trade(
            &state, &archive, &rotxn, &trade, None,
        )?;
        assert!(
            TradeSimulation::default()
                .apply(&state, &archive, &rotxn, &trade)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn sell_rollback_restores_volume() -> anyhow::Result<()> {
        use crate::math::trading::TRADE_MINER_FEE_SATS;
        use crate::state::markets::generate_market_treasury_address;
        use crate::types::{Output, Txid};

        let TradingFixture {
            env,
            state,
            archive,
            mut market,
            tip,
            ..
        } = trading_fixture();
        market.total_volume_sats = 20_000;
        market.outcome_volumes_sats = vec![0, 20_000];
        let mut rwtxn = env.write_txn()?;
        state.markets().update_market(&mut rwtxn, &market)?;
        state.markets().add_shares_to_account(
            &mut rwtxn,
            &Address::ALL_ZEROS,
            market.id,
            1,
            20_000,
            0,
        )?;
        let treasury = OutPoint::Regular {
            txid: Txid([8; 32]),
            vout: 0,
        };
        let mut diff = AccumulatorDiff::default();
        state.insert_utxo(
            &mut rwtxn,
            &treasury,
            &Output {
                address: generate_market_treasury_address(&market.id),
                content: OutputContent::MarketFunds {
                    market_id: market.id.0,
                    amount: bitcoin::Amount::from_sat(40_000),
                    is_fee: false,
                },
            },
            &mut diff,
        )?;
        state
            .markets()
            .set_market_funds_utxo(&mut rwtxn, &market.id, false, &treasury)?;
        let initial_utxos = state.get_utxos(&rwtxn)?;
        let trade = filled_tx(
            TxData::Trade {
                market_id: market.id,
                deltas: vec![ShareDelta {
                    outcome_index: 1,
                    shares: -2_000,
                }],
                trader: Address::ALL_ZEROS,
                max_cost: 0,
                tx_pow_nonce: None,
                prev_block_hash: tip,
            },
            TRADE_MINER_FEE_SATS,
        );
        crate::validation::MarketValidator::validate_trade(
            &state, &archive, &rwtxn, &trade, None,
        )?;
        let mut update = StateUpdate::new();
        assert!(matches!(
            apply_trade(&state, &rwtxn, &trade, &mut update)?,
            TradeApplyResult::Applied
        ));
        let settlement = &update.pending_trade_settlements[0];
        let gross = settlement.sell_gross_sats;
        assert!(gross > settlement.fee_sats);
        let undo = update
            .apply_all_changes(
                &state,
                &mut rwtxn,
                &mut diff,
                &mut MarketUtxoChanges::default(),
                1,
            )?
            .unwrap();
        let after = state.markets().get_market(&rwtxn, &market.id)?.unwrap();
        assert_eq!(after.total_volume_sats, market.total_volume_sats + gross);
        revert_consolidation(&state, &mut rwtxn, &mut diff, &undo)?;
        let deltas =
            revert_trade_market_state(&state, &mut rwtxn, &mut diff, &trade)?;
        disconnect_end(&state, &mut rwtxn, 1, &HashSet::new(), deltas)?;
        let restored = state.markets().get_market(&rwtxn, &market.id)?.unwrap();
        assert_eq!(restored.total_volume_sats, market.total_volume_sats);
        assert_eq!(restored.outcome_volumes_sats, market.outcome_volumes_sats);
        assert_eq!(restored.shares, market.shares);
        state.markets().verify_share_invariant(&rwtxn, &market.id)?;
        assert_eq!(state.get_utxos(&rwtxn)?, initial_utxos);
        Ok(())
    }

    /// Trade simulation prices at a beta amplified earlier in the same block.
    #[test]
    fn sim_uses_amplified_beta() {
        use crate::math::trading::TRADE_MINER_FEE_SATS;

        let TradingFixture {
            env,
            state,
            archive,
            market,
            tip,
            ..
        } = trading_fixture();
        let rotxn = env.read_txn().unwrap();

        let shares = 1_000;
        let trade = filled_tx(
            TxData::Trade {
                market_id: market.id,
                deltas: vec![ShareDelta {
                    outcome_index: 0,
                    shares,
                }],
                trader: Address::ALL_ZEROS,
                max_cost: buy_cost(&market, shares),
                tx_pow_nonce: None,
                prev_block_hash: tip,
            },
            100_000,
        );
        let amount = 1_000_000;
        let amplify = filled_tx(
            TxData::AmplifyBeta {
                market_id: market.id,
                amount,
                market_author: Address::ALL_ZEROS,
            },
            amount + TRADE_MINER_FEE_SATS,
        );

        let mut trades = TradeSimulation::default();
        assert!(matches!(
            trades.apply(&state, &archive, &rotxn, &trade).unwrap(),
            TradeApplyResult::Applied
        ));

        let mut trades = TradeSimulation::default();
        assert!(matches!(
            trades.apply(&state, &archive, &rotxn, &amplify).unwrap(),
            TradeApplyResult::Applied
        ));
        assert!(matches!(
            trades.apply(&state, &archive, &rotxn, &trade).unwrap(),
            TradeApplyResult::Skipped { .. }
        ));
    }

    /// Trade simulation rejects selling shares bought in the same block.
    #[test]
    fn sim_same_block_sell() {
        let TradingFixture {
            env,
            state,
            archive,
            market,
            tip,
            ..
        } = trading_fixture();
        let rotxn = env.read_txn().unwrap();

        let shares = 20_000;
        let trade = |shares, max_cost| {
            filled_tx(
                TxData::Trade {
                    market_id: market.id,
                    deltas: vec![ShareDelta {
                        outcome_index: 0,
                        shares,
                    }],
                    trader: Address::ALL_ZEROS,
                    max_cost,
                    tx_pow_nonce: None,
                    prev_block_hash: tip,
                },
                100_000,
            )
        };
        let buy = trade(shares, buy_cost(&market, shares));
        let sell = trade(-shares, 0);

        let mut trades = TradeSimulation::default();
        assert!(matches!(
            trades.apply(&state, &archive, &rotxn, &buy).unwrap(),
            TradeApplyResult::Applied
        ));
        let result = trades.apply(&state, &archive, &rotxn, &sell);
        assert!(
            matches!(
                &result,
                Err(Error::InvalidTransaction { reason })
                    if reason.starts_with("Insufficient shares")
            ),
            "sell of same-block shares must fail prevalidation: {:?}",
            result.as_ref().err()
        );
    }

    /// A sell beyond the shares left after a same-block sell is rejected.
    #[test]
    fn double_spend_rejected() {
        let mut state_update = StateUpdate::new();
        let trader = Address::ALL_ZEROS;
        let market_id = MarketId::new([1u8; 6]);
        let outcome_index: u32 = 0;

        let owned_shares_from_db: i64 = 100;

        state_update.add_share_account_change(
            trader,
            market_id,
            outcome_index,
            -60,
        );

        let pending_delta = state_update
            .share_account_changes
            .get(&(trader, market_id))
            .and_then(|outcomes| outcomes.get(&outcome_index))
            .copied()
            .unwrap_or(0);

        let effective_owned = owned_shares_from_db + pending_delta;
        assert_eq!(effective_owned, 40);

        let shares_to_sell: i64 = 50;
        assert!(
            effective_owned < shares_to_sell,
            "Double-spend protection: should reject sell of {shares_to_sell} when only {effective_owned} effectively owned"
        );

        let valid_sell: i64 = 40;
        assert!(
            effective_owned >= valid_sell,
            "Should allow selling {valid_sell} when {effective_owned} effectively owned"
        );
    }

    /// Buying then selling within the same block is allowed.
    #[test]
    fn buy_then_sell_allowed() {
        let mut state_update = StateUpdate::new();
        let trader = Address::ALL_ZEROS;
        let market_id = MarketId::new([2u8; 6]);
        let outcome_index: u32 = 1;

        let owned_shares_from_db: i64 = 0;

        state_update.add_share_account_change(
            trader,
            market_id,
            outcome_index,
            100,
        );

        let pending_delta = state_update
            .share_account_changes
            .get(&(trader, market_id))
            .and_then(|outcomes| outcomes.get(&outcome_index))
            .copied()
            .unwrap_or(0);

        let effective_owned = owned_shares_from_db + pending_delta;
        assert_eq!(effective_owned, 100);

        let shares_to_sell: i64 = 50;
        assert!(
            effective_owned >= shares_to_sell,
            "Should allow selling {shares_to_sell} after buying 100 in same block"
        );
    }

    /// A same-block sell of one outcome leaves other outcomes untouched.
    #[test]
    fn sells_isolated_by_outcome() {
        let mut state_update = StateUpdate::new();
        let trader = Address::ALL_ZEROS;
        let market_id = MarketId::new([3u8; 6]);

        let owned_outcome_0: i64 = 100;
        let owned_outcome_1: i64 = 100;

        state_update.add_share_account_change(trader, market_id, 0, -80);

        let pending_delta_0 = state_update
            .share_account_changes
            .get(&(trader, market_id))
            .and_then(|outcomes| outcomes.get(&0))
            .copied()
            .unwrap_or(0);
        let effective_owned_0 = owned_outcome_0 + pending_delta_0;
        assert_eq!(effective_owned_0, 20);

        let pending_delta_1 = state_update
            .share_account_changes
            .get(&(trader, market_id))
            .and_then(|outcomes| outcomes.get(&1))
            .copied()
            .unwrap_or(0);
        let effective_owned_1 = owned_outcome_1 + pending_delta_1;
        assert_eq!(effective_owned_1, 100);

        assert!(effective_owned_1 >= 100);
    }

    /// Same-block sells of one outcome accumulate against the owned shares.
    #[test]
    fn sells_accumulate() {
        let mut state_update = StateUpdate::new();
        let trader = Address::ALL_ZEROS;
        let market_id = MarketId::new([4u8; 6]);
        let outcome_index: u32 = 0;

        let owned_shares_from_db: i64 = 100;

        state_update.add_share_account_change(
            trader,
            market_id,
            outcome_index,
            -30,
        );

        state_update.add_share_account_change(
            trader,
            market_id,
            outcome_index,
            -40,
        );

        let pending_delta = state_update
            .share_account_changes
            .get(&(trader, market_id))
            .and_then(|outcomes| outcomes.get(&outcome_index))
            .copied()
            .unwrap_or(0);

        assert_eq!(pending_delta, -70);

        let effective_owned = owned_shares_from_db + pending_delta;
        assert_eq!(effective_owned, 30);

        let third_sell: i64 = 40;
        assert!(
            effective_owned < third_sell,
            "Should reject third sell: {third_sell} > {effective_owned} effective"
        );

        assert!(effective_owned >= 30);
    }

    /// Same-block buys fold into the effective shares while beta stays fixed.
    #[test]
    fn buys_fold_shares_not_beta() {
        use crate::math::trading;
        use ndarray::array;

        let outcomes = 2usize;
        let liquidity_base =
            trading::calculate_lmsr_liquidity(10_000_000.0, outcomes).round()
                as u64;
        let beta =
            trading::derive_beta_from_liquidity(liquidity_base, outcomes);

        let s0 = array![0i64, 0i64];
        let after_one = array![100_000i64, 0i64];
        let after_two = array![200_000i64, 0i64];

        let market_id = MarketId::new([7u8; 6]);
        let mut state_update = StateUpdate::new();
        state_update.add_market_update(MarketStateUpdate {
            market_id,
            legs: vec![TradeLeg {
                outcome_index: 0,
                shares: 100_000,
                volume_sats: 0,
            }],
        });
        state_update.add_pending_trade_settlement(PendingTradeSettlement {
            market_id,
            trader_address: Address::ALL_ZEROS,
            input_value_sats: 0,
            buy_cost_sats: 12_345,
            sell_gross_sats: 0,
            fee_sats: 0,
            miner_fee_sats: 0,
            transaction_id: [0u8; 32],
            is_amplify: false,
        });

        let mut effective = s0.clone();
        for leg in state_update
            .market_updates
            .iter()
            .filter(|update| update.market_id == market_id)
            .flat_map(|update| &update.legs)
        {
            effective[leg.outcome_index] += leg.shares;
        }
        assert_eq!(effective, after_one);

        let base1 =
            trading::calculate_update_cost(&s0, &after_one, beta).unwrap();
        let base2_sequential =
            trading::calculate_update_cost(&after_one, &after_two, beta)
                .unwrap();

        assert!(base2_sequential > base1);
    }
}
