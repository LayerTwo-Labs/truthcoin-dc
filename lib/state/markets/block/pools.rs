//! Listing-fee pools, and the reverts of consolidation, settlement and consensus

use std::collections::BTreeMap;

use sneed::RwTxn;

use crate::{
    state::{Error, State, markets::utxos::UtxoManager},
    types::{
        AccumulatorDiff, Address, GetValue as _, OutPoint, OutPointKey, Output,
        OutputContent,
        state::{MarketUtxo, MarketUtxoChanges, MarketUtxoReason},
    },
};

use super::revert_delete_utxo;

/// Remove a listing fee UTXO from the UTXO set, returning its output
pub(super) fn take_listing_utxo(
    state: &State,
    rwtxn: &mut RwTxn,
    accumulator_diff: &mut AccumulatorDiff,
    market_utxos: &mut MarketUtxoChanges,
    outpoint: &OutPoint,
) -> Result<Output, Error> {
    let output = state
        .utxos
        .try_get(rwtxn, &OutPointKey::from(outpoint))?
        .ok_or(crate::state::error::NoUtxo {
            outpoint: *outpoint,
        })?;
    state.delete_market_utxo(
        rwtxn,
        accumulator_diff,
        market_utxos,
        outpoint,
        MarketUtxoReason::ListingPool,
    )?;
    Ok(output)
}

/// Merge each period's new listing fee outputs and its old pool into one
/// pool UTXO
pub(super) fn consolidate_listing_fees(
    state: &State,
    rwtxn: &mut RwTxn,
    accumulator_diff: &mut AccumulatorDiff,
    market_utxos: &mut MarketUtxoChanges,
    height: u32,
    listing_fee_outputs: &[(u32, OutPoint)],
) -> Result<Vec<crate::state::undo::ListingPoolConsolidation>, Error> {
    use crate::state::markets::payouts::generate_listing_pool_address;

    let mut by_period: BTreeMap<u32, Vec<OutPoint>> = BTreeMap::new();
    for (period, outpoint) in listing_fee_outputs {
        by_period.entry(*period).or_default().push(*outpoint);
    }
    let mut consolidations = Vec::new();
    for (period, outpoints) in by_period {
        let old_pool = state.decisions().get_listing_pool(rwtxn, period)?;
        let mut consumed = Vec::new();
        let mut amount = bitcoin::Amount::ZERO;
        for outpoint in old_pool.iter().chain(&outpoints) {
            let output = take_listing_utxo(
                state,
                rwtxn,
                accumulator_diff,
                market_utxos,
                outpoint,
            )?;
            amount = amount
                .checked_add(output.get_value())
                .ok_or(crate::types::AmountOverflowError)?;
            consumed.push((*outpoint, output));
        }
        let new_pool = OutPoint::ListingFees {
            period,
            block_height: height,
        };
        state.insert_market_utxo(
            rwtxn,
            accumulator_diff,
            market_utxos,
            MarketUtxo {
                outpoint: new_pool,
                output: Output {
                    address: generate_listing_pool_address(period),
                    content: OutputContent::ListingFees { period, amount },
                },
                reason: MarketUtxoReason::ListingPool,
            },
        )?;
        state
            .decisions()
            .set_listing_pool(rwtxn, period, Some(new_pool))?;
        consolidations.push(crate::state::undo::ListingPoolConsolidation {
            period,
            consumed,
            old_pool,
            new_pool,
        });
    }
    Ok(consolidations)
}

/// Pay the listing fee pool of `period` to the reputation holders, in
/// proportion to their holdings. A share too small to pay for its own
/// spend at the minimum fee rate goes to the largest holder.
pub(super) fn pay_out_listing_pool(
    state: &State,
    rwtxn: &mut RwTxn,
    accumulator_diff: &mut AccumulatorDiff,
    market_utxos: &mut MarketUtxoChanges,
    period: u32,
    height: u32,
) -> Result<Option<crate::state::undo::ListingPoolPayout>, Error> {
    use crate::{
        math::allocation::split_by_holdings,
        state::markets::payouts::generate_listing_payout_outpoint,
    };

    let Some(pool_outpoint) =
        state.decisions().get_listing_pool(rwtxn, period)?
    else {
        return Ok(None);
    };
    let pool_sats = state
        .utxos
        .try_get(rwtxn, &OutPointKey::from(&pool_outpoint))?
        .map_or(0, |output| output.get_value().to_sat());
    let holdings: BTreeMap<Address, u64> = state
        .reputation()
        .get_all_reputations(rwtxn)?
        .into_iter()
        .map(|(address, units)| (address, units.0))
        .collect();
    let spend_size =
        crate::validation::input_size(&generate_listing_payout_outpoint(
            period,
            &Address::ALL_ZEROS,
            height,
            0,
        ))
        .map_err(Error::BincodeSerialize)?;
    let shares = split_by_holdings(
        pool_sats,
        &holdings,
        spend_size * crate::validation::MIN_FEERATE_SATS_PER_BYTE,
    );
    if shares.is_empty() {
        return Ok(None);
    }
    let pool_output = take_listing_utxo(
        state,
        rwtxn,
        accumulator_diff,
        market_utxos,
        &pool_outpoint,
    )?;
    state.decisions().set_listing_pool(rwtxn, period, None)?;
    let mut payouts = Vec::with_capacity(shares.len());
    for (sequence, (holder, sats)) in shares.into_iter().enumerate() {
        let outpoint = generate_listing_payout_outpoint(
            period,
            &holder,
            height,
            sequence as u32,
        );
        state.insert_market_utxo(
            rwtxn,
            accumulator_diff,
            market_utxos,
            MarketUtxo {
                outpoint,
                output: Output {
                    address: holder,
                    content: OutputContent::Value(bitcoin::Amount::from_sat(
                        sats,
                    )),
                },
                reason: MarketUtxoReason::ListingPayout,
            },
        )?;
        payouts.push(outpoint);
    }
    Ok(Some(crate::state::undo::ListingPoolPayout {
        period,
        pool: (pool_outpoint, pool_output),
        payouts,
    }))
}

/// Revert the listing fee pools that a block paid out and consolidated
pub(super) fn revert_listing_pools(
    state: &State,
    rwtxn: &mut RwTxn,
    accumulator_diff: &mut AccumulatorDiff,
    undo: &crate::state::undo::ListingPoolUndoData,
) -> Result<(), Error> {
    for payout in undo.payouts.iter().rev() {
        for outpoint in &payout.payouts {
            revert_delete_utxo(state, rwtxn, accumulator_diff, outpoint)?;
        }
        let (outpoint, output) = &payout.pool;
        state.insert_utxo(rwtxn, outpoint, output, accumulator_diff)?;
        state.decisions().set_listing_pool(
            rwtxn,
            payout.period,
            Some(*outpoint),
        )?;
    }
    for consolidation in undo.consolidations.iter().rev() {
        revert_delete_utxo(
            state,
            rwtxn,
            accumulator_diff,
            &consolidation.new_pool,
        )?;
        for (outpoint, output) in &consolidation.consumed {
            state.insert_utxo(rwtxn, outpoint, output, accumulator_diff)?;
        }
        state.decisions().set_listing_pool(
            rwtxn,
            consolidation.period,
            consolidation.old_pool,
        )?;
    }
    Ok(())
}

/// Revert UTXO consolidation (C3)
pub(super) fn revert_consolidation(
    state: &State,
    rwtxn: &mut RwTxn,
    accumulator_diff: &mut AccumulatorDiff,
    undo: &crate::state::undo::ConsolidationUndoData,
) -> Result<(), Error> {
    // Process entries in reverse order
    for entry in undo.entries.iter().rev() {
        // Delete new UTXOs that were created during consolidation
        if let Some(ref outpoint) = entry.new_treasury_utxo {
            revert_delete_utxo(state, rwtxn, accumulator_diff, outpoint)?;
        }
        if let Some(ref outpoint) = entry.new_fee_utxo {
            revert_delete_utxo(state, rwtxn, accumulator_diff, outpoint)?;
        }
        for outpoint in &entry.trade_change_utxos {
            revert_delete_utxo(state, rwtxn, accumulator_diff, outpoint)?;
        }

        // Restore old treasury UTXOs
        for (outpoint, filled_output) in &entry.old_treasury_utxos {
            state.insert_utxo(
                rwtxn,
                outpoint,
                filled_output,
                accumulator_diff,
            )?;
        }
        // Restore old fee UTXOs
        for (outpoint, filled_output) in &entry.old_fee_utxos {
            state.insert_utxo(
                rwtxn,
                outpoint,
                filled_output,
                accumulator_diff,
            )?;
        }

        // Restore market_funds_utxo pointers
        if let Some(ref outpoint) = entry.old_treasury_pointer {
            state.markets().set_market_funds_utxo(
                rwtxn,
                &entry.market_id,
                false,
                outpoint,
            )?;
        } else {
            state.markets().clear_market_funds_utxo(
                rwtxn,
                &entry.market_id,
                false,
            )?;
        }
        if let Some(ref outpoint) = entry.old_fee_pointer {
            state.markets().set_market_funds_utxo(
                rwtxn,
                &entry.market_id,
                true,
                outpoint,
            )?;
        } else {
            state.markets().clear_market_funds_utxo(
                rwtxn,
                &entry.market_id,
                true,
            )?;
        }
    }

    tracing::info!(
        "Reverted UTXO consolidation for {} markets",
        undo.entries.len()
    );
    Ok(())
}

/// Revert market settlement and payouts (C1)
pub(super) fn revert_settlement(
    state: &State,
    rwtxn: &mut RwTxn,
    accumulator_diff: &mut AccumulatorDiff,
    undo: &crate::state::undo::SettlementUndoData,
    block_height: u32,
) -> Result<(), Error> {
    for entry in undo.entries.iter().rev() {
        // Revert automatic share payouts (deletes payout UTXOs, restores shares)
        state.markets().revert_automatic_share_payouts(
            state,
            rwtxn,
            accumulator_diff,
            &entry.payout_summary,
            block_height,
        )?;

        // Restore treasury UTXO
        if let Some((ref outpoint, ref filled_output)) = entry.treasury_utxo {
            state.insert_utxo(
                rwtxn,
                outpoint,
                filled_output,
                accumulator_diff,
            )?;
            state.markets().set_market_funds_utxo(
                rwtxn,
                &entry.pre_settlement_market.id,
                false,
                outpoint,
            )?;
        }

        // Restore fee UTXO
        if let Some((ref outpoint, ref filled_output)) = entry.fee_utxo {
            state.insert_utxo(
                rwtxn,
                outpoint,
                filled_output,
                accumulator_diff,
            )?;
            state.markets().set_market_funds_utxo(
                rwtxn,
                &entry.pre_settlement_market.id,
                true,
                outpoint,
            )?;
        }

        // Restore market to pre-settlement state (Trading, no final prices)
        state
            .markets()
            .restore_market(rwtxn, &entry.pre_settlement_market)?;

        tracing::info!(
            "Reverted settlement for market {}",
            entry.pre_settlement_market.id
        );
    }
    Ok(())
}

/// Revert consensus voting state (C2)
pub(super) fn revert_consensus(
    state: &State,
    rwtxn: &mut RwTxn,
    undo: &crate::state::undo::ConsensusUndoData,
) -> Result<(), Error> {
    for entry in undo.entries.iter().rev() {
        // Delete decision outcomes that were written
        for decision_id in &entry.decision_outcome_ids {
            state
                .voting()
                .databases()
                .delete_decision_outcome(rwtxn, *decision_id)?;
        }

        // Delete period stats if they didn't exist before
        if !entry.had_period_stats {
            state
                .voting()
                .databases()
                .delete_period_stats(rwtxn, entry.period_id)?;
        }

        state
            .reputation()
            .clear_and_restore(rwtxn, &entry.pre_consensus_reputation)?;

        if !entry.resolved_decision_ids.is_empty() {
            tracing::info!(
                "Period {} had {} resolved decisions \
                 to revert via height rollback",
                entry.period_id.0,
                entry.resolved_decision_ids.len(),
            );
        }

        tracing::info!("Reverted consensus for period {}", entry.period_id.0);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::{
        state::{State, markets::utxos::UtxoManager},
        types::{
            AccumulatorDiff, Address, OutPoint, OutPointKey, Output,
            OutputContent, Votecoin, state::MarketUtxoChanges,
        },
    };
    use sneed::RwTxn;

    use crate::state::markets::block::test_util::utxo;

    fn listing_state() -> (tempfile::TempDir, sneed::Env, State) {
        let dir = tempfile::tempdir().unwrap();
        let mut opts = heed::EnvOpenOptions::new();
        opts.map_size(64 * 1024 * 1024).max_dbs(State::NUM_DBS);
        let env = unsafe { sneed::Env::open(&opts, dir.path()) }.unwrap();
        let state = State::new(&env, Default::default(), true).unwrap();
        (dir, env, state)
    }

    /// Insert a claim's listing fee output for `period`
    fn listing_output(
        state: &State,
        rwtxn: &mut RwTxn,
        txid: u8,
        period: u32,
        sats: u64,
    ) -> OutPoint {
        let outpoint = OutPoint::Regular {
            txid: crate::types::Txid([txid; 32]),
            vout: 0,
        };
        let output = Output {
            address:
                crate::state::markets::payouts::generate_listing_pool_address(
                    period,
                ),
            content: OutputContent::ListingFees {
                period,
                amount: bitcoin::Amount::from_sat(sats),
            },
        };
        state
            .insert_utxo(
                rwtxn,
                &outpoint,
                &output,
                &mut AccumulatorDiff::default(),
            )
            .unwrap();
        outpoint
    }

    fn consolidate(
        state: &State,
        rwtxn: &mut RwTxn,
        height: u32,
        outputs: &[(u32, OutPoint)],
    ) -> crate::state::undo::ListingPoolUndoData {
        crate::state::undo::ListingPoolUndoData {
            consolidations: consolidate_listing_fees(
                state,
                rwtxn,
                &mut AccumulatorDiff::default(),
                &mut MarketUtxoChanges::default(),
                height,
                outputs,
            )
            .unwrap(),
            payouts: Vec::new(),
        }
    }

    /// Listing fees of two blocks merge into one pool UTXO, and reverting
    /// each block restores the pool and outputs before it
    #[test]
    fn pool_accumulates_blocks() {
        let (_dir, env, state) = listing_state();
        let mut rwtxn = env.write_txn().unwrap();
        let first = listing_output(&state, &mut rwtxn, 1, 2, 300);
        let second = listing_output(&state, &mut rwtxn, 2, 2, 200);
        let undo_5 =
            consolidate(&state, &mut rwtxn, 5, &[(2, first), (2, second)]);
        let pool_5 = OutPoint::ListingFees {
            period: 2,
            block_height: 5,
        };
        let third = listing_output(&state, &mut rwtxn, 3, 2, 100);
        let undo_6 = consolidate(&state, &mut rwtxn, 6, &[(2, third)]);
        let pool_6 = OutPoint::ListingFees {
            period: 2,
            block_height: 6,
        };
        assert_eq!(utxo(&state, &rwtxn, &pool_6), Some(600));
        assert_eq!(
            state.decisions().get_listing_pool(&rwtxn, 2).unwrap(),
            Some(pool_6)
        );
        assert!(
            [first, second, third, pool_5]
                .iter()
                .all(|outpoint| utxo(&state, &rwtxn, outpoint).is_none())
        );

        let mut diff = AccumulatorDiff::default();
        revert_listing_pools(&state, &mut rwtxn, &mut diff, &undo_6).unwrap();
        assert_eq!(utxo(&state, &rwtxn, &pool_5), Some(500));
        assert_eq!(utxo(&state, &rwtxn, &third), Some(100));
        assert_eq!(utxo(&state, &rwtxn, &pool_6), None);
        assert_eq!(
            state.decisions().get_listing_pool(&rwtxn, 2).unwrap(),
            Some(pool_5)
        );

        revert_listing_pools(&state, &mut rwtxn, &mut diff, &undo_5).unwrap();
        assert_eq!(utxo(&state, &rwtxn, &first), Some(300));
        assert_eq!(utxo(&state, &rwtxn, &second), Some(200));
        assert_eq!(utxo(&state, &rwtxn, &pool_5), None);
        assert_eq!(
            state.decisions().get_listing_pool(&rwtxn, 2).unwrap(),
            None
        );
    }

    /// Each period's listing fees go to that period's own pool
    #[test]
    fn pool_per_period() {
        let (_dir, env, state) = listing_state();
        let mut rwtxn = env.write_txn().unwrap();
        let early = listing_output(&state, &mut rwtxn, 1, 2, 300);
        let late = listing_output(&state, &mut rwtxn, 2, 7, 200);
        consolidate(&state, &mut rwtxn, 5, &[(2, early), (7, late)]);
        for (period, sats) in [(2, 300), (7, 200)] {
            let pool =
                state.decisions().get_listing_pool(&rwtxn, period).unwrap();
            assert_eq!(utxo(&state, &rwtxn, &pool.unwrap()), Some(sats));
        }
    }

    /// A paid out pool reaches every holder in proportion to its holdings,
    /// the remainder to the largest, and reverting restores the pool
    #[test]
    fn pool_pays_holders() {
        let (_dir, env, state) = listing_state();
        let mut rwtxn = env.write_txn().unwrap();
        let holders = [
            (Address([1; 20]), 1, 250),
            (Address([2; 20]), 1, 250),
            (Address([3; 20]), 2, 501),
        ];
        for (address, units, _) in holders {
            state
                .reputation()
                .set_reputation(&mut rwtxn, &address, Votecoin(units))
                .unwrap();
        }
        let fees = listing_output(&state, &mut rwtxn, 1, 2, 1_001);
        consolidate(&state, &mut rwtxn, 5, &[(2, fees)]);
        let pool = state.decisions().get_listing_pool(&rwtxn, 2).unwrap();

        let mut diff = AccumulatorDiff::default();
        let payout = pay_out_listing_pool(
            &state,
            &mut rwtxn,
            &mut diff,
            &mut MarketUtxoChanges::default(),
            2,
            9,
        )
        .unwrap()
        .unwrap();
        for (sequence, (address, _, sats)) in holders.into_iter().enumerate() {
            let outpoint = crate::state::markets::payouts::generate_listing_payout_outpoint(
                2,
                &address,
                9,
                sequence as u32,
            );
            let output = state
                .utxos
                .try_get(&rwtxn, &OutPointKey::from(&outpoint))
                .unwrap()
                .unwrap();
            assert_eq!(output.address, address);
            assert_eq!(
                output.content,
                OutputContent::Value(bitcoin::Amount::from_sat(sats),)
            );
        }
        assert_eq!(utxo(&state, &rwtxn, &pool.unwrap()), None);
        assert_eq!(
            state.decisions().get_listing_pool(&rwtxn, 2).unwrap(),
            None
        );

        let undo = crate::state::undo::ListingPoolUndoData {
            consolidations: Vec::new(),
            payouts: vec![payout.clone()],
        };
        revert_listing_pools(&state, &mut rwtxn, &mut diff, &undo).unwrap();
        assert_eq!(utxo(&state, &rwtxn, &pool.unwrap()), Some(1_001));
        assert_eq!(
            state.decisions().get_listing_pool(&rwtxn, 2).unwrap(),
            pool
        );
        assert!(
            payout
                .payouts
                .iter()
                .all(|outpoint| utxo(&state, &rwtxn, outpoint).is_none())
        );
    }

    /// A period without listing fees pays nothing out
    #[test]
    fn pool_absent_skips() {
        let (_dir, env, state) = listing_state();
        let mut rwtxn = env.write_txn().unwrap();
        state
            .reputation()
            .set_reputation(&mut rwtxn, &Address([1; 20]), Votecoin(1))
            .unwrap();
        assert!(
            pay_out_listing_pool(
                &state,
                &mut rwtxn,
                &mut AccumulatorDiff::default(),
                &mut MarketUtxoChanges::default(),
                2,
                9,
            )
            .unwrap()
            .is_none()
        );
    }
}
