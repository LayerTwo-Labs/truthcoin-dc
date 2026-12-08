//! Market creation, decision claims and beta amplification

use sneed::RwTxn;

use crate::{
    math::trading,
    state::{Error, State, markets::MarketId},
    types::{FilledTransaction, OutPoint, OutputContent},
};

use super::{MarketCreation, PendingTradeSettlement, StateUpdate};

pub(super) fn apply_decision_claim(
    state: &State,
    rwtxn: &mut RwTxn,
    filled_tx: &FilledTransaction,
    block_height: u32,
) -> Result<(), Error> {
    use crate::state::decisions::{Decision, DecisionId};

    let claim = filled_tx.claim_decision().ok_or_else(|| {
        Error::InvalidTransaction {
            reason: "Not a decision claim transaction".to_string(),
        }
    })?;

    let market_maker_address_bytes = filled_tx
        .spent_utxos
        .first()
        .ok_or_else(|| Error::InvalidTransaction {
            reason: "No spent UTXOs found".to_string(),
        })?
        .address
        .0;

    let claiming_txid = filled_tx.transaction.txid();

    for entry in &claim.decisions {
        let decision_id = DecisionId::from_bytes(entry.decision_id_bytes)?;

        let entry_type = claim.decision_type.clone();

        let decision = Decision::new(
            market_maker_address_bytes,
            entry_type,
            entry.header.clone(),
            entry.description.clone(),
            entry.option_0_label.clone(),
            entry.option_1_label.clone(),
            entry.tags.clone().unwrap_or_default(),
        )?;

        state.decisions().claim_decision(
            rwtxn,
            decision_id,
            decision,
            claiming_txid,
            Some(block_height),
        )?;

        tracing::debug!(
            "Claimed decision {} (type: {:?})",
            const_hex::encode(decision_id.as_bytes()),
            claim.decision_type
        );
    }

    Ok(())
}

pub(super) fn revert_decision_claim(
    state: &State,
    rwtxn: &mut RwTxn,
    filled_tx: &FilledTransaction,
) -> Result<(), Error> {
    use crate::state::decisions::DecisionId;

    let claim = filled_tx.claim_decision().ok_or_else(|| {
        Error::InvalidTransaction {
            reason: "Not a decision claim transaction".to_string(),
        }
    })?;

    for entry in &claim.decisions {
        let decision_id = DecisionId::from_bytes(entry.decision_id_bytes)?;
        state
            .decisions()
            .revert_decision_claim(rwtxn, decision_id)?;
    }

    Ok(())
}

pub(super) fn extract_creator_address(
    filled_tx: &FilledTransaction,
) -> Result<crate::types::Address, Error> {
    filled_tx
        .spent_utxos
        .first()
        .map(|utxo| utxo.address)
        .ok_or_else(|| Error::InvalidTransaction {
            reason: "No spent UTXOs found".to_string(),
        })
}

pub(super) fn configure_market_builder(
    mut builder: crate::state::MarketBuilder,
    description: &str,
    trading_fee: Option<f64>,
    step_fee_sats: Option<u64>,
) -> crate::state::MarketBuilder {
    if !description.is_empty() {
        builder = builder.with_description(description.to_string());
    }

    if let Some(fee) = trading_fee {
        builder = builder.with_fee(fee);
    }

    if let Some(step_fee_sats) = step_fee_sats {
        builder = builder.with_step_fee(step_fee_sats);
    }

    builder
}

/// Derive the current effective beta for a market.
/// `beta = liquidity_base_sats / ln(num_outcomes)`, where the liquidity base is
/// the creation seed plus confirmed `AmplifyBeta` deposits (ordinary trade
/// proceeds are excluded). Mempool-pending deposits are not counted until they
/// confirm.
pub(super) fn market_beta(market: &crate::state::Market) -> f64 {
    trading::derive_beta_from_liquidity(
        market.liquidity_base_sats,
        market.shares().len(),
    )
}

/// Effective shares and beta for a market, folding in the trades already
/// applied to `state_update` earlier in this block. Lets same-block trades
/// price sequentially against running state instead of stale pre-block state.
/// Beta tracks the liquidity base (seed + confirmed and same-block `AmplifyBeta`
/// deposits), never ordinary trade proceeds.
pub(super) fn running_market_state(
    market_id: &MarketId,
    market: &crate::state::Market,
    state_update: &StateUpdate,
) -> (ndarray::Array1<i64>, f64) {
    let mut effective_shares = market.shares().clone();
    for leg in state_update
        .market_updates
        .iter()
        .filter(|update| update.market_id == *market_id)
        .flat_map(|update| &update.legs)
    {
        effective_shares[leg.outcome_index] += leg.shares;
    }

    let pending_amplify: u64 = state_update
        .pending_trade_settlements
        .iter()
        .filter(|s| s.market_id == *market_id && s.is_amplify)
        .map(|s| s.buy_cost_sats)
        .sum();
    let running_base =
        market.liquidity_base_sats.saturating_add(pending_amplify);

    let beta = trading::derive_beta_from_liquidity(
        running_base,
        effective_shares.len(),
    );
    (effective_shares, beta)
}

pub fn compute_market_tags(
    decisions: &std::collections::HashMap<
        crate::state::decisions::DecisionId,
        crate::state::decisions::Decision,
    >,
) -> Vec<String> {
    let mut tags = std::collections::BTreeSet::new();
    for decision in decisions.values() {
        for tag in &decision.tags {
            tags.insert(tag.clone());
        }
    }
    tags.into_iter().collect()
}

pub(super) fn revert_create_market(
    state: &State,
    rwtxn: &mut RwTxn,
    filled_tx: &FilledTransaction,
) -> Result<(), Error> {
    use crate::state::{decisions::DecisionId, markets::compute_market_id};

    let view = filled_tx.as_market_creation().ok_or_else(|| {
        Error::InvalidTransaction {
            reason: "Not a market creation transaction".to_string(),
        }
    })?;

    let creator_address = extract_creator_address(filled_tx)?;

    let market_id = compute_market_id(
        view.title,
        view.description,
        &creator_address,
        view.dimension_specs,
    );

    state.markets().delete_market(rwtxn, &market_id)?;

    for payload in view.new_claims {
        for entry in &payload.decisions {
            let decision_id = DecisionId::from_bytes(entry.decision_id_bytes)?;
            state
                .decisions()
                .revert_decision_claim(rwtxn, decision_id)?;
        }
    }

    Ok(())
}

pub(super) fn apply_market_creation(
    state: &State,
    rwtxn: &mut RwTxn,
    filled_tx: &FilledTransaction,
    state_update: &mut StateUpdate,
    height: u32,
) -> Result<(), Error> {
    use crate::state::{
        MarketBuilder,
        decisions::{Decision, DecisionId},
        markets::{DimensionSpec, generate_market_treasury_address},
    };
    use std::collections::HashMap;

    let view = filled_tx.as_market_creation().ok_or_else(|| {
        Error::InvalidTransaction {
            reason: "Not a market creation transaction".to_string(),
        }
    })?;

    let creator_address = extract_creator_address(filled_tx)?;
    let creator_address_bytes = creator_address.0;
    let claiming_txid = filled_tx.transaction.txid();

    for payload in view.new_claims {
        for entry in &payload.decisions {
            let decision_id = DecisionId::from_bytes(entry.decision_id_bytes)?;
            let decision = Decision::new(
                creator_address_bytes,
                payload.decision_type.clone(),
                entry.header.clone(),
                entry.description.clone(),
                entry.option_0_label.clone(),
                entry.option_1_label.clone(),
                entry.tags.clone().unwrap_or_default(),
            )?;
            state.decisions().claim_decision(
                rwtxn,
                decision_id,
                decision,
                claiming_txid,
                Some(height),
            )?;
        }
    }

    let dimension_specs = view.dimension_specs.to_vec();

    let mut decisions = HashMap::new();
    for spec in &dimension_specs {
        let decision_id = match spec {
            DimensionSpec::Single(decision_id)
            | DimensionSpec::Categorical(decision_id) => *decision_id,
        };

        let decision_entry = state
            .decisions()
            .get_decision_entry(rwtxn, decision_id)?
            .ok_or_else(|| Error::InvalidDecisionId {
                reason: format!("Decision {decision_id:?} does not exist"),
            })?;

        let decision = decision_entry.decision.ok_or_else(|| {
            Error::InvalidDecisionId {
                reason: format!("Decision {decision_id:?} has no decision"),
            }
        })?;

        decisions.insert(decision_id, decision);
    }

    let mut builder =
        MarketBuilder::new(view.title.to_string(), creator_address);
    builder = configure_market_builder(
        builder,
        view.description,
        view.trading_fee,
        view.step_fee_sats,
    );

    let computed_tags = compute_market_tags(&decisions);
    builder = builder.with_tags(computed_tags);

    let builder = builder
        .with_dimensions(dimension_specs.clone())
        .with_tx_pow(
            view.tx_pow_hash_selector.unwrap_or(0),
            view.tx_pow_ordering.unwrap_or(0),
            view.tx_pow_difficulty.unwrap_or(0),
        );

    let mut market = builder.build(height, None, &decisions).map_err(|e| {
        tracing::warn!("Market creation failed for '{}': {e}", view.title);
        Error::InvalidTransaction {
            reason: format!("Market creation failed: {e}"),
        }
    })?;
    tracing::info!(
        "Market built: id={} states={} tradeable={}",
        market.id,
        market.shares().len(),
        market.get_outcome_count()
    );

    let market_id = market.id;
    let market_id_bytes = *market_id.as_bytes();
    let txid = filled_tx.txid();
    let treasury_address = generate_market_treasury_address(&market_id);

    for (vout, output) in filled_tx.transaction.outputs.iter().enumerate() {
        if let OutputContent::MarketFunds {
            market_id: output_market_id,
            amount,
            is_fee: false,
        } = &output.content
            && output_market_id == &market_id_bytes
            && output.address == treasury_address
        {
            let outpoint = OutPoint::Regular {
                txid,
                vout: vout as u32,
            };
            state
                .markets()
                .set_market_funds_utxo(rwtxn, &market_id, false, &outpoint)?;

            market.liquidity_base_sats = amount.to_sat();

            tracing::debug!(
                "Registered MarketFunds (treasury) UTXO for market {:?} with {} sats at {:?}",
                market_id,
                amount.to_sat(),
                outpoint
            );
            break;
        }
    }

    state_update.add_market_creation(MarketCreation {
        market: market.clone(),
    });

    Ok(())
}

pub(super) fn apply_amplify_beta(
    filled_tx: &FilledTransaction,
    state_update: &mut StateUpdate,
) -> Result<(), Error> {
    let amplify =
        filled_tx
            .amplify_beta()
            .ok_or_else(|| Error::InvalidTransaction {
                reason: "Not an amplify_beta transaction".to_string(),
            })?;

    let input_value_sats = filled_tx
        .get_value_in()
        .map_err(|_| Error::InvalidTransaction {
            reason: "Failed to compute input value".to_string(),
        })?
        .to_sat();

    state_update.add_pending_trade_settlement(PendingTradeSettlement {
        market_id: amplify.market_id,
        trader_address: amplify.market_author,
        input_value_sats,
        buy_cost_sats: amplify.amount,
        sell_gross_sats: 0,
        fee_sats: 0,
        miner_fee_sats: crate::validation::trade_miner_fee(
            &filled_tx.transaction,
            filled_tx.actor_address.is_some(),
        )
        .map_err(Error::BincodeSerialize)?
        .to_sat(),
        transaction_id: filled_tx.transaction.txid().0,
        is_amplify: true,
    });

    Ok(())
}

pub(super) fn revert_amplify_beta(
    state: &State,
    rwtxn: &mut RwTxn,
    filled_tx: &FilledTransaction,
) -> Result<(), Error> {
    let amplify =
        filled_tx
            .amplify_beta()
            .ok_or_else(|| Error::InvalidTransaction {
                reason: "Not an amplify_beta transaction".to_string(),
            })?;

    let mut market = state
        .markets()
        .get_market(rwtxn, &amplify.market_id)?
        .ok_or_else(|| Error::InvalidTransaction {
            reason: "Market not found during amplify_beta revert".to_string(),
        })?;
    market.liquidity_base_sats = market
        .liquidity_base_sats
        .checked_sub(amplify.amount)
        .ok_or_else(|| Error::InvalidTransaction {
            reason: "Liquidity base underflow during amplify_beta revert"
                .to_string(),
        })?;
    state.markets().update_market(rwtxn, &market)?;

    Ok(())
}
