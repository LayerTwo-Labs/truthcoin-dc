//! Decision claims, market creation, trades and share sends

use std::collections::BTreeMap;

use crate::{
    math::{
        markets,
        safe_math::{Rounding, to_sats},
        trading,
    },
    state::markets::{
        DEFAULT_MARKET_BETA, DimensionSpec, MarketId, parse_dimensions,
    },
    types::{
        Address, AmountOverflowError, Output, OutputContent, Transaction,
        TxData, transaction::SendShares,
    },
};

use super::{
    Change, CreateMarketInput, DecisionClaimInput, Error, Fee, SpendOptions,
    Wallet, listing_fee_outputs, new_tx, outputs_value, spend_inputs,
};

impl Wallet {
    /// Create a transaction to claim a decision. It pays `listing_fees`, by
    /// decision period, into the listing fee pools, and the miner fee at
    /// `fee_rate` sat/byte.
    /// Returns a new transaction ready to be signed and sent.
    pub fn claim_decision(
        &self,
        options: SpendOptions,
        input: DecisionClaimInput,
        listing_fees: &BTreeMap<u32, u64>,
        fee_rate: u64,
    ) -> Result<Transaction, Error> {
        let DecisionClaimInput {
            decision_type,
            decisions,
        } = input;
        let data = TxData::ClaimDecision(crate::types::ClaimDecisionPayload {
            decision_type,
            decisions,
        });
        let pool_outputs = listing_fee_outputs(listing_fees);
        let cost = outputs_value(&pool_outputs)?;
        let (tx, ()) = self.fund_tx(
            cost,
            Change::NewAddress,
            Fee::rate(fee_rate)?,
            |spend| {
                let selected = self.select_coins(spend, options)?;
                let mut tx = new_tx(
                    spend_inputs(selected.coins.clone()),
                    pool_outputs.clone(),
                );
                tx.data = Some(data.clone());
                Ok((tx, selected.coins.into_values().collect(), ()))
            },
        )?;
        Ok(tx)
    }

    /// Create a prediction market using dimension bracket notation
    ///
    /// Implements Bitcoin Hivemind Section 3.1 - Market Creation
    ///
    /// Dimension notation examples:
    /// - Single binary: `[00004008]`
    /// - Multiple independent: `[00004008,00004009]`
    /// - Categorical: `[[00004008,00004009,0000400a]]`
    /// - Mixed: `[00004008,[00004009,0000400a]]`
    pub fn create_market(
        &self,
        options: SpendOptions,
        input: CreateMarketInput,
        listing_fees: &BTreeMap<u32, u64>,
        fee_rate: u64,
    ) -> Result<(Transaction, crate::state::markets::MarketId), Error> {
        use crate::state::markets::{
            compute_market_id, generate_market_treasury_address,
        };

        let CreateMarketInput {
            title,
            description,
            dimensions,
            beta: input_beta,
            trading_fee,
            step_fee_sats,
            initial_liquidity,
            category_option_counts,
            tx_pow_hash_selector,
            tx_pow_ordering,
            tx_pow_difficulty,
            new_claims,
        } = input;

        let dimension_specs = parse_dimensions(&dimensions).map_err(|_| {
            Error::InvalidDecisionId {
                reason: "Failed to parse dimension specification".to_string(),
            }
        })?;

        let num_outcomes: usize = {
            let mut cat_idx = 0usize;
            dimension_specs.iter().fold(1, |acc, spec| match spec {
                DimensionSpec::Single(_) => acc * 2,
                DimensionSpec::Categorical(_) => {
                    let n = category_option_counts
                        .as_ref()
                        .and_then(|c| c.get(cat_idx).copied())
                        .unwrap_or(2);
                    cat_idx += 1;
                    acc * n
                }
            })
        };

        let storage_fee = bitcoin::Amount::from_sat(
            markets::market_storage_fee(num_outcomes),
        );

        // Determine treasury from inputs (mutually exclusive).
        // Beta is derived from treasury: `beta = treasury / ln(num_outcomes)`.
        let treasury_sats = match (input_beta, initial_liquidity) {
            (Some(_), Some(_)) => {
                return Err(Error::InvalidDecisionId {
                    reason:
                        "Specify either beta or initial_liquidity, not both"
                            .to_string(),
                });
            }
            (Some(b), None) => {
                let liq_f64 =
                    trading::calculate_lmsr_liquidity(b, num_outcomes);
                to_sats(liq_f64, Rounding::Up)
                    .map_err(|_| AmountOverflowError)?
            }
            (None, Some(liq)) => liq,
            (None, None) => {
                let liq_f64 = trading::calculate_lmsr_liquidity(
                    DEFAULT_MARKET_BETA,
                    num_outcomes,
                );
                to_sats(liq_f64, Rounding::Up)
                    .map_err(|_| AmountOverflowError)?
            }
        };

        let pool_outputs = listing_fee_outputs(listing_fees);
        let cost = outputs_value(&pool_outputs)?
            .checked_add(storage_fee)
            .and_then(|cost| {
                cost.checked_add(bitcoin::Amount::from_sat(treasury_sats))
            })
            .ok_or(AmountOverflowError)?;
        self.fund_tx(cost, Change::NewAddress, Fee::rate(fee_rate)?, |spend| {
            let selected = self.select_coins(spend, options)?;
            let inputs = spend_inputs(selected.coins.clone());
            let (first_input, _) =
                inputs.first().ok_or(Error::NotEnoughFunds)?;
            let creator_address = selected
                .coins
                .get(first_input)
                .ok_or(Error::NotEnoughFunds)?
                .address;
            let market_id = compute_market_id(
                &title,
                &description,
                &creator_address,
                &dimension_specs,
            );
            let mut outputs = Vec::new();
            if treasury_sats > 0 {
                outputs.push(Output {
                    address: generate_market_treasury_address(&market_id),
                    content: OutputContent::MarketFunds {
                        market_id: *market_id.as_bytes(),
                        amount: bitcoin::Amount::from_sat(treasury_sats),
                        is_fee: false,
                    },
                });
            }
            outputs.extend(pool_outputs.iter().cloned());
            let mut tx = new_tx(inputs, outputs);
            tx.data = Some(TxData::CreateMarket {
                title: title.clone(),
                description: description.clone(),
                dimension_specs: dimension_specs.clone(),
                new_claims: new_claims.clone(),
                trading_fee,
                step_fee_sats,
                tx_pow_hash_selector,
                tx_pow_ordering,
                tx_pow_difficulty,
            });
            Ok((tx, selected.coins.into_values().collect(), market_id))
        })
    }

    /// Build a trade that moves `market_id`'s share vector by `deltas`. The
    /// inputs cover `max_cost`, when positive, and the miner fee.
    #[allow(clippy::too_many_arguments)]
    pub fn trade(
        &self,
        options: SpendOptions,
        market_id: crate::state::markets::MarketId,
        deltas: Vec<crate::types::ShareDelta>,
        trader: Address,
        max_cost: i64,
        tx_pow_config: Option<crate::types::tx_pow::TxPowConfig>,
        prev_block_hash: crate::types::BlockHash,
    ) -> Result<Transaction, Error> {
        let tx_pow_nonce = match tx_pow_config {
            Some(config) if config.is_enabled() => {
                let pow_data = crate::types::tx_pow::serialize_trade_for_pow(
                    market_id.as_bytes(),
                    &deltas,
                    &trader,
                    max_cost,
                    &prev_block_hash,
                );
                Some(config.mine(&pow_data))
            }
            _ => None,
        };

        let data = TxData::Trade {
            market_id: MarketId::new(*market_id.as_bytes()),
            deltas,
            trader,
            max_cost,
            tx_pow_nonce,
            prev_block_hash,
        };
        let cost = bitcoin::Amount::from_sat(max_cost.max(0).unsigned_abs());
        let (tx, ()) =
            self.fund_tx(cost, Change::Settled, Fee::Trade, |spend| {
                let selected = self.select_coins(spend, options)?;
                let mut tx =
                    new_tx(spend_inputs(selected.coins.clone()), Vec::new());
                tx.data = Some(data.clone());
                Ok((tx, selected.coins.into_values().collect(), ()))
            })?;
        Ok(tx)
    }

    /// Build an `AmplifyBeta` transaction that adds `amount` sats to the
    /// market's treasury, increasing its LMSR beta (liquidity depth).
    /// The wallet must own a UTXO belonging to `market_author` so the
    /// authorization can prove author identity.
    pub fn amplify_beta(
        &self,
        options: SpendOptions,
        market_id: crate::state::markets::MarketId,
        amount: u64,
        market_author: Address,
    ) -> Result<Transaction, Error> {
        if amount == 0 {
            return Err(Error::InvalidDecisionId {
                reason: "AmplifyBeta amount must be positive".to_string(),
            });
        }

        let data = TxData::AmplifyBeta {
            market_id: MarketId::new(*market_id.as_bytes()),
            amount,
            market_author,
        };
        let cost = bitcoin::Amount::from_sat(amount);
        let (tx, ()) =
            self.fund_tx(cost, Change::Settled, Fee::Trade, |spend| {
                let selected = self.select_coins(spend, options)?;
                if !selected
                    .coins
                    .values()
                    .any(|output| output.address == market_author)
                {
                    return Err(Error::NotEnoughFunds);
                }
                let mut tx =
                    new_tx(spend_inputs(selected.coins.clone()), Vec::new());
                tx.data = Some(data.clone());
                Ok((tx, selected.coins.into_values().collect(), ()))
            })?;
        Ok(tx)
    }

    /// Send shares of one outcome to another address. The sender pays the
    /// market its step fee, on top of the miner fee at `fee_rate` sat/byte.
    pub fn send_shares(
        &self,
        options: SpendOptions,
        send: SendShares,
        fee_rate: u64,
    ) -> Result<Transaction, Error> {
        let SendShares {
            market_id,
            outcome_index,
            shares,
            sender,
            dest,
            step_fee_sats,
        } = send;
        let data = TxData::SendShares {
            market_id,
            outcome_index,
            shares,
            sender,
            dest,
            step_fee_sats,
        };
        self.fund_actor_tx(
            data,
            sender,
            bitcoin::Amount::from_sat(step_fee_sats),
            fee_rate,
            options,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap, HashSet};

    use crate::types::{
        Address, GetValue, OutPoint, Output, OutputContent, Transaction, TxData,
    };

    use crate::types::Txid;
    use crate::wallet::test_util::options;
    use crate::wallet::{
        DecisionClaimInput, Wallet, listing_fee_outputs, new_tx,
    };

    /// A claim takes a new wallet address for its change only when the
    /// funded transaction has change worth more than spending it costs
    #[test]
    fn claim_change_address() -> anyhow::Result<()> {
        let entry = crate::types::DecisionClaimEntry {
            decision_id_bytes: [0, 0, 0, 1],
            header: "decision".to_string(),
            description: String::new(),
            option_0_label: None,
            option_1_label: None,
            option_labels: None,
            tags: None,
        };
        let listing_fees = BTreeMap::from([(2, 5_000)]);
        let outpoint = OutPoint::Regular {
            txid: crate::types::Txid([5; 32]),
            vout: 0,
        };
        let mut unfunded = new_tx(
            vec![(outpoint, [0; 32])],
            listing_fee_outputs(&listing_fees),
        );
        unfunded.data =
            Some(TxData::ClaimDecision(crate::types::ClaimDecisionPayload {
                decision_type: crate::state::decisions::DecisionType::Binary,
                decisions: vec![entry.clone()],
            }));
        let fee = crate::validation::min_tx_fee(&unfunded, false)?;
        let claim =
            |change: u64| -> anyhow::Result<(Transaction, HashSet<Address>)> {
                let temp_dir = temp_dir::TempDir::with_prefix(format!(
                    "wallet-claim-{change}-{}-{}",
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)?
                        .as_nanos(),
                    std::process::id()
                ))?;
                let wallet = Wallet::new(temp_dir.path())?;
                wallet.set_seed(&[0x42; 64])?;
                let coin = Output {
                    address: wallet.get_new_address()?,
                    content: OutputContent::Value(bitcoin::Amount::from_sat(
                        5_000 + fee.to_sat() + change,
                    )),
                };
                wallet.put_utxos(
                    &HashMap::new(),
                    &HashMap::new(),
                    &HashMap::from([(outpoint, coin)]),
                )?;
                let addresses: HashSet<Address> =
                    wallet.get_issued_addresses()?.into_iter().collect();
                let tx = wallet.claim_decision(
                    options(false),
                    DecisionClaimInput {
                        decision_type:
                            crate::state::decisions::DecisionType::Binary,
                        decisions: vec![entry.clone()],
                    },
                    &listing_fees,
                    1,
                )?;
                let new_addresses = wallet
                    .get_issued_addresses()?
                    .into_iter()
                    .filter(|address| !addresses.contains(address))
                    .collect();
                Ok((tx, new_addresses))
            };

        let (exact, new_addresses) = claim(0)?;
        anyhow::ensure!(new_addresses.is_empty());
        anyhow::ensure!(
            exact
                .outputs
                .iter()
                .all(|output| !output.content.is_value())
        );

        let (dust, new_addresses) = claim(100)?;
        anyhow::ensure!(new_addresses.is_empty());
        anyhow::ensure!(
            dust.outputs.iter().all(|output| !output.content.is_value())
        );

        let (tx, new_addresses) = claim(700)?;
        let change: HashSet<Address> = tx
            .outputs
            .iter()
            .filter(|output| output.content.is_value())
            .map(|output| output.address)
            .collect();
        anyhow::ensure!(change.len() == 1 && change == new_addresses);
        Ok(())
    }

    /// A send leaves the market's step fee unspent besides the miner fee
    #[test]
    fn send_pays_step_fee() -> anyhow::Result<()> {
        use crate::{types::transaction::SendShares, validation::min_tx_fee};

        let temp_dir = temp_dir::TempDir::with_prefix(format!(
            "wallet-send-shares-{}-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos(),
            std::process::id()
        ))?;
        let wallet = Wallet::new(temp_dir.path())?;
        wallet.set_seed(&[0x42; 64])?;
        let sender = wallet.get_new_address()?;
        let coin = bitcoin::Amount::from_sat(100_000);
        wallet.put_utxos(
            &HashMap::new(),
            &HashMap::new(),
            &HashMap::from([(
                OutPoint::Regular {
                    txid: Txid([5; 32]),
                    vout: 0,
                },
                Output {
                    address: sender,
                    content: OutputContent::Value(coin),
                },
            )]),
        )?;

        let tx = wallet.send_shares(
            options(false),
            SendShares {
                market_id: crate::state::markets::MarketId::new([1; 6]),
                outcome_index: 0,
                shares: 500,
                sender,
                dest: Address([5; 20]),
                step_fee_sats: 10,
            },
            1,
        )?;
        let value_out = tx
            .outputs
            .iter()
            .map(Output::get_value)
            .sum::<bitcoin::Amount>();
        anyhow::ensure!(
            coin - value_out
                == min_tx_fee(&tx, false)? + bitcoin::Amount::from_sat(10)
        );
        anyhow::ensure!(tx.outputs.iter().all(|out| out.address == sender));
        Ok(())
    }
}
