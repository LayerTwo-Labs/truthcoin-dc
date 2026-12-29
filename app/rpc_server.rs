use std::{
    collections::{HashMap, HashSet},
    net::SocketAddr,
    path::Path,
    sync::Arc,
};

use bitcoin::Amount;
use jsonrpsee::{
    PendingSubscriptionSink, SubscriptionMessage,
    core::{
        RpcResult, SubscriptionResult, async_trait,
        middleware::RpcServiceBuilder,
    },
    server::{Server, middleware::http::HostFilterLayer},
    types::ErrorObject,
};
use tokio::sync::broadcast::error::RecvError;
use tower_http::{
    request_id::{
        MakeRequestId, PropagateRequestIdLayer, RequestId, SetRequestIdLayer,
    },
    trace::{DefaultOnFailure, DefaultOnResponse, TraceLayer},
};
use truthcoin_dc::{
    math::{
        safe_math::{self, Rounding},
        trading,
    },
    node::Node,
    state::{
        MarketState,
        channels::{self, Channel},
    },
    types::{
        Address, Authorization, AuthorizedTransaction, Block, BlockHash,
        BlockIndex, BlockIndexTx, EncryptionPubKey, M6id, MempoolTx, OfferId,
        PointedOutput, ShareDelta, SpentOutput, TxData, Txid, VerifyingKey,
        Votecoin, VotecoinOffer, WithdrawalBundle,
        authorization::{self, Dst, Signature},
        channel::{
            ChannelBalance, ChannelId, ChannelRecord, ChannelState,
            ChannelTrade, SignedChannelState,
        },
        net::{Peer, PeerAddress},
        transaction::SendShares,
        wallet::{Balance, TransferDests},
    },
    validation::DecisionValidator,
    wallet::{
        self, CreateMarketInput, DecisionClaimInput,
        channels::{CloseTerms, MarketTerms, OpeningTerms, Refusal},
    },
};
use truthcoin_dc_app_rpc_api::{
    self as rpc_api,
    channels::{
        ChannelBackup, ChannelCloseRequest, ChannelOpenRequest,
        ChannelOpenResponse, ChannelProposal, ChannelPunishRequest,
        ListedChannel, OwnChannel, OwnChannels,
    },
    markets::{
        ConsensusResults, CreateTradeRequest, CreateTradeResponse,
        DecisionFilter, DecisionListItem, DecisionState, DecisionSummary,
        MarketAmplifyBetaRequest, MarketBuyRequest, MarketBuyResponse,
        MarketDimension, MarketDimensionKind, MarketOutcome, MarketSellRequest,
        MarketSellResponse, MarketSendSharesRequest, MarketStatus,
        MarketTradeRequest, MarketTradeResponse, ParticipationStats,
        PeriodStats, VoteFilter, VoteInfo, VoterInfo, VoterInfoFull,
        VotingPeriodFull,
    },
    node::TxInfo,
    typewit::const_marker::Bool,
};

use crate::{
    app::{App, MainchainTransport},
    rpc_auth::{BearerAuthLayer, GuardLayer},
};

const CONSENSUS_ALGORITHM_VERSION: &str = "SVD-PCA-v1.0";

fn custom_err_msg(err_msg: impl Into<String>) -> ErrorObject<'static> {
    ErrorObject::owned(-1, err_msg.into(), Option::<()>::None)
}

fn custom_err<Error>(error: Error) -> ErrorObject<'static>
where
    anyhow::Error: From<Error>,
{
    let error = anyhow::Error::from(error);
    custom_err_msg(format!("{error:#}"))
}

#[derive(Clone)]
#[repr(transparent)]
pub struct RpcServerImpl<const ENABLE_PRIVATE_API: bool> {
    app: App,
}

fn market_dimension_data(
    market: &truthcoin_dc::state::markets::Market,
    decisions: &HashMap<
        truthcoin_dc::state::decisions::DecisionId,
        truthcoin_dc::state::decisions::Decision,
    >,
) -> Result<Vec<MarketDimension>, truthcoin_dc::state::Error> {
    market
        .dimension_specs
        .iter()
        .enumerate()
        .map(|(dimension_index, dimension_spec)| {
            let decision_id = match dimension_spec {
                truthcoin_dc::state::markets::DimensionSpec::Single(id)
                | truthcoin_dc::state::markets::DimensionSpec::Categorical(
                    id,
                ) => *id,
            };
            let decision = decisions.get(&decision_id).ok_or(
                truthcoin_dc::state::markets::MarketError::DecisionNotFound {
                    decision_id,
                },
            )?;

            let kind = match &decision.decision_type {
                truthcoin_dc::state::decisions::DecisionType::Binary => {
                    let (lower, upper) = decision.get_binary_labels();
                    MarketDimensionKind::Binary {
                        lower_label: lower,
                        upper_label: upper,
                    }
                }
                truthcoin_dc::state::decisions::DecisionType::Scaled {
                    min,
                    max,
                    increment,
                } => {
                    let lower = decision
                        .option_0_label
                        .clone()
                        .unwrap_or_else(|| "Lower basis".to_string());
                    let upper = decision
                        .option_1_label
                        .clone()
                        .unwrap_or_else(|| "Upper basis".to_string());
                    MarketDimensionKind::Scaled {
                        min: *min,
                        max: *max,
                        increment: *increment,
                        // Decision definitions currently have no unit field.
                        unit: None,
                        lower_label: lower,
                        upper_label: upper,
                    }
                }
                truthcoin_dc::state::decisions::DecisionType::Category {
                    options,
                } => MarketDimensionKind::Category {
                    options: options.clone(),
                },
            };

            Ok(MarketDimension {
                dimension_index,
                decision_id: decision_id.to_hex(),
                name: decision.header.clone(),
                kind,
            })
        })
        .collect()
}

fn market_outcomes(
    market: &truthcoin_dc::state::markets::Market,
    decisions: &HashMap<
        truthcoin_dc::state::decisions::DecisionId,
        truthcoin_dc::state::decisions::Decision,
    >,
    prices: &[f64],
) -> Vec<MarketOutcome> {
    market
        .get_valid_state_combos()
        .iter()
        .enumerate()
        .map(|(display_index, (full_state_index, coordinates))| {
            let name = match market
                .describe_outcome_by_state(*full_state_index, decisions)
            {
                Ok(description) => description,
                Err(_) => format!("Outcome {full_state_index}"),
            };
            let current_price =
                prices.get(display_index).copied().unwrap_or(0.0);

            MarketOutcome {
                outcome_index: display_index,
                label: name,
                price: current_price,
                volume_sats: market
                    .outcome_volumes_sats
                    .get(display_index)
                    .copied()
                    .unwrap_or(0),
                full_state_index: *full_state_index,
                coordinates: (*coordinates).clone(),
            }
        })
        .collect()
}

/// Per-decision slot allocation request.
pub(crate) struct SlotRequest {
    pub period_index: u32,
    pub decision_type: truthcoin_dc::state::decisions::DecisionType,
    pub header: String,
    pub description: String,
    pub option_0_label: Option<String>,
    pub option_1_label: Option<String>,
    pub option_labels: Option<Vec<String>>,
    pub tags: Option<Vec<String>>,
}

/// Result of allocating a slot for one decision: assigned ID + entry + fee.
#[allow(dead_code)]
pub(crate) struct AllocatedSlot {
    pub decision_id: truthcoin_dc::state::decisions::DecisionId,
    pub decision_type: truthcoin_dc::state::decisions::DecisionType,
    pub entry: truthcoin_dc::types::DecisionClaimEntry,
    pub listing_fee_sats: u64,
}

/// Allocate slots and compute listing fees for a batch of new decision
/// claims. For each request, picks the cheapest unlocked slot in the
/// requested period, considering tier pricing and the mempool's pending
/// claims. Returns one [`AllocatedSlot`] per request in input order.
pub(crate) fn allocate_decision_slots(
    node: &Node<MainchainTransport>,
    requests: &[SlotRequest],
) -> RpcResult<Vec<AllocatedSlot>> {
    use std::collections::{BTreeMap, BTreeSet};
    use truthcoin_dc::math::decisions as math_decisions;
    use truthcoin_dc::types::DecisionClaimEntry;

    let pending_claim_ids: BTreeSet<[u8; 4]> =
        node.get_pending_decision_claim_ids().map_err(custom_err)?;

    let mut per_period_picked: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    let mut allocated = Vec::with_capacity(requests.len());

    for (i, req) in requests.iter().enumerate() {
        if req.header.len() > 100 {
            return Err(custom_err_msg(format!(
                "Header for entry {i} (period {}) must be 100 bytes or less",
                req.period_index
            )));
        }
        if req.description.len() > 2000 {
            return Err(custom_err_msg(format!(
                "Description for entry {i} (period {}) must be 2000 bytes \
                 or less",
                req.period_index
            )));
        }

        let pricing = node
            .get_listing_fee_info(req.period_index)
            .map_err(custom_err)?
            .ok_or_else(|| {
                custom_err_msg(format!(
                    "no pricing record for period {}",
                    req.period_index
                ))
            })?;

        let available = node
            .get_available_decisions_in_period(
                truthcoin_dc::state::voting::types::VotingPeriodId::new(
                    req.period_index,
                ),
            )
            .map_err(custom_err)?;

        let picked_set = per_period_picked.entry(req.period_index).or_default();

        let picked = available
            .into_iter()
            .find(|id| {
                math_decisions::slot_unlocked(
                    id.decision_index(),
                    pricing.mints,
                ) && !pending_claim_ids.contains(&id.as_bytes())
                    && !picked_set.contains(&id.decision_index())
            })
            .ok_or_else(|| {
                custom_err_msg(format!(
                    "No available standard slot in period {}",
                    req.period_index
                ))
            })?;

        picked_set.insert(picked.decision_index());

        let listing_fee_sats = math_decisions::fee_for_index(
            pricing.p_period,
            pricing.mints,
            picked.decision_index(),
        )
        .map_err(|e| custom_err_msg(e.to_string()))?;

        allocated.push(AllocatedSlot {
            decision_id: picked,
            decision_type: req.decision_type.clone(),
            entry: DecisionClaimEntry {
                decision_id_bytes: picked.as_bytes(),
                header: req.header.clone(),
                description: req.description.clone(),
                option_0_label: req.option_0_label.clone(),
                option_1_label: req.option_1_label.clone(),
                option_labels: req.option_labels.clone(),
                tags: req.tags.clone(),
            },
            listing_fee_sats,
        });
    }

    Ok(allocated)
}

/// The listing fees of allocated slots, by decision period
pub(crate) fn listing_fees_by_period(
    allocated: &[AllocatedSlot],
) -> RpcResult<std::collections::BTreeMap<u32, u64>> {
    let mut listing_fees = std::collections::BTreeMap::new();
    for slot in allocated {
        let owed: &mut u64 = listing_fees
            .entry(slot.decision_id.period_index())
            .or_default();
        *owed = owed
            .checked_add(slot.listing_fee_sats)
            .ok_or_else(|| custom_err_msg("listing fee overflow"))?;
    }
    Ok(listing_fees)
}

/// The listing fees of all periods together
fn total_listing_fee(
    listing_fees: &std::collections::BTreeMap<u32, u64>,
) -> RpcResult<u64> {
    listing_fees
        .values()
        .try_fold(0u64, |total, fee| total.checked_add(*fee))
        .ok_or_else(|| custom_err_msg("listing fee overflow"))
}

/// The fee rate the caller asked for, or else the minimum, in sat/byte
pub(crate) fn fee_rate_or_min(fee_rate: Option<u64>) -> u64 {
    fee_rate.unwrap_or(truthcoin_dc::validation::MIN_FEERATE_SATS_PER_BYTE)
}

fn parse_market_id(
    market_id: &str,
) -> RpcResult<truthcoin_dc::state::MarketId> {
    let market_id_bytes = const_hex::decode(market_id)
        .map_err(|_| custom_err_msg("Invalid market ID hex format"))?;

    if market_id_bytes.len() != 6 {
        return Err(custom_err_msg("Market ID must be exactly 6 bytes"));
    }

    let mut id_array = [0u8; 6];
    id_array.copy_from_slice(&market_id_bytes);
    Ok(truthcoin_dc::state::MarketId::new(id_array))
}

impl<const ENABLE_PRIVATE_API: bool> RpcServerImpl<ENABLE_PRIVATE_API> {
    #[inline(always)]
    fn node(&self) -> &Node<MainchainTransport> {
        &self.app.node
    }

    /// What a channel opening needs to know of a market that is trading
    fn market_terms(
        &self,
        market_id: &truthcoin_dc::state::MarketId,
    ) -> RpcResult<MarketTerms> {
        let market = self
            .node()
            .get_market_by_id(market_id)
            .map_err(custom_err)?
            .ok_or_else(|| custom_err_msg("Market not found"))?;
        if market.state() != MarketState::Trading {
            return Err(custom_err_msg("Market is not trading"));
        }
        Ok(MarketTerms {
            outcomes: market.shares().len(),
            step_fee_sats: market.step_fee_sats,
        })
    }

    fn channel(&self, channel_id: &ChannelId) -> RpcResult<Channel> {
        self.app
            .node
            .try_get_channel(channel_id)
            .map_err(custom_err)?
            .ok_or_else(|| {
                custom_err(channels::Error::UnknownChannel(*channel_id))
            })
    }

    /// Price a trade against the market's mempool shares, and the prices it
    /// leaves
    fn quote_market_trade(
        &self,
        market: &truthcoin_dc::state::Market,
        deltas: &[ShareDelta],
    ) -> RpcResult<(trading::TradeQuote, Vec<f64>)> {
        let current_shares = self
            .node()
            .get_mempool_shares(&market.id)
            .map_err(custom_err)?
            .unwrap_or_else(|| market.shares().clone());
        let beta = self.node().get_market_beta(market).map_err(custom_err)?;
        let quote = trading::quote_trade(
            &current_shares,
            deltas,
            beta,
            market.trading_fee(),
        )
        .map_err(|e| custom_err_msg(format!("Invalid trade: {e}")))?;
        let new_prices = trading::calculate_prices(&quote.new_shares, beta)
            .map(|prices| prices.to_vec())
            .unwrap_or_default();
        Ok((quote, new_prices))
    }

    /// Build, sign and send a trade bound to the current tip
    fn send_market_trade(
        &self,
        market: &truthcoin_dc::state::Market,
        deltas: Vec<ShareDelta>,
        trader: Address,
        max_cost: i64,
    ) -> RpcResult<Txid> {
        let prev_block_hash = self
            .node()
            .try_get_tip()
            .map_err(custom_err)?
            .ok_or_else(|| custom_err_msg("Chain has no tip"))?;
        let tx = self
            .app
            .wallet
            .trade(
                self.app.spend_options().map_err(custom_err)?,
                market.id,
                deltas,
                trader,
                max_cost,
                Some(market.tx_pow_config()),
                prev_block_hash,
            )
            .map_err(custom_err)?;
        let txid = tx.txid();
        self.app.sign_and_send(tx).map_err(custom_err)?;
        Ok(txid)
    }

    fn first_wallet_address(&self) -> RpcResult<Address> {
        self.app
            .wallet
            .get_addresses()
            .map_err(custom_err)?
            .into_iter()
            .next()
            .ok_or_else(|| custom_err_msg("Wallet has no addresses"))
    }

    async fn decisions_status(
        &self,
    ) -> RpcResult<truthcoin_dc_app_rpc_api::markets::DecisionPeriodStatus>
    {
        let config = self.node().get_decision_config();
        let is_testing_mode = config.is_blocks_mode();
        let blocks_per_period =
            if is_testing_mode { config.length() } else { 0 };

        let current_period =
            self.node().get_current_period().map_err(custom_err)?;

        let genesis_ts = self
            .node()
            .get_genesis_timestamp()
            .map_err(custom_err)?
            .unwrap_or(0);
        let current_period_name = self
            .node()
            .get_decisions_db()
            .period_to_string(current_period, genesis_ts);

        Ok(truthcoin_dc_app_rpc_api::markets::DecisionPeriodStatus {
            is_testing_mode,
            blocks_per_period,
            current_period,
            current_period_name,
        })
    }

    async fn get_decision_by_id(
        &self,
        decision_id_hex: String,
    ) -> RpcResult<Option<truthcoin_dc_app_rpc_api::markets::DecisionDetails>>
    {
        let decision_id =
            DecisionValidator::parse_decision_id_from_hex(&decision_id_hex)
                .map_err(custom_err)?;
        let entry_opt = self
            .node()
            .get_decision_entry(decision_id)
            .map_err(custom_err)?;

        let result = entry_opt.map(|entry| {
            let content = match entry.decision {
                None => truthcoin_dc_app_rpc_api::markets::DecisionContentInfo::Empty,
                Some(decision) => {
                    truthcoin_dc_app_rpc_api::markets::DecisionContentInfo::Decision({
                        let id = const_hex::encode(decision.id());
                        let mm = const_hex::encode(
                            decision.market_maker_pubkey_hash,
                        );
                        truthcoin_dc_app_rpc_api::markets::DecisionInfo {
                            id,
                            market_maker_pubkey_hash: mm,
                            is_standard: decision_id.is_standard(),
                            decision_type: decision.decision_type,
                            header: decision.header,
                            description: decision.description,
                            tags: decision.tags,
                        }
                    })
                }
            };

            truthcoin_dc_app_rpc_api::markets::DecisionDetails {
                decision_id_hex: decision_id.to_hex(),
                period_index: decision_id.period_index(),
                decision_index: decision_id.decision_index(),
                content,
            }
        });

        Ok(result)
    }

    async fn view_market(
        &self,
        market_id: String,
    ) -> RpcResult<Option<truthcoin_dc_app_rpc_api::markets::MarketData>> {
        let market_id_struct = parse_market_id(&market_id)?;

        let (market, computed_state) = match self
            .app
            .node
            .get_market_by_id_with_state(&market_id_struct)
            .map_err(custom_err)?
        {
            Some((market, computed_state)) => (market, computed_state),
            None => return Ok(None),
        };

        let decisions = self
            .app
            .node
            .get_market_decisions(&market)
            .map_err(custom_err)?;

        let valid_state_combos = market.get_valid_state_combos();

        let mempool_shares_opt = self
            .app
            .node
            .get_mempool_shares(&market_id_struct)
            .map_err(custom_err)?;
        let effective_b =
            self.app.node.get_market_beta(&market).map_err(custom_err)?;
        let shares_for_pricing =
            mempool_shares_opt.as_ref().unwrap_or(market.shares());
        let prices: Vec<f64> =
            trading::calculate_prices(shares_for_pricing, effective_b)
                .map(|p| p.to_vec())
                .unwrap_or_else(|_| {
                    let n = shares_for_pricing.len();
                    if n > 0 {
                        vec![1.0 / n as f64; n]
                    } else {
                        Vec::new()
                    }
                });

        let total_volume_sats = market.total_volume_sats;
        let dimensions =
            market_dimension_data(&market, &decisions).map_err(custom_err)?;
        let outcomes = market_outcomes(&market, &decisions, &prices);

        let resolution = if computed_state
            == truthcoin_dc::state::markets::MarketState::Settled
        {
            let final_prices = market.final_prices();
            let mut winning_outcomes = Vec::new();

            for (i, (state_idx, _combo)) in
                valid_state_combos.iter().enumerate()
            {
                let final_price = final_prices.get(i).copied().unwrap_or(0.0);
                if final_price > 0.0 {
                    let name = match market
                        .describe_outcome_by_state(*state_idx, &decisions)
                    {
                        Ok(description) => description,
                        Err(_) => format!("Outcome {state_idx}"),
                    };
                    winning_outcomes.push(
                        truthcoin_dc_app_rpc_api::markets::WinningOutcome {
                            outcome_index: i,
                            label: name,
                            price: final_price,
                        },
                    );
                }
            }

            let summary = if winning_outcomes.len() == 1 {
                format!("Resolved: {}", winning_outcomes[0].label)
            } else if winning_outcomes.is_empty() {
                "No winning outcome".to_string()
            } else {
                let names: Vec<String> = winning_outcomes
                    .iter()
                    .map(|w| format!("{} ({:.1}%)", w.label, w.price * 100.0))
                    .collect();
                format!("Resolved: {}", names.join(", "))
            };

            Some(truthcoin_dc_app_rpc_api::markets::MarketResolution {
                winning_outcomes,
                summary,
            })
        } else {
            None
        };

        let treasury_sats = self
            .app
            .node
            .get_market_treasury_sats(&market_id_struct)
            .map_err(custom_err)?;
        let market_data = truthcoin_dc_app_rpc_api::markets::MarketData {
            market_id,
            title: market.title.clone(),
            description: market.description.clone(),
            tags: market.tags.clone(),
            creator_address: market.creator_address.to_string(),
            created_at_height: market.created_at_height,
            expires_at_height: market.expires_at_height,
            dimensions,
            outcomes,
            state: MarketStatus::from(computed_state),
            beta: effective_b,
            liquidity_base_sats: market.liquidity_base_sats,
            treasury_sats,
            total_volume_sats,
            trading_fee_rate: market.trading_fee(),
            step_fee_sats: market.step_fee_sats,
            resolution,
            tx_pow_hash_selector: market.tx_pow_hash_selector,
            tx_pow_ordering: market.tx_pow_ordering,
            tx_pow_difficulty: market.tx_pow_difficulty,
        };

        Ok(Some(market_data))
    }

    async fn user_positions(
        &self,
        address: Address,
    ) -> RpcResult<truthcoin_dc_app_rpc_api::markets::UserHoldings> {
        let node = &self.node();

        let positions_data = node
            .get_user_share_positions(&address)
            .map_err(custom_err)?;

        let mut positions = Vec::new();
        let mut total_value = 0.0;
        let mut total_cost_basis = 0.0;
        let mut active_markets = std::collections::HashSet::new();
        let mut last_updated_height = 0u32;

        let unique_market_ids: Vec<truthcoin_dc::state::MarketId> =
            positions_data
                .iter()
                .map(|(market_id, _, _)| *market_id)
                .collect::<std::collections::HashSet<_>>()
                .into_iter()
                .collect();

        let markets_map = node
            .get_markets_batch(&unique_market_ids)
            .map_err(custom_err)?;

        let mut prices_cache = std::collections::HashMap::new();
        for (market_id, market) in &markets_map {
            let beta = node.get_market_beta(market).map_err(custom_err)?;
            prices_cache.insert(*market_id, market.current_prices(beta));
        }

        for (market_id, outcome_index, position_data) in positions_data {
            if let (Some(market), Some(current_prices)) =
                (markets_map.get(&market_id), prices_cache.get(&market_id))
            {
                let outcome_price = current_prices
                    .get(outcome_index as usize)
                    .copied()
                    .unwrap_or(0.0);
                let shares = position_data;
                let current_value = shares as f64 * outcome_price;

                let outcome_name = if let Some(combo) =
                    market.state_combos.get(outcome_index as usize)
                {
                    format!("Outcome {outcome_index}: {combo:?}")
                } else {
                    format!("Outcome {outcome_index}")
                };

                positions.push(
                    truthcoin_dc_app_rpc_api::markets::SharePosition {
                        market_id: market_id.to_string(),
                        outcome_index: outcome_index as usize,
                        outcome_name,
                        shares,
                        avg_purchase_price: outcome_price,
                        current_price: outcome_price,
                        current_value,
                        unrealized_pnl: 0.0,
                        cost_basis: current_value,
                    },
                );

                total_value += current_value;
                total_cost_basis += current_value;
                active_markets.insert(market_id);
                last_updated_height =
                    last_updated_height.max(market.last_updated_height);
            }
        }

        let total_unrealized_pnl = total_value - total_cost_basis;

        Ok(truthcoin_dc_app_rpc_api::markets::UserHoldings {
            address: address.to_string(),
            positions,
            total_value,
            total_cost_basis,
            total_unrealized_pnl,
            active_markets: active_markets.len(),
            last_updated_height,
        })
    }

    async fn market_user_positions(
        &self,
        address: Address,
        market_id: String,
    ) -> RpcResult<Vec<truthcoin_dc_app_rpc_api::markets::SharePosition>> {
        let market_id_struct = parse_market_id(&market_id)?;
        let node = &self.node();

        let positions_data = node
            .get_market_user_positions(&address, &market_id_struct)
            .map_err(custom_err)?;

        let mut positions = Vec::new();

        if let Ok(Some(market)) = node.get_market_by_id(&market_id_struct) {
            let beta = node.get_market_beta(&market).map_err(custom_err)?;
            let current_prices = market.current_prices(beta);

            for (outcome_index, position_data) in positions_data {
                let outcome_price = current_prices
                    .get(outcome_index as usize)
                    .copied()
                    .unwrap_or(0.0);
                let shares = position_data;
                let current_value = shares as f64 * outcome_price;

                let outcome_name = if let Some(combo) =
                    market.state_combos.get(outcome_index as usize)
                {
                    format!("Outcome {outcome_index}: {combo:?}")
                } else {
                    format!("Outcome {outcome_index}")
                };

                positions.push(
                    truthcoin_dc_app_rpc_api::markets::SharePosition {
                        market_id: market_id.clone(),
                        outcome_index: outcome_index as usize,
                        outcome_name,
                        shares,
                        avg_purchase_price: outcome_price,
                        current_price: outcome_price,
                        current_value,
                        unrealized_pnl: 0.0,
                        cost_basis: current_value,
                    },
                );
            }
        }

        Ok(positions)
    }
}

/// Trade legs in the canonical order, ascending by outcome
fn share_deltas(mut deltas: Vec<ShareDelta>) -> Vec<ShareDelta> {
    deltas.sort_by_key(|delta| delta.outcome_index);
    deltas
}

fn check_buy_limit(cost_sats: u64, max_cost: u64) -> RpcResult<()> {
    if cost_sats > max_cost {
        return Err(custom_err_msg(format!(
            "Share cost {cost_sats} sats exceeds maximum cost {max_cost} sats (slippage protection)",
        )));
    }
    Ok(())
}

pub struct PrivateOnlyRpcServerImpl;

#[async_trait]
impl rpc_api::open_api::RpcServer for PrivateOnlyRpcServerImpl {
    async fn openapi_schema(&self) -> RpcResult<utoipa::openapi::OpenApi> {
        rpc_api::private_openapi().map_err(custom_err)
    }
}

#[async_trait]
impl rpc_api::open_api::RpcServer for RpcServerImpl<false> {
    async fn openapi_schema(&self) -> RpcResult<utoipa::openapi::OpenApi> {
        rpc_api::public_openapi().map_err(custom_err)
    }
}

#[async_trait]
impl rpc_api::open_api::RpcServer for RpcServerImpl<true> {
    async fn openapi_schema(&self) -> RpcResult<utoipa::openapi::OpenApi> {
        rpc_api::openapi().map_err(custom_err)
    }
}

#[async_trait]
impl rpc_api::node::PrivateRpcServer for RpcServerImpl<true> {
    async fn connect_peer(&self, addr: PeerAddress) -> RpcResult<()> {
        let resolved_addr = truthcoin_dc::net::resolve_peer_address(
            self.app.node.dns_resolver(),
            addr,
        )
        .await
        .map_err(custom_err)?;
        self.app
            .node
            .connect_peer(resolved_addr)
            .map_err(custom_err)
    }

    async fn forget_peer(&self, addr: PeerAddress) -> RpcResult<()> {
        match self.app.node.forget_peer(&addr) {
            Ok(_) => Ok(()),
            Err(err) => Err(custom_err(err)),
        }
    }

    async fn invalidate_block(
        &self,
        block_hash: truthcoin_dc::types::BlockHash,
    ) -> RpcResult<()> {
        self.app
            .node
            .invalidate_block(block_hash)
            .map_err(custom_err)
    }

    async fn remove_from_mempool(&self, txid: Txid) -> RpcResult<()> {
        self.app.node.remove_from_mempool(txid).map_err(custom_err)
    }

    async fn stop(&self) {
        std::process::exit(0);
    }

    async fn sync_to_tip(&self, block_hash: BlockHash) -> RpcResult<bool> {
        self.node()
            .sync_to_tip(block_hash)
            .await
            .map_err(custom_err)
    }
}

#[async_trait]
impl<const ENABLE_PRIVATE_API: bool>
    rpc_api::node::get_block::RpcServer<Bool<false>>
    for RpcServerImpl<ENABLE_PRIVATE_API>
{
    async fn get_block(
        &self,
        block_hash: truthcoin_dc::types::BlockHash,
        _verbose: Bool<false>,
    ) -> RpcResult<
        Option<<Bool<false> as rpc_api::node::get_block::Verbosity>::Response>,
    > {
        let Some(header) = self
            .app
            .node
            .try_get_header(block_hash)
            .map_err(custom_err)?
        else {
            return Ok(None);
        };
        let body = self.app.node.get_body(block_hash).map_err(custom_err)?;
        let block = truthcoin_dc::types::Block { header, body };
        Ok(Some(block))
    }
}

#[async_trait]
impl<const ENABLE_PRIVATE_API: bool>
    rpc_api::node::get_block::RpcServer<Bool<true>>
    for RpcServerImpl<ENABLE_PRIVATE_API>
{
    async fn get_block(
        &self,
        block_hash: truthcoin_dc::types::BlockHash,
        _verbose: Bool<true>,
    ) -> RpcResult<
        Option<<Bool<true> as rpc_api::node::get_block::Verbosity>::Response>,
    > {
        let Some(header) = self
            .app
            .node
            .try_get_header(block_hash)
            .map_err(custom_err)?
        else {
            return Ok(None);
        };
        let truthcoin_dc::types::Body {
            coinbase,
            transactions,
            authorizations,
            actor_proofs,
        } = self.app.node.get_body(block_hash).map_err(custom_err)?;
        let transactions_verbose = transactions
            .into_iter()
            .map(|tx| {
                Ok(truthcoin_dc_app_rpc_api::node::TransactionVerbose {
                    canonical_bytes: tx.canonical_bytes()?,
                    tx,
                })
            })
            .collect::<std::io::Result<_>>()
            .map_err(custom_err)?;
        let body = truthcoin_dc_app_rpc_api::node::get_block::BodyVerbose {
            coinbase,
            transactions: transactions_verbose,
            authorizations,
            actor_proofs,
        };
        let block_verbose =
            truthcoin_dc_app_rpc_api::node::get_block::BlockVerbose {
                header,
                body,
            };
        Ok(Some(block_verbose))
    }
}

#[async_trait]
impl<const ENABLE_PRIVATE_API: bool> rpc_api::node::RpcServer
    for RpcServerImpl<ENABLE_PRIVATE_API>
{
    async fn connect_block(
        &self,
        block: Block,
        main_block_hash: bitcoin::BlockHash,
    ) -> RpcResult<bool> {
        self.app
            .local_pool
            .spawn_pinned({
                let app = self.app.clone();
                move || async move {
                    app.connect_block(block, main_block_hash)
                        .await
                        .map_err(custom_err)
                }
            })
            .await
            .unwrap()
    }

    async fn get_block_hash(
        &self,
        height: u32,
    ) -> RpcResult<Option<truthcoin_dc::types::BlockHash>> {
        self.app.node.try_get_block_hash(height).map_err(custom_err)
    }

    async fn get_block_index(
        &self,
        block_hash: truthcoin_dc::types::BlockHash,
    ) -> RpcResult<BlockIndex> {
        let (body, events) = self
            .app
            .node
            .get_block_index(block_hash)
            .map_err(custom_err)?;
        let skipped_tx_indices = self
            .app
            .node
            .get_skipped_tx_indices(block_hash)
            .map_err(custom_err)?;
        let txs = body
            .transactions
            .iter()
            .enumerate()
            .map(|(tx_idx, tx)| {
                BlockIndexTx::new(
                    tx,
                    skipped_tx_indices.contains(&(tx_idx as u32)),
                )
            })
            .collect::<Result<_, _>>()
            .map_err(custom_err)?;
        let market_utxos = self
            .app
            .node
            .get_market_utxos(block_hash)
            .map_err(custom_err)?;
        Ok(BlockIndex::new(txs, events, market_utxos))
    }

    async fn get_best_sidechain_block_hash(
        &self,
    ) -> RpcResult<Option<truthcoin_dc::types::BlockHash>> {
        self.app.node.try_get_tip().map_err(custom_err)
    }

    async fn get_best_mainchain_block_hash(
        &self,
    ) -> RpcResult<Option<bitcoin::BlockHash>> {
        let Some(sidechain_hash) =
            self.app.node.try_get_tip().map_err(custom_err)?
        else {
            // No sidechain tip, so no best mainchain block hash.
            return Ok(None);
        };
        let block_hash = self
            .app
            .node
            .get_best_main_verification(sidechain_hash)
            .map_err(custom_err)?;
        Ok(Some(block_hash))
    }

    async fn get_bmm_inclusions(
        &self,
        block_hash: truthcoin_dc::types::BlockHash,
    ) -> RpcResult<Vec<bitcoin::BlockHash>> {
        self.app
            .node
            .get_bmm_inclusions(block_hash)
            .map_err(custom_err)
    }

    async fn get_stxos(
        &self,
        addresses: HashSet<Address>,
    ) -> RpcResult<Vec<PointedOutput<SpentOutput>>> {
        let res = self
            .app
            .node
            .get_stxos_by_addresses(&addresses)
            .map_err(custom_err)?
            .into_iter()
            .map(|(outpoint, output)| PointedOutput { outpoint, output })
            .collect();
        Ok(res)
    }

    async fn get_transaction(
        &self,
        txid: Txid,
    ) -> RpcResult<Option<rpc_api::node::GetTransactionResponse>> {
        let res =
            self.app
                .node
                .try_get_transaction(txid)
                .map_err(custom_err)?
                .map(|(tx, block_hash)| {
                    rpc_api::node::GetTransactionResponse { tx, block_hash }
                });
        Ok(res)
    }

    async fn get_utxos(
        &self,
        addresses: HashSet<Address>,
    ) -> RpcResult<Vec<PointedOutput>> {
        let res = self
            .app
            .node
            .get_utxos_by_addresses(&addresses)
            .map_err(custom_err)?
            .into_iter()
            .map(|(outpoint, output)| PointedOutput { outpoint, output })
            .collect();
        Ok(res)
    }

    async fn get_withdrawal_bundle(
        &self,
        m6id: M6id,
    ) -> RpcResult<Option<rpc_api::node::GetWithdrawalBundleResponse>> {
        let Some((bundle_info, bundle_status)) = self
            .app
            .node
            .try_get_withdrawal_bundle(&m6id)
            .map_err(custom_err)?
        else {
            return Ok(None);
        };
        let response = rpc_api::node::GetWithdrawalBundleResponse {
            info: bundle_info,
            status: bundle_status,
        };
        Ok(Some(response))
    }

    async fn getblockcount(&self) -> RpcResult<u32> {
        let height = self.app.node.try_get_height().map_err(custom_err)?;
        let block_count = height.map_or(0, |height| height + 1);
        Ok(block_count)
    }

    async fn latest_failed_withdrawal_bundle_height(
        &self,
    ) -> RpcResult<Option<u32>> {
        let height = self
            .app
            .node
            .get_latest_failed_withdrawal_bundle_height()
            .map_err(custom_err)?;
        Ok(height)
    }

    async fn list_mempool(&self) -> RpcResult<Vec<MempoolTx>> {
        let txs = self.app.node.get_all_transactions().map_err(custom_err)?;
        txs.into_iter()
            .map(|authorized| MempoolTx::new(authorized.transaction))
            .collect::<Result<_, _>>()
            .map_err(custom_err)
    }

    async fn list_peers(&self) -> RpcResult<Vec<Peer>> {
        let peers = self.app.node.get_active_peers();
        Ok(peers)
    }

    async fn channel_get(
        &self,
        channel_id: ChannelId,
    ) -> RpcResult<Option<Channel>> {
        self.app
            .node
            .try_get_channel(&channel_id)
            .map_err(custom_err)
    }

    async fn channel_list(
        &self,
        party: Option<Address>,
    ) -> RpcResult<Vec<ListedChannel>> {
        let channels = self.app.node.get_channels(party).map_err(custom_err)?;
        Ok(channels
            .into_iter()
            .map(|(channel_id, channel)| ListedChannel {
                channel_id,
                channel,
            })
            .collect())
    }

    async fn list_offers(&self) -> RpcResult<Vec<rpc_api::node::OfferInfo>> {
        let mut offers: Vec<_> = self
            .app
            .node
            .get_offers()
            .map_err(custom_err)?
            .into_iter()
            .map(|signed_offer| {
                let offer = signed_offer.offer;
                rpc_api::node::OfferInfo {
                    offer_id: offer.id(),
                    seller: offer.seller,
                    amount: offer.amount,
                    price_sats: offer.price.to_sat(),
                    pay_to: offer.pay_to,
                    voting_period: offer.voting_period,
                }
            })
            .collect();
        offers.sort_by(|a, b| {
            (u128::from(a.price_sats) * u128::from(b.amount.0))
                .cmp(&(u128::from(b.price_sats) * u128::from(a.amount.0)))
        });
        Ok(offers)
    }

    async fn list_utxos(&self) -> RpcResult<Vec<PointedOutput>> {
        let utxos = self.app.node.get_all_utxos().map_err(custom_err)?;
        let res = utxos
            .into_iter()
            .map(|(outpoint, output)| PointedOutput { outpoint, output })
            .collect();
        Ok(res)
    }

    async fn mainchain_sync_progress(
        &self,
    ) -> RpcResult<truthcoin_dc::types::MainchainSyncProgress> {
        Ok(self.app.node.mainchain_sync_progress())
    }

    async fn pending_withdrawal_bundle(
        &self,
    ) -> RpcResult<Option<WithdrawalBundle>> {
        self.app
            .node
            .try_get_pending_withdrawal_bundle()
            .map_err(custom_err)
    }

    async fn sidechain_wealth_sats(&self) -> RpcResult<u64> {
        let sidechain_wealth =
            self.app.node.get_sidechain_wealth().map_err(custom_err)?;
        Ok(sidechain_wealth.to_sat())
    }

    async fn submit_transaction(
        &self,
        mut transaction: truthcoin_dc::types::AuthorizedTransaction,
    ) -> RpcResult<Txid> {
        let () = self
            .app
            .submit_transaction(&mut transaction)
            .map_err(custom_err)?;
        Ok(transaction.transaction.txid())
    }

    async fn await_block_height(
        &self,
        target_height: u32,
        timeout_ms: Option<u64>,
    ) -> RpcResult<u32> {
        use tokio::time::{Duration, sleep, timeout};

        let timeout_duration =
            Duration::from_millis(timeout_ms.unwrap_or(10000));

        let result = timeout(timeout_duration, async {
            loop {
                let current_height = self
                    .node()
                    .try_get_height()
                    .map_err(custom_err)?
                    .unwrap_or(0);

                if current_height >= target_height {
                    return Ok::<u32, jsonrpsee::types::ErrorObjectOwned>(
                        current_height,
                    );
                }

                sleep(Duration::from_millis(100)).await;
            }
        })
        .await;

        match result {
            Ok(Ok(height)) => Ok(height),
            Ok(Err(e)) => Err(e),
            Err(_) => {
                // Timeout - return current height
                let current_height = self
                    .node()
                    .try_get_height()
                    .map_err(custom_err)?
                    .unwrap_or(0);
                Err(custom_err_msg(format!(
                    "Timeout waiting for block height {target_height}. Current height: {current_height}"
                )))
            }
        }
    }

    async fn get_transaction_info(
        &self,
        txid: Txid,
    ) -> RpcResult<Option<TxInfo>> {
        let Some((filled_tx, txin)) = self
            .app
            .node
            .try_get_filled_transaction(txid)
            .map_err(custom_err)?
        else {
            return Ok(None);
        };
        let confirmations = match txin {
            Some(txin) => {
                let tip_height = self
                    .app
                    .node
                    .try_get_height()
                    .map_err(custom_err)?
                    .expect("Height should exist for tip");
                let height = self
                    .app
                    .node
                    .get_height(txin.block_hash)
                    .map_err(custom_err)?;
                Some(tip_height - height)
            }
            None => None,
        };
        let fee_sats = filled_tx
            .transaction
            .get_fee()
            .map_err(custom_err)?
            .to_sat();
        let res = TxInfo {
            confirmations,
            fee_sats,
            txin,
        };
        Ok(Some(res))
    }

    async fn push_tx(&self, tx_hex: String) -> RpcResult<Txid> {
        let bytes = const_hex::decode(&tx_hex)
            .map_err(|e| custom_err_msg(format!("invalid hex: {e}")))?;
        let tx: AuthorizedTransaction =
            bincode::deserialize(&bytes).map_err(|e| {
                custom_err_msg(format!(
                    "failed to deserialize AuthorizedTransaction: {e}"
                ))
            })?;
        let txid = tx.transaction.txid();
        self.app.node.submit_transaction(tx).map_err(custom_err)?;
        Ok(txid)
    }

    async fn calculate_initial_liquidity(
        &self,
        request: truthcoin_dc_app_rpc_api::markets::CalculateInitialLiquidityRequest,
    ) -> RpcResult<truthcoin_dc_app_rpc_api::markets::InitialLiquidityCalculation>
    {
        use truthcoin_dc::state::markets::{DimensionSpec, parse_dimensions};

        let beta = request.beta;

        if beta <= 0.0 {
            return Err(custom_err_msg(format!(
                "Beta parameter must be positive, got: {beta}",
            )));
        }

        let (num_outcomes, market_config, outcome_breakdown) =
            if let Some(num) = request.num_outcomes {
                if num < 2 {
                    return Err(custom_err_msg(
                        "Number of outcomes must be at least 2".to_string(),
                    ));
                }
                (
                    num,
                    format!("Preview: {num} outcomes"),
                    format!("{num} outcomes specified"),
                )
            } else if let Some(ref dimensions) = request.dimensions {
                let dimension_specs =
                    parse_dimensions(dimensions).map_err(|e| {
                        custom_err_msg(format!(
                            "Failed to parse dimensions: {e}"
                        ))
                    })?;

                let mut count = 1usize;
                let mut dim_descriptions = Vec::new();

                for spec in &dimension_specs {
                    match spec {
                        DimensionSpec::Single(_) => {
                            // Binary decisions have 2 tradeable outcomes: yes (1), no (0)
                            // Note: NA/unresolved is a voting outcome only, not tradeable
                            count *= 2;
                            dim_descriptions.push("binary(2)".to_string());
                        }
                        DimensionSpec::Categorical(id) => {
                            let n = self
                                .node()
                                .get_decision_entry(*id)
                                .ok()
                                .flatten()
                                .and_then(|e| e.decision)
                                .and_then(|d| d.option_count())
                                .unwrap_or(2);
                            count *= n;
                            dim_descriptions.push(format!("categorical({n})"));
                        }
                    }
                }

                (
                    count,
                    format!("{} dimensions", dimension_specs.len()),
                    format!(
                        "{} = {} outcomes",
                        dim_descriptions.join(" × "),
                        count
                    ),
                )
            } else {
                return Err(custom_err_msg(
                    "Either dimensions or num_outcomes must be provided"
                        .to_string(),
                ));
            };

        let initial_liquidity_sats = safe_math::to_sats(
            trading::calculate_lmsr_liquidity(beta, num_outcomes),
            Rounding::Up,
        )
        .map_err(|e| {
            custom_err_msg(format!("Liquidity calculation failed: {e}"))
        })?;

        Ok(
            truthcoin_dc_app_rpc_api::markets::InitialLiquidityCalculation {
                beta,
                num_outcomes,
                initial_liquidity_sats,
                min_treasury_sats: initial_liquidity_sats,
                market_config,
                outcome_breakdown,
            },
        )
    }

    async fn decision_fee_for_id(
        &self,
        decision_id_hex: String,
    ) -> RpcResult<u64> {
        use truthcoin_dc::state::decisions::DecisionId;
        let decision_id = DecisionId::from_hex(&decision_id_hex)
            .map_err(|e| custom_err_msg(format!("invalid decision id: {e}")))?;
        self.node()
            .fee_for_decision_id(decision_id)
            .map_err(custom_err)
    }

    async fn decision_get(
        &self,
        decision_id: String,
    ) -> RpcResult<Option<truthcoin_dc_app_rpc_api::markets::DecisionDetails>>
    {
        self.get_decision_by_id(decision_id).await
    }

    async fn decision_list(
        &self,
        filter: Option<DecisionFilter>,
    ) -> RpcResult<Vec<DecisionListItem>> {
        use truthcoin_dc::state::voting::types::VotingPeriodId;

        let mut results = Vec::new();

        let periods_to_check: Vec<u32> = if let Some(ref f) = filter {
            if let Some(p) = f.period {
                vec![p]
            } else {
                let all_decisions = self
                    .node()
                    .get_all_decision_periods()
                    .map_err(custom_err)?;
                all_decisions.into_iter().map(|(p, _)| p).collect()
            }
        } else {
            let all_decisions =
                self.node().get_all_decision_periods().map_err(custom_err)?;
            all_decisions.into_iter().map(|(p, _)| p).collect()
        };

        for period in periods_to_check {
            let period_id = VotingPeriodId(period);

            let available = self
                .node()
                .get_available_decisions_in_period(period_id)
                .map_err(custom_err)?;
            for decision_id in available {
                let state = DecisionState::Created;

                if let Some(ref f) = filter
                    && let Some(ref status) = f.status
                    && !matches!(status, DecisionState::Created)
                {
                    continue;
                }

                results.push(DecisionListItem {
                    decision_id_hex: decision_id.to_hex(),
                    period_index: decision_id.period_index(),
                    decision_index: decision_id.decision_index(),
                    state,
                    decision: None,
                });
            }

            let claimed = self
                .node()
                .get_claimed_decisions_in_period(period_id)
                .map_err(custom_err)?;
            for entry in claimed {
                let state = self
                    .node()
                    .get_decision_state(entry.decision_id)
                    .map_err(custom_err)?;

                if let Some(ref f) = filter
                    && let Some(ref status) = f.status
                    && *status != state
                {
                    continue;
                }

                let did = entry.decision_id;
                let decision = entry.decision.map(|d| {
                    let id = const_hex::encode(d.id());
                    let mm = const_hex::encode(d.market_maker_pubkey_hash);
                    truthcoin_dc_app_rpc_api::markets::DecisionInfo {
                        id,
                        market_maker_pubkey_hash: mm,
                        is_standard: did.is_standard(),
                        decision_type: d.decision_type,
                        header: d.header,
                        description: d.description,
                        tags: d.tags,
                    }
                });

                results.push(DecisionListItem {
                    decision_id_hex: did.to_hex(),
                    period_index: did.period_index(),
                    decision_index: did.decision_index(),
                    state,
                    decision,
                });
            }
        }

        Ok(results)
    }

    async fn decision_listing_fee(
        &self,
        period: u32,
    ) -> RpcResult<truthcoin_dc_app_rpc_api::markets::DecisionListingFeeInfo>
    {
        use truthcoin_dc::math::decisions as math_decisions;
        let pricing = self
            .node()
            .get_listing_fee_info(period)
            .map_err(custom_err)?
            .ok_or_else(|| {
                custom_err_msg(format!("no pricing record for period {period}"))
            })?;

        Ok(truthcoin_dc_app_rpc_api::markets::DecisionListingFeeInfo {
            p_period: pricing.p_period,
            p_floor: pricing.p_floor,
            mints: pricing.mints,
            tier_prices: math_decisions::tier_prices(pricing.p_period),
            last_reprice_block: pricing.last_reprice_block,
            period_capacity: pricing.period_capacity(),
            claimed: pricing.claimed,
        })
    }

    async fn decision_status(
        &self,
    ) -> RpcResult<truthcoin_dc_app_rpc_api::markets::DecisionPeriodStatus>
    {
        self.decisions_status().await
    }

    async fn list_open_periods_with_pricing(
        &self,
    ) -> RpcResult<Vec<truthcoin_dc_app_rpc_api::markets::PeriodPricingSummary>>
    {
        use truthcoin_dc::math::decisions as math_decisions;
        use truthcoin_dc::state::voting::types::VotingPeriodId;
        use truthcoin_dc_app_rpc_api::markets::PeriodPricingSummary;

        let current = self.app.node.get_current_period().map_err(custom_err)?;

        const PERIODS_AHEAD: u32 = 19;
        let mut summaries = Vec::with_capacity(PERIODS_AHEAD as usize + 1);

        for period in current..=current.saturating_add(PERIODS_AHEAD) {
            let Some(pricing) = self
                .app
                .node
                .get_listing_fee_info(period)
                .map_err(custom_err)?
            else {
                continue;
            };

            let available = self
                .app
                .node
                .get_available_decisions_in_period(VotingPeriodId::new(period))
                .map_err(custom_err)?;

            let mut slots_by_tier = [0u32; 5];
            let mut cheapest_tier: Option<u8> = None;
            let mut cheapest_fee: Option<u64> = None;
            for id in &available {
                if !math_decisions::slot_unlocked(
                    id.decision_index(),
                    pricing.mints,
                ) {
                    continue;
                }
                let tier = (id.decision_index() / 100) as usize;
                if tier >= 5 {
                    continue;
                }
                slots_by_tier[tier] = slots_by_tier[tier].saturating_add(1);
                if cheapest_tier.is_none_or(|t| (tier as u8) < t) {
                    cheapest_tier = Some(tier as u8);
                    cheapest_fee = math_decisions::fee_for_index(
                        pricing.p_period,
                        pricing.mints,
                        id.decision_index(),
                    )
                    .ok();
                }
            }

            if let (Some(tier), Some(fee)) = (cheapest_tier, cheapest_fee) {
                summaries.push(PeriodPricingSummary {
                    period_index: period,
                    cheapest_available_slot_sats: fee,
                    cheapest_available_tier: tier,
                    slots_available_by_tier: slots_by_tier.to_vec(),
                });
            }
        }

        Ok(summaries)
    }

    async fn market_get(
        &self,
        market_id: String,
    ) -> RpcResult<Option<truthcoin_dc_app_rpc_api::markets::MarketData>> {
        self.view_market(market_id).await
    }

    async fn market_list(
        &self,
    ) -> RpcResult<Vec<truthcoin_dc_app_rpc_api::markets::MarketSummary>> {
        let markets_with_states = self
            .app
            .node
            .get_all_markets_with_states()
            .map_err(custom_err)?;

        let market_summaries = markets_with_states
            .into_iter()
            .map(|(market, computed_state)| {
                let market_id_hex = const_hex::encode(market.id.as_bytes());

                truthcoin_dc_app_rpc_api::markets::MarketSummary {
                    market_id: market_id_hex,
                    title: market.title.clone(),
                    description: if market.description.chars().count() > 100 {
                        let truncated: String =
                            market.description.chars().take(97).collect();
                        format!("{truncated}...")
                    } else {
                        market.description.clone()
                    },
                    outcome_count: market.get_outcome_count(),
                    state: MarketStatus::from(computed_state),
                    volume_sats: market.total_volume_sats,
                    created_at_height: market.created_at_height,
                }
            })
            .collect();

        Ok(market_summaries)
    }

    async fn market_price_history(
        &self,
        market_id: String,
    ) -> RpcResult<Vec<truthcoin_dc_app_rpc_api::markets::MarketPricePoint>>
    {
        let market_id = parse_market_id(&market_id)?;
        let points = self
            .app
            .node
            .try_get_market_price_history(&market_id)
            .map_err(custom_err)?
            .ok_or_else(|| custom_err_msg("Market not found"))?;
        Ok(points
            .into_iter()
            .map(
                |point| truthcoin_dc_app_rpc_api::markets::MarketPricePoint {
                    height: point.height,
                    block_hash: point.block_hash,
                    timestamp: point.mainchain_timestamp,
                    prices: point.prices,
                },
            )
            .collect())
    }

    async fn market_positions(
        &self,
        address: Address,
        market_id: Option<String>,
    ) -> RpcResult<truthcoin_dc_app_rpc_api::markets::UserHoldings> {
        if let Some(mid) = market_id {
            let positions = self.market_user_positions(address, mid).await?;

            let total_value: f64 =
                positions.iter().map(|p| p.current_value).sum();
            let total_cost_basis: f64 =
                positions.iter().map(|p| p.cost_basis).sum();

            Ok(truthcoin_dc_app_rpc_api::markets::UserHoldings {
                address: address.to_string(),
                positions,
                total_value,
                total_cost_basis,
                total_unrealized_pnl: total_value - total_cost_basis,
                active_markets: 1,
                last_updated_height: 0,
            })
        } else {
            self.user_positions(address).await
        }
    }

    async fn vote_list(&self, filter: VoteFilter) -> RpcResult<Vec<VoteInfo>> {
        use std::collections::{HashMap, HashSet};
        use truthcoin_dc::state::decisions::{Decision, DecisionId};
        use truthcoin_dc::state::voting::types::VotingPeriodId;

        let rotxn = self.node().read_txn().map_err(custom_err)?;

        struct VoteData {
            voter_address: String,
            decision_id: DecisionId,
            decision_id_hex: String,
            internal_value: f64,
            period_id: u32,
            block_height: u32,
        }

        let mut votes_to_process: Vec<VoteData> = Vec::new();

        if let Some(voter_address) = filter.voter {
            let all_votes = self
                .app
                .node
                .voting_state()
                .databases()
                .get_votes_by_voter(&rotxn, voter_address)
                .map_err(custom_err)?;

            for (vote_key, vote_entry) in all_votes {
                if let Some(pid) = filter.period_id
                    && vote_key.period_id != VotingPeriodId::new(pid)
                {
                    continue;
                }

                if let Some(ref did) = filter.decision_id
                    && vote_key.decision_id.to_hex() != *did
                {
                    continue;
                }

                votes_to_process.push(VoteData {
                    voter_address: voter_address.to_string(),
                    decision_id: vote_key.decision_id,
                    decision_id_hex: vote_key.decision_id.to_hex(),
                    internal_value: vote_entry.to_float(),
                    period_id: vote_key.period_id.as_u32(),
                    block_height: vote_entry.block_height,
                });
            }
        } else if let Some(ref decision_id) = filter.decision_id {
            let decision_id =
                DecisionValidator::parse_decision_id_from_hex(decision_id)
                    .map_err(|e| {
                        custom_err_msg(format!("Invalid decision ID: {e}"))
                    })?;

            let votes = self
                .app
                .node
                .voting_state()
                .databases()
                .get_votes_for_decision(&rotxn, decision_id)
                .map_err(custom_err)?;

            for (vote_key, vote_entry) in votes {
                if let Some(pid) = filter.period_id
                    && vote_key.period_id != VotingPeriodId::new(pid)
                {
                    continue;
                }

                votes_to_process.push(VoteData {
                    voter_address: vote_key.voter_address.to_string(),
                    decision_id: vote_key.decision_id,
                    decision_id_hex: vote_key.decision_id.to_hex(),
                    internal_value: vote_entry.to_float(),
                    period_id: vote_key.period_id.as_u32(),
                    block_height: vote_entry.block_height,
                });
            }
        } else if let Some(period_id) = filter.period_id {
            let voting_period_id = VotingPeriodId::new(period_id);
            let votes = self
                .app
                .node
                .voting_state()
                .databases()
                .get_votes_for_period(&rotxn, voting_period_id)
                .map_err(custom_err)?;

            for (vote_key, vote_entry) in votes {
                votes_to_process.push(VoteData {
                    voter_address: vote_key.voter_address.to_string(),
                    decision_id: vote_key.decision_id,
                    decision_id_hex: vote_key.decision_id.to_hex(),
                    internal_value: vote_entry.to_float(),
                    period_id: vote_key.period_id.as_u32(),
                    block_height: vote_entry.block_height,
                });
            }
        }

        // Batch fetch all_decisions needed for denormalization (avoids N+1 queries)
        let unique_decision_ids: HashSet<DecisionId> =
            votes_to_process.iter().map(|v| v.decision_id).collect();

        let decision_cache: HashMap<DecisionId, Option<Decision>> =
            unique_decision_ids
                .into_iter()
                .filter_map(|id| {
                    self.node().get_decision_entry(id).ok().map(|entry_opt| {
                        (id, entry_opt.and_then(|s| s.decision))
                    })
                })
                .collect();

        let vote_infos = votes_to_process
            .into_iter()
            .map(|vote| {
                let display_value = decision_cache
                    .get(&vote.decision_id)
                    .and_then(|opt| opt.as_ref())
                    .map(|decision| {
                        decision.denormalize_value(vote.internal_value)
                    })
                    .unwrap_or(vote.internal_value);

                VoteInfo {
                    voter_address: vote.voter_address,
                    decision_id: vote.decision_id_hex,
                    vote_value: display_value,
                    period_id: vote.period_id,
                    block_height: vote.block_height,
                    txid: String::from(""),
                    is_batch_vote: false,
                }
            })
            .collect();

        Ok(vote_infos)
    }

    async fn vote_period(
        &self,
        period_id: Option<u32>,
    ) -> RpcResult<Option<VotingPeriodFull>> {
        use truthcoin_dc::state::voting::types::VotingPeriodId;

        // Gather config values BEFORE opening the main read transaction
        let current_height = self
            .node()
            .try_get_height()
            .map_err(custom_err)?
            .unwrap_or(0);
        let current_timestamp_for_period =
            self.node().get_mainchain_timestamp().map_err(custom_err)?;
        let config = self.node().get_decision_config();
        let decisions_db = self.node().get_decisions_db();

        let genesis_ts = self
            .node()
            .get_genesis_timestamp()
            .map_err(custom_err)?
            .unwrap_or(0);

        let period_id = if let Some(pid) = period_id {
            pid
        } else {
            let rotxn = self.node().read_txn().map_err(custom_err)?;
            let mainchain_ts =
                self.node().get_mainchain_timestamp().map_err(custom_err)?;

            let active_period_opt = self
                .app
                .node
                .voting_state()
                .get_active_period(
                    &rotxn,
                    mainchain_ts,
                    current_height,
                    config,
                    decisions_db,
                    genesis_ts,
                )
                .map_err(custom_err)?;

            match active_period_opt {
                Some(period) => period.id.as_u32(),
                None => return Ok(None),
            }
        };

        let voting_period_id = VotingPeriodId::new(period_id);

        // Collect decision data BEFORE opening the main read transaction
        // to avoid nested transactions
        let rotxn = self.node().read_txn().map_err(custom_err)?;

        let has_consensus = self
            .app
            .node
            .voting_state()
            .databases()
            .has_consensus(&rotxn, voting_period_id)
            .map_err(custom_err)?;

        let period = match truthcoin_dc::state::voting::period_calculator::calculate_voting_period(
            &rotxn,
            voting_period_id,
            current_height,
            current_timestamp_for_period,
            config,
            decisions_db,
            has_consensus,
            genesis_ts,
        ) {
            Ok(p) => p,
            Err(_) => return Ok(None),
        };

        // Collect decision IDs to fetch outside the transaction
        let period_decision_ids: Vec<_> = period.decision_ids.clone();

        drop(rotxn);

        let decisions: Vec<DecisionSummary> = period_decision_ids
            .iter()
            .map(|decision_id| {
                let entry_opt =
                    self.node().get_decision_entry(*decision_id).ok().flatten();
                let (header, is_standard, decision_type) = entry_opt
                    .and_then(|s| s.decision)
                    .map(|d| {
                        (d.header, decision_id.is_standard(), d.decision_type)
                    })
                    .unwrap_or((
                        String::new(),
                        decision_id.is_standard(),
                        truthcoin_dc::state::decisions::DecisionType::Binary,
                    ));

                DecisionSummary {
                    decision_id_hex: decision_id.to_hex(),
                    header,
                    is_standard,
                    decision_type,
                }
            })
            .collect();

        let rotxn = self.node().read_txn().map_err(custom_err)?;

        let (total_voters, total_votes, _) = self
            .app
            .node
            .voting_state()
            .get_participation_stats(
                &rotxn,
                voting_period_id,
                config,
                decisions_db,
            )
            .map_err(custom_err)?;

        let votes = self
            .app
            .node
            .voting_state()
            .databases()
            .get_votes_for_period(&rotxn, voting_period_id)
            .map_err(custom_err)?;

        let active_voters: std::collections::HashSet<_> =
            votes.keys().map(|k| k.voter_address).collect();

        let participation_rate = if total_voters > 0 {
            active_voters.len() as f64 / total_voters as f64
        } else {
            0.0
        };

        let stats = PeriodStats {
            total_voters,
            active_voters: active_voters.len() as u64,
            total_votes,
            participation_rate,
        };

        let consensus = if period.status
            == truthcoin_dc::state::voting::types::VotingPeriodStatus::Resolved
        {
            let outcomes_map = self
                .app
                .node
                .voting_state()
                .databases()
                .get_consensus_outcomes_for_period(&rotxn, voting_period_id)
                .map_err(custom_err)?;

            let mut outcomes = std::collections::HashMap::new();
            for (decision_id, outcome) in outcomes_map {
                let display_outcome = if let Ok(Some(entry)) =
                    self.node().get_decision_entry(decision_id)
                {
                    if let Some(decision) = entry.decision {
                        decision.denormalize_value(outcome)
                    } else {
                        outcome
                    }
                } else {
                    outcome
                };
                outcomes.insert(decision_id.to_hex(), display_outcome);
            }

            let period_stats = self
                .app
                .node
                .voting_state()
                .databases()
                .get_period_stats(&rotxn, voting_period_id)
                .map_err(custom_err)?;

            let mut score_changes = std::collections::HashMap::new();
            let (first_loading, certainty) = if let Some(ref ps) = period_stats
            {
                if let Some(ref rep_changes) = ps.reputation_changes {
                    for (voter_id, (old_score, new_score)) in rep_changes {
                        score_changes.insert(
                            voter_id.to_string(),
                            truthcoin_dc_app_rpc_api::markets::ScoreChange {
                                old_score: *old_score,
                                new_score: *new_score,
                            },
                        );
                    }
                }
                (
                    ps.first_loading.clone().unwrap_or_default(),
                    ps.certainty.unwrap_or(0.0),
                )
            } else {
                (Vec::new(), 0.0)
            };

            Some(ConsensusResults {
                outcomes,
                first_loading,
                certainty,
                score_changes,
                outliers: Vec::new(),
                vote_matrix_dimensions: (active_voters.len(), decisions.len()),
                algorithm_version: CONSENSUS_ALGORITHM_VERSION.to_string(),
            })
        } else {
            None
        };

        Ok(Some(VotingPeriodFull {
            period_id,
            status: format!("{:?}", period.status),
            start_height: 0, // Not stored
            end_height: 0,   // Not stored
            start_time: period.start_timestamp,
            end_time: period.end_timestamp,
            decisions,
            stats,
            consensus,
        }))
    }

    async fn vote_simulate(
        &self,
        request: truthcoin_dc_app_rpc_api::markets::VoteSimulateRequest,
    ) -> RpcResult<truthcoin_dc_app_rpc_api::markets::VoteSimulateResponse>
    {
        use truthcoin_dc::state::voting::simulate::{
            Scenario, ScenarioVoter, simulate,
        };
        use truthcoin_dc_app_rpc_api::markets::{
            ScoreChange, SimulatedDecision, SimulatedVoterTrace,
            VoteSimulateResponse,
        };

        let old_scores: Vec<_> = request
            .voters
            .iter()
            .map(|voter| voter.reputation)
            .collect();
        let scenario = Scenario {
            voters: request
                .voters
                .into_iter()
                .map(|voter| ScenarioVoter {
                    reputation: voter.reputation,
                    reveal_height: voter.reveal_height.unwrap_or(1),
                })
                .collect(),
            decisions: request.decisions,
            votes: request.votes,
        };
        let simulation = simulate(&scenario).map_err(custom_err)?;

        Ok(VoteSimulateResponse {
            decisions: simulation
                .decisions
                .into_iter()
                .map(|decision| SimulatedDecision {
                    outcome: decision.outcome,
                    categorical_winner: decision.categorical_winner,
                    had_votes: decision.had_votes,
                    weighted_mean: decision
                        .trace
                        .map(|trace| trace.weighted_mean),
                    certainty: decision.trace.map(|trace| trace.certainty),
                    deadlocked: decision
                        .trace
                        .is_some_and(|trace| trace.deadlocked),
                })
                .collect(),
            score_changes: old_scores
                .into_iter()
                .zip(simulation.reputations)
                .map(|(old_score, new_score)| ScoreChange {
                    old_score,
                    new_score,
                })
                .collect(),
            first_loading: simulation.first_loading,
            certainty: simulation.certainty,
            voter_traces: simulation
                .voter_traces
                .into_iter()
                .map(|trace| SimulatedVoterTrace {
                    first_score: trace.first_score,
                    raw_reputation: trace.raw_reputation,
                    smooth_reputation: trace.smooth_reputation,
                })
                .collect(),
            catch_tolerance:
                truthcoin_dc::math::voting::constants::CONSENSUS_CATCH_TOLERANCE,
            algorithm_version: CONSENSUS_ALGORITHM_VERSION.to_string(),
        })
    }

    async fn vote_voter(
        &self,
        address: Address,
    ) -> RpcResult<Option<VoterInfoFull>> {
        let current_timestamp =
            self.node().get_mainchain_timestamp().map_err(custom_err)?;
        let current_height = self
            .node()
            .try_get_height()
            .map_err(custom_err)?
            .unwrap_or(0);
        let config = self.node().get_decision_config();
        let decisions_db = self.node().get_decisions_db();

        let rotxn = self.node().read_txn().map_err(custom_err)?;

        let votecoin_balance = self
            .app
            .node
            .reputation()
            .get_reputation(&rotxn, &address)
            .map_err(custom_err)?;

        let votes = self
            .app
            .node
            .voting_state()
            .databases()
            .get_votes_by_voter(&rotxn, address)
            .map_err(custom_err)?;

        let genesis_ts_voter = self
            .node()
            .get_genesis_timestamp()
            .map_err(custom_err)?
            .unwrap_or(0);

        let active_period_opt = self
            .app
            .node
            .voting_state()
            .get_active_period(
                &rotxn,
                current_timestamp,
                current_height,
                config,
                decisions_db,
                genesis_ts_voter,
            )
            .map_err(custom_err)?;

        let mut periods_active: std::collections::HashSet<u32> =
            std::collections::HashSet::new();
        for key in votes.keys() {
            periods_active.insert(key.period_id.as_u32());
        }

        let current_period_participation =
            if let Some(period) = active_period_opt {
                let period_votes: Vec<_> = votes
                    .iter()
                    .filter(|(key, _)| key.period_id == period.id)
                    .collect();

                let votes_cast = period_votes.len() as u32;
                let decisions_available = period.decision_ids.len() as u32;
                let participation_rate = if decisions_available > 0 {
                    votes_cast as f64 / decisions_available as f64
                } else {
                    0.0
                };

                Some(ParticipationStats {
                    period_id: period.id.as_u32(),
                    votes_cast,
                    decisions_available,
                    participation_rate,
                })
            } else {
                None
            };

        Ok(Some(VoterInfoFull {
            address: address.to_string(),
            votecoin_balance,
            total_votes: votes.len() as u64,
            periods_active: periods_active.len() as u32,
            is_active: !votes.is_empty(),
            current_period_participation,
        }))
    }

    async fn vote_voters(&self) -> RpcResult<Vec<VoterInfo>> {
        let rotxn = self.node().read_txn().map_err(custom_err)?;

        let reputations = self
            .app
            .node
            .reputation()
            .get_all_reputations(&rotxn)
            .map_err(custom_err)?;

        let mut voter_infos = Vec::with_capacity(reputations.len());

        for (voter_address, votecoin_balance) in reputations {
            let votes = self
                .app
                .node
                .voting_state()
                .databases()
                .get_votes_by_voter(&rotxn, voter_address)
                .map_err(custom_err)?;

            voter_infos.push(VoterInfo {
                address: voter_address.to_string(),
                votecoin_balance,
                total_votes: votes.len() as u64,
                is_active: !votes.is_empty(),
            });
        }

        Ok(voter_infos)
    }

    async fn voter_addresses(&self) -> RpcResult<Vec<VoterInfo>> {
        let holders = self.app.voter_addresses().map_err(custom_err)?;
        let rotxn = self.node().read_txn().map_err(custom_err)?;
        holders
            .into_iter()
            .map(|(address, votecoin_balance)| {
                let votes = self
                    .app
                    .node
                    .voting_state()
                    .databases()
                    .get_votes_by_voter(&rotxn, address)
                    .map_err(custom_err)?;
                Ok(VoterInfo {
                    address: address.to_string(),
                    votecoin_balance,
                    total_votes: votes.len() as u64,
                    is_active: !votes.is_empty(),
                })
            })
            .collect()
    }

    async fn votecoin_balance(&self, address: Address) -> RpcResult<Votecoin> {
        let rotxn = self.node().read_txn().map_err(custom_err)?;

        let votecoin_balance = self
            .app
            .node
            .reputation()
            .get_reputation(&rotxn, &address)
            .map_err(custom_err)?;

        Ok(votecoin_balance)
    }
}

#[async_trait]
impl<const ENABLE_PRIVATE_API: bool> rpc_api::events::RpcServer
    for RpcServerImpl<ENABLE_PRIVATE_API>
{
    async fn subscribe_events(
        &self,
        pending: PendingSubscriptionSink,
    ) -> SubscriptionResult {
        let mut events_rx = self.app.node.subscribe_events();
        let sink = pending.accept().await?;
        loop {
            let event = tokio::select! {
                () = sink.closed() => return Ok(()),
                event = events_rx.recv() => event,
            };
            let event = match event {
                Ok(event) => event,
                Err(RecvError::Lagged(_)) => {
                    return Err("subscriber lagged behind the events".into());
                }
                Err(RecvError::Closed) => {
                    return Err("event channel closed".into());
                }
            };
            let msg = SubscriptionMessage::new(
                sink.method_name(),
                sink.subscription_id(),
                &event,
            )?;
            if sink.send(msg).await.is_err() {
                return Ok(());
            }
        }
    }
}

#[async_trait]
impl rpc_api::wallet::RpcServer for RpcServerImpl<true> {
    async fn balance(&self) -> RpcResult<Balance> {
        self.app
            .wallet
            .get_balance(self.app.spend_zero_conf_change)
            .map_err(custom_err)
    }

    async fn create_deposit(
        &self,
        address: Address,
        value_sats: u64,
        fee_sats: u64,
    ) -> RpcResult<bitcoin::Txid> {
        let app = self.app.clone();
        tokio::task::spawn_blocking(move || {
            app.deposit_blocking(
                address,
                bitcoin::Amount::from_sat(value_sats),
                bitcoin::Amount::from_sat(fee_sats),
            )
            .map_err(custom_err)
        })
        .await
        .unwrap()
    }

    async fn create_transfer(
        &self,
        dest: Address,
        value_sats: u64,
        fee_rate: Option<u64>,
    ) -> RpcResult<Txid> {
        let accumulator =
            self.app.node.get_tip_accumulator().map_err(custom_err)?;
        let tx = self
            .app
            .wallet
            .create_transaction(
                &accumulator,
                self.app.spend_options().map_err(custom_err)?,
                dest,
                Amount::from_sat(value_sats),
                fee_rate_or_min(fee_rate),
            )
            .map_err(custom_err)?;
        let txid = tx.txid();
        let () = self.app.sign_and_send(tx).map_err(custom_err)?;
        Ok(txid)
    }

    async fn create_transfer_many(
        &self,
        dests: TransferDests,
        fee_rate: Option<u64>,
    ) -> RpcResult<Txid> {
        let dests = dests
            .0
            .into_iter()
            .map(|(address, value_sats)| {
                (address, Amount::from_sat(value_sats))
            })
            .collect();
        let accumulator =
            self.app.node.get_tip_accumulator().map_err(custom_err)?;
        let tx = self
            .app
            .wallet
            .create_transaction_many(
                &accumulator,
                self.app.spend_options().map_err(custom_err)?,
                &dests,
                fee_rate_or_min(fee_rate),
            )
            .map_err(custom_err)?;
        let txid = tx.txid();
        let () = self.app.sign_and_send(tx).map_err(custom_err)?;
        Ok(txid)
    }

    async fn create_withdrawal(
        &self,
        mainchain_address: bitcoin::Address<bitcoin::address::NetworkUnchecked>,
        amount_sats: u64,
        fee_rate: Option<u64>,
        mainchain_fee_sats: u64,
    ) -> RpcResult<Txid> {
        let accumulator =
            self.app.node.get_tip_accumulator().map_err(custom_err)?;
        let tx = self
            .app
            .wallet
            .create_withdrawal(
                &accumulator,
                self.app.spend_options().map_err(custom_err)?,
                mainchain_address,
                Amount::from_sat(amount_sats),
                Amount::from_sat(mainchain_fee_sats),
                fee_rate_or_min(fee_rate),
            )
            .map_err(custom_err)?;
        let txid = tx.txid();
        let () = self.app.sign_and_send(tx).map_err(custom_err)?;
        Ok(txid)
    }

    async fn format_deposit_address(
        &self,
        address: Address,
    ) -> RpcResult<String> {
        let deposit_address = address.format_for_deposit();
        Ok(deposit_address)
    }

    async fn generate_mnemonic(&self) -> RpcResult<String> {
        let mnemonic = bip39::Mnemonic::new(
            bip39::MnemonicType::Words12,
            bip39::Language::English,
        );
        Ok(mnemonic.to_string())
    }

    async fn get_block_template(
        &self,
    ) -> RpcResult<rpc_api::wallet::GetBlockTemplateResponse> {
        let template = self
            .app
            .local_pool
            .spawn_pinned({
                let app = self.app.clone();
                move || async move {
                    app.get_block_template().await.map_err(custom_err)
                }
            })
            .await
            .unwrap()?;
        Ok(rpc_api::wallet::GetBlockTemplateResponse {
            critical_hash: template.header.hash(),
            block: Block {
                header: template.header,
                body: template.body,
            },
            fees_sats: template.fees.to_sat(),
        })
    }

    async fn get_new_address(&self) -> RpcResult<Address> {
        self.app.wallet.get_new_address().map_err(custom_err)
    }

    async fn get_wallet_addresses(&self) -> RpcResult<Vec<Address>> {
        let mut res =
            self.app.wallet.get_issued_addresses().map_err(custom_err)?;
        res.sort_by_key(|addr| addr.as_base58());
        Ok(res)
    }

    async fn get_wallet_utxos(&self) -> RpcResult<Vec<PointedOutput>> {
        let utxos = self.app.wallet.get_utxos().map_err(custom_err)?;
        let utxos = utxos
            .into_iter()
            .map(|(outpoint, output)| PointedOutput { outpoint, output })
            .collect();
        Ok(utxos)
    }

    async fn get_unconfirmed_wallet_utxos(
        &self,
    ) -> RpcResult<Vec<PointedOutput>> {
        let utxos = self
            .app
            .wallet
            .get_unconfirmed_utxos()
            .map_err(custom_err)?;
        let utxos = utxos
            .into_iter()
            .map(|(outpoint, output)| PointedOutput { outpoint, output })
            .collect();
        Ok(utxos)
    }

    async fn mine(&self, fee: Option<u64>) -> RpcResult<()> {
        let fee = fee.map(bitcoin::Amount::from_sat);
        self.app
            .local_pool
            .spawn_pinned({
                let app = self.app.clone();
                move || async move { app.mine(fee).await.map_err(custom_err) }
            })
            .await
            .unwrap()
    }

    async fn set_seed_from_mnemonic(&self, mnemonic: String) -> RpcResult<()> {
        let mnemonic =
            bip39::Mnemonic::from_phrase(&mnemonic, bip39::Language::English)
                .map_err(custom_err)?;
        let seed = bip39::Seed::new(&mnemonic, "");
        let seed_bytes: [u8; 64] = seed.as_bytes().try_into().map_err(
            |err: <[u8; 64] as TryFrom<&[u8]>>::Error| custom_err(err),
        )?;
        self.app.wallet.set_seed(&seed_bytes).map_err(custom_err)
    }

    async fn import_private_key(
        &self,
        private_key: String,
    ) -> RpcResult<Address> {
        let secret: [u8; 32] = const_hex::decode_to_array(private_key.trim())
            .map_err(custom_err)?;
        self.app
            .wallet
            .import_private_key(secret)
            .map_err(custom_err)
    }

    async fn sign_transaction(
        &self,
        transaction: truthcoin_dc::types::Transaction,
        broadcast: Option<bool>,
    ) -> RpcResult<truthcoin_dc::types::AuthorizedTransaction> {
        let mut authorized = self
            .app
            .wallet
            .authorize(rand::rng(), transaction)
            .map_err(custom_err)?;
        if let Some(true) = broadcast {
            let () = self
                .app
                .submit_transaction(&mut authorized)
                .map_err(custom_err)?;
        }
        Ok(authorized)
    }

    async fn decrypt_msg(
        &self,
        encryption_pubkey: EncryptionPubKey,
        ciphertext: String,
    ) -> RpcResult<String> {
        let ciphertext_bytes = const_hex::decode(&ciphertext).map_err(|e| {
            ErrorObject::owned(
                -32602,
                "Invalid hex string",
                Some(e.to_string()),
            )
        })?;

        let decrypted_bytes = self
            .app
            .wallet
            .decrypt_msg(&encryption_pubkey, &ciphertext_bytes)
            .map_err(custom_err)?;

        Ok(const_hex::encode(decrypted_bytes))
    }

    async fn encrypt_msg(
        &self,
        _encryption_pubkey: EncryptionPubKey,
        _msg: String,
    ) -> RpcResult<String> {
        Err(ErrorObject::owned(
            -32601,
            "Encryption not implemented",
            Some("Use external encryption tools"),
        ))
    }

    async fn get_new_encryption_key(&self) -> RpcResult<EncryptionPubKey> {
        self.app.wallet.get_new_encryption_key().map_err(custom_err)
    }

    async fn get_new_verifying_key(&self) -> RpcResult<VerifyingKey> {
        self.app.wallet.get_new_verifying_key().map_err(custom_err)
    }

    async fn my_unconfirmed_utxos(&self) -> RpcResult<Vec<PointedOutput>> {
        let addresses = self.app.wallet.get_addresses().map_err(custom_err)?;
        let utxos = self
            .app
            .node
            .get_unconfirmed_utxos_by_addresses(&addresses)
            .map_err(custom_err)?
            .into_iter()
            .map(|(outpoint, output)| PointedOutput { outpoint, output })
            .collect();
        Ok(utxos)
    }

    async fn refresh_wallet(&self) -> RpcResult<()> {
        self.app.update().map_err(custom_err)
    }

    async fn sign_arbitrary_msg(
        &self,
        verifying_key: VerifyingKey,
        msg: String,
    ) -> RpcResult<Signature> {
        self.app
            .wallet
            .sign_arbitrary_msg(rand::rng(), &verifying_key, &msg)
            .map_err(custom_err)
    }

    async fn sign_arbitrary_msg_as_addr(
        &self,
        address: Address,
        msg: String,
    ) -> RpcResult<Authorization> {
        self.app
            .wallet
            .sign_arbitrary_msg_as_addr(rand::rng(), &address, &msg)
            .map_err(custom_err)
    }

    async fn verify_signature(
        &self,
        signature: Signature,
        verifying_key: VerifyingKey,
        dst: Dst,
        msg: String,
    ) -> RpcResult<bool> {
        let res = authorization::verify(
            signature,
            &verifying_key,
            dst,
            msg.as_bytes(),
        );
        Ok(res)
    }

    async fn get_voter_address(&self) -> RpcResult<Address> {
        self.app.wallet.voter_address().map_err(custom_err)
    }

    async fn transfer_votecoin(
        &self,
        dest: Address,
        amount: Votecoin,
        fee_rate: Option<u64>,
        sender: Option<Address>,
    ) -> RpcResult<Txid> {
        let sender = self.app.resolve_voter(sender).map_err(custom_err)?;
        let tx = self
            .app
            .wallet
            .transfer_reputation(
                self.app.spend_options().map_err(custom_err)?,
                sender,
                dest,
                amount,
                fee_rate_or_min(fee_rate),
            )
            .map_err(custom_err)?;
        let txid = tx.txid();
        let () = self.app.sign_and_send(tx).map_err(custom_err)?;
        Ok(txid)
    }

    async fn create_offer(
        &self,
        amount: Votecoin,
        price_sats: u64,
        seller: Option<Address>,
        pay_to: Option<Address>,
    ) -> RpcResult<OfferId> {
        let seller = self.app.resolve_voter(seller).map_err(custom_err)?;
        let voting_period =
            self.app.node.get_current_period().map_err(custom_err)?;
        let offer = VotecoinOffer {
            seller,
            amount,
            price: Amount::from_sat(price_sats),
            pay_to: pay_to.unwrap_or(seller),
            voting_period,
            nonce: rand::random(),
        };
        let signed_offer = self
            .app
            .wallet
            .sign_offer(rand::rng(), offer)
            .map_err(custom_err)?;
        self.app
            .node
            .submit_offer(&signed_offer)
            .map_err(custom_err)?;
        Ok(signed_offer.id())
    }

    async fn take_offer(
        &self,
        offer_id: OfferId,
        fee_rate: Option<u64>,
        buyer: Option<Address>,
    ) -> RpcResult<Txid> {
        let offer = self
            .app
            .node
            .get_offer(&offer_id)
            .map_err(custom_err)?
            .ok_or_else(|| {
                custom_err_msg(format!("offer {offer_id} is not on the board"))
            })?;
        let buyer = match buyer {
            Some(buyer) => buyer,
            None => self.app.wallet.get_new_address().map_err(custom_err)?,
        };
        let tx = self
            .app
            .wallet
            .take_offer(
                offer,
                buyer,
                fee_rate_or_min(fee_rate),
                self.app.spend_options().map_err(custom_err)?,
            )
            .map_err(custom_err)?;
        let txid = tx.txid();
        let () = self.app.sign_and_send(tx).map_err(custom_err)?;
        Ok(txid)
    }

    async fn cancel_offer(
        &self,
        offer_id: OfferId,
        fee_rate: Option<u64>,
    ) -> RpcResult<Txid> {
        let offer = self
            .app
            .node
            .get_offer(&offer_id)
            .map_err(custom_err)?
            .ok_or_else(|| {
                custom_err_msg(format!("offer {offer_id} is not on the board"))
            })?
            .offer;
        let _: Address = self
            .app
            .resolve_voter(Some(offer.seller))
            .map_err(custom_err)?;
        let tx = self
            .app
            .wallet
            .cancel_offer(
                offer,
                fee_rate_or_min(fee_rate),
                self.app.spend_options().map_err(custom_err)?,
            )
            .map_err(custom_err)?;
        let txid = tx.txid();
        let () = self.app.sign_and_send(tx).map_err(custom_err)?;
        Ok(txid)
    }

    async fn decision_claim(
        &self,
        request: truthcoin_dc_app_rpc_api::markets::DecisionClaimRequest,
    ) -> RpcResult<truthcoin_dc_app_rpc_api::markets::DecisionClaimResponse>
    {
        use truthcoin_dc::state::decisions::DecisionType;

        let decision_type = match request.decision_type.as_str() {
            "binary" => DecisionType::Binary,
            "scaled" => {
                let min_val = request.min.ok_or_else(|| {
                    custom_err_msg("min is required for scaled decisions")
                })?;
                let max_val = request.max.ok_or_else(|| {
                    custom_err_msg("max is required for scaled decisions")
                })?;
                let increment = request.increment.unwrap_or(1.0);
                DecisionType::Scaled {
                    min: min_val,
                    max: max_val,
                    increment,
                }
            }
            "category" => {
                if request.decisions.len() != 1 {
                    return Err(custom_err_msg(
                        "Category claim must have exactly \
                         1 decision entry",
                    ));
                }
                let labels = request.decisions[0]
                    .option_labels
                    .clone()
                    .unwrap_or_default();
                if labels.len() < 2 {
                    return Err(custom_err_msg(
                        "Category claim requires at least \
                         2 option labels",
                    ));
                }
                DecisionType::Category { options: labels }
            }
            other => {
                return Err(custom_err_msg(format!(
                    "Unknown decision_type: '{other}'. \
                     Expected 'binary', 'scaled', or 'category'"
                )));
            }
        };

        let slot_requests: Vec<SlotRequest> = request
            .decisions
            .iter()
            .map(|item| SlotRequest {
                period_index: item.period_index,
                decision_type: decision_type.clone(),
                header: item.header.clone(),
                description: item.description.clone().unwrap_or_default(),
                option_0_label: item.option_0_label.clone(),
                option_1_label: item.option_1_label.clone(),
                option_labels: item.option_labels.clone(),
                tags: item.tags.clone(),
            })
            .collect();

        let allocated =
            allocate_decision_slots(&self.app.node, &slot_requests)?;

        let listing_fees = listing_fees_by_period(&allocated)?;
        let listing_fee_paid_sats = total_listing_fee(&listing_fees)?;

        if let Some(cap) = request.max_listing_fee_sats
            && listing_fee_paid_sats > cap
        {
            return Err(custom_err_msg(format!(
                "Listing fee {listing_fee_paid_sats} exceeds \
                 max_listing_fee_sats {cap}"
            )));
        }

        let entries: Vec<_> =
            allocated.iter().map(|slot| slot.entry.clone()).collect();
        let decision_ids_hex: Vec<String> = allocated
            .iter()
            .map(|slot| slot.decision_id.to_hex())
            .collect();

        let tx = self
            .app
            .wallet
            .claim_decision(
                self.app.spend_options().map_err(custom_err)?,
                DecisionClaimInput {
                    decision_type,
                    decisions: entries,
                },
                &listing_fees,
                fee_rate_or_min(request.fee_rate),
            )
            .map_err(custom_err)?;

        let txid = tx.txid();
        self.app.sign_and_send(tx).map_err(custom_err)?;
        Ok(truthcoin_dc_app_rpc_api::markets::DecisionClaimResponse {
            txid,
            decision_ids: decision_ids_hex,
            listing_fee_paid_sats,
        })
    }

    async fn market_create(
        &self,
        request: truthcoin_dc_app_rpc_api::markets::MarketCreateRequest,
    ) -> RpcResult<truthcoin_dc_app_rpc_api::markets::MarketCreateResponse>
    {
        use truthcoin_dc::state::decisions::{DecisionId, DecisionType};
        use truthcoin_dc::types::ClaimDecisionPayload;
        use truthcoin_dc_app_rpc_api::markets::{
            ClaimedDecisionInfo, DimensionInput, MarketCreateResponse,
        };

        if request.dimensions.is_empty() {
            return Err(custom_err_msg(
                "market_create requires at least one dimension",
            ));
        }

        let mut slot_requests: Vec<SlotRequest> = Vec::new();
        let mut existing_ids: Vec<Option<DecisionId>> = Vec::new();

        for (i, dim) in request.dimensions.iter().enumerate() {
            match dim {
                DimensionInput::Existing { id } => {
                    let decision_id =
                        DecisionId::from_hex(id).map_err(|e| {
                            custom_err_msg(format!(
                                "Dimension {i}: invalid decision id {id}: {e}"
                            ))
                        })?;
                    existing_ids.push(Some(decision_id));
                }
                DimensionInput::New {
                    period_index,
                    decision_type,
                    header,
                    description,
                    option_0_label,
                    option_1_label,
                    option_labels,
                    tags,
                    min,
                    max,
                    increment,
                } => {
                    let ty = match decision_type.as_str() {
                        "binary" => DecisionType::Binary,
                        "scaled" => {
                            let min_v = min.ok_or_else(|| {
                                custom_err_msg(format!(
                                    "Dimension {i}: scaled decision requires \
                                     min"
                                ))
                            })?;
                            let max_v = max.ok_or_else(|| {
                                custom_err_msg(format!(
                                    "Dimension {i}: scaled decision requires \
                                     max"
                                ))
                            })?;
                            let inc = increment.unwrap_or(1.0);
                            DecisionType::Scaled {
                                min: min_v,
                                max: max_v,
                                increment: inc,
                            }
                        }
                        "category" => {
                            let labels =
                                option_labels.clone().ok_or_else(|| {
                                    custom_err_msg(format!(
                                        "Dimension {i}: category decision \
                                         requires option_labels"
                                    ))
                                })?;
                            if labels.len() < 2 {
                                return Err(custom_err_msg(format!(
                                    "Dimension {i}: category decision requires \
                                     at least 2 option_labels"
                                )));
                            }
                            DecisionType::Category { options: labels }
                        }
                        other => {
                            return Err(custom_err_msg(format!(
                                "Dimension {i}: unknown decision_type '{other}'"
                            )));
                        }
                    };

                    slot_requests.push(SlotRequest {
                        period_index: *period_index,
                        decision_type: ty,
                        header: header.clone(),
                        description: description.clone().unwrap_or_default(),
                        option_0_label: option_0_label.clone(),
                        option_1_label: option_1_label.clone(),
                        option_labels: option_labels.clone(),
                        tags: tags.clone(),
                    });
                    existing_ids.push(None);
                }
            }
        }

        let allocated =
            allocate_decision_slots(&self.app.node, &slot_requests)?;

        let listing_fees = listing_fees_by_period(&allocated)?;
        let listing_fee_sats = total_listing_fee(&listing_fees)?;

        if let Some(cap) = request.max_listing_fee_sats
            && listing_fee_sats > cap
        {
            return Err(custom_err_msg(format!(
                "Listing fee {listing_fee_sats} exceeds \
                 max_listing_fee_sats {cap}"
            )));
        }

        let mut resolved: Vec<(DecisionId, DecisionType)> =
            Vec::with_capacity(request.dimensions.len());
        let mut new_decisions_info: Vec<ClaimedDecisionInfo> = Vec::new();
        let mut alloc_iter = allocated.iter();
        for (i, dim) in request.dimensions.iter().enumerate() {
            match dim {
                DimensionInput::Existing { .. } => {
                    let decision_id = existing_ids[i]
                        .expect("existing dim must have resolved id");
                    let entry = self
                        .app
                        .node
                        .get_decision_entry(decision_id)
                        .map_err(custom_err)?
                        .ok_or_else(|| {
                            custom_err_msg(format!(
                                "Dimension {i}: decision {} does not exist",
                                decision_id.to_hex()
                            ))
                        })?;
                    let decision = entry.decision.ok_or_else(|| {
                        custom_err_msg(format!(
                            "Dimension {i}: decision {} was never claimed",
                            decision_id.to_hex()
                        ))
                    })?;
                    resolved
                        .push((decision_id, decision.decision_type.clone()));
                }
                DimensionInput::New { period_index, .. } => {
                    let slot = alloc_iter.next().expect(
                        "allocated count must match new dimension count",
                    );
                    resolved
                        .push((slot.decision_id, slot.decision_type.clone()));
                    new_decisions_info.push(ClaimedDecisionInfo {
                        id: slot.decision_id.to_hex(),
                        period_index: *period_index,
                        listing_fee_paid_sats: slot.listing_fee_sats,
                    });
                }
            }
        }

        let dimensions_str = {
            let inner: Vec<String> = resolved
                .iter()
                .map(|(id, ty)| match ty {
                    DecisionType::Category { .. } => {
                        format!("[{}]", id.to_hex())
                    }
                    _ => id.to_hex(),
                })
                .collect();
            format!("[{}]", inner.join(","))
        };

        let category_option_counts: Vec<usize> = resolved
            .iter()
            .filter_map(|(_, ty)| match ty {
                DecisionType::Category { options } => Some(options.len()),
                _ => None,
            })
            .collect();
        let category_option_counts = if category_option_counts.is_empty() {
            None
        } else {
            Some(category_option_counts)
        };

        let new_claims: Vec<ClaimDecisionPayload> = allocated
            .iter()
            .map(|slot| ClaimDecisionPayload {
                decision_type: slot.decision_type.clone(),
                decisions: vec![slot.entry.clone()],
            })
            .collect();

        let (tx, market_id) = self
            .app
            .wallet
            .create_market(
                self.app.spend_options().map_err(custom_err)?,
                CreateMarketInput {
                    title: request.title,
                    description: request.description,
                    dimensions: dimensions_str,
                    beta: request.beta,
                    trading_fee: request.trading_fee,
                    step_fee_sats: request.step_fee_sats,
                    initial_liquidity: request.initial_liquidity,
                    category_option_counts,
                    tx_pow_hash_selector: request.tx_pow_hash_selector,
                    tx_pow_ordering: request.tx_pow_ordering,
                    tx_pow_difficulty: request.tx_pow_difficulty,
                    new_claims,
                },
                &listing_fees,
                fee_rate_or_min(request.fee_rate),
            )
            .map_err(custom_err)?;

        let txid = tx.txid();
        self.app.sign_and_send(tx).map_err(custom_err)?;

        Ok(MarketCreateResponse {
            txid,
            market_id: market_id.to_string(),
            claimed_decisions: new_decisions_info,
        })
    }

    async fn market_buy(
        &self,
        request: MarketBuyRequest,
    ) -> RpcResult<MarketBuyResponse> {
        let market_id_struct = parse_market_id(&request.market_id)?;

        let market = self
            .node()
            .get_market_by_id(&market_id_struct)
            .map_err(custom_err)?
            .ok_or_else(|| custom_err_msg("Market not found"))?;

        let deltas = vec![ShareDelta {
            outcome_index: request.outcome_index as u32,
            shares: request.shares_amount,
        }];
        let (quote, new_prices) = self.quote_market_trade(&market, &deltas)?;
        let cost_sats = u64::try_from(quote.net_cost_sats)
            .map_err(|_| custom_err_msg("A buy must cost something"))?;
        let trading_fee_sats = quote.fee_sats;
        let new_price = new_prices
            .get(request.outcome_index)
            .copied()
            .unwrap_or(0.0);

        if request.dry_run.unwrap_or(false) {
            return Ok(MarketBuyResponse {
                txid: None,
                cost_sats,
                trading_fee_sats,
                new_price,
            });
        }

        let max_cost = request.max_cost.ok_or_else(|| {
            custom_err_msg("max_cost is required when dry_run is false")
        })?;

        check_buy_limit(cost_sats, max_cost)?;

        let trade_max_cost = i64::try_from(max_cost)
            .map_err(|_| custom_err_msg("max_cost is too large"))?;
        let txid = self.send_market_trade(
            &market,
            deltas,
            self.first_wallet_address()?,
            trade_max_cost,
        )?;

        Ok(MarketBuyResponse {
            txid: Some(txid.to_string()),
            cost_sats,
            trading_fee_sats,
            new_price,
        })
    }

    async fn market_sell(
        &self,
        request: MarketSellRequest,
    ) -> RpcResult<MarketSellResponse> {
        let market_id_struct = parse_market_id(&request.market_id)?;

        let market = self
            .node()
            .get_market_by_id(&market_id_struct)
            .map_err(custom_err)?
            .ok_or_else(|| custom_err_msg("Market not found"))?;

        let seller_positions = self
            .node()
            .get_user_share_positions(&request.seller_address)
            .map_err(custom_err)?;

        let owned_shares = seller_positions
            .iter()
            .find(|(mid, oidx, _)| {
                *mid == market_id_struct
                    && *oidx == request.outcome_index as u32
            })
            .map(|(_, _, shares)| *shares)
            .unwrap_or(0);

        if owned_shares < request.shares_amount {
            return Err(custom_err_msg(format!(
                "Insufficient shares: address {} owns {} but trying to sell {}",
                request.seller_address, owned_shares, request.shares_amount
            )));
        }

        let deltas = vec![ShareDelta {
            outcome_index: request.outcome_index as u32,
            shares: -request.shares_amount,
        }];
        let (quote, new_prices) = self.quote_market_trade(&market, &deltas)?;
        let proceeds_sats = quote.sell_gross_sats;
        let trading_fee_sats = quote.fee_sats;
        let net_proceeds_sats =
            u64::try_from(-quote.net_cost_sats).map_err(|_| {
                custom_err_msg(format!(
                    "Trading fee {trading_fee_sats} sats exceeds proceeds \
                     {proceeds_sats} sats"
                ))
            })?;
        let new_price = new_prices
            .get(request.outcome_index)
            .copied()
            .unwrap_or(0.0);

        if request.dry_run.unwrap_or(false) {
            return Ok(MarketSellResponse {
                txid: None,
                proceeds_sats,
                trading_fee_sats,
                net_proceeds_sats,
                new_price,
            });
        }

        let min_proceeds = request.min_proceeds.unwrap_or(0);

        if net_proceeds_sats < min_proceeds {
            return Err(custom_err_msg(format!(
                "Net proceeds {net_proceeds_sats} below minimum {min_proceeds} (slippage protection)",
            )));
        }

        let max_cost = i64::try_from(min_proceeds)
            .map(|min_proceeds| -min_proceeds)
            .map_err(|_| custom_err_msg("min_proceeds is too large"))?;
        let txid = self.send_market_trade(
            &market,
            deltas,
            request.seller_address,
            max_cost,
        )?;

        Ok(MarketSellResponse {
            txid: Some(txid.to_string()),
            proceeds_sats,
            trading_fee_sats,
            net_proceeds_sats,
            new_price,
        })
    }

    async fn market_trade(
        &self,
        request: MarketTradeRequest,
    ) -> RpcResult<MarketTradeResponse> {
        let market_id_struct = parse_market_id(&request.market_id)?;
        let market = self
            .node()
            .get_market_by_id(&market_id_struct)
            .map_err(custom_err)?
            .ok_or_else(|| custom_err_msg("Market not found"))?;

        let deltas = share_deltas(request.deltas);
        let (quote, new_prices) = self.quote_market_trade(&market, &deltas)?;
        let response = |txid: Option<String>| MarketTradeResponse {
            txid,
            buy_cost_sats: quote.buy_cost_sats,
            sell_gross_sats: quote.sell_gross_sats,
            trading_fee_sats: quote.fee_sats,
            net_cost_sats: quote.net_cost_sats,
            new_prices: new_prices.clone(),
        };
        if request.dry_run.unwrap_or(false) {
            return Ok(response(None));
        }

        let max_cost = request.max_cost.ok_or_else(|| {
            custom_err_msg("max_cost is required when dry_run is false")
        })?;
        if quote.net_cost_sats > max_cost {
            return Err(custom_err_msg(format!(
                "Trade net cost {} sats exceeds maximum cost {max_cost} sats (slippage protection)",
                quote.net_cost_sats
            )));
        }
        let trader = match request.trader_address {
            Some(address) => address,
            None if deltas.iter().all(|delta| delta.shares > 0) => {
                self.first_wallet_address()?
            }
            None => {
                return Err(custom_err_msg(
                    "trader_address is required for a trade that sells",
                ));
            }
        };
        let txid = self.send_market_trade(&market, deltas, trader, max_cost)?;
        Ok(response(Some(txid.to_string())))
    }

    async fn channel_open(
        &self,
        request: ChannelOpenRequest,
    ) -> RpcResult<ChannelOpenResponse> {
        let market_id = parse_market_id(&request.market_id)?;
        let market = self.market_terms(&market_id)?;
        let opening = self
            .app
            .wallet
            .open_channel(
                self.app.spend_options().map_err(custom_err)?,
                OpeningTerms {
                    market_id,
                    parties: request.parties,
                    opening: request.opening,
                    window: request.window,
                },
                market,
                fee_rate_or_min(request.fee_rate),
            )
            .map_err(custom_err)?;
        let txid = match opening.actor {
            Some(_) => None,
            None => {
                self.app
                    .sign_and_send(opening.transaction.clone())
                    .map_err(custom_err)?;
                Some(opening.transaction.txid())
            }
        };
        Ok(ChannelOpenResponse {
            channel_id: opening.id,
            transaction: opening.transaction,
            txid,
        })
    }

    async fn channel_sign_actor(
        &self,
        transaction: truthcoin_dc::types::Transaction,
        party: Address,
        balance: ChannelBalance,
    ) -> RpcResult<Authorization> {
        let Some(TxData::ChannelOpen { market_id, .. }) = &transaction.data
        else {
            return Err(custom_err_msg("Not the opening of a channel"));
        };
        let market = self.market_terms(market_id)?;
        let spent = self
            .app
            .node
            .try_get_spent_outputs(&transaction)
            .map_err(custom_err)?
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| {
                custom_err_msg(
                    "The opening spends an output this node does not know",
                )
            })?;
        self.app
            .wallet
            .sign_channel_actor(
                rand::rng(),
                &transaction,
                &spent,
                party,
                &balance,
                market,
            )
            .map_err(custom_err)
    }

    async fn channel_send_open(
        &self,
        channel_id: ChannelId,
        actor_proof: Authorization,
    ) -> RpcResult<Txid> {
        let authorized = self
            .app
            .wallet
            .authorize_channel_open(rand::rng(), channel_id, actor_proof)
            .map_err(custom_err)?;
        let txid = authorized.transaction.txid();
        self.app
            .submit_transaction(authorized)
            .map_err(custom_err)?;
        self.app
            .wallet
            .forget_channel_open(channel_id)
            .map_err(custom_err)?;
        Ok(txid)
    }

    async fn channel_forget(&self, channel_id: ChannelId) -> RpcResult<()> {
        let node = &self.app.node;
        let in_use = node
            .try_get_channel(&channel_id)
            .map_err(custom_err)?
            .is_some()
            || node
                .has_pending_channel_tx(&channel_id)
                .map_err(custom_err)?;
        if in_use {
            return Err(custom_err(wallet::Error::from(Refusal::ChannelInUse)));
        }
        self.app
            .wallet
            .forget_channel(channel_id)
            .map_err(custom_err)
    }

    async fn channel_list_mine(&self) -> RpcResult<OwnChannels> {
        let wallet = &self.app.wallet;
        let channels = wallet
            .channel_records()
            .map_err(custom_err)?
            .into_iter()
            .map(|(channel_id, party, record)| {
                let channel = self
                    .app
                    .node
                    .try_get_channel(&channel_id)
                    .map_err(custom_err)?;
                let window_end = channel.as_ref().and_then(|channel| {
                    let pending = channel.pending.as_ref()?;
                    Some(pending.height.saturating_add(channel.window))
                });
                Ok(OwnChannel {
                    channel_id,
                    party,
                    channel,
                    agreed: record.agreed().cloned(),
                    record,
                    window_end,
                })
            })
            .collect::<RpcResult<_>>()?;
        Ok(OwnChannels {
            channels,
            pending_opens: wallet.pending_opens().map_err(custom_err)?,
        })
    }

    async fn channel_export(&self) -> RpcResult<Vec<ChannelBackup>> {
        let records = self.app.wallet.channel_records().map_err(custom_err)?;
        Ok(records
            .into_iter()
            .map(|(channel_id, party, record)| ChannelBackup {
                channel_id,
                party,
                record,
            })
            .collect())
    }

    async fn channel_import(
        &self,
        records: Vec<ChannelBackup>,
    ) -> RpcResult<u32> {
        let mut imported = 0;
        for ChannelBackup {
            channel_id,
            party,
            record,
        } in records
        {
            let channel = self.channel(&channel_id)?;
            self.app
                .wallet
                .import_channel_record(&channel, channel_id, party, record)
                .map_err(custom_err)?;
            imported += 1;
        }
        Ok(imported)
    }

    async fn channel_propose(
        &self,
        channel_id: ChannelId,
        party: Address,
        trade: ChannelTrade,
    ) -> RpcResult<ChannelProposal> {
        let channel = self.channel(&channel_id)?;
        let [update, lock_in] = self
            .app
            .wallet
            .propose_channel_trade(&channel, channel_id, party, &trade)
            .map_err(custom_err)?;
        Ok(ChannelProposal { update, lock_in })
    }

    async fn channel_record(
        &self,
        channel_id: ChannelId,
        party: Address,
    ) -> RpcResult<Option<ChannelRecord>> {
        self.app
            .wallet
            .channel_record(channel_id, party)
            .map_err(custom_err)
    }

    async fn channel_sign(
        &self,
        state: ChannelState,
        signer: Address,
    ) -> RpcResult<SignedChannelState> {
        let channel = self.channel(&state.channel_id)?;
        self.app
            .wallet
            .sign_channel_state(rand::rng(), &channel, signer, state)
            .map_err(custom_err)
    }

    async fn channel_store(
        &self,
        state: SignedChannelState,
    ) -> RpcResult<bool> {
        let channel = self.channel(&state.state.channel_id)?;
        self.app
            .wallet
            .store_channel_state(&channel, &state)
            .map_err(custom_err)
    }

    async fn channel_close(
        &self,
        request: ChannelCloseRequest,
    ) -> RpcResult<Txid> {
        let channel = self.channel(&request.channel_id)?;
        let built = self
            .app
            .wallet
            .close_channel(
                self.app.spend_options().map_err(custom_err)?,
                &channel,
                request.channel_id,
                CloseTerms {
                    closer: request.closer,
                    state: request.state,
                    accept: request.accept,
                },
                fee_rate_or_min(request.fee_rate),
            )
            .map_err(custom_err)?;
        let txid = built.transaction.txid();
        self.app
            .send_channel_tx(built, request.channel_id, request.closer)
            .map_err(custom_err)?;
        Ok(txid)
    }

    async fn channel_punish(
        &self,
        request: ChannelPunishRequest,
    ) -> RpcResult<Txid> {
        let tx = self
            .app
            .wallet
            .punish_channel(
                self.app.spend_options().map_err(custom_err)?,
                request.channel_id,
                request.first,
                request.second,
                fee_rate_or_min(request.fee_rate),
            )
            .map_err(custom_err)?;
        let txid = tx.txid();
        self.app.sign_and_send(tx).map_err(custom_err)?;
        Ok(txid)
    }

    async fn market_send_shares(
        &self,
        request: MarketSendSharesRequest,
    ) -> RpcResult<String> {
        let market_id = parse_market_id(&request.market_id)?;
        let market = self
            .node()
            .get_market_by_id(&market_id)
            .map_err(custom_err)?
            .ok_or_else(|| custom_err_msg("Market not found"))?;
        let tx = self
            .app
            .wallet
            .send_shares(
                self.app.spend_options().map_err(custom_err)?,
                SendShares {
                    market_id,
                    outcome_index: request.outcome_index,
                    shares: request.shares,
                    sender: request.sender,
                    dest: request.dest,
                    step_fee_sats: market.step_fee_sats,
                },
                fee_rate_or_min(request.fee_rate),
            )
            .map_err(custom_err)?;
        let txid = tx.txid();
        self.app.sign_and_send(tx).map_err(custom_err)?;
        Ok(txid.to_string())
    }

    async fn market_amplify_beta(
        &self,
        request: MarketAmplifyBetaRequest,
    ) -> RpcResult<String> {
        let market_id = parse_market_id(&request.market_id)?;
        let market = self
            .node()
            .get_market_by_id(&market_id)
            .map_err(custom_err)?
            .ok_or_else(|| custom_err_msg("Market not found"))?;
        let tx = self
            .app
            .wallet
            .amplify_beta(
                self.app.spend_options().map_err(custom_err)?,
                market_id,
                request.amount_sats,
                market.creator_address,
            )
            .map_err(custom_err)?;
        let txid = tx.txid();
        self.app.sign_and_send(tx).map_err(custom_err)?;
        Ok(txid.to_string())
    }

    async fn vote_submit(
        &self,
        votes: Vec<truthcoin_dc_app_rpc_api::markets::BallotItem>,
        fee_rate: Option<u64>,
        voter: Option<Address>,
    ) -> RpcResult<String> {
        use truthcoin_dc::types::BallotItem;

        if votes.is_empty() {
            return Err(custom_err_msg("Ballot cannot be empty"));
        }

        let mut batch_items = Vec::new();
        let mut period_id: Option<u32> = None;

        for vote in votes {
            let decision_id = DecisionValidator::parse_decision_id_from_hex(
                &vote.decision_id,
            )
            .map_err(|e| custom_err_msg(format!("Invalid decision ID: {e}")))?;

            let vote_period = decision_id.voting_period();

            match period_id {
                None => period_id = Some(vote_period),
                Some(p) if p != vote_period => {
                    return Err(custom_err_msg(format!(
                        "All votes in ballot must be for \
                         same period. Expected {}, got {} \
                         for decision {}",
                        p, vote_period, vote.decision_id
                    )));
                }
                _ => {}
            }

            let entry = self
                .node()
                .get_decision_entry(decision_id)
                .map_err(custom_err)?
                .ok_or_else(|| {
                    custom_err_msg(format!(
                        "Decision {} does not exist",
                        vote.decision_id
                    ))
                })?;

            let decision = entry.decision.ok_or_else(|| {
                custom_err_msg(format!(
                    "Decision {} has no decision claimed",
                    vote.decision_id
                ))
            })?;

            let normalized_value = match vote.vote_value {
                Some(value) => decision
                    .validate_and_normalize(value)
                    .map_err(|e| custom_err_msg(format!("{e}")))?,
                None => decision.inconclusive_vote(),
            };

            batch_items.push(BallotItem {
                decision_id_bytes: decision_id.as_bytes(),
                vote_value: normalized_value,
            });
        }

        let period_id = period_id.unwrap();

        let voter = self.app.resolve_voter(voter).map_err(custom_err)?;
        self.node()
            .prepare_ballot(period_id, voter, &batch_items)
            .map_err(custom_err)?;

        tracing::info!(
            "vote_submit: Voter sealing a ballot of {} votes for period {}",
            batch_items.len(),
            period_id
        );

        let tx = self
            .app
            .wallet
            .submit_ballot(
                rand::rng(),
                voter,
                batch_items,
                period_id,
                fee_rate_or_min(fee_rate),
                self.app.spend_options().map_err(custom_err)?,
            )
            .map_err(custom_err)?;

        let txid = tx.txid();

        self.app.sign_and_send(tx).map_err(custom_err)?;

        Ok(format!("{txid}"))
    }

    async fn vote_reveal(
        &self,
        voting_period: u32,
        fee_rate: Option<u64>,
        voter: Option<Address>,
    ) -> RpcResult<String> {
        let voter = self.app.resolve_voter(voter).map_err(custom_err)?;
        let sealed_ballot = self
            .node()
            .get_sealed_ballot(voting_period, voter)
            .map_err(custom_err)?
            .ok_or_else(|| {
                custom_err_msg(format!(
                    "No sealed ballot for period {voting_period}"
                ))
            })?;
        let ballot = self
            .app
            .wallet
            .sealed_ballot(&sealed_ballot.commitment)
            .map_err(custom_err)?
            .ok_or_else(|| {
                custom_err_msg(format!(
                    "This wallet does not hold the sealed ballot for period \
                     {voting_period}"
                ))
            })?;
        let tx = self
            .app
            .wallet
            .reveal_ballot(
                ballot,
                fee_rate_or_min(fee_rate),
                self.app.spend_options().map_err(custom_err)?,
            )
            .map_err(custom_err)?;
        let txid = tx.txid();
        self.app.sign_and_send(tx).map_err(custom_err)?;
        Ok(txid.to_string())
    }

    async fn create_trade(
        &self,
        request: CreateTradeRequest,
    ) -> RpcResult<CreateTradeResponse> {
        let market_id_struct = parse_market_id(&request.market_id)?;

        let market = self
            .node()
            .get_market_by_id(&market_id_struct)
            .map_err(custom_err)?
            .ok_or_else(|| custom_err_msg("Market not found"))?;

        let prev_block_bytes = const_hex::decode(&request.prev_block_hash)
            .map_err(|e| {
                custom_err_msg(format!("invalid prev_block_hash hex: {e}"))
            })?;
        if prev_block_bytes.len() != 32 {
            return Err(custom_err_msg(
                "prev_block_hash must be 32 bytes (64 hex chars)",
            ));
        }
        let mut prev_arr = [0u8; 32];
        prev_arr.copy_from_slice(&prev_block_bytes);
        let prev_block_hash = BlockHash(prev_arr);

        let trader = match request.trader_address {
            Some(addr) => addr,
            None => self.first_wallet_address()?,
        };

        let deltas = share_deltas(request.deltas);
        let tx = self
            .app
            .wallet
            .trade(
                self.app.spend_options().map_err(custom_err)?,
                market_id_struct,
                deltas,
                trader,
                request.max_cost,
                Some(market.tx_pow_config()),
                prev_block_hash,
            )
            .map_err(custom_err)?;

        let authorized = self
            .app
            .wallet
            .authorize(rand::rng(), tx)
            .map_err(custom_err)?;
        let txid = authorized.transaction.txid();
        let bytes = bincode::serialize(&authorized).map_err(|e| {
            custom_err_msg(format!(
                "failed to serialize AuthorizedTransaction: {e}"
            ))
        })?;
        Ok(CreateTradeResponse {
            signed_tx_hex: const_hex::encode(bytes),
            txid: txid.to_string(),
        })
    }
}

#[derive(Clone, Debug)]
struct RequestIdMaker;

impl MakeRequestId for RequestIdMaker {
    fn make_request_id<B>(
        &mut self,
        _: &http::Request<B>,
    ) -> Option<RequestId> {
        use uuid::Uuid;
        // the 'simple' format renders the UUID with no dashes, which
        // makes for easier copy/pasting.
        let id = Uuid::new_v4();
        let id = id.as_simple();
        let id = format!("req_{id}"); // prefix all IDs with "req_", to make them easier to identify

        let Ok(header_value) = http::HeaderValue::from_str(&id) else {
            return None;
        };

        Some(RequestId::new(header_value))
    }
}

pub struct ServerAddesses {
    pub _rpc_addr: SocketAddr,
    pub _private_rpc_addr: SocketAddr,
}

/// Refuses a request on a loopback address whose `Host` names another
/// site, so a web page cannot reach the RPC through DNS rebinding.
fn loopback_host_filter(addr: SocketAddr) -> anyhow::Result<HostFilterLayer> {
    if !addr.ip().is_loopback() {
        return Ok(HostFilterLayer::disable());
    }
    Ok(HostFilterLayer::new([
        "localhost:*",
        "127.0.0.1:*",
        "[::1]:*",
    ])?)
}

/// Every wallet and node-private method, so a new one is guarded with no
/// list to update.
fn guarded_methods(app: &App) -> anyhow::Result<HashSet<&'static str>> {
    let rpc_server_impl = RpcServerImpl::<true> { app: app.clone() };
    let mut rpc_module =
        rpc_api::node::PrivateRpcServer::into_rpc(rpc_server_impl.clone());
    rpc_module.merge(rpc_api::wallet::RpcServer::into_rpc(rpc_server_impl))?;
    Ok(rpc_module.method_names().collect())
}

pub async fn run_server(
    app: App,
    private_rpc_addr: SocketAddr,
    rpc_addr: SocketAddr,
    rpc_auth_token: Arc<str>,
    rpc_cookie_path: &Path,
) -> anyhow::Result<ServerAddesses> {
    const REQUEST_ID_HEADER: &str = "x-request-id";

    // Ordering here matters! Order here is from official docs on request IDs tracings
    // https://docs.rs/tower-http/latest/tower_http/request_id/index.html#using-trace
    let tracer = || {
        tower::ServiceBuilder::new()
            .layer(SetRequestIdLayer::new(
                http::HeaderName::from_static(REQUEST_ID_HEADER),
                RequestIdMaker,
            ))
            .layer(
                TraceLayer::new_for_http()
                    .make_span_with(move |request: &http::Request<_>| {
                        let request_id = request
                            .headers()
                            .get(http::HeaderName::from_static(
                                REQUEST_ID_HEADER,
                            ))
                            .and_then(|h| h.to_str().ok())
                            .filter(|s| !s.is_empty());

                        tracing::span!(
                            tracing::Level::DEBUG,
                            "request",
                            method = %request.method(),
                            uri = %request.uri(),
                            request_id , // this is needed for the record call below to work
                        )
                    })
                    .on_request(())
                    .on_eos(())
                    .on_response(
                        DefaultOnResponse::new().level(tracing::Level::INFO),
                    )
                    .on_failure(
                        DefaultOnFailure::new().level(tracing::Level::ERROR),
                    ),
            )
            .layer(PropagateRequestIdLayer::new(http::HeaderName::from_static(
                REQUEST_ID_HEADER,
            )))
            .into_inner()
    };

    let http_middleware = |addr| -> anyhow::Result<_> {
        Ok(tower::ServiceBuilder::new()
            .layer(tracer())
            .layer(loopback_host_filter(addr)?)
            .layer(BearerAuthLayer::new(rpc_auth_token.clone())))
    };
    let guard_layer = GuardLayer::new(guarded_methods(&app)?, rpc_cookie_path);
    let rpc_middleware = || {
        RpcServiceBuilder::new()
            .rpc_logger(1024)
            .layer(guard_layer.clone())
    };

    let server = Server::builder()
        .set_http_middleware(http_middleware(rpc_addr)?)
        .set_rpc_middleware(rpc_middleware())
        .build(rpc_addr)
        .await?;
    let rpc_server_addr = server.local_addr()?;

    let (_task_handle, server_addrs) = if private_rpc_addr != rpc_addr {
        let private_rpc_server = Server::builder()
            .set_http_middleware(http_middleware(private_rpc_addr)?)
            .set_rpc_middleware(rpc_middleware())
            .build(private_rpc_addr)
            .await?;
        let private_rpc_server_addr = private_rpc_server.local_addr()?;

        let rpc_server_handle = {
            let rpc_server_impl = RpcServerImpl::<false> { app: app.clone() };
            let mut rpc_module =
                rpc_api::open_api::RpcServer::into_rpc(rpc_server_impl.clone());
            rpc_module.merge(
                rpc_api::node::get_block::untyped::RpcServer::into_rpc(
                    rpc_server_impl.clone(),
                ),
            )?;
            rpc_module.merge(rpc_api::events::RpcServer::into_rpc(
                rpc_server_impl.clone(),
            ))?;
            rpc_module
                .merge(rpc_api::node::RpcServer::into_rpc(rpc_server_impl))?;
            server.start(rpc_module)
        };
        let private_only_rpc_server_handle = {
            let rpc_server_impl = RpcServerImpl::<true> { app };
            let mut rpc_module = rpc_api::open_api::RpcServer::into_rpc(
                PrivateOnlyRpcServerImpl,
            );
            rpc_module.merge(
                rpc_api::node::get_block::untyped::RpcServer::into_rpc(
                    rpc_server_impl.clone(),
                ),
            )?;
            rpc_module.merge(rpc_api::node::PrivateRpcServer::into_rpc(
                rpc_server_impl.clone(),
            ))?;
            rpc_module
                .merge(rpc_api::wallet::RpcServer::into_rpc(rpc_server_impl))?;
            private_rpc_server.start(rpc_module)
        };
        let server_addrs = ServerAddesses {
            _rpc_addr: rpc_server_addr,
            _private_rpc_addr: private_rpc_server_addr,
        };
        let task_handle = tokio::spawn(async {
            tokio::select! {
                () = rpc_server_handle.stopped() => (),
                () = private_only_rpc_server_handle.stopped() => (),
            }
        });
        (task_handle, server_addrs)
    } else {
        let rpc_server_impl = RpcServerImpl::<true> { app };
        let mut rpc_module =
            rpc_api::open_api::RpcServer::into_rpc(rpc_server_impl.clone());
        rpc_module.merge(rpc_api::node::PrivateRpcServer::into_rpc(
            rpc_server_impl.clone(),
        ))?;
        rpc_module.merge(
            rpc_api::node::get_block::untyped::RpcServer::into_rpc(
                rpc_server_impl.clone(),
            ),
        )?;
        rpc_module.merge(rpc_api::events::RpcServer::into_rpc(
            rpc_server_impl.clone(),
        ))?;
        rpc_module.merge(rpc_api::node::RpcServer::into_rpc(
            rpc_server_impl.clone(),
        ))?;
        rpc_module
            .merge(rpc_api::wallet::RpcServer::into_rpc(rpc_server_impl))?;

        let server_addrs = ServerAddesses {
            _rpc_addr: rpc_server_addr,
            _private_rpc_addr: rpc_server_addr,
        };
        let handle = server.start(rpc_module);
        let task_handle = tokio::spawn(handle.stopped());
        (task_handle, server_addrs)
    };
    Ok(server_addrs)
}

#[cfg(test)]
mod tests {
    use super::{
        check_buy_limit, loopback_host_filter, market_dimension_data,
        market_outcomes,
    };
    use std::{collections::HashMap, net::SocketAddr};

    use jsonrpsee::{RpcModule, server::Server};
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    use truthcoin_dc::state::{
        MarketBuilder,
        decisions::{Decision, DecisionId, DecisionType},
        markets::DimensionSpec,
    };
    use truthcoin_dc::types::Address;
    use truthcoin_dc_app_rpc_api::markets::MarketDimensionKind;

    /// A market buy's cost limit leaves out the miner fee
    #[test]
    fn buy_limit_excludes_miner_fee() -> anyhow::Result<()> {
        let Err(err) = check_buy_limit(1011, 1010) else {
            anyhow::bail!("max_cost 1010 sats passed the buy limit");
        };
        assert_eq!(
            err.message(),
            "Share cost 1011 sats exceeds maximum cost 1010 sats (slippage protection)"
        );
        assert!(check_buy_limit(1011, 1011).is_ok());
        Ok(())
    }

    /// A multidimensional market exposes ordered categorical and scaled axes
    #[test]
    fn multidimensional_axes() {
        let category_id = DecisionId::new(true, 1, 0).unwrap();
        let scaled_id = DecisionId::new(true, 1, 1).unwrap();
        let mut decisions = HashMap::new();
        decisions.insert(
            category_id,
            Decision::new(
                [0; 20],
                DecisionType::Category {
                    options: vec![
                        "North, East".to_string(),
                        "Central [C]".to_string(),
                        "South × West".to_string(),
                    ],
                },
                "Region".to_string(),
                String::new(),
                None,
                None,
                Vec::new(),
            )
            .unwrap(),
        );
        decisions.insert(
            scaled_id,
            Decision::new(
                [0; 20],
                DecisionType::Scaled {
                    min: 10.0,
                    max: 50.0,
                    increment: 5.0,
                },
                "Estimate".to_string(),
                String::new(),
                Some("Low basis".to_string()),
                Some("High basis".to_string()),
                Vec::new(),
            )
            .unwrap(),
        );

        let market = MarketBuilder::new(
            "Categorical × scaled".to_string(),
            Address::ALL_ZEROS,
        )
        .with_dimensions(vec![
            DimensionSpec::Categorical(category_id),
            DimensionSpec::Single(scaled_id),
        ])
        .build(42, None, &decisions)
        .unwrap();

        let dimensions = market_dimension_data(&market, &decisions).unwrap();
        assert_eq!(dimensions.len(), 2);
        assert_eq!(dimensions[0].dimension_index, 0);
        assert_eq!(dimensions[0].decision_id, category_id.to_hex());
        assert!(matches!(
            &dimensions[0].kind,
            MarketDimensionKind::Category { options }
                if options == &vec![
                    "North, East".to_string(),
                    "Central [C]".to_string(),
                    "South × West".to_string(),
                ]
        ));
        assert_eq!(dimensions[1].dimension_index, 1);
        assert_eq!(dimensions[1].decision_id, scaled_id.to_hex());
        assert!(matches!(
            &dimensions[1].kind,
            MarketDimensionKind::Scaled {
                min,
                max,
                increment,
                unit,
                lower_label,
                upper_label,
            } if *min == 10.0
                && *max == 50.0
                && *increment == 5.0
                && unit.is_none()
                && lower_label == "Low basis"
                && upper_label == "High basis"
        ));

        let prices = vec![
            1.0 / market.get_outcome_count() as f64;
            market.get_outcome_count()
        ];
        let outcomes = market_outcomes(&market, &decisions, &prices);
        let valid_combos = market.get_valid_state_combos();
        assert_eq!(outcomes.len(), valid_combos.len());

        for (display_index, (outcome, (full_state_index, coordinates))) in
            outcomes.iter().zip(valid_combos.iter()).enumerate()
        {
            assert_eq!(outcome.outcome_index, display_index);
            assert_eq!(outcome.full_state_index, *full_state_index);
            assert_eq!(outcome.coordinates.as_slice(), coordinates.as_slice());
            assert_eq!(outcome.price, prices[display_index]);
            assert!(
                outcome.label.contains("Region")
                    || outcome.label.contains("Estimate")
            );
        }
    }

    async fn post_status_line(
        addr: SocketAddr,
        host: &str,
    ) -> anyhow::Result<String> {
        let body = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
        let request = format!(
            "POST / HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let mut stream = tokio::net::TcpStream::connect(addr).await?;
        stream.write_all(request.as_bytes()).await?;
        let mut response = String::new();
        stream.read_to_string(&mut response).await?;
        Ok(response.lines().next().unwrap_or_default().to_owned())
    }

    /// A page that rebinds its domain to 127.0.0.1 sends its own name in
    /// `Host`.
    #[tokio::test]
    async fn refuse_foreign_host() -> anyhow::Result<()> {
        let addr = SocketAddr::from(([127, 0, 0, 1], 0));
        let server = Server::builder()
            .set_http_middleware(
                tower::ServiceBuilder::new().layer(loopback_host_filter(addr)?),
            )
            .build(addr)
            .await?;
        let addr = server.local_addr()?;
        let mut module = RpcModule::new(());
        module.register_method("ping", |_, _, _| "pong")?;
        let handle = server.start(module);

        let port = addr.port();
        assert!(
            post_status_line(addr, &format!("evil.example:{port}"))
                .await?
                .starts_with("HTTP/1.1 403")
        );
        for host in [format!("127.0.0.1:{port}"), format!("localhost:{port}")] {
            assert!(
                post_status_line(addr, &host)
                    .await?
                    .starts_with("HTTP/1.1 200")
            );
        }
        handle.stop()?;
        Ok(())
    }
}
