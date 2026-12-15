use std::{collections::HashMap, future::Future};

use bip300301_enforcer_integration_tests::{
    integration_test::{
        activate_sidechain, deposit, fund_enforcer, propose_sidechain,
    },
    setup::{
        Mode, Network, PostSetup as EnforcerPostSetup,
        PreSetup as EnforcerPreSetup, SetupOpts as EnforcerSetupOpts,
        Sidechain as _,
    },
    util::{AbortOnDrop, AsyncTrial, TestFailureCollector, TestFileRegistry},
};
use futures::{
    FutureExt as _, StreamExt as _, channel::mpsc, future::BoxFuture,
};
use tokio::time::sleep;
use tracing::Instrument as _;
use truthcoin_dc::state::channels::{Party, payout_outpoint};
use truthcoin_dc::types::{
    Address, GetAddress as _, GetValue as _, OutPoint, OutputContent,
    ShareDelta, TxData, Votecoin,
    authorization::{Dst, Signature},
    channel::{
        ChannelBalance, ChannelId, ChannelState, ChannelStateType, ChannelTrade,
    },
};
use truthcoin_dc_app_rpc_api::{
    channels::{ChannelCloseRequest, ChannelOpenRequest},
    markets::{
        BallotItem, CreateTradeRequest, DecisionClaimItem,
        DecisionClaimRequest, DecisionContentInfo, DecisionFilter,
        DecisionState, DimensionInput, MarketBuyRequest, MarketCreateRequest,
        MarketSellRequest, MarketSendSharesRequest, MarketStatus,
        MarketTradeRequest, SimulatedVoter, VoteFilter, VoteSimulateRequest,
    },
    node::{PrivateRpcClient as _, RpcClient as _},
    wallet::RpcClient as _,
};

use crate::{
    setup::{Init, PostSetup},
    util::BinPaths,
};

/// Pre-calculated expected values for whitepaper Figure 5 vote matrix
mod expected {
    /// Expected consensus outcomes for the vote matrix:
    /// D1: All vote 1.0 → 1.0
    /// D2: 6 vote 0.5, 1 votes 1.0 → ~0.57, rounds to 0.5 with catch_tl
    /// D3: All vote 0.0 → 0.0
    /// D4: All vote 0.0 → 0.0
    pub const OUTCOMES: [f64; 4] = [1.0, 0.5, 0.0, 0.0];

    /// Step fee of the first four markets, set apart from the default
    pub const STEP_FEE_SATS: u64 = 25;

    /// Voter 2 is the dissenter (0-indexed) - voted 1.0 on D2 when consensus is 0.5
    pub const DISSENTER_INDEX: usize = 2;

    /// LMSR invariant tolerance - prices must sum to 1.0 within this tolerance
    pub const PRICE_SUM_TOLERANCE: f64 = 1e-6;

    /// Reputation change tolerance for comparisons
    pub const REPUTATION_TOLERANCE: i64 = 100;

    /// Outcome value tolerance for consensus verification
    pub const OUTCOME_TOLERANCE: f64 = 0.01;
}

/// Pre-calculated LMSR values for deterministic testing.
/// All values calculated with fee_rate = 0.5%
mod expected_costs {
    /// Initial liquidity for test markets (~0.07 BTC)
    /// For binary markets, this gives β = 6931472 / ln(2) ≈ 10,000,001.18
    /// Increased 10x from original to reduce slippage sensitivity in tests
    pub const INITIAL_LIQUIDITY: u64 = 6_931_472;

    /// Explicit beta for advanced market creation path
    /// For binary markets, min treasury = β × ln(2) = 10,000,000 × 0.693... ≈ 6931472
    /// Increased 10x from original to reduce slippage sensitivity in tests
    pub const BETA: f64 = 10_000_000.0;
}

/// Expected values for Phase 2 comprehensive testing
/// All values are pre-calculated based on the vote matrix and Truthcoin consensus algorithms.
///
/// Consensus Algorithm Summary:
/// - Binary decisions: weighted_mean + catch_tl(tolerance=0.2)
///   - If mean < 0.4 → 0.0 (No)
///   - If mean > 0.6 → 1.0 (Yes)
///   - If 0.4 ≤ mean ≤ 0.6 → 0.5 (Inconclusive)
/// - Scaled decisions: weighted_median (continuous value in [0,1])
///
/// Final Price Calculation (calculate_final_prices):
/// - Binary: If consensus > 0.7 → Yes axis, < 0.3 → No axis, else split
/// - Scaled: Proportional [1-outcome, outcome]
/// - Multi-dim: Tensor product of per-dimension axes, normalized to sum=1.0
mod expected_phase2 {
    /// Tolerance for floating-point comparisons in assertions
    pub const FLOAT_TOLERANCE: f64 = 0.01;

    /// Scaled decision parameters and expected outcomes
    pub mod scaled {
        /// BTC price prediction range
        pub const BTC_PRICE_MIN: f64 = 10000.0;
        pub const BTC_PRICE_MAX: f64 = 200000.0;
        /// Step size for BTC price votes. 143_000 / 152_500 / 162_000 are all
        /// divisible by 100, so existing batch votes stay aligned.
        pub const BTC_PRICE_INCREMENT: f64 = 100.0;

        /// Expected consensus for scaled BTC price (weighted median)
        /// Votes: [0.75, 0.80, 0.70, 0.75, 0.78, 0.76, 0.74]
        /// Sorted: [0.70, 0.74, 0.75, 0.75, 0.76, 0.78, 0.80]
        /// With equal weights (1/7), median at 50% cumulative → 0.75
        pub const EXPECTED_BTC_CONSENSUS: f64 = 0.75;

        /// Expected ETH/BTC consensus
        /// Votes: [0.50, 0.60, 0.40, 0.50, 0.55, 0.52, 0.48]
        /// Sorted: [0.40, 0.48, 0.50, 0.50, 0.52, 0.55, 0.60]
        /// Median → 0.50
        pub const EXPECTED_ETH_BTC_CONSENSUS: f64 = 0.50;
    }

    /// Categorical decision expected outcomes
    /// With single-decision categories, the consensus outcome is the
    /// winning option index. 6/7 voters pick option 0 → consensus = 0.0.
    pub mod categorical {
        /// Election: 6/7 vote option 0 (Candidate A), 1/7 votes option 1 → consensus ≈ 0.0
        pub const EXPECTED_CAT_ELECTION: f64 = 0.0;
        /// TVL: 6/7 vote option 0 (Ethereum), 1/7 votes option 1 → consensus ≈ 0.0
        pub const EXPECTED_CAT_TVL: f64 = 0.0;
    }

    /// Binary decision expected consensus outcomes
    /// catch_tl tolerance = 0.2: <0.4→0, >0.6→1, else→0.5
    pub mod binary {
        /// bin_30 (Inflation>3%): 5/7 = 0.714 > 0.6 → 1.0
        pub const EXPECTED_BIN_30: f64 = 1.0;
        /// bin_31 (Fed cuts): 5/7 = 0.714 > 0.6 → 1.0
        pub const EXPECTED_BIN_31: f64 = 1.0;
        /// bin_32 (Unemployment): voters 0-2 vote YES. Phase 8 consensus
        /// cut voter 2's reputation, so they hold 0.404 of it, and the
        /// SVD-smoothed weights that resolve the period put them under the
        /// 0.4 line → 0.0
        pub const EXPECTED_BIN_32: f64 = 0.0;
        /// bin_33 (GDP growth): 5/7 = 0.714 > 0.6 → 1.0
        pub const EXPECTED_BIN_33: f64 = 1.0;
        /// bin_34 (Housing): voters 0-2 vote YES, as on bin_32 → 0.0
        pub const EXPECTED_BIN_34: f64 = 0.0;
        /// bin_35 (Consumer conf): voters 0-2 vote YES, as on bin_32 → 0.0
        pub const EXPECTED_BIN_35: f64 = 0.0;
        /// bin_36 (Retail): voters 0-2 vote YES, as on bin_32 → 0.0
        pub const EXPECTED_BIN_36: f64 = 0.0;
        /// bin_37 (Manufacturing): voters 0-2 vote YES, as on bin_32 → 0.0
        pub const EXPECTED_BIN_37: f64 = 0.0;
    }

    /// Market structure verification - expected outcome counts
    pub mod markets {
        /// Market A: Single scaled decision → 2 outcomes (No, Yes)
        pub const MARKET_A_OUTCOMES: usize = 2;
        /// Market B: 3-way categorical → 3 tradeable outcomes
        pub const MARKET_B_OUTCOMES: usize = 3;
        /// Market C: 4-way categorical → 4 tradeable outcomes
        pub const MARKET_C_OUTCOMES: usize = 4;
        /// Market D: 2×2 binary (bin_30, bin_31) → 4 outcomes
        pub const MARKET_D_OUTCOMES: usize = 4;
        /// Market E: 2×2×2 binary (bin_30, bin_31, bin_32) → 8 outcomes
        pub const MARKET_E_OUTCOMES: usize = 8;
        /// Market F: 8-dimensional binary → 256 outcomes
        pub const MARKET_F_OUTCOMES: usize = 256;

        // === Mixed decision type markets ===

        /// Market G: Scaled × Binary (scaled_0 × bin_30) → 2×2 = 4 outcomes
        /// Tests proportional axis [0.25, 0.75] combined with binary axis
        pub const MARKET_G_OUTCOMES: usize = 4;

        /// Market H: Scaled × Categorical (scaled_0 × 3-way cat) → 2×3 = 6 outcomes
        /// Tests proportional axis combined with categorical (3 tradeable options)
        pub const MARKET_H_OUTCOMES: usize = 6;

        /// Market I: Scaled × Scaled (scaled_0 × scaled_1) → 2×2 = 4 outcomes
        /// Tests two proportional axes: [0.25, 0.75] × [0.50, 0.50]
        pub const MARKET_I_OUTCOMES: usize = 4;

        /// Market J: Scaled × Binary × Binary × Categorical → 2×2×2×3 = 24 outcomes
        /// Tests ultimate mixed market with all dimension types
        pub const MARKET_J_OUTCOMES: usize = 24;
    }

    /// LMSR invariants
    pub mod lmsr {
        pub const PRICE_SUM_TOLERANCE: f64 = 1e-6;
    }
}

/// Assertion helpers for test verification
mod debug_helpers {
    use truthcoin_dc_app_rpc_api::markets::{MarketData, MarketStatus};

    /// Log detailed market state for debugging (only called on assertion failures)
    fn log_market_detail(market: &MarketData, label: &str) {
        tracing::error!("=== {} Details ===", label);
        tracing::error!("  Market ID: {}", market.market_id);
        tracing::error!(
            "  State: {}, Treasury: {}",
            market.state,
            market.treasury_sats
        );
        tracing::error!("  Outcome count: {}", market.outcomes.len());
        let price_sum: f64 = market.outcomes.iter().map(|o| o.price).sum();
        tracing::error!("  Price sum: {:.10}", price_sum);
    }

    /// Assert with detailed logging on failure
    pub fn assert_float_eq(
        actual: f64,
        expected: f64,
        tolerance: f64,
        context: &str,
    ) -> anyhow::Result<()> {
        let diff = (actual - expected).abs();
        if diff >= tolerance {
            tracing::error!("=== ASSERTION FAILED ===");
            tracing::error!("  Context: {}", context);
            tracing::error!("  Expected: {:.10}", expected);
            tracing::error!("  Actual:   {:.10}", actual);
            tracing::error!("  Diff:     {:.10}", diff);
            tracing::error!("  Tolerance: {:.10}", tolerance);
            anyhow::bail!(
                "{context}: expected {expected}, got {actual} (diff {diff} >= tolerance {tolerance})"
            );
        }
        Ok(())
    }

    /// Assert outcome count with detailed logging
    pub fn assert_outcome_count(
        market: &MarketData,
        expected: usize,
        market_label: &str,
    ) -> anyhow::Result<()> {
        if market.outcomes.len() != expected {
            tracing::error!("=== OUTCOME COUNT MISMATCH ===");
            log_market_detail(market, market_label);
            anyhow::bail!(
                "{} outcome count mismatch: expected {}, got {}",
                market_label,
                expected,
                market.outcomes.len()
            );
        }
        Ok(())
    }

    /// Assert LMSR price sum invariant with detailed logging
    pub fn assert_lmsr_invariant(
        market: &MarketData,
        market_label: &str,
    ) -> anyhow::Result<()> {
        let price_sum: f64 = market.outcomes.iter().map(|o| o.price).sum();
        let tolerance = super::expected_phase2::lmsr::PRICE_SUM_TOLERANCE;

        if (price_sum - 1.0).abs() >= tolerance {
            tracing::error!("=== LMSR INVARIANT VIOLATED ===");
            log_market_detail(market, market_label);
            anyhow::bail!(
                "{market_label} LMSR invariant violated: prices sum to {price_sum}, expected 1.0"
            );
        }
        Ok(())
    }

    /// Assert settled market treasury is zero with detailed logging
    pub fn assert_treasury_zero(
        market: &MarketData,
        market_id: &str,
    ) -> anyhow::Result<()> {
        if market.state == MarketStatus::Settled && market.treasury_sats != 0 {
            tracing::error!("=== TREASURY NOT ZERO FOR SETTLED MARKET ===");
            log_market_detail(market, &format!("Market {market_id}"));
            anyhow::bail!(
                "Settled market {} should have zero treasury, got {}",
                market_id,
                market.treasury_sats
            );
        }
        Ok(())
    }
}

/// Helper functions for verifying market UTXO state transitions
mod utxo_verification {
    use std::collections::HashMap;
    use truthcoin_dc::types::{OutPoint, OutputContent, PointedOutput};

    /// Extract market treasury UTXOs from a list of all UTXOs
    /// Returns a map of market_id (hex) -> (outpoint, amount_sats)
    pub fn get_market_treasury_utxos(
        utxos: &[PointedOutput],
    ) -> HashMap<String, (OutPoint, u64)> {
        utxos
            .iter()
            .filter_map(|pointed| {
                if let OutputContent::MarketFunds {
                    market_id,
                    amount,
                    is_fee: false,
                } = &pointed.output.content
                {
                    Some((
                        const_hex::encode(market_id),
                        (pointed.outpoint, amount.to_sat()),
                    ))
                } else {
                    None
                }
            })
            .collect()
    }

    /// Extract market author fee UTXOs from a list of all UTXOs
    /// Returns a map of market_id (hex) -> (outpoint, amount_sats)
    pub fn get_market_author_fee_utxos(
        utxos: &[PointedOutput],
    ) -> HashMap<String, (OutPoint, u64)> {
        utxos
            .iter()
            .filter_map(|pointed| {
                if let OutputContent::MarketFunds {
                    market_id,
                    amount,
                    is_fee: true,
                } = &pointed.output.content
                {
                    Some((
                        const_hex::encode(market_id),
                        (pointed.outpoint, amount.to_sat()),
                    ))
                } else {
                    None
                }
            })
            .collect()
    }
}

#[derive(Debug)]
struct TruthcoinNodes {
    issuer: PostSetup,
    voter_0: PostSetup,
    voter_1: PostSetup,
    voter_2: PostSetup,
    voter_3: PostSetup,
    voter_4: PostSetup,
    voter_5: PostSetup,
    voter_6: PostSetup,
}

impl TruthcoinNodes {
    async fn setup(
        bin_paths: &BinPaths,
        res_tx: mpsc::UnboundedSender<anyhow::Result<()>>,
        enforcer_post_setup: &EnforcerPostSetup,
    ) -> anyhow::Result<Self> {
        let truthcoin_app = bin_paths.truthcoin()?.clone();
        let setup_single = |suffix: &str| {
            PostSetup::setup(
                Init {
                    data_dir_suffix: Some(suffix.to_owned()),
                    ..Init::new(truthcoin_app.clone())
                },
                enforcer_post_setup,
                res_tx.clone(),
            )
        };
        let res = Self {
            issuer: setup_single("issuer").await?,
            voter_0: setup_single("voter_0").await?,
            voter_1: setup_single("voter_1").await?,
            voter_2: setup_single("voter_2").await?,
            voter_3: setup_single("voter_3").await?,
            voter_4: setup_single("voter_4").await?,
            voter_5: setup_single("voter_5").await?,
            voter_6: setup_single("voter_6").await?,
        };
        for voter in [
            &res.voter_0,
            &res.voter_1,
            &res.voter_2,
            &res.voter_3,
            &res.voter_4,
            &res.voter_5,
            &res.voter_6,
        ] {
            res.issuer
                .rpc_client
                .connect_peer(voter.net_addr().into())
                .await?;
        }
        Ok(res)
    }

    async fn refresh_all_wallets(&self) -> anyhow::Result<()> {
        for node in [
            &self.issuer,
            &self.voter_0,
            &self.voter_1,
            &self.voter_2,
            &self.voter_3,
            &self.voter_4,
            &self.voter_5,
            &self.voter_6,
        ] {
            node.rpc_client.refresh_wallet().await?;
        }
        Ok(())
    }

    /// Mine until the decisions claimed in `claim_period` stop voting and
    /// start revealing
    async fn mine_until_revealing(
        &self,
        enforcer_post_setup: &mut EnforcerPostSetup,
        claim_period: u32,
    ) -> anyhow::Result<()> {
        for _ in 0..20 {
            self.issuer.bmm_single(enforcer_post_setup).await?;
            sleep(std::time::Duration::from_millis(100)).await;
            let revealing = self
                .issuer
                .rpc_client
                .decision_list(Some(DecisionFilter {
                    period: Some(claim_period),
                    status: Some(DecisionState::Revealing),
                }))
                .await?;
            if !revealing.is_empty() {
                return Ok(());
            }
        }
        anyhow::bail!(
            "decisions claimed in period {claim_period} never started revealing"
        )
    }

    fn voters(&self) -> [&PostSetup; 7] {
        [
            &self.voter_0,
            &self.voter_1,
            &self.voter_2,
            &self.voter_3,
            &self.voter_4,
            &self.voter_5,
            &self.voter_6,
        ]
    }

    /// Mine until no node holds a pending transaction, so the next block
    /// carries only what is sent after this
    async fn settle_mempools(
        &self,
        enforcer_post_setup: &mut EnforcerPostSetup,
    ) -> anyhow::Result<()> {
        for _ in 0..10 {
            let mut pending = 0;
            for node in std::iter::once(&self.issuer).chain(self.voters()) {
                pending += node.rpc_client.list_mempool().await?.len();
            }
            if pending == 0 {
                return Ok(());
            }
            self.issuer.bmm_single(enforcer_post_setup).await?;
            sleep(std::time::Duration::from_secs(1)).await;
        }
        anyhow::bail!("mempools never emptied")
    }

    /// Wait until `node` has the issuer's tip
    async fn sync_to_issuer_tip(&self, node: &PostSetup) -> anyhow::Result<()> {
        let tip = self
            .issuer
            .rpc_client
            .get_best_sidechain_block_hash()
            .await?
            .ok_or_else(|| anyhow::anyhow!("issuer has no tip"))?;
        for _ in 0..20 {
            drop(node.rpc_client.sync_to_tip(tip).await);
            if node.rpc_client.get_best_sidechain_block_hash().await?
                == Some(tip)
            {
                return Ok(());
            }
            sleep(std::time::Duration::from_millis(500)).await;
        }
        anyhow::bail!("node never reached the issuer tip {tip}")
    }

    /// Each voter reveals its sealed ballot for `voting_period`, paying the
    /// minimum fee
    async fn reveal_ballots(&self, voting_period: u32) -> anyhow::Result<()> {
        for voter in self.voters() {
            self.sync_to_issuer_tip(voter).await?;
            voter.rpc_client.refresh_wallet().await?;
            voter
                .rpc_client
                .vote_reveal(voting_period, None, None)
                .await?;
        }
        Ok(())
    }

    /// Wait until `count` ballot reveals reach the issuer's mempool
    async fn wait_for_reveals(&self, count: usize) -> anyhow::Result<()> {
        for _ in 0..40 {
            let reveals = self
                .issuer
                .rpc_client
                .list_mempool()
                .await?
                .into_iter()
                .filter(|mempool_tx| {
                    matches!(
                        mempool_tx.tx.data,
                        Some(TxData::RevealBallot { .. })
                    )
                })
                .count();
            if reveals == count {
                return Ok(());
            }
            sleep(std::time::Duration::from_millis(500)).await;
        }
        anyhow::bail!("expected {count} ballot reveals in the issuer mempool")
    }
}

// Increased 10x to match 10x increase in market liquidity (INITIAL_LIQUIDITY/BETA)
const DEPOSIT_AMOUNT: bitcoin::Amount = bitcoin::Amount::from_sat(210_000_000);
const DEPOSIT_FEE: bitcoin::Amount = bitcoin::Amount::from_sat(1_000_000);

/// `vote_simulate` gives the consensus that the chain stored for a resolved
/// period, from the voters, decisions and votes that the node reports
async fn check_simulation_matches(
    node: &PostSetup,
    period_id: u32,
) -> anyhow::Result<()> {
    let period = node
        .rpc_client
        .vote_period(Some(period_id))
        .await?
        .ok_or_else(|| anyhow::anyhow!("Period {period_id} not found"))?;
    let consensus = period
        .consensus
        .ok_or_else(|| anyhow::anyhow!("Period {period_id} is unresolved"))?;

    // Rows and columns in the order of the vote matrix of the chain
    let mut voters: Vec<(Address, Votecoin, Votecoin)> = consensus
        .score_changes
        .iter()
        .map(|(address, change)| {
            Ok((address.parse()?, change.old_score, change.new_score))
        })
        .collect::<anyhow::Result<_>>()?;
    voters.sort();
    let mut decisions: Vec<_> = period
        .decisions
        .into_iter()
        .filter(|decision| decision.is_standard)
        .collect();
    decisions.sort_by(|a, b| a.decision_id_hex.cmp(&b.decision_id_hex));

    let cast = node
        .rpc_client
        .vote_list(VoteFilter {
            voter: None,
            decision_id: None,
            period_id: Some(period_id),
        })
        .await?;
    let mut votes = vec![vec![None; decisions.len()]; voters.len()];
    let mut heights = vec![None; voters.len()];
    for vote in cast {
        let voter: Address = vote.voter_address.parse()?;
        let (Some(i), Some(j)) = (
            voters.iter().position(|(address, _, _)| *address == voter),
            decisions
                .iter()
                .position(|d| d.decision_id_hex == vote.decision_id),
        ) else {
            continue;
        };
        votes[i][j] = Some(vote.vote_value);
        heights[i] = Some(vote.block_height);
    }

    let simulation = node
        .rpc_client
        .vote_simulate(VoteSimulateRequest {
            voters: voters
                .iter()
                .zip(heights)
                .map(|((_, old_score, _), reveal_height)| SimulatedVoter {
                    reputation: *old_score,
                    reveal_height,
                })
                .collect(),
            decisions: decisions
                .iter()
                .map(|decision| decision.decision_type.clone())
                .collect(),
            votes,
        })
        .await?;

    for (decision, simulated) in decisions.iter().zip(&simulation.decisions) {
        let stored = consensus.outcomes.get(&decision.decision_id_hex);
        anyhow::ensure!(
            stored == Some(&simulated.outcome),
            "Decision {}: stored {stored:?}, simulated {}",
            decision.decision_id_hex,
            simulated.outcome
        );
    }
    for ((address, _, new_score), simulated) in
        voters.iter().zip(&simulation.score_changes)
    {
        anyhow::ensure!(
            *new_score == simulated.new_score,
            "Voter {address}: stored {new_score}, simulated {}",
            simulated.new_score
        );
    }
    anyhow::ensure!(consensus.first_loading == simulation.first_loading);
    anyhow::ensure!(consensus.certainty == simulation.certainty);
    Ok(())
}

/// Sats in the listing fee pool of a decision period
async fn listing_pool_sats(
    node: &PostSetup,
    period: u32,
) -> anyhow::Result<u64> {
    Ok(node
        .rpc_client
        .list_utxos()
        .await?
        .iter()
        .filter(|utxo| {
            matches!(
                utxo.outpoint,
                OutPoint::ListingFees { period: pool_period, .. }
                    if pool_period == period
            )
        })
        .map(|utxo| utxo.output.get_value().to_sat())
        .sum())
}

/// The sats of the listing fee pool of a decision period and the payouts
/// made from it, read from the index of the block that paid it out
async fn listing_payout(
    node: &PostSetup,
    period: u32,
) -> anyhow::Result<(u64, Vec<(Address, u64)>)> {
    use jsonrpsee::{core::client::ClientT as _, rpc_params};
    use truthcoin_dc::types::{Block, state::MarketUtxoReason};

    let mut block_hash =
        node.rpc_client.get_best_sidechain_block_hash().await?;
    while let Some(hash) = block_hash {
        let index = node.rpc_client.get_block_index(hash).await?;
        let payouts: Vec<(Address, u64)> = index
            .market_creates
            .iter()
            .filter(|utxo| utxo.reason == MarketUtxoReason::ListingPayout)
            .map(|utxo| (utxo.output.address, utxo.output.get_value().to_sat()))
            .collect();
        let pool: u64 = index
            .market_deletes
            .iter()
            .filter(|utxo| {
                matches!(
                    utxo.outpoint,
                    OutPoint::ListingFees { period: pool_period, .. }
                        if pool_period == period
                )
            })
            .map(|utxo| utxo.output.get_value().to_sat())
            .sum();
        if !payouts.is_empty() && pool > 0 {
            return Ok((pool, payouts));
        }
        let block: Option<Block> = node
            .rpc_client
            .request("get_block", rpc_params![hash, false])
            .await?;
        block_hash = block.and_then(|block| block.header.prev_side_hash);
    }
    anyhow::bail!("No block paid out the listing fee pool of period {period}")
}

/// `funder` builds and funds a channel opening; `hub`, party 0, signs once
/// as the actor to put its shares in; `funder` sends it
async fn open_channel(
    funder: &PostSetup,
    hub: &PostSetup,
    market_id: &str,
    parties: [Address; 2],
    opening: [ChannelBalance; 2],
) -> anyhow::Result<ChannelId> {
    let built = funder
        .rpc_client
        .channel_open(ChannelOpenRequest {
            market_id: market_id.to_owned(),
            parties,
            opening: opening.clone(),
            window: 6,
            fee_rate: None,
        })
        .await?;
    anyhow::ensure!(built.txid.is_none());
    let [hub_balance, _] = opening;
    // The opening may spend the change of one sent moments ago, which the
    // hub must first hear of
    let mut attempts = 0;
    let actor_proof = loop {
        let signed = hub
            .rpc_client
            .channel_sign_actor(
                built.transaction.clone(),
                parties[0],
                hub_balance.clone(),
            )
            .await;
        match signed {
            Ok(actor_proof) => break actor_proof,
            Err(_) if attempts < 20 => {
                attempts += 1;
                sleep(std::time::Duration::from_millis(500)).await;
            }
            Err(err) => return Err(err.into()),
        }
    };
    funder
        .rpc_client
        .channel_send_open(built.channel_id, actor_proof)
        .await?;
    Ok(built.channel_id)
}

/// Off chain, one trade and its lock-in: both wallets sign and keep
/// `traded` and then `locked_in`, the customer first
async fn trade_with_lock_in(
    hub: &PostSetup,
    customer: &PostSetup,
    parties: [Address; 2],
    traded: ChannelState,
    locked_in: ChannelState,
) -> anyhow::Result<()> {
    let [hub_address, customer_address] = parties;
    let (hub, customer) = (&hub.rpc_client, &customer.rpc_client);
    let signed = customer
        .channel_sign(traded.clone(), customer_address)
        .await?;
    hub.channel_store(signed).await?;
    for state in [traded, locked_in.clone()] {
        let signed = hub.channel_sign(state, hub_address).await?;
        customer.channel_store(signed).await?;
    }
    let signed = customer.channel_sign(locked_in, customer_address).await?;
    hub.channel_store(signed).await?;
    Ok(())
}

/// The chain as it stood when a balance was read
struct BalancePoint {
    blocks: u32,
    utxos: Vec<truthcoin_dc::types::PointedOutput>,
    /// Mempool transactions, whose fees the balance already reflected
    pending: Vec<truthcoin_dc::types::Txid>,
}

impl BalancePoint {
    async fn now(issuer: &PostSetup) -> anyhow::Result<Self> {
        Ok(Self {
            blocks: issuer.rpc_client.getblockcount().await?,
            utxos: issuer.rpc_client.list_utxos().await?,
            pending: issuer
                .rpc_client
                .list_mempool()
                .await?
                .into_iter()
                .map(|tx| tx.txid)
                .collect(),
        })
    }
}

/// The channel payouts that blocks created since the chain had `from_blocks`
/// blocks, by outpoint. A payout is a coin its owner may have spent since.
async fn channel_payouts(
    issuer: &PostSetup,
    from_blocks: u32,
) -> anyhow::Result<HashMap<OutPoint, u64>> {
    use truthcoin_dc::types::state::MarketUtxoReason;

    let mut payouts = HashMap::new();
    for height in from_blocks..issuer.rpc_client.getblockcount().await? {
        let hash =
            issuer.rpc_client.get_block_hash(height).await?.ok_or_else(
                || anyhow::anyhow!("no block at height {height}"),
            )?;
        payouts.extend(
            issuer
                .rpc_client
                .get_block_index(hash)
                .await?
                .market_creates
                .into_iter()
                .filter(|utxo| utxo.reason == MarketUtxoReason::ChannelPayout)
                .map(|utxo| (utxo.outpoint, utxo.output.get_value().to_sat())),
        );
    }
    Ok(payouts)
}

/// What channels moved in and out of a wallet's balance since `since`: the
/// payouts its addresses received in blocks, less the miner fees its coins
/// paid for channel transactions that were not yet in the mempool then
async fn channel_net(
    issuer: &PostSetup,
    since: &BalancePoint,
    wallet: &[Address],
) -> anyhow::Result<i64> {
    use jsonrpsee::{core::client::ClientT as _, rpc_params};
    use truthcoin_dc::types::{Block, state::MarketUtxoReason};

    let mut outputs: HashMap<OutPoint, truthcoin_dc::types::Output> = since
        .utxos
        .iter()
        .map(|utxo| (utxo.outpoint, utxo.output.clone()))
        .collect();
    let blocks = issuer.rpc_client.getblockcount().await?;
    let mut net = 0i64;
    for height in since.blocks..blocks {
        let hash =
            issuer.rpc_client.get_block_hash(height).await?.ok_or_else(
                || anyhow::anyhow!("no block at height {height}"),
            )?;
        let block: Block = issuer
            .rpc_client
            .request("get_block", rpc_params![hash, false])
            .await?;
        for tx in &block.body.transactions {
            let is_channel_tx = matches!(
                tx.data,
                Some(
                    TxData::ChannelOpen { .. }
                        | TxData::ChannelClose { .. }
                        | TxData::ChannelPunish { .. }
                )
            );
            let spent: Option<Vec<_>> = tx
                .inputs
                .iter()
                .map(|(outpoint, _)| outputs.get(outpoint))
                .collect();
            if is_channel_tx
                && !since.pending.contains(&tx.txid())
                && let Some(spent) = spent
                && spent.iter().all(|coin| wallet.contains(&coin.address))
            {
                let value = |coins: &mut dyn Iterator<
                    Item = &truthcoin_dc::types::Output,
                >| {
                    coins
                        .map(|coin| coin.get_value().to_sat() as i64)
                        .sum::<i64>()
                };
                net -= value(&mut spent.into_iter())
                    - value(&mut tx.outputs.iter());
            }
            outputs.extend(tx.outputs_by_outpoint());
        }
        net += issuer
            .rpc_client
            .get_block_index(hash)
            .await?
            .market_creates
            .iter()
            .filter(|utxo| {
                utxo.reason == MarketUtxoReason::ChannelPayout
                    && wallet.contains(&utxo.output.address)
            })
            .map(|utxo| utxo.output.get_value().to_sat() as i64)
            .sum::<i64>();
    }
    Ok(net)
}

/// Shares of outcome 0 that an address holds in a market
async fn outcome_shares(
    node: &PostSetup,
    address: Address,
    market_id: &str,
) -> anyhow::Result<i64> {
    Ok(market_holdings(node, address, market_id)
        .await?
        .get(&0)
        .copied()
        .unwrap_or(0))
}

/// The number and the poster of a channel's pending close
async fn pending_close(
    node: &PostSetup,
    channel_id: ChannelId,
) -> anyhow::Result<Option<(u64, Party)>> {
    Ok(node
        .rpc_client
        .channel_get(channel_id)
        .await?
        .and_then(|channel| channel.pending)
        .map(|pending| (pending.number, pending.poster)))
}

/// `closer` pays out the other party's pending post, or is refused
async fn accept_post(
    node: &PostSetup,
    channel_id: ChannelId,
    closer: Address,
    accept: bool,
) -> anyhow::Result<()> {
    node.rpc_client
        .channel_close(ChannelCloseRequest {
            channel_id,
            closer,
            state: None,
            accept,
            fee_rate: None,
        })
        .await?;
    Ok(())
}

/// The record the wallet of `node` keeps for a party of a channel
async fn channel_record(
    node: &PostSetup,
    channel_id: ChannelId,
    party: Address,
) -> anyhow::Result<truthcoin_dc::types::channel::ChannelRecord> {
    node.rpc_client
        .channel_record(channel_id, party)
        .await?
        .ok_or_else(|| anyhow::anyhow!("no channel record"))
}

/// Shares an address holds in each outcome of a market
async fn market_holdings(
    node: &PostSetup,
    address: Address,
    market_id: &str,
) -> anyhow::Result<HashMap<usize, i64>> {
    Ok(node
        .rpc_client
        .market_positions(address, Some(market_id.to_owned()))
        .await?
        .positions
        .into_iter()
        .map(|position| (position.outcome_index, position.shares))
        .collect())
}

async fn setup(
    bin_paths: &BinPaths,
    res_tx: mpsc::UnboundedSender<anyhow::Result<()>>,
) -> anyhow::Result<(EnforcerPostSetup, TruthcoinNodes)> {
    let enforcer_pre_setup =
        EnforcerPreSetup::new(&bin_paths.others, Network::Regtest)?;
    let mut enforcer_post_setup = {
        let setup_opts: EnforcerSetupOpts = Default::default();
        enforcer_pre_setup
            .setup(Mode::Mempool, setup_opts, res_tx.clone())
            .await?
    };
    let () = propose_sidechain::<PostSetup>(&mut enforcer_post_setup).await?;
    let () = activate_sidechain::<PostSetup>(&mut enforcer_post_setup).await?;
    let () = fund_enforcer::<PostSetup>(&mut enforcer_post_setup).await?;
    let mut truthcoin_nodes =
        TruthcoinNodes::setup(bin_paths, res_tx, &enforcer_post_setup).await?;
    let issuer_deposit_address =
        truthcoin_nodes.issuer.get_deposit_address().await?;
    let () = deposit(
        &mut enforcer_post_setup,
        &mut truthcoin_nodes.issuer,
        &issuer_deposit_address,
        DEPOSIT_AMOUNT,
        DEPOSIT_FEE,
    )
    .await?;
    Ok((enforcer_post_setup, truthcoin_nodes))
}

const VOTE_CALL_MSG: &str = "test vote call";
const VOTE_YES_MSG: &str = "test vote call YES";
const VOTE_NO_MSG: &str = "test vote call NO";
fn roundtrip_task(
    bin_paths: BinPaths,
    res_tx: mpsc::UnboundedSender<anyhow::Result<()>>,
) -> std::pin::Pin<Box<dyn Future<Output = anyhow::Result<()>> + Send>> {
    Box::pin(roundtrip_task_inner(bin_paths, res_tx))
}

async fn roundtrip_task_inner(
    bin_paths: BinPaths,
    res_tx: mpsc::UnboundedSender<anyhow::Result<()>>,
) -> anyhow::Result<()> {
    let (mut enforcer_post_setup, mut truthcoin_nodes) =
        setup(&bin_paths, res_tx.clone()).await?;

    let issuer_vk = truthcoin_nodes
        .issuer
        .rpc_client
        .get_new_verifying_key()
        .await?;

    let _issuer_addr =
        truthcoin_nodes.issuer.rpc_client.get_new_address().await?;

    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;

    let _utxos = truthcoin_nodes.issuer.rpc_client.get_wallet_utxos().await?;
    let voters = [
        &truthcoin_nodes.voter_0,
        &truthcoin_nodes.voter_1,
        &truthcoin_nodes.voter_2,
        &truthcoin_nodes.voter_3,
        &truthcoin_nodes.voter_4,
        &truthcoin_nodes.voter_5,
        &truthcoin_nodes.voter_6,
    ];

    let mut voter_addrs = Vec::new();
    for voter in &voters[..6] {
        voter_addrs.push(voter.rpc_client.get_voter_address().await?);
    }
    voter_addrs.push(
        truthcoin_nodes
            .voter_6
            .rpc_client
            .import_private_key(const_hex::encode([7u8; 32]))
            .await?,
    );
    let [
        voter_addr_0,
        voter_addr_1,
        voter_addr_2,
        voter_addr_3,
        voter_addr_4,
        voter_addr_5,
        voter_addr_6,
    ]: [Address; 7] = voter_addrs.try_into().unwrap();

    let voter_addresses = [
        voter_addr_0,
        voter_addr_1,
        voter_addr_2,
        voter_addr_3,
        voter_addr_4,
        voter_addr_5,
        voter_addr_6,
    ];

    truthcoin_nodes.issuer.rpc_client.refresh_wallet().await?;

    const VOTER_ALLOCATION: Votecoin = Votecoin(142_857);
    for &voter_addr in &voter_addresses {
        truthcoin_nodes
            .issuer
            .rpc_client
            .transfer_votecoin(voter_addr, VOTER_ALLOCATION, None, None)
            .await?;

        truthcoin_nodes
            .issuer
            .bmm_single(&mut enforcer_post_setup)
            .await?;

        sleep(std::time::Duration::from_secs(2)).await;
    }

    let vote_call_msg_sig: Signature = truthcoin_nodes
        .issuer
        .rpc_client
        .sign_arbitrary_msg(issuer_vk, VOTE_CALL_MSG.to_owned())
        .await?;

    for voter in [
        &truthcoin_nodes.voter_0,
        &truthcoin_nodes.voter_1,
        &truthcoin_nodes.voter_2,
        &truthcoin_nodes.voter_3,
        &truthcoin_nodes.voter_4,
        &truthcoin_nodes.voter_5,
        &truthcoin_nodes.voter_6,
    ] {
        anyhow::ensure!(
            voter
                .rpc_client
                .verify_signature(
                    vote_call_msg_sig,
                    issuer_vk,
                    Dst::Arbitrary,
                    VOTE_CALL_MSG.to_owned()
                )
                .await?
        )
    }

    let vote_weights: HashMap<Address, Votecoin> = {
        let mut weights = HashMap::new();
        for &voter_addr in &voter_addresses {
            let balance = truthcoin_nodes
                .issuer
                .rpc_client
                .votecoin_balance(voter_addr)
                .await?;
            if !balance.is_zero() {
                weights.insert(voter_addr, balance);
            }
        }
        weights
    };
    anyhow::ensure!(
        vote_weights.len() == 7,
        "Expected 7 voters with votecoin, got {}",
        vote_weights.len()
    );
    for (&addr, &weight) in &vote_weights {
        anyhow::ensure!(
            weight == VOTER_ALLOCATION,
            "Voter {} has weight {}, expected {}",
            addr.as_base58(),
            weight,
            VOTER_ALLOCATION
        );
    }

    let vote_auth_0 = truthcoin_nodes
        .voter_0
        .rpc_client
        .sign_arbitrary_msg_as_addr(voter_addr_0, VOTE_YES_MSG.to_owned())
        .await?;
    let vote_auth_1 = truthcoin_nodes
        .voter_1
        .rpc_client
        .sign_arbitrary_msg_as_addr(voter_addr_1, VOTE_NO_MSG.to_owned())
        .await?;
    let (total_yes, total_no) = {
        let (mut total_yes, mut total_no) = (0_u64, 0_u64);
        let mut vote_weights = vote_weights;
        for vote_auth in [vote_auth_0, vote_auth_1] {
            let voter_addr = vote_auth.get_address();
            if truthcoin_nodes
                .issuer
                .rpc_client
                .verify_signature(
                    vote_auth.signature,
                    vote_auth.verifying_key,
                    Dst::Arbitrary,
                    VOTE_YES_MSG.to_owned(),
                )
                .await?
            {
                if let Some(weight) = vote_weights.remove(&voter_addr) {
                    total_yes += weight.0;
                }
            } else if truthcoin_nodes
                .issuer
                .rpc_client
                .verify_signature(
                    vote_auth.signature,
                    vote_auth.verifying_key,
                    Dst::Arbitrary,
                    VOTE_NO_MSG.to_owned(),
                )
                .await?
                && let Some(weight) = vote_weights.remove(&voter_addr)
            {
                total_no += weight.0;
            }
        }
        (total_yes, total_no)
    };
    anyhow::ensure!(
        total_yes > 0,
        "Expected voter_0 YES vote weight > 0, got {total_yes}"
    );
    anyhow::ensure!(
        total_no > 0,
        "Expected voter_1 NO vote weight > 0, got {total_no}"
    );

    let issuer_height =
        truthcoin_nodes.issuer.rpc_client.getblockcount().await?;
    for voter in voters.iter() {
        let mut synced = false;
        for _ in 0..20 {
            let height = voter.rpc_client.getblockcount().await?;
            if height >= issuer_height {
                synced = true;
                break;
            }
            sleep(std::time::Duration::from_millis(500)).await;
        }
        anyhow::ensure!(
            synced,
            "voter failed to sync to issuer height {issuer_height}"
        );
    }

    tracing::info!("✓ Phase 1: Votecoin distribution and voting verified");

    // Increased 10x to match 10x increase in market liquidity (INITIAL_LIQUIDITY/BETA)
    const VOTER_DEPOSIT_AMOUNT: bitcoin::Amount =
        bitcoin::Amount::from_sat(50_000_000);
    const VOTER_DEPOSIT_FEE: bitcoin::Amount =
        bitcoin::Amount::from_sat(500_000);

    let voter_0_deposit_address =
        truthcoin_nodes.voter_0.get_deposit_address().await?;
    deposit(
        &mut enforcer_post_setup,
        &mut truthcoin_nodes.voter_0,
        &voter_0_deposit_address,
        VOTER_DEPOSIT_AMOUNT,
        VOTER_DEPOSIT_FEE,
    )
    .await?;
    sleep(std::time::Duration::from_secs(1)).await;

    let voter_1_deposit_address =
        truthcoin_nodes.voter_1.get_deposit_address().await?;
    deposit(
        &mut enforcer_post_setup,
        &mut truthcoin_nodes.voter_1,
        &voter_1_deposit_address,
        VOTER_DEPOSIT_AMOUNT,
        VOTER_DEPOSIT_FEE,
    )
    .await?;
    sleep(std::time::Duration::from_secs(1)).await;

    // Extra deposit for voter_1 to ensure they have funds for voting after trading
    let voter_1_deposit_address_2 =
        truthcoin_nodes.voter_1.get_deposit_address().await?;
    deposit(
        &mut enforcer_post_setup,
        &mut truthcoin_nodes.voter_1,
        &voter_1_deposit_address_2,
        VOTER_DEPOSIT_AMOUNT,
        VOTER_DEPOSIT_FEE,
    )
    .await?;
    sleep(std::time::Duration::from_secs(1)).await;

    let voter_2_deposit_address =
        truthcoin_nodes.voter_2.get_deposit_address().await?;
    deposit(
        &mut enforcer_post_setup,
        &mut truthcoin_nodes.voter_2,
        &voter_2_deposit_address,
        VOTER_DEPOSIT_AMOUNT,
        VOTER_DEPOSIT_FEE,
    )
    .await?;
    sleep(std::time::Duration::from_secs(1)).await;

    let voter_3_deposit_address =
        truthcoin_nodes.voter_3.get_deposit_address().await?;
    deposit(
        &mut enforcer_post_setup,
        &mut truthcoin_nodes.voter_3,
        &voter_3_deposit_address,
        VOTER_DEPOSIT_AMOUNT,
        VOTER_DEPOSIT_FEE,
    )
    .await?;
    sleep(std::time::Duration::from_secs(1)).await;

    for voter in [
        &truthcoin_nodes.voter_0,
        &truthcoin_nodes.voter_1,
        &truthcoin_nodes.voter_2,
        &truthcoin_nodes.voter_3,
    ] {
        let balance = voter.rpc_client.balance().await?;
        anyhow::ensure!(balance.total > bitcoin::Amount::ZERO);
    }

    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(1)).await;

    // Reprice baseline. With --decision-config-testing 10, BLOCKS_PER_PERIOD=10
    // and REPRICE_INTERVAL=2, so a period sees 5 reprice events: heights 2/4/6/8
    // (mid-period) plus the transition at height 10 (forced reprice on surviving
    // periods, completing MID_PERIOD_REPRICES=5). With zero sales in this period,
    // each reprice halves p_period; after the 4th mid-period reprice it sits at
    // p_floor=GENESIS_P_PERIOD_SATS/16=625 and stays there until claims push
    // it up. By this point the chain has advanced past height 8 (Phase 1
    // votecoin distribution + four deposits each BMM sidechain blocks), so we
    // expect period 3 to be at floor. We assert invariants that hold regardless:
    //   - p_floor == GENESIS_P_PERIOD_SATS/16 (proves seeding source)
    //   - claimed == 0 (no claims yet in this period)
    //   - tier_prices derives correctly from p_period
    //   - p_period is between p_floor and GENESIS_P_PERIOD_SATS
    let pricing_pre_phase2 = truthcoin_nodes
        .issuer
        .rpc_client
        .decision_listing_fee(3)
        .await?;
    anyhow::ensure!(
        pricing_pre_phase2.p_floor == 625,
        "Expected p_floor=625 (GENESIS_P_PERIOD_SATS/16), got {}",
        pricing_pre_phase2.p_floor
    );
    anyhow::ensure!(
        pricing_pre_phase2.claimed == 0,
        "Expected claimed=0 before phase 2 claims, got {}",
        pricing_pre_phase2.claimed
    );
    anyhow::ensure!(
        pricing_pre_phase2.p_period >= pricing_pre_phase2.p_floor
            && pricing_pre_phase2.p_period <= 10_000,
        "p_period {} outside [floor={}, genesis=10_000]",
        pricing_pre_phase2.p_period,
        pricing_pre_phase2.p_floor
    );
    let p = pricing_pre_phase2.p_period;
    anyhow::ensure!(
        pricing_pre_phase2.tier_prices
            == [p / 4, p / 2, p, p.saturating_mul(2), p.saturating_mul(4)],
        "tier_prices {:?} don't derive from p_period={}",
        pricing_pre_phase2.tier_prices,
        p
    );
    tracing::info!(
        "✓ Reprice baseline: period 3 at p_period={}, p_floor={}, claimed=0",
        pricing_pre_phase2.p_period,
        pricing_pre_phase2.p_floor
    );

    let decision_claims = [
        (voter_addr_0, 0, "Will Bitcoin reach $100k in 2025?"),
        (
            voter_addr_1,
            1,
            "Will the temperature in Florida be below 60 degrees?",
        ),
        (voter_addr_2, 2, "Will there be 1M BTC addresses by 2026?"),
        (voter_addr_3, 3, "Will BIP 444 activate"),
    ];

    // All four claims go through the issuer's node (single mempool). With
    // auto-pick the slot picker reads only the local mempool; in a star
    // topology where voters peer with the issuer but not each other,
    // parallel claims from different voter nodes can't see each other's
    // pending txs and auto-pick the same slot. Routing through the issuer
    // gives every claim a coherent view of pending state in one mempool, so
    // all four land in distinct slots in a single block. The market_maker
    // for each decision becomes the issuer's address; the test counts fee
    // UTXOs per market_id, not per owner, so this is invariant-preserving.
    let mut listing_fees_paid = 0;
    for (_voter_addr, _decision_index, header) in &decision_claims {
        listing_fees_paid += truthcoin_nodes
            .issuer
            .rpc_client
            .decision_claim(DecisionClaimRequest {
                decision_type: "binary".to_string(),
                decisions: vec![DecisionClaimItem {
                    period_index: 3,
                    header: header.to_string(),
                    description: None,
                    option_0_label: None,
                    option_1_label: None,
                    option_labels: None,
                    tags: None,
                }],
                min: None,
                max: None,
                increment: None,
                fee_rate: None,
                max_listing_fee_sats: None,
            })
            .await?
            .listing_fee_paid_sats;
    }

    sleep(std::time::Duration::from_millis(500)).await;

    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;

    sleep(std::time::Duration::from_secs(2)).await;

    // Reprice observation after phase 2 claims confirm. Per the sequencing
    // fix, the block that includes the claims runs the tx loop first, then
    // process_block_pricing — so any reprice that fires in this block sees
    // the 4 sales. We assert the observable path fired (claimed counted,
    // p_period within bounds) rather than reproducing the reprice formula.
    let listing_pool = listing_pool_sats(&truthcoin_nodes.issuer, 3).await?;
    anyhow::ensure!(
        listing_pool == listing_fees_paid,
        "Listing pool of period 3 holds {listing_pool} sats, but its claims \
         paid {listing_fees_paid}"
    );

    let pricing_post_phase2 = truthcoin_nodes
        .issuer
        .rpc_client
        .decision_listing_fee(3)
        .await?;
    anyhow::ensure!(
        pricing_post_phase2.claimed == 4,
        "Expected 4 claimed after phase 2, got {}",
        pricing_post_phase2.claimed
    );
    anyhow::ensure!(
        pricing_post_phase2.p_period <= pricing_pre_phase2.p_period,
        "p_period unexpectedly increased: pre={} post={}",
        pricing_pre_phase2.p_period,
        pricing_post_phase2.p_period
    );
    anyhow::ensure!(
        pricing_post_phase2.p_period >= pricing_pre_phase2.p_floor,
        "p_period {} fell below floor {}",
        pricing_post_phase2.p_period,
        pricing_pre_phase2.p_floor
    );
    tracing::info!(
        "✓ Reprice after phase 2: claimed={}, p_period={} (pre={})",
        pricing_post_phase2.claimed,
        pricing_post_phase2.p_period,
        pricing_pre_phase2.p_period
    );

    let issuer_height =
        truthcoin_nodes.issuer.rpc_client.getblockcount().await?;
    for voter in [
        &truthcoin_nodes.voter_0,
        &truthcoin_nodes.voter_1,
        &truthcoin_nodes.voter_2,
        &truthcoin_nodes.voter_3,
    ]
    .iter()
    {
        let mut block_received = false;
        for _ in 0..20 {
            let voter_height = voter.rpc_client.getblockcount().await?;
            if voter_height >= issuer_height {
                block_received = true;
                break;
            }
            sleep(std::time::Duration::from_millis(500)).await;
        }
        anyhow::ensure!(block_received);
    }

    // Manual wallet refresh for multi-node test environment (8 nodes on one machine)
    truthcoin_nodes.refresh_all_wallets().await?;

    let wallet_utxos = truthcoin_nodes
        .voter_0
        .rpc_client
        .get_wallet_utxos()
        .await?;
    let chain_utxos = truthcoin_nodes.voter_0.rpc_client.list_utxos().await?;
    let voter_0_addresses: Vec<_> =
        wallet_utxos.iter().map(|u| u.output.address).collect();
    let voter_0_chain_bitcoin_utxos: Vec<_> = chain_utxos
        .iter()
        .filter(|utxo| {
            matches!(utxo.output.content, OutputContent::Value(_))
                && voter_0_addresses.contains(&utxo.output.address)
        })
        .collect();

    anyhow::ensure!(!voter_0_chain_bitcoin_utxos.is_empty());

    let claimed_decisions = truthcoin_nodes
        .issuer
        .rpc_client
        .decision_list(Some(DecisionFilter {
            period: Some(3),
            status: Some(DecisionState::Claimed),
        }))
        .await?;

    anyhow::ensure!(claimed_decisions.len() == 4);

    tracing::info!("✓ Phase 2: Claimed 4 decisions");
    for entry in claimed_decisions.iter() {
        let header = entry
            .decision
            .as_ref()
            .map(|d| d.header.as_str())
            .unwrap_or("Unknown");
        tracing::info!("  - {}", header);
    }

    let market_decision_ids: Vec<String> = claimed_decisions
        .iter()
        .map(|entry| entry.decision_id_hex.clone())
        .collect();
    let market_configs = [
        (
            &truthcoin_nodes.voter_0,
            0,
            "Will Bitcoin reach $100k in 2025?",
            "Binary market tracking BTC price prediction",
        ),
        (
            &truthcoin_nodes.voter_1,
            1,
            "Will the temperature in Florida be below 60 degrees?",
            "Weather prediction market for Florida temperature",
        ),
        (
            &truthcoin_nodes.voter_2,
            2,
            "Will there be 1M BTC addresses by 2026?",
            "Tracking Bitcoin adoption milestone",
        ),
        (
            &truthcoin_nodes.voter_3,
            3,
            "Will BIP 444 activate",
            "Prediction market for BIP 444 activation",
        ),
    ];

    // Create markets via v2 with Existing dimension referencing each
    // Phase 2 decision. Same-period decisions are still in Claimed state
    // (no period boundary has crossed since Phase 2), so Existing resolves.
    for (idx, (voter_node, decision_idx, title, description)) in
        market_configs.iter().enumerate()
    {
        let decision_id = market_decision_ids[*decision_idx].clone();

        let (beta, initial_liquidity) = match idx {
            0 => (None, Some(expected_costs::INITIAL_LIQUIDITY)),
            1 => (Some(expected_costs::BETA), None),
            2 => (None, Some(expected_costs::INITIAL_LIQUIDITY * 2)),
            _ => (Some(expected_costs::BETA), None),
        };

        let request = MarketCreateRequest {
            title: title.to_string(),
            description: description.to_string(),
            dimensions: vec![DimensionInput::Existing { id: decision_id }],
            beta,
            trading_fee: Some(0.005),
            step_fee_sats: Some(expected::STEP_FEE_SATS),
            initial_liquidity,
            tx_pow_hash_selector: None,
            tx_pow_ordering: None,
            tx_pow_difficulty: None,
            fee_rate: Some(2),
            max_listing_fee_sats: None,
        };

        voter_node.rpc_client.market_create(request).await?;
    }

    sleep(std::time::Duration::from_millis(500)).await;

    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;

    sleep(std::time::Duration::from_secs(2)).await;

    let markets = truthcoin_nodes.issuer.rpc_client.market_list().await?;
    anyhow::ensure!(markets.len() == 4);

    for market in &markets {
        anyhow::ensure!(market.state == MarketStatus::Trading);
        anyhow::ensure!(market.outcome_count == 2 || market.outcome_count == 3);
    }

    tracing::info!("✓ Phase 3: Created 4 binary markets");
    for market in markets.iter() {
        tracing::info!("  - {}", market.title);
    }

    let market_ids: Vec<String> =
        markets.iter().map(|m| m.market_id.clone()).collect();

    // Verify LMSR invariants for initial market state
    for market_id in &market_ids {
        let market_data = truthcoin_nodes
            .issuer
            .rpc_client
            .market_get(market_id.clone())
            .await?
            .ok_or_else(|| anyhow::anyhow!("Market not found: {market_id}"))?;

        let price_sum: f64 = market_data.outcomes.iter().map(|o| o.price).sum();
        anyhow::ensure!(
            (price_sum - 1.0).abs() < expected::PRICE_SUM_TOLERANCE,
            "LMSR invariant violated: prices sum to {price_sum} (expected 1.0) for market {market_id}"
        );

        if market_data.outcomes.len() == 2 {
            for outcome in &market_data.outcomes {
                anyhow::ensure!(
                    (outcome.price - 0.5).abs() < 0.01,
                    "Initial binary market price should be 0.5, got {} for outcome {}",
                    outcome.price,
                    outcome.label
                );
            }
        }
    }

    // Verify each market has a treasury UTXO after creation
    let all_utxos = truthcoin_nodes.issuer.rpc_client.list_utxos().await?;
    let initial_market_utxos =
        utxo_verification::get_market_treasury_utxos(&all_utxos);

    anyhow::ensure!(
        initial_market_utxos.len() == 4,
        "Expected 4 market treasury UTXOs after creation, found {}",
        initial_market_utxos.len()
    );

    for market_id in &market_ids {
        anyhow::ensure!(
            initial_market_utxos.contains_key(market_id),
            "Market {market_id} should have a treasury UTXO after creation"
        );
    }

    truthcoin_nodes.refresh_all_wallets().await?;
    sleep(std::time::Duration::from_secs(1)).await;

    let pre_trade_tip = truthcoin_nodes
        .issuer
        .rpc_client
        .get_best_sidechain_block_hash()
        .await?
        .expect("Issuer should have a tip before trading starts");
    let pre_trade_tip_hex = const_hex::encode(pre_trade_tip.0);

    for (i, market_id) in market_ids.iter().enumerate() {
        let voter = match i {
            0 => &truthcoin_nodes.voter_0,
            1 => &truthcoin_nodes.voter_1,
            2 => &truthcoin_nodes.voter_2,
            3 => &truthcoin_nodes.voter_3,
            _ => unreachable!(),
        };

        // Expected cost: ~25440 sats (25313 base + 127 fee)
        // With 10x higher beta, slippage is much lower so this max_cost has plenty of room
        voter
            .rpc_client
            .market_buy(MarketBuyRequest {
                market_id: market_id.clone(),
                outcome_index: 0,
                shares_amount: 50000,
                max_cost: Some(10_000_000), // Large buffer to avoid slippage failures
                dry_run: None,
            })
            .await?;
    }
    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(1)).await;

    truthcoin_nodes.refresh_all_wallets().await?;
    sleep(std::time::Duration::from_millis(500)).await;

    truthcoin_nodes.voter_1.rpc_client.refresh_wallet().await?;
    sleep(std::time::Duration::from_millis(500)).await;

    // Market 0, trade 2: buy 50000 @ outcome 1 (~24812 sats)
    truthcoin_nodes
        .voter_1
        .rpc_client
        .market_buy(MarketBuyRequest {
            market_id: market_ids[0].clone(),
            outcome_index: 1,
            shares_amount: 50000,
            max_cost: Some(10_000_000), // Large buffer to avoid slippage failures
            dry_run: None,
        })
        .await?;
    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(1)).await;

    truthcoin_nodes.refresh_all_wallets().await?;
    sleep(std::time::Duration::from_millis(500)).await;

    truthcoin_nodes.voter_2.rpc_client.refresh_wallet().await?;
    sleep(std::time::Duration::from_millis(500)).await;

    // Market 1, trade 2: buy 500000 @ outcome 0 (~288469 sats)
    truthcoin_nodes
        .voter_2
        .rpc_client
        .market_buy(MarketBuyRequest {
            market_id: market_ids[1].clone(),
            outcome_index: 0,
            shares_amount: 500000,
            max_cost: Some(10_000_000), // Large buffer to avoid slippage failures
            dry_run: None,
        })
        .await?;
    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(1)).await;

    truthcoin_nodes.refresh_all_wallets().await?;
    sleep(std::time::Duration::from_millis(500)).await;

    let voter_2_deposit_address =
        truthcoin_nodes.voter_2.get_deposit_address().await?;
    deposit(
        &mut enforcer_post_setup,
        &mut truthcoin_nodes.voter_2,
        &voter_2_deposit_address,
        VOTER_DEPOSIT_AMOUNT,
        VOTER_DEPOSIT_FEE,
    )
    .await?;
    sleep(std::time::Duration::from_millis(500)).await;

    let voter_3_deposit_address =
        truthcoin_nodes.voter_3.get_deposit_address().await?;
    deposit(
        &mut enforcer_post_setup,
        &mut truthcoin_nodes.voter_3,
        &voter_3_deposit_address,
        VOTER_DEPOSIT_AMOUNT,
        VOTER_DEPOSIT_FEE,
    )
    .await?;
    sleep(std::time::Duration::from_millis(500)).await;

    let voter_4_deposit_address =
        truthcoin_nodes.voter_4.get_deposit_address().await?;
    deposit(
        &mut enforcer_post_setup,
        &mut truthcoin_nodes.voter_4,
        &voter_4_deposit_address,
        VOTER_DEPOSIT_AMOUNT,
        VOTER_DEPOSIT_FEE,
    )
    .await?;
    sleep(std::time::Duration::from_millis(500)).await;

    let voter_5_deposit_address =
        truthcoin_nodes.voter_5.get_deposit_address().await?;
    deposit(
        &mut enforcer_post_setup,
        &mut truthcoin_nodes.voter_5,
        &voter_5_deposit_address,
        VOTER_DEPOSIT_AMOUNT,
        VOTER_DEPOSIT_FEE,
    )
    .await?;
    sleep(std::time::Duration::from_millis(500)).await;

    let voter_6_deposit_address =
        truthcoin_nodes.voter_6.get_deposit_address().await?;
    deposit(
        &mut enforcer_post_setup,
        &mut truthcoin_nodes.voter_6,
        &voter_6_deposit_address,
        VOTER_DEPOSIT_AMOUNT,
        VOTER_DEPOSIT_FEE,
    )
    .await?;
    sleep(std::time::Duration::from_secs(1)).await;

    truthcoin_nodes.voter_3.rpc_client.refresh_wallet().await?;
    sleep(std::time::Duration::from_millis(500)).await;

    // Market 2 batched trades: buy 20000 @ outcome 0 (~10352), then 20000 @ outcome 1 (~9750)
    for outcome in [0, 1] {
        truthcoin_nodes
            .voter_3
            .rpc_client
            .market_buy(MarketBuyRequest {
                market_id: market_ids[2].clone(),
                outcome_index: outcome,
                shares_amount: 20000,
                max_cost: Some(10_000_000), // Large buffer to avoid slippage failures
                dry_run: None,
            })
            .await?;
    }
    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(1)).await;

    truthcoin_nodes.refresh_all_wallets().await?;
    sleep(std::time::Duration::from_millis(500)).await;

    let voter_0_deposit_address =
        truthcoin_nodes.voter_0.get_deposit_address().await?;
    deposit(
        &mut enforcer_post_setup,
        &mut truthcoin_nodes.voter_0,
        &voter_0_deposit_address,
        VOTER_DEPOSIT_AMOUNT,
        VOTER_DEPOSIT_FEE,
    )
    .await?;
    sleep(std::time::Duration::from_secs(1)).await;

    truthcoin_nodes.voter_3.rpc_client.refresh_wallet().await?;
    sleep(std::time::Duration::from_millis(500)).await;

    // Market 1, trade 3: buy 200000 @ outcome 0 (~132036 sats)
    truthcoin_nodes
        .voter_3
        .rpc_client
        .market_buy(MarketBuyRequest {
            market_id: market_ids[1].clone(),
            outcome_index: 0,
            shares_amount: 200000,
            max_cost: Some(10_000_000), // Large buffer to avoid slippage failures
            dry_run: None,
        })
        .await?;
    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(1)).await;

    truthcoin_nodes.refresh_all_wallets().await?;
    sleep(std::time::Duration::from_millis(500)).await;

    truthcoin_nodes.voter_0.rpc_client.refresh_wallet().await?;
    sleep(std::time::Duration::from_millis(500)).await;

    // Market 1, trade 4: buy 150000 @ outcome 1 (~50871 sats)
    truthcoin_nodes
        .voter_0
        .rpc_client
        .market_buy(MarketBuyRequest {
            market_id: market_ids[1].clone(),
            outcome_index: 1,
            shares_amount: 150000,
            max_cost: Some(10_000_000), // Large buffer to avoid slippage failures
            dry_run: None,
        })
        .await?;
    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(1)).await;

    truthcoin_nodes.refresh_all_wallets().await?;
    sleep(std::time::Duration::from_millis(500)).await;

    truthcoin_nodes.refresh_all_wallets().await?;
    sleep(std::time::Duration::from_millis(500)).await;

    // Market 3 batched trades:
    // Trade 2: buy 100000 @ outcome 0 (~52761 sats) - voter_0
    // Trade 3: buy 100000 @ outcome 1 (~47741 sats) - voter_1
    // These are batched in the same block - costs are pre-calculated accounting for state changes
    truthcoin_nodes
        .voter_0
        .rpc_client
        .market_buy(MarketBuyRequest {
            market_id: market_ids[3].clone(),
            outcome_index: 0,
            shares_amount: 100000,
            max_cost: Some(10_000_000), // Large buffer to avoid slippage failures
            dry_run: None,
        })
        .await?;

    truthcoin_nodes
        .voter_1
        .rpc_client
        .market_buy(MarketBuyRequest {
            market_id: market_ids[3].clone(),
            outcome_index: 1,
            shares_amount: 100000,
            max_cost: Some(10_000_000), // Large buffer to avoid slippage failures
            dry_run: None,
        })
        .await?;
    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(1)).await;

    truthcoin_nodes.refresh_all_wallets().await?;
    sleep(std::time::Duration::from_millis(500)).await;

    let final_height =
        truthcoin_nodes.issuer.rpc_client.getblockcount().await?;
    for voter in [
        &truthcoin_nodes.voter_0,
        &truthcoin_nodes.voter_1,
        &truthcoin_nodes.voter_2,
        &truthcoin_nodes.voter_3,
        &truthcoin_nodes.voter_4,
        &truthcoin_nodes.voter_5,
        &truthcoin_nodes.voter_6,
    ] {
        let voter_height = voter.rpc_client.getblockcount().await?;
        anyhow::ensure!(voter_height == final_height);
    }

    let final_markets = truthcoin_nodes.issuer.rpc_client.market_list().await?;
    anyhow::ensure!(final_markets.len() == 4);

    for market in &final_markets {
        let market_detail = truthcoin_nodes
            .issuer
            .rpc_client
            .market_get(market.market_id.clone())
            .await?;
        if let Some(market_data) = market_detail {
            anyhow::ensure!(market_data.treasury_sats > 0);
        } else {
            anyhow::bail!("Market not found");
        }
    }

    // Verify LMSR invariants still hold after all trades
    for market_id in &market_ids {
        let market_data = truthcoin_nodes
            .issuer
            .rpc_client
            .market_get(market_id.clone())
            .await?
            .ok_or_else(|| anyhow::anyhow!("Market not found: {market_id}"))?;

        let price_sum: f64 = market_data.outcomes.iter().map(|o| o.price).sum();
        anyhow::ensure!(
            (price_sum - 1.0).abs() < expected::PRICE_SUM_TOLERANCE,
            "LMSR invariant violated after trading: prices sum to {price_sum} for market {market_id}"
        );

        for outcome in &market_data.outcomes {
            anyhow::ensure!(
                outcome.price > 0.0 && outcome.price < 1.0,
                "LMSR price out of bounds: {} for outcome {} in market {}",
                outcome.price,
                outcome.label,
                market_id
            );
        }

        anyhow::ensure!(
            market_data.treasury_sats > 0,
            "Market treasury should be positive after trades: {market_id}"
        );
    }

    tracing::info!("✓ Phase 4: Completed 7 blocks of trading");

    // Verify UTXOs were consumed and recreated during trades
    let post_trade_utxos =
        truthcoin_nodes.issuer.rpc_client.list_utxos().await?;
    let post_trade_market_utxos =
        utxo_verification::get_market_treasury_utxos(&post_trade_utxos);
    let post_trade_fee_utxos =
        utxo_verification::get_market_author_fee_utxos(&post_trade_utxos);

    anyhow::ensure!(
        post_trade_market_utxos.len() == 4,
        "Expected 4 market treasury UTXOs after trades, found {}",
        post_trade_market_utxos.len()
    );

    for market_id in &market_ids {
        anyhow::ensure!(
            post_trade_market_utxos.contains_key(market_id),
            "Market {market_id} should have a treasury UTXO after trades"
        );

        let (new_outpoint, new_amount) = &post_trade_market_utxos[market_id];
        let (old_outpoint, old_amount) = &initial_market_utxos[market_id];

        anyhow::ensure!(
            new_outpoint != old_outpoint,
            "Market {market_id} treasury OutPoint should change after trades"
        );

        anyhow::ensure!(
            new_amount >= old_amount,
            "Market {market_id} treasury should not decrease: {old_amount} -> {new_amount}"
        );

        if let Some((_fee_outpoint, fee_amount)) =
            post_trade_fee_utxos.get(market_id)
        {
            anyhow::ensure!(
                *fee_amount > 0,
                "Market {market_id} author fee should be > 0 after trades"
            );
        }
    }

    // A holder sends shares to another wallet in the next block, and the
    // market keeps its step fee
    const SENT_SHARES: u64 = 1_000;
    let send_market = &market_ids[0];
    let mut share_sender = None;
    for address in truthcoin_nodes
        .voter_0
        .rpc_client
        .get_wallet_addresses()
        .await?
    {
        let held =
            market_holdings(&truthcoin_nodes.issuer, address, send_market)
                .await?
                .get(&0)
                .copied()
                .unwrap_or(0);
        if held > 0 {
            share_sender = Some((address, held));
            break;
        }
    }
    let (share_sender, shares_held) = share_sender
        .ok_or_else(|| anyhow::anyhow!("voter 0 holds no shares to send"))?;
    let share_dest =
        truthcoin_nodes.voter_4.rpc_client.get_new_address().await?;
    let send_shares = |shares| {
        truthcoin_nodes.voter_0.rpc_client.market_send_shares(
            MarketSendSharesRequest {
                market_id: send_market.clone(),
                outcome_index: 0,
                shares,
                sender: share_sender,
                dest: share_dest,
                fee_rate: None,
            },
        )
    };
    assert!(send_shares(shares_held as u64 + 1).await.is_err());
    send_shares(SENT_SHARES).await?;

    // In that block the issuer also funds five channels with the same
    // holder, who signs once as the actor for each to put shares in. One is
    // traded in and closed together; one is posted and replaced; one is
    // punished for a stale post; one carries an unsigned proposal; one stays
    // open until its market settles. The wallets' watchers send the
    // answers; the test sends none of them.
    const CHANNEL_SHARES: u64 = 1_000;
    const CHANNEL_SATS: [u64; 2] = [2_000, 13_000];
    const CHANNEL_TRADES: u64 = 3;
    const TRADE_SHARES: u64 = 100;
    const TRADE_SATS: u64 = 300;
    anyhow::ensure!(shares_held as u64 >= SENT_SHARES + 5 * CHANNEL_SHARES);
    let send_market_data = truthcoin_nodes
        .issuer
        .rpc_client
        .market_get(send_market.clone())
        .await?
        .ok_or_else(|| anyhow::anyhow!("Market not found"))?;
    let step_fee_sats = send_market_data.step_fee_sats;
    anyhow::ensure!(step_fee_sats == expected::STEP_FEE_SATS);
    let channel_balances = |hub_sats, customer_sats, customer_shares| {
        let shares = |held| {
            let mut shares = vec![0; send_market_data.outcomes.len()];
            shares[0] = held;
            shares
        };
        [
            ChannelBalance {
                sats: hub_sats,
                shares: shares(CHANNEL_SHARES - customer_shares),
            },
            ChannelBalance {
                sats: customer_sats,
                shares: shares(customer_shares),
            },
        ]
    };
    let channel_opening =
        || channel_balances(CHANNEL_SATS[0], CHANNEL_SATS[1], 0);
    // After `number / 2` trades, with the customer bearing the step fees
    let channel_state = |channel_id, number: u64, r#type| {
        let trades = number / 2;
        ChannelState {
            channel_id,
            number,
            r#type,
            balances: channel_balances(
                CHANNEL_SATS[0] + TRADE_SATS * trades,
                CHANNEL_SATS[1]
                    - TRADE_SATS * trades
                    - step_fee_sats * (number - 1),
                TRADE_SHARES * trades,
            ),
        }
    };

    // The hub signs only for the balance it agreed to, and an opening is
    // sent only for the channel it was built for
    let mut channels = Vec::new();
    let traded_customer =
        truthcoin_nodes.issuer.rpc_client.get_new_address().await?;
    let built = truthcoin_nodes
        .issuer
        .rpc_client
        .channel_open(ChannelOpenRequest {
            market_id: send_market.clone(),
            parties: [share_sender, traded_customer],
            opening: channel_opening(),
            window: 6,
            fee_rate: None,
        })
        .await?;
    anyhow::ensure!(built.txid.is_none());
    let [hub_opening, customer_opening] = channel_opening();
    assert!(
        truthcoin_nodes
            .voter_0
            .rpc_client
            .channel_sign_actor(
                built.transaction.clone(),
                share_sender,
                customer_opening,
            )
            .await
            .is_err()
    );
    let actor_proof = truthcoin_nodes
        .voter_0
        .rpc_client
        .channel_sign_actor(built.transaction, share_sender, hub_opening)
        .await?;
    assert!(
        truthcoin_nodes
            .issuer
            .rpc_client
            .channel_send_open(ChannelId([0; 20]), actor_proof.clone())
            .await
            .is_err()
    );
    truthcoin_nodes
        .issuer
        .rpc_client
        .channel_send_open(built.channel_id, actor_proof)
        .await?;
    channels.push((built.channel_id, traded_customer));
    for _ in 0..4 {
        let customer =
            truthcoin_nodes.issuer.rpc_client.get_new_address().await?;
        let channel_id = open_channel(
            &truthcoin_nodes.issuer,
            &truthcoin_nodes.voter_0,
            send_market,
            [share_sender, customer],
            channel_opening(),
        )
        .await?;
        channels.push((channel_id, customer));
    }
    let [
        (traded_id, traded_customer),
        (replaced_id, replaced_customer),
        (stale_id, stale_customer),
        (proposal_id, proposal_customer),
        (settling_id, settling_customer),
    ] = channels[..]
    else {
        anyhow::bail!("expected five channels");
    };
    // A close or a punish spends confirmed coins only, so the issuer splits
    // off a coin for each one it sends in a block
    let mut issuer_coins = std::collections::BTreeMap::new();
    for _ in 0..6 {
        let address =
            truthcoin_nodes.issuer.rpc_client.get_new_address().await?;
        issuer_coins.insert(address, 50_000);
    }
    truthcoin_nodes
        .issuer
        .rpc_client
        .create_transfer_many(
            truthcoin_dc::types::wallet::TransferDests(issuer_coins),
            None,
        )
        .await?;

    const OFFER_AMOUNT: Votecoin = Votecoin(10_000);
    const OFFER_PRICE_SATS: u64 = 100_000;
    for (round, (seller, seller_addr, buyer, buyer_addr)) in [
        (
            &truthcoin_nodes.voter_0,
            voter_addr_0,
            &truthcoin_nodes.voter_1,
            voter_addr_1,
        ),
        (
            &truthcoin_nodes.voter_1,
            voter_addr_1,
            &truthcoin_nodes.voter_0,
            voter_addr_0,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        if round == 1 {
            // The channels are open. Off chain, the issuer buys shares from
            // voter 0: three times in the first channel and once in each
            // other, every trade with its lock-in.
            let hub = &truthcoin_nodes.voter_0.rpc_client;
            let customer = &truthcoin_nodes.issuer.rpc_client;
            for ((channel_id, channel_customer), trades) in
                channels.iter().zip([CHANNEL_TRADES, 1, 1, 1, 1])
            {
                for trade in 1..=trades {
                    // The wallet proposes the states the test expects
                    let proposal = customer
                        .channel_propose(
                            *channel_id,
                            *channel_customer,
                            ChannelTrade {
                                outcome_index: 0,
                                shares: TRADE_SHARES as i64,
                                sats: TRADE_SATS as i64,
                                fee_payer: *channel_customer,
                            },
                        )
                        .await?;
                    let expected = |number| {
                        channel_state(
                            *channel_id,
                            number,
                            ChannelStateType::Update,
                        )
                    };
                    anyhow::ensure!(proposal.update == expected(2 * trade));
                    anyhow::ensure!(
                        proposal.lock_in == expected(2 * trade + 1)
                    );
                    trade_with_lock_in(
                        &truthcoin_nodes.voter_0,
                        &truthcoin_nodes.issuer,
                        [share_sender, *channel_customer],
                        proposal.update,
                        proposal.lock_in,
                    )
                    .await?;
                }
            }
            let last = 2 * CHANNEL_TRADES + 1;
            anyhow::ensure!(
                hub.channel_list(Some(share_sender)).await?.len() == 5
            );
            // The issuer's wallet lists its side of each channel, and
            // forgets none that is open
            let own = customer.channel_list_mine().await?;
            anyhow::ensure!(
                own.pending_opens.is_empty() && own.channels.len() == 5
            );
            anyhow::ensure!(own.channels.iter().all(|own| {
                let expected =
                    if own.channel_id == traded_id { last } else { 3 };
                own.channel.is_some()
                    && own.agreed.as_ref().map(|agreed| agreed.number)
                        == Some(expected)
            }));
            assert!(customer.channel_forget(traded_id).await.is_err());
            // A backup holds every record, and replaces none that is live
            let backup = customer.channel_export().await?;
            anyhow::ensure!(backup.len() == own.channels.len());
            assert!(customer.channel_import(backup).await.is_err());
            let traded_record = channel_record(
                &truthcoin_nodes.issuer,
                traded_id,
                traded_customer,
            )
            .await?;
            anyhow::ensure!(traded_record.highest_signed() == last);
            anyhow::ensure!(
                traded_record
                    .held
                    .iter()
                    .map(|held| held.state.number)
                    .eq([last, last - 1])
            );
            assert!(
                hub.channel_sign(
                    channel_state(
                        traded_id,
                        last + 2,
                        ChannelStateType::Update
                    ),
                    share_sender,
                )
                .await
                .is_err()
            );

            // A proposal that leaves voter 0 only the reserve: voter 0 keeps
            // it and does not sign it
            let mut proposal =
                channel_state(proposal_id, 4, ChannelStateType::Update);
            let [hub_balance, customer_balance] = &mut proposal.balances;
            customer_balance.sats += hub_balance.sats - 1_000;
            hub_balance.sats = 1_000;
            let signed_proposal =
                customer.channel_sign(proposal, proposal_customer).await?;
            anyhow::ensure!(!hub.channel_store(signed_proposal).await?);

            // The stale post: the issuer signed state 3 and posts the
            // opening. Its wallet refuses, so the transaction is built by
            // hand, before the wallet spends any coin in this block.
            let close = |channel_id, closer, state| {
                customer.channel_close(ChannelCloseRequest {
                    channel_id,
                    closer,
                    state,
                    accept: false,
                    fee_rate: None,
                })
            };
            assert!(close(stale_id, stale_customer, None).await.is_err());
            customer.refresh_wallet().await?;
            let coin = customer
                .get_wallet_utxos()
                .await?
                .into_iter()
                .filter(|utxo| {
                    matches!(utxo.outpoint, OutPoint::Regular { .. })
                        && utxo.output.content.is_value()
                })
                .max_by_key(|utxo| utxo.output.get_value())
                .ok_or_else(|| anyhow::anyhow!("the issuer holds no coin"))?;
            let stale_post = truthcoin_dc::types::Transaction {
                inputs: vec![(coin.outpoint, truthcoin_dc::types::hash(&coin))]
                    .into(),
                outputs: vec![truthcoin_dc::types::Output {
                    address: coin.output.address,
                    content: OutputContent::Value(
                        coin.output.get_value()
                            - bitcoin::Amount::from_sat(2_000),
                    ),
                }]
                .into(),
                data: Some(TxData::ChannelClose {
                    channel_id: stale_id,
                    closer: stale_customer,
                    state: None,
                }),
                ..Default::default()
            };
            customer.sign_transaction(stale_post, Some(true)).await?;

            // The first channel closes together: voter 0 signs a close of
            // the last state and the issuer puts it on chain
            let signed_close = hub
                .channel_sign(
                    channel_state(traded_id, last, ChannelStateType::Close),
                    share_sender,
                )
                .await?;
            close(traded_id, traded_customer, Some(signed_close)).await?;
            // Two honest posts, each one behind what the issuer signed. The
            // first will be replaced by voter 0's watcher, which also holds
            // state 3. The second must not be: the only higher state voter
            // 0 holds there is the proposal it never signed.
            for (channel_id, party, number) in [
                (replaced_id, replaced_customer, 2),
                (proposal_id, proposal_customer, 3),
            ] {
                let held =
                    channel_record(&truthcoin_nodes.issuer, channel_id, party)
                        .await?
                        .held
                        .into_iter()
                        .find(|held| held.state.number == number)
                        .ok_or_else(|| anyhow::anyhow!("state is not held"))?;
                close(channel_id, party, Some(held)).await?;
            }
        }
        let seller_votecoin_before =
            seller.rpc_client.votecoin_balance(seller_addr).await?;
        let buyer_votecoin_before =
            buyer.rpc_client.votecoin_balance(buyer_addr).await?;
        let offer_id = seller
            .rpc_client
            .create_offer(
                OFFER_AMOUNT,
                OFFER_PRICE_SATS,
                Some(seller_addr),
                None,
            )
            .await?;
        let mut on_buyer_board = false;
        for _ in 0..20 {
            if buyer
                .rpc_client
                .list_offers()
                .await?
                .iter()
                .any(|offer| offer.offer_id == offer_id)
            {
                on_buyer_board = true;
                break;
            }
            sleep(std::time::Duration::from_millis(500)).await;
        }
        anyhow::ensure!(
            on_buyer_board,
            "offer {offer_id} did not reach the buyer"
        );
        let take_txid = buyer
            .rpc_client
            .take_offer(offer_id, None, Some(buyer_addr))
            .await?;
        sleep(std::time::Duration::from_secs(1)).await;
        truthcoin_nodes
            .issuer
            .bmm_single(&mut enforcer_post_setup)
            .await?;
        truthcoin_nodes.sync_to_issuer_tip(seller).await?;
        truthcoin_nodes.sync_to_issuer_tip(buyer).await?;
        seller.rpc_client.refresh_wallet().await?;

        anyhow::ensure!(
            seller.rpc_client.votecoin_balance(seller_addr).await?
                == Votecoin(seller_votecoin_before.0 - OFFER_AMOUNT.0)
        );
        anyhow::ensure!(
            buyer.rpc_client.votecoin_balance(buyer_addr).await?
                == Votecoin(buyer_votecoin_before.0 + OFFER_AMOUNT.0)
        );
        anyhow::ensure!(
            seller
                .rpc_client
                .get_wallet_utxos()
                .await?
                .iter()
                .any(|utxo| {
                    matches!(
                        utxo.outpoint,
                        truthcoin_dc::types::OutPoint::Regular { txid, .. }
                            if txid == take_txid
                    ) && utxo.output.address == seller_addr
                        && utxo.output.get_value()
                            == bitcoin::Amount::from_sat(OFFER_PRICE_SATS)
                }),
            "the seller did not receive the price of offer {offer_id}"
        );
        for node in [seller, buyer] {
            anyhow::ensure!(
                node.rpc_client
                    .list_offers()
                    .await?
                    .iter()
                    .all(|offer| offer.offer_id != offer_id)
            );
        }
        assert!(
            buyer
                .rpc_client
                .take_offer(offer_id, None, Some(buyer_addr))
                .await
                .is_err()
        );
    }
    tracing::info!("✓ Votecoin offers taken between voters");

    anyhow::ensure!(
        outcome_shares(&truthcoin_nodes.issuer, share_sender, send_market)
            .await?
            == shares_held
                - (SENT_SHARES
                    + TRADE_SHARES * CHANNEL_TRADES
                    + 4 * CHANNEL_SHARES) as i64
    );
    anyhow::ensure!(
        outcome_shares(&truthcoin_nodes.issuer, traded_customer, send_market)
            .await?
            == (TRADE_SHARES * CHANNEL_TRADES) as i64
    );
    anyhow::ensure!(
        outcome_shares(&truthcoin_nodes.issuer, share_dest, send_market)
            .await?
            == SENT_SHARES as i64
    );
    let market_fee_sats = |utxos: &[truthcoin_dc::types::PointedOutput]| {
        utxo_verification::get_market_author_fee_utxos(utxos)
            .get(send_market)
            .map_or(0, |(_, amount)| *amount)
    };
    let utxo_sats = |utxos: &[truthcoin_dc::types::PointedOutput],
                     outpoint: OutPoint| {
        utxos
            .iter()
            .find(|utxo| utxo.outpoint == outpoint)
            .map(|utxo| utxo.output.get_value().to_sat())
    };
    let posted_fee_sats =
        market_fee_sats(&truthcoin_nodes.issuer.rpc_client.list_utxos().await?);
    anyhow::ensure!(
        posted_fee_sats
            == post_trade_fee_utxos
                .get(send_market)
                .map_or(0, |(_, amount)| *amount)
                + step_fee_sats * (1 + 2 * CHANNEL_TRADES)
    );

    // The first channel is closed, three posts are on chain, and the last
    // channel is untouched
    for (channel_id, number) in
        [(replaced_id, 2), (stale_id, 1), (proposal_id, 3)]
    {
        anyhow::ensure!(
            pending_close(&truthcoin_nodes.issuer, channel_id).await?
                == Some((number, Party::One))
        );
    }
    let open_channels = truthcoin_nodes
        .issuer
        .rpc_client
        .channel_list(Some(share_sender))
        .await?;
    anyhow::ensure!(open_channels.len() == 4);
    let settling_channel = open_channels
        .iter()
        .find(|channel| channel.channel_id == settling_id)
        .ok_or_else(|| anyhow::anyhow!("the last channel is not open"))?;
    anyhow::ensure!(settling_channel.channel.pending.is_none());
    let reserve_sats = settling_channel.channel.reserve_sats;
    // Shares cannot be sent to a channel, and a stranger cannot track one
    assert!(
        truthcoin_nodes
            .voter_0
            .rpc_client
            .market_send_shares(MarketSendSharesRequest {
                market_id: send_market.clone(),
                outcome_index: 0,
                shares: 1,
                sender: share_sender,
                dest: Address(settling_id.0),
                fee_rate: None,
            })
            .await
            .is_err()
    );
    let posted_blocks =
        truthcoin_nodes.issuer.rpc_client.getblockcount().await?;
    let posted_hub_shares =
        outcome_shares(&truthcoin_nodes.issuer, share_sender, send_market)
            .await?;

    let current_height =
        truthcoin_nodes.issuer.rpc_client.getblockcount().await?;

    let voting_period_start_height = 31u32;
    let blocks_to_mine =
        voting_period_start_height.saturating_sub(current_height);

    for _ in 0..blocks_to_mine {
        truthcoin_nodes
            .issuer
            .bmm_single(&mut enforcer_post_setup)
            .await?;
        sleep(std::time::Duration::from_millis(500)).await;
    }

    sleep(std::time::Duration::from_secs(2)).await;

    truthcoin_nodes.refresh_all_wallets().await?;
    sleep(std::time::Duration::from_secs(3)).await;

    let final_height =
        truthcoin_nodes.issuer.rpc_client.getblockcount().await?;
    anyhow::ensure!(final_height >= voting_period_start_height);

    for voter in [
        &truthcoin_nodes.voter_0,
        &truthcoin_nodes.voter_1,
        &truthcoin_nodes.voter_2,
        &truthcoin_nodes.voter_3,
        &truthcoin_nodes.voter_4,
        &truthcoin_nodes.voter_5,
        &truthcoin_nodes.voter_6,
    ]
    .iter()
    {
        let voter_height = voter.rpc_client.getblockcount().await?;
        anyhow::ensure!(voter_height == final_height);
    }

    let decisions_at_voting = truthcoin_nodes
        .issuer
        .rpc_client
        .decision_list(Some(DecisionFilter {
            period: Some(3),
            status: Some(DecisionState::Voting),
        }))
        .await?;
    anyhow::ensure!(decisions_at_voting.len() == 4);

    for entry in &decisions_at_voting {
        let decision_detail = truthcoin_nodes
            .issuer
            .rpc_client
            .decision_get(entry.decision_id_hex.clone())
            .await?;
        let is_voting = decision_detail
            .map(|s| matches!(s.content, DecisionContentInfo::Decision(_)))
            .unwrap_or(false);
        anyhow::ensure!(is_voting);
    }

    let markets_during_voting =
        truthcoin_nodes.issuer.rpc_client.market_list().await?;
    anyhow::ensure!(markets_during_voting.len() == 4);

    for market in markets_during_voting.iter() {
        anyhow::ensure!(market.state == MarketStatus::Trading);
    }

    for market in &markets_during_voting {
        let market_detail = truthcoin_nodes
            .issuer
            .rpc_client
            .market_get(market.market_id.clone())
            .await?;
        anyhow::ensure!(market_detail.is_some());
    }

    tracing::info!(
        "✓ Phase 5: Markets remain Trading while decisions are voting"
    );

    // Capture pre-settlement holdings + treasury to verify fixed-redemption
    // payouts, the creator refund, and share clearing in Phase 8.
    let settlement_address_nodes = [
        &truthcoin_nodes.issuer,
        &truthcoin_nodes.voter_0,
        &truthcoin_nodes.voter_1,
        &truthcoin_nodes.voter_2,
        &truthcoin_nodes.voter_3,
        &truthcoin_nodes.voter_4,
        &truthcoin_nodes.voter_5,
    ];
    let mut pre_settlement_positions: Vec<(String, Address, usize, i64)> =
        Vec::new();
    for market in &markets_during_voting {
        for node in settlement_address_nodes {
            let addrs = node.rpc_client.get_wallet_addresses().await?;
            for addr in &addrs {
                let holdings = truthcoin_nodes
                    .issuer
                    .rpc_client
                    .market_positions(*addr, Some(market.market_id.clone()))
                    .await?;
                for pos in &holdings.positions {
                    if pos.shares > 0 {
                        pre_settlement_positions.push((
                            market.market_id.clone(),
                            *addr,
                            pos.outcome_index,
                            pos.shares,
                        ));
                    }
                }
            }
        }
    }
    let pre_settlement_treasury = utxo_verification::get_market_treasury_utxos(
        &truthcoin_nodes.issuer.rpc_client.list_utxos().await?,
    );

    let voting_decision_ids: Vec<String> = decisions_at_voting
        .iter()
        .map(|entry| entry.decision_id_hex.clone())
        .collect();

    anyhow::ensure!(voting_decision_ids.len() == 4);

    // Whitepaper vote matrix (Figure 5, left example - 7 voters, 4 decisions)
    // Voter 1: [1.0, 0.5, 0.0, 0.0]
    // Voter 2: [1.0, 0.5, 0.0, 0.0]
    // Voter 3: [1.0, 1.0, 0.0, 0.0]  <- dissenter on D2
    // Voter 4: [1.0, 0.5, 0.0, 0.0]
    // Voter 5: [1.0, 0.5, 0.0, 0.0]
    // Voter 6: [1.0, 0.5, 0.0, 0.0]
    // Voter 7: [1.0, 0.5, 0.0, 0.0]
    let vote_matrix: Vec<Vec<f64>> = vec![
        vec![1.0, 0.5, 0.0, 0.0], // Voter 0 (1 in whitepaper)
        vec![1.0, 0.5, 0.0, 0.0], // Voter 1 (2 in whitepaper)
        vec![1.0, 1.0, 0.0, 0.0], // Voter 2 (3 in whitepaper) - dissenter
        vec![1.0, 0.5, 0.0, 0.0], // Voter 3 (4 in whitepaper)
        vec![1.0, 0.5, 0.0, 0.0], // Voter 4 (5 in whitepaper)
        vec![1.0, 0.5, 0.0, 0.0], // Voter 5 (6 in whitepaper)
        vec![1.0, 0.5, 0.0, 0.0], // Voter 6 (7 in whitepaper)
    ];

    let voters = [
        &truthcoin_nodes.voter_0,
        &truthcoin_nodes.voter_1,
        &truthcoin_nodes.voter_2,
        &truthcoin_nodes.voter_3,
        &truthcoin_nodes.voter_4,
        &truthcoin_nodes.voter_5,
        &truthcoin_nodes.voter_6,
    ];
    let voting_period_id = 4u32;
    let ballot = |votes: &[f64]| -> Vec<BallotItem> {
        votes
            .iter()
            .zip(&voting_decision_ids)
            .map(|(&vote_value, decision_id)| BallotItem {
                decision_id: decision_id.clone(),
                vote_value: Some(vote_value),
            })
            .collect()
    };
    let mut pre_ballot_balances = Vec::new();
    for voter in voters {
        pre_ballot_balances.push(voter.rpc_client.balance().await?.total);
    }
    // Voter 0's watcher answers channel posts during these blocks, which
    // moves its balance too: the fee checks below take that out exactly
    let ballot_point = BalancePoint::now(&truthcoin_nodes.issuer).await?;

    assert!(
        voters[0]
            .rpc_client
            .vote_submit(ballot(&vote_matrix[0][..3]), None, None)
            .await
            .is_err()
    );
    assert!(
        voters[0]
            .rpc_client
            .vote_submit(
                ballot(&vote_matrix[0]),
                None,
                Some(voter_addresses[1])
            )
            .await
            .is_err()
    );
    voters[2]
        .rpc_client
        .vote_submit(ballot(&vote_matrix[2]), None, None)
        .await?;
    assert!(
        voters[2]
            .rpc_client
            .vote_submit(ballot(&vote_matrix[2]), None, None)
            .await
            .is_err()
    );
    sleep(std::time::Duration::from_millis(500)).await;
    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(2)).await;
    assert!(
        voters[2]
            .rpc_client
            .vote_submit(ballot(&vote_matrix[2]), None, None)
            .await
            .is_err()
    );
    assert!(
        voters[2]
            .rpc_client
            .vote_reveal(voting_period_id, None, None)
            .await
            .is_err()
    );
    assert!(
        voters[0]
            .rpc_client
            .vote_submit(ballot(&vote_matrix[0]), Some(0), None)
            .await
            .is_err()
    );

    for (idx, (voter, votes)) in voters.iter().zip(&vote_matrix).enumerate() {
        if idx != 2 {
            voter
                .rpc_client
                .vote_submit(ballot(votes), None, None)
                .await?;
        }
    }

    sleep(std::time::Duration::from_millis(500)).await;
    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(2)).await;

    truthcoin_nodes.refresh_all_wallets().await?;
    sleep(std::time::Duration::from_secs(1)).await;

    anyhow::ensure!(
        truthcoin_nodes
            .issuer
            .rpc_client
            .vote_list(VoteFilter {
                voter: None,
                decision_id: None,
                period_id: Some(voting_period_id),
            })
            .await?
            .is_empty(),
        "sealed votes must stay hidden while the period is voting"
    );
    let issuer_voter_address = truthcoin_nodes
        .issuer
        .rpc_client
        .get_voter_address()
        .await?;
    truthcoin_nodes
        .issuer
        .rpc_client
        .create_transfer(issuer_voter_address, 100_000, None)
        .await?;
    let mut sealed_balances = Vec::new();
    for (index, (voter, pre_balance)) in
        voters.iter().zip(&pre_ballot_balances).enumerate()
    {
        let balance = voter.rpc_client.balance().await?.total;
        let from_channels = if index == 0 {
            channel_net(
                &truthcoin_nodes.issuer,
                &ballot_point,
                &voter.rpc_client.get_wallet_addresses().await?,
            )
            .await?
        } else {
            0
        };
        anyhow::ensure!(
            balance.to_sat() as i64 - from_channels
                < pre_balance.to_sat() as i64,
            "a ballot pays its fee"
        );
        sealed_balances.push(balance);
    }
    let sealed_point = BalancePoint::now(&truthcoin_nodes.issuer).await?;

    // In that block voter 0's watcher punished the stale post and replaced
    // the first honest post with state 3. It left the second alone: the
    // only higher state it holds there is the proposal it never signed.
    anyhow::ensure!(
        pending_close(&truthcoin_nodes.issuer, stale_id)
            .await?
            .is_none()
    );
    anyhow::ensure!(
        pending_close(&truthcoin_nodes.issuer, replaced_id).await?
            == Some((3, Party::Zero))
    );
    anyhow::ensure!(
        pending_close(&truthcoin_nodes.issuer, proposal_id).await?
            == Some((3, Party::One))
    );
    // No watcher accepts a post. Each side accepts the other's here, and
    // must say so, having signed state 3.
    let issuer = &truthcoin_nodes.issuer;
    let voter_0 = &truthcoin_nodes.voter_0;
    assert!(
        accept_post(issuer, replaced_id, replaced_customer, false)
            .await
            .is_err()
    );
    accept_post(issuer, replaced_id, replaced_customer, true).await?;
    assert!(
        accept_post(voter_0, proposal_id, share_sender, false)
            .await
            .is_err()
    );
    accept_post(voter_0, proposal_id, share_sender, true).await?;
    sleep(std::time::Duration::from_secs(2)).await;

    tracing::info!("✓ Phase 6: Sealed ballots committed");

    let period_id = voting_period_id;

    // Capture pre-consensus reputation BEFORE the period closes. Consensus
    // runs after the reveal window closes, so reputation must not move
    // before then.
    let mut pre_consensus_rep: HashMap<Address, Votecoin> = HashMap::new();
    for &voter_addr in &voter_addresses {
        let rep = truthcoin_nodes
            .issuer
            .rpc_client
            .votecoin_balance(voter_addr)
            .await?;
        pre_consensus_rep.insert(voter_addr, rep);
    }

    truthcoin_nodes
        .mine_until_revealing(&mut enforcer_post_setup, 3)
        .await?;
    anyhow::ensure!(
        truthcoin_nodes
            .issuer
            .rpc_client
            .decision_list(Some(DecisionFilter {
                period: Some(3),
                status: Some(DecisionState::Voting),
            }))
            .await?
            .is_empty()
    );
    anyhow::ensure!(
        truthcoin_nodes
            .issuer
            .rpc_client
            .vote_period(Some(period_id))
            .await?
            .and_then(|info| info.consensus)
            .is_none(),
        "consensus must wait for the reveal window"
    );
    for &voter_addr in &voter_addresses {
        let rep = truthcoin_nodes
            .issuer
            .rpc_client
            .votecoin_balance(voter_addr)
            .await?;
        anyhow::ensure!(rep == pre_consensus_rep[&voter_addr]);
    }
    anyhow::ensure!(
        utxo_verification::get_market_treasury_utxos(
            &truthcoin_nodes.issuer.rpc_client.list_utxos().await?,
        ) == pre_settlement_treasury,
        "payouts must wait for the reveal window"
    );
    for market in truthcoin_nodes.issuer.rpc_client.market_list().await? {
        anyhow::ensure!(market.state == MarketStatus::Trading);
    }

    // The punished and the two accepted channels have paid out, before the
    // market settles
    let watched_utxos = truthcoin_nodes.issuer.rpc_client.list_utxos().await?;
    let watched_payouts =
        channel_payouts(&truthcoin_nodes.issuer, posted_blocks).await?;
    let paid_to = |channel_id, party| {
        watched_payouts
            .get(&payout_outpoint(&channel_id, party))
            .copied()
    };
    for channel_id in [replaced_id, stale_id, proposal_id] {
        anyhow::ensure!(
            truthcoin_nodes
                .issuer
                .rpc_client
                .channel_get(channel_id)
                .await?
                .is_none(),
            "channel {channel_id} is still open"
        );
    }
    let channel_total = CHANNEL_SATS[0] + CHANNEL_SATS[1];
    anyhow::ensure!(
        paid_to(stale_id, Party::Zero) == Some(channel_total - reserve_sats)
    );
    anyhow::ensure!(paid_to(stale_id, Party::One).is_none());
    for channel_id in [replaced_id, proposal_id] {
        anyhow::ensure!(
            paid_to(channel_id, Party::Zero)
                == Some(CHANNEL_SATS[0] + TRADE_SATS)
        );
        anyhow::ensure!(
            paid_to(channel_id, Party::One)
                == Some(CHANNEL_SATS[1] - TRADE_SATS - 2 * step_fee_sats)
        );
    }
    anyhow::ensure!(
        market_fee_sats(&watched_utxos)
            == posted_fee_sats + reserve_sats + 4 * step_fee_sats
    );
    for (address, shares) in [
        (replaced_customer, TRADE_SHARES),
        (proposal_customer, TRADE_SHARES),
        (stale_customer, 0),
        (Address(settling_id.0), CHANNEL_SHARES),
    ] {
        anyhow::ensure!(
            outcome_shares(&truthcoin_nodes.issuer, address, send_market)
                .await?
                == shares as i64
        );
    }
    anyhow::ensure!(
        outcome_shares(&truthcoin_nodes.issuer, share_sender, send_market)
            .await?
            == posted_hub_shares
                + (3 * CHANNEL_SHARES - 2 * TRADE_SHARES) as i64
    );
    // The channel payouts moved shares after the settlement snapshot, and
    // the open channel holds shares like any address: take that market's
    // positions again
    pre_settlement_positions.retain(|(market_id, ..)| market_id != send_market);
    let mut send_market_holders = vec![Address(settling_id.0)];
    for node in [
        &truthcoin_nodes.issuer,
        &truthcoin_nodes.voter_0,
        &truthcoin_nodes.voter_1,
        &truthcoin_nodes.voter_2,
        &truthcoin_nodes.voter_3,
        &truthcoin_nodes.voter_4,
        &truthcoin_nodes.voter_5,
    ] {
        send_market_holders
            .extend(node.rpc_client.get_wallet_addresses().await?);
    }
    for holder in send_market_holders {
        for (outcome_index, shares) in
            market_holdings(&truthcoin_nodes.issuer, holder, send_market)
                .await?
        {
            if shares > 0 {
                pre_settlement_positions.push((
                    send_market.clone(),
                    holder,
                    outcome_index,
                    shares,
                ));
            }
        }
    }
    tracing::info!("✓ Channels replaced, accepted and punished by watchers");
    truthcoin_nodes
        .sync_to_issuer_tip(&truthcoin_nodes.voter_0)
        .await?;
    truthcoin_nodes.refresh_all_wallets().await?;
    for (sender, dest) in [
        (&truthcoin_nodes.voter_0, voter_addresses[1]),
        (&truthcoin_nodes.issuer, voter_addresses[0]),
    ] {
        let result = sender
            .rpc_client
            .transfer_votecoin(dest, Votecoin(1), None, None)
            .await;
        anyhow::ensure!(
            matches!(&result, Err(err) if err.to_string().contains("locked")),
            "expected a reputation lock, got {result:?}"
        );
    }
    truthcoin_nodes
        .sync_to_issuer_tip(&truthcoin_nodes.voter_1)
        .await?;
    assert!(
        truthcoin_nodes
            .voter_1
            .rpc_client
            .market_buy(MarketBuyRequest {
                market_id: markets_during_voting[0].market_id.clone(),
                outcome_index: 0,
                shares_amount: 1000,
                max_cost: Some(10_000_000),
                dry_run: None,
            })
            .await
            .is_err()
    );

    truthcoin_nodes.reveal_ballots(period_id).await?;
    assert!(
        voters[0]
            .rpc_client
            .vote_reveal(period_id, None, None)
            .await
            .is_err()
    );
    truthcoin_nodes.wait_for_reveals(voters.len()).await?;
    for (index, (voter, sealed_balance)) in
        voters.iter().zip(&sealed_balances).enumerate()
    {
        let balance = voter.rpc_client.balance().await?.total;
        let from_channels = if index == 0 {
            channel_net(
                &truthcoin_nodes.issuer,
                &sealed_point,
                &voter.rpc_client.get_wallet_addresses().await?,
            )
            .await?
        } else {
            0
        };
        anyhow::ensure!(
            balance.to_sat() as i64 - from_channels
                < sealed_balance.to_sat() as i64,
            "a reveal pays its fee"
        );
    }
    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(2)).await;

    tracing::info!("✓ Phase 7: Voting period closed and ballots revealed");

    // Period-transition assertion: the bulk BMM above crossed at least one
    // period boundary. Verify that the transition code paths fired by
    // checking a surviving period's last_reprice_block is recent and that
    // the chain has minted forward (a period that didn't exist before now
    // does, with sensible pricing).
    let post_phase7_height =
        truthcoin_nodes.issuer.rpc_client.getblockcount().await?;
    let post_phase7_status =
        truthcoin_nodes.issuer.rpc_client.decision_status().await?;
    let surviving_period = post_phase7_status.current_period.saturating_add(1);
    let surviving_pricing = truthcoin_nodes
        .issuer
        .rpc_client
        .decision_listing_fee(surviving_period)
        .await?;
    anyhow::ensure!(
        u64::from(surviving_pricing.last_reprice_block) + 20
            >= u64::from(post_phase7_height),
        "Surviving period {surviving_period}: last_reprice_block={} \
         far behind current height {post_phase7_height}",
        surviving_pricing.last_reprice_block
    );

    let new_period = post_phase7_status.current_period + 19;
    let new_pricing = truthcoin_nodes
        .issuer
        .rpc_client
        .decision_listing_fee(new_period)
        .await?;
    anyhow::ensure!(
        new_pricing.claimed == 0,
        "Newly seeded period {new_period} should have no claims, got {}",
        new_pricing.claimed
    );
    anyhow::ensure!(
        new_pricing.p_period >= new_pricing.p_floor,
        "Newly seeded period {new_period}: p_period {} below floor {}",
        new_pricing.p_period,
        new_pricing.p_floor
    );
    tracing::info!(
        "✓ Period-transition: surviving period {surviving_period} \
         last_reprice_block={}, new period {new_period} \
         seeded with p_period={}",
        surviving_pricing.last_reprice_block,
        new_pricing.p_period
    );

    // ==========================================================================
    // Phase 8: Period Resolution (Consensus + Redistribution + Market Redemption)
    // ==========================================================================
    // Consensus runs atomically during connect_block once the reveal window
    // closes. It already executed in the block that carried the reveals
    // above — read the post-consensus state now.
    // ==========================================================================

    for decision_id in voting_decision_ids.iter() {
        let votes = truthcoin_nodes
            .issuer
            .rpc_client
            .vote_list(VoteFilter {
                voter: None,
                decision_id: Some(decision_id.clone()),
                period_id: None,
            })
            .await?;

        anyhow::ensure!(votes.len() == 7);

        for vote in &votes {
            let voter_idx = voter_addresses
                .iter()
                .position(|addr| addr.to_string() == vote.voter_address)
                .ok_or_else(|| anyhow::anyhow!("Unknown voter address"))?;

            let decision_idx = voting_decision_ids
                .iter()
                .position(|id| id == decision_id)
                .unwrap();

            let expected_value = vote_matrix[voter_idx][decision_idx];
            anyhow::ensure!((vote.vote_value - expected_value).abs() < 0.01);
        }
    }

    for voter_addr in voter_addresses.iter() {
        let voter_votes = truthcoin_nodes
            .issuer
            .rpc_client
            .vote_list(VoteFilter {
                voter: Some(*voter_addr),
                decision_id: None,
                period_id: Some(voting_period_id),
            })
            .await?;

        anyhow::ensure!(voter_votes.len() == 4);
    }

    tracing::info!("\n=== Vote Matrix (Bitcoin Hivemind Figure 5) ===");
    tracing::info!("       D1    D2    D3    D4");
    tracing::info!("     ╔═════╦═════╦═════╦═════╗");
    for (voter_idx, votes) in vote_matrix.iter().enumerate() {
        tracing::info!(
            "V{} → ║ {:>3} ║ {:>3} ║ {:>3} ║ {:>3} ║{}",
            voter_idx + 1,
            votes[0],
            votes[1],
            votes[2],
            votes[3],
            if voter_idx == 2 { " (dissenter)" } else { "" }
        );
    }
    tracing::info!("     ╚═════╩═════╩═════╩═════╝\n");

    // Mine one more block to ensure all nodes have converged
    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_millis(100)).await;

    anyhow::ensure!(listing_pool_sats(&truthcoin_nodes.issuer, 3).await? == 0);
    let (paid_pool, payouts) =
        listing_payout(&truthcoin_nodes.issuer, 3).await?;
    let paid_out: u64 = payouts.iter().map(|(_, sats)| sats).sum();
    anyhow::ensure!(
        paid_pool >= listing_pool && paid_out == paid_pool,
        "Holders received {paid_out} sats of the {paid_pool} sat listing pool \
         of period 3, which held {listing_pool} after its claims"
    );
    for (holder, _) in &payouts {
        anyhow::ensure!(
            !truthcoin_nodes
                .issuer
                .rpc_client
                .votecoin_balance(*holder)
                .await?
                .is_zero(),
            "Listing payout went to {holder}, which holds no reputation"
        );
    }

    let mut post_consensus_rep: HashMap<Address, Votecoin> = HashMap::new();
    for &voter_addr in &voter_addresses {
        let rep = truthcoin_nodes
            .issuer
            .rpc_client
            .votecoin_balance(voter_addr)
            .await?;
        post_consensus_rep.insert(voter_addr, rep);
    }

    let period_info = truthcoin_nodes
        .issuer
        .rpc_client
        .vote_period(Some(period_id))
        .await?
        .ok_or_else(|| anyhow::anyhow!("Period {period_id} not found"))?;

    let period_status = period_info.status.clone();

    let consensus_results = period_info
        .consensus
        .clone()
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Failed to get consensus results. Period status: {period_status}. Note: Consensus should be calculated automatically by the protocol when period closes."
            )
        })?;

    anyhow::ensure!(period_status == "Resolved" || period_status == "resolved");

    check_simulation_matches(&truthcoin_nodes.issuer, period_id).await?;

    let dissenter_addr = voter_addresses[expected::DISSENTER_INDEX];
    let dissenter_pre = pre_consensus_rep[&dissenter_addr];
    let dissenter_post = post_consensus_rep[&dissenter_addr];
    let dissenter_delta = dissenter_post.0 as i64 - dissenter_pre.0 as i64;

    anyhow::ensure!(
        dissenter_delta < 0,
        "Dissenter should have lost reputation: \
         pre={dissenter_pre}, post={dissenter_post}, \
         delta={dissenter_delta:+}",
    );

    for (i, &voter_addr) in voter_addresses.iter().enumerate() {
        if i != expected::DISSENTER_INDEX {
            let pre = pre_consensus_rep[&voter_addr];
            let post = post_consensus_rep[&voter_addr];
            let delta = post.0 as i64 - pre.0 as i64;
            anyhow::ensure!(
                delta >= -expected::REPUTATION_TOLERANCE,
                "Conformer V{} lost too much reputation: \
                 pre={pre}, post={post}, \
                 delta={delta:+}",
                i + 1,
            );
        }
    }

    for (i, &voter_addr) in voter_addresses.iter().enumerate() {
        if i != expected::DISSENTER_INDEX {
            let conformer_post = post_consensus_rep[&voter_addr];
            anyhow::ensure!(
                dissenter_post.0 as i64
                    <= conformer_post.0 as i64 + expected::REPUTATION_TOLERANCE,
                "Dissenter should have lower or equal \
                 reputation than conformer V{}",
                i + 1
            );
        }
    }

    let total_pre: i64 =
        pre_consensus_rep.values().map(|units| units.0 as i64).sum();
    let total_post: i64 = post_consensus_rep
        .values()
        .map(|units| units.0 as i64)
        .sum();
    anyhow::ensure!(
        (total_pre - total_post).abs() < expected::REPUTATION_TOLERANCE,
        "Reputation conservation violated: \
         pre={total_pre}, post={total_post}, \
         diff={}",
        (total_pre - total_post).abs()
    );

    // Verify consensus outcomes match pre-calculated expected values
    for (i, decision_id) in voting_decision_ids.iter().enumerate() {
        let actual =
            consensus_results.outcomes.get(decision_id).unwrap_or(&-1.0);
        let expected = expected::OUTCOMES[i];
        anyhow::ensure!(
            (actual - expected).abs() < expected::OUTCOME_TOLERANCE,
            "Consensus outcome mismatch for D{}: expected {}, got {}",
            i + 1,
            expected,
            actual
        );
    }

    // Verify market settlement and share redemption
    let settled_markets =
        truthcoin_nodes.issuer.rpc_client.market_list().await?;
    anyhow::ensure!(
        settled_markets.len() == 4,
        "Expected 4 markets, got {}",
        settled_markets.len()
    );

    for market_summary in &settled_markets {
        let market_data = truthcoin_nodes
            .issuer
            .rpc_client
            .market_get(market_summary.market_id.clone())
            .await?;

        anyhow::ensure!(
            market_data.is_some(),
            "Market {} not found after period resolution",
            market_summary.market_id
        );

        let market = market_data.unwrap();
        anyhow::ensure!(
            market.state == MarketStatus::Settled,
            "Expected market {} to be Settled, got {}",
            market_summary.market_id,
            market.state
        );
        anyhow::ensure!(
            market.treasury_sats == 0,
            "Expected market {} treasury to be 0, got {}",
            market_summary.market_id,
            market.treasury_sats
        );
        anyhow::ensure!(
            market.resolution.is_some(),
            "Expected market {} to have resolution info",
            market_summary.market_id
        );
    }

    // Verify market payouts based on consensus outcomes
    for market_summary in &settled_markets {
        let market_data = truthcoin_nodes
            .issuer
            .rpc_client
            .market_get(market_summary.market_id.clone())
            .await?
            .ok_or_else(|| anyhow::anyhow!("Market not found"))?;

        let resolution = market_data
            .resolution
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("No resolution for market"))?;

        anyhow::ensure!(
            !market_data.dimensions.is_empty(),
            "Market {} has no decisions",
            market_summary.market_id
        );
        let market_decision_id = &market_data.dimensions[0].decision_id;
        let expected_outcome = consensus_results
            .outcomes
            .get(market_decision_id)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "No consensus outcome for decision {market_decision_id}"
                )
            })?;

        let tolerance = 0.01;

        if (*expected_outcome - 1.0).abs() < tolerance {
            anyhow::ensure!(
                !resolution.winning_outcomes.is_empty(),
                "Market {} should have winning outcomes for consensus 1.0",
                market_summary.market_id
            );
            let yes_outcome = resolution
                .winning_outcomes
                .iter()
                .find(|o| o.outcome_index == 1);
            anyhow::ensure!(
                yes_outcome.is_some(),
                "Expected Yes (index 1) to be a winning outcome"
            );
            anyhow::ensure!(
                (yes_outcome.unwrap().price - 1.0).abs() < tolerance,
                "Yes outcome price should be 1.0"
            );
        } else if expected_outcome.abs() < tolerance {
            anyhow::ensure!(
                !resolution.winning_outcomes.is_empty(),
                "Market {} should have winning outcomes for consensus 0.0",
                market_summary.market_id
            );
            let no_outcome = resolution
                .winning_outcomes
                .iter()
                .find(|o| o.outcome_index == 0);
            anyhow::ensure!(
                no_outcome.is_some(),
                "Expected No (index 0) to be a winning outcome"
            );
            anyhow::ensure!(
                (no_outcome.unwrap().price - 1.0).abs() < tolerance,
                "No outcome price should be 1.0"
            );
        } else {
            anyhow::ensure!(
                resolution.winning_outcomes.len() == 2,
                "Market with Inconclusive consensus should have 2 winning outcomes (50/50 split)"
            );
            for winning in &resolution.winning_outcomes {
                anyhow::ensure!(
                    (winning.price - 0.5).abs() < tolerance,
                    "Inconclusive outcome should have price ~0.5"
                );
            }
        }

        anyhow::ensure!(
            market_data.treasury_sats == 0,
            "Market treasury should be 0 after payout distribution"
        );
    }

    // Verify market UTXOs consumed after payout distribution
    let post_settlement_utxos =
        truthcoin_nodes.issuer.rpc_client.list_utxos().await?;
    let remaining_treasury_utxos =
        utxo_verification::get_market_treasury_utxos(&post_settlement_utxos);
    let remaining_fee_utxos =
        utxo_verification::get_market_author_fee_utxos(&post_settlement_utxos);

    for market_id in &market_ids {
        anyhow::ensure!(
            !remaining_treasury_utxos.contains_key(market_id),
            "Market {market_id} treasury UTXO should be consumed after settlement"
        );
        anyhow::ensure!(
            !remaining_fee_utxos.contains_key(market_id),
            "Market {market_id} author fee UTXO should be consumed after settlement"
        );
    }

    anyhow::ensure!(
        remaining_treasury_utxos.is_empty(),
        "No market treasury UTXOs should remain after settlement"
    );
    anyhow::ensure!(
        remaining_fee_utxos.is_empty(),
        "No market author fee UTXOs should remain after settlement"
    );

    // Verify reputation is not mutated by market payout distribution
    for &voter_addr in &voter_addresses {
        let rep = truthcoin_nodes
            .issuer
            .rpc_client
            .votecoin_balance(voter_addr)
            .await?;
        let expected_rep = post_consensus_rep[&voter_addr];
        anyhow::ensure!(
            rep == expected_rep,
            "Reputation mutated by market payouts for {voter_addr}: \
             consensus_post={expected_rep}, post_payout={rep}",
        );
    }

    // Verify the new fixed-redemption payout behavior end-to-end.
    let post_settlement_utxos =
        truthcoin_nodes.issuer.rpc_client.list_utxos().await?;
    let payout_exists = |address: Option<&Address>, amount: u64| -> bool {
        post_settlement_utxos.iter().any(|p| {
            matches!(p.outpoint, truthcoin_dc::types::OutPoint::Payout { .. })
                && address.map(|a| p.output.address == *a).unwrap_or(true)
                && p.output.get_value().to_sat() == amount
        })
    };

    let mut market_winning_prices: HashMap<String, HashMap<usize, f64>> =
        HashMap::new();
    for market_summary in &settled_markets {
        let market_data = truthcoin_nodes
            .issuer
            .rpc_client
            .market_get(market_summary.market_id.clone())
            .await?
            .ok_or_else(|| anyhow::anyhow!("Market not found"))?;
        if let Some(resolution) = &market_data.resolution {
            let entry = market_winning_prices
                .entry(market_summary.market_id.clone())
                .or_default();
            for wo in &resolution.winning_outcomes {
                entry.insert(wo.outcome_index, wo.price);
            }
        }
    }

    // Every captured share position is cleared at settlement (winners redeemed,
    // losers removed).
    for (market_id, addr, outcome_index, _shares) in &pre_settlement_positions {
        let holdings = truthcoin_nodes
            .issuer
            .rpc_client
            .market_positions(*addr, Some(market_id.clone()))
            .await?;
        let still_held: i64 = holdings
            .positions
            .iter()
            .filter(|p| p.outcome_index == *outcome_index)
            .map(|p| p.shares)
            .sum();
        anyhow::ensure!(
            still_held == 0,
            "Settlement should clear position: market {market_id} \
             outcome {outcome_index} still holds {still_held}"
        );
    }

    // On clean-binary markets (single winner at final_price 1.0): each winning
    // share redeems for exactly its share count, independent of other holders
    // (no parimutuel dilution), and the creator is refunded the unused subsidy.
    let mut verified_redemption = false;
    for market_summary in &settled_markets {
        let market_id = &market_summary.market_id;
        let Some(winning) = market_winning_prices.get(market_id) else {
            continue;
        };
        let clean_binary = winning.len() == 1
            && winning
                .values()
                .next()
                .map(|p| (*p - 1.0).abs() < 0.01)
                .unwrap_or(false);
        if !clean_binary {
            continue;
        }
        let winning_outcome = *winning.keys().next().unwrap();

        let mut total_redeemed: u64 = 0;
        for (m_id, addr, outcome_index, shares) in &pre_settlement_positions {
            if m_id == market_id
                && *outcome_index == winning_outcome
                && *shares > 0
            {
                let expected = *shares as u64;
                anyhow::ensure!(
                    payout_exists(Some(addr), expected),
                    "Fixed-redemption payout of {expected} sats missing for \
                     {addr} in market {market_id}"
                );
                total_redeemed += expected;
                verified_redemption = true;
            }
        }

        if let Some((_, treasury_amount)) =
            pre_settlement_treasury.get(market_id)
            && *treasury_amount > total_redeemed
        {
            let refund = treasury_amount - total_redeemed;
            anyhow::ensure!(
                payout_exists(None, refund),
                "Creator refund UTXO of {refund} sats missing for \
                 market {market_id}"
            );
        }
    }
    anyhow::ensure!(
        verified_redemption,
        "Expected a clean-binary winning position to verify fixed redemption"
    );

    tracing::info!("✓ Phase 8: Period resolution completed");

    // Fund all voters with multiple UTXOs for comprehensive testing

    // Increased 10x to match 10x increase in market liquidity (INITIAL_LIQUIDITY/BETA)
    const PHASE9_DEPOSIT_AMOUNT: bitcoin::Amount =
        bitcoin::Amount::from_sat(50_000_000);
    const PHASE9_DEPOSIT_FEE: bitcoin::Amount =
        bitcoin::Amount::from_sat(500_000);
    const UTXOS_PER_NODE: usize = 5;

    let voter_nodes_mut = [
        &mut truthcoin_nodes.voter_0,
        &mut truthcoin_nodes.voter_1,
        &mut truthcoin_nodes.voter_2,
        &mut truthcoin_nodes.voter_3,
        &mut truthcoin_nodes.voter_4,
        &mut truthcoin_nodes.voter_5,
        &mut truthcoin_nodes.voter_6,
    ];

    for voter in voter_nodes_mut.into_iter() {
        for _ in 0..UTXOS_PER_NODE {
            let deposit_address = voter.get_deposit_address().await?;
            deposit(
                &mut enforcer_post_setup,
                voter,
                &deposit_address,
                PHASE9_DEPOSIT_AMOUNT,
                PHASE9_DEPOSIT_FEE,
            )
            .await?;
            sleep(std::time::Duration::from_millis(100)).await;
        }
    }

    let issuer_utxo_count = 10;
    for _ in 0..issuer_utxo_count {
        let issuer_deposit_address =
            truthcoin_nodes.issuer.get_deposit_address().await?;
        deposit(
            &mut enforcer_post_setup,
            &mut truthcoin_nodes.issuer,
            &issuer_deposit_address,
            PHASE9_DEPOSIT_AMOUNT,
            PHASE9_DEPOSIT_FEE,
        )
        .await?;
        sleep(std::time::Duration::from_millis(100)).await;
    }

    sleep(std::time::Duration::from_secs(1)).await;

    // ==========================================================================
    // Phase 9: Build 10 markets (A-J) via market_create with bundled claims.
    //
    // Markets are split into 3 blocks based on decision dependency order.
    // Same-block Existing refs are unsafe because the mempool packs txs in
    // txid order, not insertion order, so a referencer could land before its
    // claimer. Each block's claims must commit before the next block runs.
    //   Block 1 (claimers, all-New):   A, B, C, D claim 5 decisions
    //   Block 2 (uses Block 1):        E (claims 32), G, H, I (claims 1), J
    //   Block 3 (uses Block 2's 32):   F (claims 33-37)
    // ==========================================================================

    let phase9_height =
        truthcoin_nodes.issuer.rpc_client.getblockcount().await?;
    let current_period = phase9_height / 10;
    let test_period = current_period + 3;

    truthcoin_nodes.refresh_all_wallets().await?;
    sleep(std::time::Duration::from_secs(1)).await;

    // ------ Block 1: A, B, C, D (claim 5 fresh decisions) ------

    let market_a_response = truthcoin_nodes
        .issuer
        .rpc_client
        .market_create(MarketCreateRequest {
            title: "BTC Price Prediction Market".to_string(),
            description: "Market based on BTC price prediction".to_string(),
            dimensions: vec![DimensionInput::New {
                period_index: test_period,
                decision_type: "scaled".to_string(),
                header: "What will BTC price be EOY 2025? (USD)".to_string(),
                description: None,
                option_0_label: None,
                option_1_label: None,
                option_labels: None,
                tags: None,
                min: Some(expected_phase2::scaled::BTC_PRICE_MIN),
                max: Some(expected_phase2::scaled::BTC_PRICE_MAX),
                increment: Some(expected_phase2::scaled::BTC_PRICE_INCREMENT),
            }],
            beta: Some(expected_costs::BETA),
            trading_fee: Some(0.005),
            step_fee_sats: None,
            initial_liquidity: None,
            tx_pow_hash_selector: None,
            tx_pow_ordering: None,
            tx_pow_difficulty: None,
            fee_rate: None,
            max_listing_fee_sats: None,
        })
        .await?;
    let market_a_id = market_a_response.market_id.clone();
    let scaled_dec_0 = market_a_response.claimed_decisions[0].id.clone();

    let market_b_response = truthcoin_nodes
        .issuer
        .rpc_client
        .market_create(MarketCreateRequest {
            title: "2028 Presidential Election".to_string(),
            description: "Who will win the 2028 presidential election?"
                .to_string(),
            dimensions: vec![DimensionInput::New {
                period_index: test_period,
                decision_type: "category".to_string(),
                header: "Who will win the 2028 election?".to_string(),
                description: None,
                option_0_label: None,
                option_1_label: None,
                option_labels: Some(vec![
                    "Candidate A".to_string(),
                    "Candidate B".to_string(),
                    "Candidate C".to_string(),
                ]),
                tags: None,
                min: None,
                max: None,
                increment: None,
            }],
            beta: Some(expected_costs::BETA),
            trading_fee: Some(0.005),
            step_fee_sats: None,
            initial_liquidity: None,
            tx_pow_hash_selector: None,
            tx_pow_ordering: None,
            tx_pow_difficulty: None,
            fee_rate: None,
            max_listing_fee_sats: None,
        })
        .await?;
    let market_b_id = market_b_response.market_id.clone();
    let cat_dec_10 = market_b_response.claimed_decisions[0].id.clone();

    let market_c_response = truthcoin_nodes
        .issuer
        .rpc_client
        .market_create(MarketCreateRequest {
            title: "2025 DeFi TVL Leader".to_string(),
            description:
                "Which chain will have the highest TVL at end of 2025?"
                    .to_string(),
            dimensions: vec![DimensionInput::New {
                period_index: test_period,
                decision_type: "category".to_string(),
                header: "Which chain will have highest TVL?".to_string(),
                description: None,
                option_0_label: None,
                option_1_label: None,
                option_labels: Some(vec![
                    "Ethereum".to_string(),
                    "Solana".to_string(),
                    "Arbitrum".to_string(),
                    "Other".to_string(),
                ]),
                tags: None,
                min: None,
                max: None,
                increment: None,
            }],
            beta: Some(expected_costs::BETA),
            trading_fee: Some(0.005),
            step_fee_sats: None,
            initial_liquidity: None,
            tx_pow_hash_selector: None,
            tx_pow_ordering: None,
            tx_pow_difficulty: None,
            fee_rate: None,
            max_listing_fee_sats: None,
        })
        .await?;
    let market_c_id = market_c_response.market_id.clone();
    let cat_dec_20 = market_c_response.claimed_decisions[0].id.clone();

    let market_d_response = truthcoin_nodes
        .issuer
        .rpc_client
        .market_create(MarketCreateRequest {
            title: "Inflation & Fed Policy".to_string(),
            description: "Combined market on inflation and Fed rate decisions"
                .to_string(),
            dimensions: vec![
                DimensionInput::New {
                    period_index: test_period,
                    decision_type: "binary".to_string(),
                    header: "Will inflation exceed 3% in 2025?".to_string(),
                    description: None,
                    option_0_label: None,
                    option_1_label: None,
                    option_labels: None,
                    tags: None,
                    min: None,
                    max: None,
                    increment: None,
                },
                DimensionInput::New {
                    period_index: test_period,
                    decision_type: "binary".to_string(),
                    header: "Will the Fed cut rates in 2025?".to_string(),
                    description: None,
                    option_0_label: None,
                    option_1_label: None,
                    option_labels: None,
                    tags: None,
                    min: None,
                    max: None,
                    increment: None,
                },
            ],
            beta: Some(expected_costs::BETA),
            trading_fee: Some(0.005),
            step_fee_sats: None,
            initial_liquidity: None,
            tx_pow_hash_selector: None,
            tx_pow_ordering: None,
            tx_pow_difficulty: None,
            fee_rate: None,
            max_listing_fee_sats: None,
        })
        .await?;
    let market_d_id = market_d_response.market_id.clone();
    let bin_dec_30 = market_d_response.claimed_decisions[0].id.clone();
    let bin_dec_31 = market_d_response.claimed_decisions[1].id.clone();

    // The channel that stayed open across settlement holds its market's
    // payout. Voter 0 signs a close, and the issuer puts it on chain.
    let settled_channel = truthcoin_nodes
        .issuer
        .rpc_client
        .channel_get(settling_id)
        .await?
        .ok_or_else(|| anyhow::anyhow!("the settled channel is gone"))?;
    // The channel holds shares of outcome 0 only, which redeem at the
    // price the market resolved that outcome to: one payout, or none
    let outcome_price = truthcoin_nodes
        .issuer
        .rpc_client
        .market_get(send_market.clone())
        .await?
        .and_then(|market| market.resolution)
        .ok_or_else(|| anyhow::anyhow!("the market has not resolved"))?
        .winning_outcomes
        .iter()
        .find(|outcome| outcome.outcome_index == 0)
        .map_or(0.0, |outcome| outcome.price);
    let settlement_paid = (CHANNEL_SHARES as f64 * outcome_price) as u64;
    let settled_utxos = truthcoin_nodes.issuer.rpc_client.list_utxos().await?;
    let recorded: Vec<u64> = settled_channel
        .settled
        .iter()
        .map(|paid| paid.sats)
        .collect();
    anyhow::ensure!(
        recorded
            == Vec::from_iter((settlement_paid > 0).then_some(settlement_paid)),
        "the channel recorded {recorded:?} of {settlement_paid} sats paid"
    );
    for paid in &settled_channel.settled {
        anyhow::ensure!(
            utxo_sats(&settled_utxos, paid.outpoint) == Some(paid.sats)
        );
    }
    let signed_close = truthcoin_nodes
        .voter_0
        .rpc_client
        .channel_sign(
            channel_state(settling_id, 3, ChannelStateType::Close),
            share_sender,
        )
        .await?;
    truthcoin_nodes
        .issuer
        .rpc_client
        .channel_close(ChannelCloseRequest {
            channel_id: settling_id,
            closer: settling_customer,
            state: Some(signed_close),
            accept: false,
            fee_rate: None,
        })
        .await?;

    sleep(std::time::Duration::from_secs(2)).await;
    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(2)).await;
    truthcoin_nodes.issuer.rpc_client.refresh_wallet().await?;

    anyhow::ensure!(
        truthcoin_nodes
            .issuer
            .rpc_client
            .channel_get(settling_id)
            .await?
            .is_none()
    );
    let closed_utxos = truthcoin_nodes.issuer.rpc_client.list_utxos().await?;
    for paid in &settled_channel.settled {
        anyhow::ensure!(utxo_sats(&closed_utxos, paid.outpoint).is_none());
    }
    let hub_part =
        settlement_paid * (CHANNEL_SHARES - TRADE_SHARES) / CHANNEL_SHARES;
    anyhow::ensure!(
        utxo_sats(&closed_utxos, payout_outpoint(&settling_id, Party::Zero))
            == Some(CHANNEL_SATS[0] + TRADE_SATS + hub_part)
    );
    anyhow::ensure!(
        utxo_sats(&closed_utxos, payout_outpoint(&settling_id, Party::One))
            == Some(
                CHANNEL_SATS[1] - TRADE_SATS - 2 * step_fee_sats
                    + settlement_paid
                    - hub_part
            )
    );
    anyhow::ensure!(market_fee_sats(&closed_utxos) == 0);
    tracing::info!(
        "✓ Channel closed after settlement with {settlement_paid} sats paid"
    );

    // ------ Block 2: E, G, H, I, J (use Block 1 decisions) ------

    let market_e_response = truthcoin_nodes
        .issuer
        .rpc_client
        .market_create(MarketCreateRequest {
            title: "Macro Indicators 2025".to_string(),
            description:
                "Combined market on inflation, Fed policy, and unemployment"
                    .to_string(),
            dimensions: vec![
                DimensionInput::Existing {
                    id: bin_dec_30.clone(),
                },
                DimensionInput::Existing {
                    id: bin_dec_31.clone(),
                },
                DimensionInput::New {
                    period_index: test_period,
                    decision_type: "binary".to_string(),
                    header: "Will unemployment rise above 5%?".to_string(),
                    description: None,
                    option_0_label: None,
                    option_1_label: None,
                    option_labels: None,
                    tags: None,
                    min: None,
                    max: None,
                    increment: None,
                },
            ],
            beta: Some(expected_costs::BETA),
            trading_fee: Some(0.005),
            step_fee_sats: None,
            initial_liquidity: None,
            tx_pow_hash_selector: None,
            tx_pow_ordering: None,
            tx_pow_difficulty: None,
            fee_rate: None,
            max_listing_fee_sats: None,
        })
        .await?;
    let market_e_id = market_e_response.market_id.clone();
    let bin_dec_32 = market_e_response.claimed_decisions[0].id.clone();

    let market_g_response = truthcoin_nodes
        .issuer
        .rpc_client
        .market_create(MarketCreateRequest {
            title: "BTC Price vs Inflation".to_string(),
            description: "Combined scaled (BTC) and binary (inflation) market"
                .to_string(),
            dimensions: vec![
                DimensionInput::Existing {
                    id: scaled_dec_0.clone(),
                },
                DimensionInput::Existing {
                    id: bin_dec_30.clone(),
                },
            ],
            beta: Some(expected_costs::BETA),
            trading_fee: Some(0.005),
            step_fee_sats: None,
            initial_liquidity: None,
            tx_pow_hash_selector: None,
            tx_pow_ordering: None,
            tx_pow_difficulty: None,
            fee_rate: None,
            max_listing_fee_sats: None,
        })
        .await?;
    let market_g_id = market_g_response.market_id.clone();

    let market_h_response = truthcoin_nodes
        .issuer
        .rpc_client
        .market_create(MarketCreateRequest {
            title: "BTC Price vs Election".to_string(),
            description:
                "Combined scaled (BTC) and categorical (election) market"
                    .to_string(),
            dimensions: vec![
                DimensionInput::Existing {
                    id: scaled_dec_0.clone(),
                },
                DimensionInput::Existing {
                    id: cat_dec_10.clone(),
                },
            ],
            beta: Some(expected_costs::BETA),
            trading_fee: Some(0.005),
            step_fee_sats: None,
            initial_liquidity: None,
            tx_pow_hash_selector: None,
            tx_pow_ordering: None,
            tx_pow_difficulty: None,
            fee_rate: None,
            max_listing_fee_sats: None,
        })
        .await?;
    let market_h_id = market_h_response.market_id.clone();

    let market_i_response = truthcoin_nodes
        .issuer
        .rpc_client
        .market_create(MarketCreateRequest {
            title: "BTC Price vs ETH/BTC Ratio".to_string(),
            description: "Combined two-scaled market".to_string(),
            dimensions: vec![
                DimensionInput::Existing {
                    id: scaled_dec_0.clone(),
                },
                DimensionInput::New {
                    period_index: test_period,
                    decision_type: "scaled".to_string(),
                    header: "ETH/BTC ratio at end of 2025".to_string(),
                    description: None,
                    option_0_label: None,
                    option_1_label: None,
                    option_labels: None,
                    tags: None,
                    min: Some(0.0),
                    max: Some(100.0),
                    increment: None,
                },
            ],
            beta: Some(expected_costs::BETA),
            trading_fee: Some(0.005),
            step_fee_sats: None,
            initial_liquidity: None,
            tx_pow_hash_selector: None,
            tx_pow_ordering: None,
            tx_pow_difficulty: None,
            fee_rate: None,
            max_listing_fee_sats: None,
        })
        .await?;
    let market_i_id = market_i_response.market_id.clone();
    let scaled_dec_1 = market_i_response.claimed_decisions[0].id.clone();

    let market_j_response = truthcoin_nodes
        .issuer
        .rpc_client
        .market_create(MarketCreateRequest {
            title: "Ultimate Macro Predictor".to_string(),
            description: "Combined scaled, binary, and categorical market"
                .to_string(),
            dimensions: vec![
                DimensionInput::Existing {
                    id: scaled_dec_0.clone(),
                },
                DimensionInput::Existing {
                    id: bin_dec_30.clone(),
                },
                DimensionInput::Existing {
                    id: bin_dec_31.clone(),
                },
                DimensionInput::Existing {
                    id: cat_dec_10.clone(),
                },
            ],
            beta: Some(expected_costs::BETA),
            trading_fee: Some(0.005),
            step_fee_sats: None,
            initial_liquidity: None,
            tx_pow_hash_selector: None,
            tx_pow_ordering: None,
            tx_pow_difficulty: None,
            fee_rate: None,
            max_listing_fee_sats: None,
        })
        .await?;
    let market_j_id = market_j_response.market_id.clone();

    sleep(std::time::Duration::from_secs(2)).await;
    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(2)).await;
    truthcoin_nodes.issuer.rpc_client.refresh_wallet().await?;

    // ------ Block 3: F (uses Block 2's bin_dec_32) ------

    let market_f_response = truthcoin_nodes
        .issuer
        .rpc_client
        .market_create(MarketCreateRequest {
            title: "2025 Macro Indicators Full".to_string(),
            description: "8-way binary market on macro indicators".to_string(),
            dimensions: vec![
                DimensionInput::Existing {
                    id: bin_dec_30.clone(),
                },
                DimensionInput::Existing {
                    id: bin_dec_31.clone(),
                },
                DimensionInput::Existing {
                    id: bin_dec_32.clone(),
                },
                DimensionInput::New {
                    period_index: test_period,
                    decision_type: "binary".to_string(),
                    header: "Will GDP growth exceed 3% in 2025?".to_string(),
                    description: None,
                    option_0_label: None,
                    option_1_label: None,
                    option_labels: None,
                    tags: None,
                    min: None,
                    max: None,
                    increment: None,
                },
                DimensionInput::New {
                    period_index: test_period,
                    decision_type: "binary".to_string(),
                    header: "Will housing prices rise in 2025?".to_string(),
                    description: None,
                    option_0_label: None,
                    option_1_label: None,
                    option_labels: None,
                    tags: None,
                    min: None,
                    max: None,
                    increment: None,
                },
                DimensionInput::New {
                    period_index: test_period,
                    decision_type: "binary".to_string(),
                    header: "Will consumer confidence increase?".to_string(),
                    description: None,
                    option_0_label: None,
                    option_1_label: None,
                    option_labels: None,
                    tags: None,
                    min: None,
                    max: None,
                    increment: None,
                },
                DimensionInput::New {
                    period_index: test_period,
                    decision_type: "binary".to_string(),
                    header: "Will retail sales exceed $7T?".to_string(),
                    description: None,
                    option_0_label: None,
                    option_1_label: None,
                    option_labels: None,
                    tags: None,
                    min: None,
                    max: None,
                    increment: None,
                },
                DimensionInput::New {
                    period_index: test_period,
                    decision_type: "binary".to_string(),
                    header: "Will manufacturing output increase?".to_string(),
                    description: None,
                    option_0_label: None,
                    option_1_label: None,
                    option_labels: None,
                    tags: None,
                    min: None,
                    max: None,
                    increment: None,
                },
            ],
            beta: Some(expected_costs::BETA),
            trading_fee: Some(0.005),
            step_fee_sats: None,
            initial_liquidity: None,
            tx_pow_hash_selector: None,
            tx_pow_ordering: None,
            tx_pow_difficulty: None,
            fee_rate: None,
            max_listing_fee_sats: None,
        })
        .await?;
    let market_f_id = market_f_response.market_id.clone();
    let bin_dec_33 = market_f_response.claimed_decisions[0].id.clone();
    let bin_dec_34 = market_f_response.claimed_decisions[1].id.clone();
    let bin_dec_35 = market_f_response.claimed_decisions[2].id.clone();
    let bin_dec_36 = market_f_response.claimed_decisions[3].id.clone();
    let bin_dec_37 = market_f_response.claimed_decisions[4].id.clone();

    sleep(std::time::Duration::from_secs(2)).await;
    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(2)).await;

    let claimed_decisions = truthcoin_nodes
        .issuer
        .rpc_client
        .decision_list(Some(DecisionFilter {
            period: Some(test_period),
            status: Some(DecisionState::Claimed),
        }))
        .await?;
    anyhow::ensure!(
        claimed_decisions.len() == 12,
        "Expected 12 claimed decisions in period {}, found {}",
        test_period,
        claimed_decisions.len()
    );

    truthcoin_nodes.refresh_all_wallets().await?;
    truthcoin_nodes.issuer.rpc_client.refresh_wallet().await?;

    let issuer_tip = truthcoin_nodes
        .issuer
        .rpc_client
        .get_best_sidechain_block_hash()
        .await?
        .expect("Issuer should have a tip");
    let issuer_height =
        truthcoin_nodes.issuer.rpc_client.getblockcount().await?;

    for voter in [
        &truthcoin_nodes.voter_0,
        &truthcoin_nodes.voter_1,
        &truthcoin_nodes.voter_2,
        &truthcoin_nodes.voter_3,
        &truthcoin_nodes.voter_4,
        &truthcoin_nodes.voter_5,
        &truthcoin_nodes.voter_6,
    ] {
        drop(voter.rpc_client.sync_to_tip(issuer_tip).await);
        let mut synced = false;
        for _ in 0..20 {
            let voter_height = voter.rpc_client.getblockcount().await?;
            if voter_height >= issuer_height {
                synced = true;
                break;
            }
            sleep(std::time::Duration::from_millis(500)).await;
        }
        anyhow::ensure!(
            synced,
            "Voter failed to sync to issuer height {issuer_height}"
        );
        voter.rpc_client.refresh_wallet().await?;
    }
    sleep(std::time::Duration::from_millis(500)).await;

    let markets = truthcoin_nodes.issuer.rpc_client.market_list().await?;
    let phase9_market_ids = [
        &market_a_id,
        &market_b_id,
        &market_c_id,
        &market_d_id,
        &market_e_id,
        &market_f_id,
        &market_g_id,
        &market_h_id,
        &market_i_id,
        &market_j_id,
    ];
    for market in &markets {
        if phase9_market_ids.contains(&&market.market_id) {
            let market_detail = truthcoin_nodes
                .issuer
                .rpc_client
                .market_get(market.market_id.clone())
                .await?
                .ok_or_else(|| anyhow::anyhow!("Market not found"))?;
            let price_sum: f64 =
                market_detail.outcomes.iter().map(|o| o.price).sum();
            anyhow::ensure!(
                (price_sum - 1.0).abs() < expected::PRICE_SUM_TOLERANCE,
                "LMSR invariant violated for market {}: prices sum to {}",
                market.market_id,
                price_sum
            );
        }
    }

    let market_a_detail = truthcoin_nodes
        .issuer
        .rpc_client
        .market_get(market_a_id.clone())
        .await?
        .ok_or_else(|| anyhow::anyhow!("Market A not found"))?;
    anyhow::ensure!(
        market_a_detail.outcomes.len() == 2,
        "Market A should have 2 outcomes, found {}",
        market_a_detail.outcomes.len()
    );

    tracing::info!("✓ Phase 9: Built 10 v2 markets (A-J) across 3 blocks");

    // Chain-binding rejection checks: verify the validator rejects trades
    // whose `prev_block_hash` is either unknown or outside the recency
    // window. Built via create_trade (signs only) then pushed via push_tx.
    // Both calls must be rejected — neither trade should reach the mempool.
    {
        let trader_addr = truthcoin_nodes
            .voter_0
            .rpc_client
            .get_wallet_addresses()
            .await?
            .into_iter()
            .next()
            .expect("voter_0 should have at least one address");

        // Unknown block hash (all-zeros) fails the Archive height lookup.
        let unknown_hex = "0".repeat(64);
        let unknown_build = truthcoin_nodes
            .voter_0
            .rpc_client
            .create_trade(CreateTradeRequest {
                market_id: market_a_id.clone(),
                deltas: vec![ShareDelta {
                    outcome_index: 0,
                    shares: 1000,
                }],
                max_cost: 9_999_000,
                trader_address: Some(trader_addr),
                prev_block_hash: unknown_hex,
            })
            .await?;
        let unknown_push = truthcoin_nodes
            .voter_0
            .rpc_client
            .push_tx(unknown_build.signed_tx_hex)
            .await;
        anyhow::ensure!(
            unknown_push.is_err(),
            "Trade bound to unknown prev_block_hash should be rejected, \
             but push_tx returned {unknown_push:?}"
        );
        tracing::info!("✓ chain-binding: unknown prev_block_hash rejected");

        // Stale hash: `pre_trade_tip` was captured before Phase 3 trading,
        // which is far more than POW_BOUND_WINDOW_BLOCKS (=10) blocks ago.
        // The hash is on the active chain but exceeds the window.
        let stale_build = truthcoin_nodes
            .voter_0
            .rpc_client
            .create_trade(CreateTradeRequest {
                market_id: market_a_id.clone(),
                deltas: vec![ShareDelta {
                    outcome_index: 0,
                    shares: 1000,
                }],
                max_cost: 9_999_000,
                trader_address: Some(trader_addr),
                prev_block_hash: pre_trade_tip_hex.clone(),
            })
            .await?;
        let stale_push = truthcoin_nodes
            .voter_0
            .rpc_client
            .push_tx(stale_build.signed_tx_hex)
            .await;
        anyhow::ensure!(
            stale_push.is_err(),
            "Trade bound to out-of-window prev_block_hash should be \
             rejected, but push_tx returned {stale_push:?}"
        );
        tracing::info!(
            "✓ chain-binding: out-of-window prev_block_hash rejected"
        );
    }

    // Trade on Market A (scaled)
    truthcoin_nodes
        .voter_0
        .rpc_client
        .market_buy(MarketBuyRequest {
            market_id: market_a_id.clone(),
            outcome_index: 0, // Yes
            shares_amount: 30000,
            max_cost: Some(10_000_000), // Large buffer to avoid slippage failures
            dry_run: None,
        })
        .await?;

    // Trade on Market B (3-way categorical)
    truthcoin_nodes
        .voter_1
        .rpc_client
        .market_buy(MarketBuyRequest {
            market_id: market_b_id.clone(),
            outcome_index: 0, // Candidate A
            shares_amount: 40000,
            max_cost: Some(10_000_000), // Large buffer to avoid slippage failures
            dry_run: None,
        })
        .await?;
    truthcoin_nodes
        .voter_2
        .rpc_client
        .market_buy(MarketBuyRequest {
            market_id: market_b_id.clone(),
            outcome_index: 1, // Candidate B
            shares_amount: 20000,
            max_cost: Some(10_000_000), // Large buffer to avoid slippage failures
            dry_run: None,
        })
        .await?;

    // Mine single block with all trades
    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(1)).await;

    // Sync and refresh wallets
    let issuer_tip = truthcoin_nodes
        .issuer
        .rpc_client
        .get_best_sidechain_block_hash()
        .await?
        .expect("Issuer should have a tip");
    for voter in [
        &truthcoin_nodes.voter_0,
        &truthcoin_nodes.voter_1,
        &truthcoin_nodes.voter_2,
        &truthcoin_nodes.voter_3,
        &truthcoin_nodes.voter_4,
        &truthcoin_nodes.voter_5,
        &truthcoin_nodes.voter_6,
    ] {
        let _sync_result = voter.rpc_client.sync_to_tip(issuer_tip).await;
        voter.rpc_client.refresh_wallet().await?;
    }
    sleep(std::time::Duration::from_millis(500)).await;

    // Test 1: Multiple buys on same market, different outcomes
    truthcoin_nodes
        .voter_3
        .rpc_client
        .market_buy(MarketBuyRequest {
            market_id: market_a_id.clone(),
            outcome_index: 0,
            shares_amount: 25000,
            max_cost: Some(10_000_000),
            dry_run: None,
        })
        .await?;

    truthcoin_nodes
        .voter_4
        .rpc_client
        .market_buy(MarketBuyRequest {
            market_id: market_a_id.clone(),
            outcome_index: 1,
            shares_amount: 20000,
            max_cost: Some(10_000_000),
            dry_run: None,
        })
        .await?;

    // voter_5 buys outcome 2 on Market B
    truthcoin_nodes
        .voter_5
        .rpc_client
        .market_buy(MarketBuyRequest {
            market_id: market_b_id.clone(),
            outcome_index: 2,
            shares_amount: 30000,
            max_cost: Some(10_000_000), // Large buffer to avoid slippage failures
            dry_run: None,
        })
        .await?;

    sleep(std::time::Duration::from_secs(5)).await;
    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(1)).await;

    // Sync and refresh wallets
    let issuer_tip = truthcoin_nodes
        .issuer
        .rpc_client
        .get_best_sidechain_block_hash()
        .await?
        .expect("Issuer should have a tip");
    for voter in [
        &truthcoin_nodes.voter_0,
        &truthcoin_nodes.voter_1,
        &truthcoin_nodes.voter_2,
        &truthcoin_nodes.voter_3,
        &truthcoin_nodes.voter_4,
        &truthcoin_nodes.voter_5,
    ] {
        let _sync_result = voter.rpc_client.sync_to_tip(issuer_tip).await;
        voter.rpc_client.refresh_wallet().await?;
    }
    sleep(std::time::Duration::from_millis(500)).await;

    // Test 2: Verify positions before selling
    let voter_3_addresses = truthcoin_nodes
        .voter_3
        .rpc_client
        .get_wallet_addresses()
        .await?;
    let mut voter_3_shares_outcome_0: i64 = 0;
    let mut voter_3_seller_address: Option<Address> = None;
    for addr in &voter_3_addresses {
        let positions = truthcoin_nodes
            .voter_3
            .rpc_client
            .market_positions(*addr, Some(market_a_id.clone()))
            .await?;
        for pos in &positions.positions {
            if pos.outcome_index == 0 && pos.shares > 0 {
                voter_3_shares_outcome_0 += pos.shares;
                if voter_3_seller_address.is_none() {
                    voter_3_seller_address = Some(*addr);
                }
            }
        }
    }
    let voter_3_seller_address =
        voter_3_seller_address.expect("voter_3 should have shares");
    anyhow::ensure!(
        voter_3_shares_outcome_0 >= 25000,
        "voter_3 should have at least 25000 shares from Test 1 buy"
    );

    let voter_4_addresses = truthcoin_nodes
        .voter_4
        .rpc_client
        .get_wallet_addresses()
        .await?;
    let mut voter_4_shares_outcome_1: i64 = 0;
    for addr in &voter_4_addresses {
        let positions = truthcoin_nodes
            .voter_4
            .rpc_client
            .market_positions(*addr, Some(market_a_id.clone()))
            .await?;
        for pos in &positions.positions {
            if pos.outcome_index == 1 && pos.shares > 0 {
                voter_4_shares_outcome_1 += pos.shares;
            }
        }
    }
    anyhow::ensure!(
        voter_4_shares_outcome_1 >= 20000,
        "voter_4 should have at least 20000 shares from Test 1 buy"
    );

    // Test 3: Partial sell with balance verification
    let pre_sell_shares = voter_3_shares_outcome_0;
    let shares_to_sell: i64 = 12000;

    let sell_response = truthcoin_nodes
        .voter_3
        .rpc_client
        .market_sell(MarketSellRequest {
            market_id: market_a_id.clone(),
            outcome_index: 0,
            shares_amount: shares_to_sell,
            seller_address: voter_3_seller_address,
            min_proceeds: Some(0), // No slippage protection for test
            dry_run: None,
        })
        .await?;

    anyhow::ensure!(
        sell_response.txid.is_some(),
        "Sell transaction should have a txid"
    );
    anyhow::ensure!(
        sell_response.net_proceeds_sats > 0,
        "Should receive proceeds from sell"
    );

    sleep(std::time::Duration::from_secs(2)).await;

    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(2)).await;

    // Sync and refresh wallets
    let issuer_tip = truthcoin_nodes
        .issuer
        .rpc_client
        .get_best_sidechain_block_hash()
        .await?
        .expect("Issuer should have a tip");
    for voter in [
        &truthcoin_nodes.voter_0,
        &truthcoin_nodes.voter_1,
        &truthcoin_nodes.voter_2,
        &truthcoin_nodes.voter_3,
    ] {
        let _sync_result = voter.rpc_client.sync_to_tip(issuer_tip).await;
        voter.rpc_client.refresh_wallet().await?;
    }
    sleep(std::time::Duration::from_secs(1)).await;

    // Verify post-sell balance decreased correctly
    let voter_3_addresses_post = truthcoin_nodes
        .voter_3
        .rpc_client
        .get_wallet_addresses()
        .await?;
    let mut post_sell_shares: i64 = 0;
    for addr in &voter_3_addresses_post {
        let positions = truthcoin_nodes
            .voter_3
            .rpc_client
            .market_positions(*addr, Some(market_a_id.clone()))
            .await?;
        for pos in &positions.positions {
            if pos.outcome_index == 0 {
                post_sell_shares += pos.shares;
            }
        }
    }

    let expected_remaining = pre_sell_shares - shares_to_sell;
    anyhow::ensure!(
        (post_sell_shares - expected_remaining).abs() < 1,
        "Post-sell balance {post_sell_shares} should be approximately {expected_remaining} (pre: {pre_sell_shares} - sold: {shares_to_sell})"
    );

    // Test 4: Buy and Sell in same block
    truthcoin_nodes
        .voter_3
        .rpc_client
        .market_buy(MarketBuyRequest {
            market_id: market_a_id.clone(),
            outcome_index: 1,
            shares_amount: 15000,
            max_cost: Some(10_000_000), // Large buffer to avoid slippage failures
            dry_run: None,
        })
        .await?;

    // voter_1 sells some shares from Market B (they bought 40000 outcome 0 earlier in initial trades)
    let voter_1_addresses = truthcoin_nodes
        .voter_1
        .rpc_client
        .get_wallet_addresses()
        .await?;
    let mut voter_1_market_b_shares: i64 = 0;
    let mut voter_1_market_b_seller: Option<Address> = None;
    for addr in &voter_1_addresses {
        let positions = truthcoin_nodes
            .voter_1
            .rpc_client
            .market_positions(*addr, Some(market_b_id.clone()))
            .await?;
        for pos in &positions.positions {
            if pos.outcome_index == 0 && pos.shares > 0 {
                voter_1_market_b_shares += pos.shares;
                if voter_1_market_b_seller.is_none() {
                    voter_1_market_b_seller = Some(*addr);
                }
            }
        }
    }
    let voter_1_market_b_seller =
        voter_1_market_b_seller.expect("voter_1 should have Market B shares");
    anyhow::ensure!(
        voter_1_market_b_shares >= 40000,
        "voter_1 should own at least 40000 shares of Market B outcome 0"
    );

    let voter_1_sell_amount: i64 = 20000;
    truthcoin_nodes
        .voter_1
        .rpc_client
        .market_sell(MarketSellRequest {
            market_id: market_b_id.clone(),
            outcome_index: 0,
            shares_amount: voter_1_sell_amount,
            seller_address: voter_1_market_b_seller,
            min_proceeds: Some(0),
            dry_run: None,
        })
        .await?;

    // Mine both transactions in same block
    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(1)).await;

    // Sync and refresh wallets
    let issuer_tip = truthcoin_nodes
        .issuer
        .rpc_client
        .get_best_sidechain_block_hash()
        .await?
        .expect("Issuer should have a tip");
    for voter in [
        &truthcoin_nodes.voter_0,
        &truthcoin_nodes.voter_1,
        &truthcoin_nodes.voter_2,
        &truthcoin_nodes.voter_3,
        &truthcoin_nodes.voter_4,
    ] {
        let _sync_result = voter.rpc_client.sync_to_tip(issuer_tip).await;
        voter.rpc_client.refresh_wallet().await?;
    }
    sleep(std::time::Duration::from_millis(500)).await;

    // Test 5: Multiple users buy and sell same outcome
    truthcoin_nodes
        .voter_4
        .rpc_client
        .market_buy(MarketBuyRequest {
            market_id: market_a_id.clone(),
            outcome_index: 0,
            shares_amount: 100000,
            max_cost: Some(100_000_000), // Large buffer to avoid slippage failures
            dry_run: None,
        })
        .await?;

    truthcoin_nodes
        .voter_5
        .rpc_client
        .market_buy(MarketBuyRequest {
            market_id: market_a_id.clone(),
            outcome_index: 0,
            shares_amount: 120000,
            max_cost: Some(100_000_000), // Large buffer to avoid slippage failures
            dry_run: None,
        })
        .await?;

    truthcoin_nodes
        .voter_6
        .rpc_client
        .market_buy(MarketBuyRequest {
            market_id: market_a_id.clone(),
            outcome_index: 0,
            shares_amount: 80000,
            max_cost: Some(100_000_000), // Large buffer to avoid slippage failures
            dry_run: None,
        })
        .await?;

    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(1)).await;

    // Sync and refresh wallets
    let issuer_tip = truthcoin_nodes
        .issuer
        .rpc_client
        .get_best_sidechain_block_hash()
        .await?
        .expect("Issuer should have a tip");
    for voter in [&truthcoin_nodes.voter_4, &truthcoin_nodes.voter_5] {
        let _sync_result = voter.rpc_client.sync_to_tip(issuer_tip).await;
        voter.rpc_client.refresh_wallet().await?;
    }
    sleep(std::time::Duration::from_millis(500)).await;

    // Check voter_4's position before sell
    let voter_4_addrs = truthcoin_nodes
        .voter_4
        .rpc_client
        .get_wallet_addresses()
        .await?;
    let mut voter_4_pre_sell: i64 = 0;
    let mut voter_4_test5_seller: Option<Address> = None;
    for addr in &voter_4_addrs {
        let positions = truthcoin_nodes
            .voter_4
            .rpc_client
            .market_positions(*addr, Some(market_a_id.clone()))
            .await?;
        for pos in &positions.positions {
            if pos.outcome_index == 0 && pos.shares > 0 {
                voter_4_pre_sell += pos.shares;
                if voter_4_test5_seller.is_none() {
                    voter_4_test5_seller = Some(*addr);
                }
            }
        }
    }
    let voter_4_test5_seller =
        voter_4_test5_seller.expect("voter_4 should have outcome 0 shares");
    let voter_4_sell_amt: i64 = 50000;

    truthcoin_nodes
        .voter_4
        .rpc_client
        .market_sell(MarketSellRequest {
            market_id: market_a_id.clone(),
            outcome_index: 0,
            shares_amount: voter_4_sell_amt,
            seller_address: voter_4_test5_seller,
            min_proceeds: Some(0),
            dry_run: None,
        })
        .await?;

    sleep(std::time::Duration::from_secs(2)).await;
    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(2)).await;

    // Sync and refresh
    let issuer_tip = truthcoin_nodes
        .issuer
        .rpc_client
        .get_best_sidechain_block_hash()
        .await?
        .expect("Issuer should have a tip");
    let _sync_result = truthcoin_nodes
        .voter_4
        .rpc_client
        .sync_to_tip(issuer_tip)
        .await;
    truthcoin_nodes.voter_4.rpc_client.refresh_wallet().await?;
    sleep(std::time::Duration::from_secs(1)).await;

    // Verify voter_4 post-sell balance
    let mut voter_4_post_sell: i64 = 0;
    for addr in &voter_4_addrs {
        let positions = truthcoin_nodes
            .voter_4
            .rpc_client
            .market_positions(*addr, Some(market_a_id.clone()))
            .await?;
        for pos in &positions.positions {
            if pos.outcome_index == 0 {
                voter_4_post_sell += pos.shares;
            }
        }
    }
    let voter_4_expected = voter_4_pre_sell - voter_4_sell_amt;
    anyhow::ensure!(
        (voter_4_post_sell - voter_4_expected).abs() < 1,
        "voter_4 post-sell balance {voter_4_post_sell} should be ~{voter_4_expected}"
    );

    // Test 6: Dry run sell (no execution)
    let dry_run_result = truthcoin_nodes
        .voter_3
        .rpc_client
        .market_sell(MarketSellRequest {
            market_id: market_a_id.clone(),
            outcome_index: 0,
            shares_amount: 10000,
            seller_address: voter_3_seller_address,
            min_proceeds: Some(0),
            dry_run: Some(true),
        })
        .await?;

    anyhow::ensure!(
        dry_run_result.txid.is_none(),
        "Dry run should not produce a txid"
    );
    anyhow::ensure!(
        dry_run_result.net_proceeds_sats > 0,
        "Dry run should calculate proceeds"
    );

    // Refresh wallets
    truthcoin_nodes.refresh_all_wallets().await?;
    sleep(std::time::Duration::from_millis(500)).await;

    // Test 8: Single-address sell
    truthcoin_nodes.voter_6.rpc_client.refresh_wallet().await?;
    truthcoin_nodes
        .voter_6
        .rpc_client
        .market_buy(MarketBuyRequest {
            market_id: market_a_id.clone(),
            outcome_index: 1,
            shares_amount: 100000,
            max_cost: Some(100_000_000), // Large buffer to avoid slippage failures
            dry_run: None,
        })
        .await?;

    // Wait for P2P propagation before mining
    sleep(std::time::Duration::from_secs(5)).await;

    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(1)).await;
    truthcoin_nodes.voter_6.rpc_client.refresh_wallet().await?;

    // Find the address that holds the shares
    let voter_6_addresses = truthcoin_nodes
        .voter_6
        .rpc_client
        .get_wallet_addresses()
        .await?;
    let mut seller_address: Option<Address> = None;
    let mut shares_at_address: i64 = 0;

    for addr in &voter_6_addresses {
        let positions = truthcoin_nodes
            .voter_6
            .rpc_client
            .market_positions(*addr, Some(market_a_id.clone()))
            .await?;
        for pos in &positions.positions {
            if pos.outcome_index == 1 && pos.shares > 0 {
                seller_address = Some(*addr);
                shares_at_address = pos.shares;
                break;
            }
        }
        if seller_address.is_some() {
            break;
        }
    }

    let seller_address = seller_address.expect("voter_6 should have shares");
    anyhow::ensure!(
        shares_at_address >= 15000,
        "voter_6 should have at least 15000 shares"
    );

    let sell_amount: i64 = 50000;
    let sell_response = truthcoin_nodes
        .voter_6
        .rpc_client
        .market_sell(MarketSellRequest {
            market_id: market_a_id.clone(),
            outcome_index: 1,
            shares_amount: sell_amount,
            seller_address,
            min_proceeds: Some(0),
            dry_run: None,
        })
        .await?;

    anyhow::ensure!(sell_response.txid.is_some(), "Sell should produce a txid");
    anyhow::ensure!(
        sell_response.net_proceeds_sats > 0,
        "Sell should have positive proceeds"
    );

    // Wait for P2P propagation before mining
    sleep(std::time::Duration::from_secs(2)).await;

    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(2)).await;

    // Sync and refresh
    let issuer_tip = truthcoin_nodes
        .issuer
        .rpc_client
        .get_best_sidechain_block_hash()
        .await?
        .expect("Issuer should have a tip");
    let _sync_result = truthcoin_nodes
        .voter_6
        .rpc_client
        .sync_to_tip(issuer_tip)
        .await;
    truthcoin_nodes.voter_6.rpc_client.refresh_wallet().await?;
    sleep(std::time::Duration::from_secs(1)).await;

    // Verify post-sell balance
    let post_positions = truthcoin_nodes
        .voter_6
        .rpc_client
        .market_positions(seller_address, Some(market_a_id.clone()))
        .await?;
    let voter_6_post_sell = post_positions
        .positions
        .iter()
        .find(|p| p.outcome_index == 1)
        .map(|p| p.shares)
        .unwrap_or(0);

    let expected_remaining = shares_at_address - sell_amount;
    anyhow::ensure!(
        (voter_6_post_sell - expected_remaining).abs() < 1,
        "voter_6 post-sell balance {voter_6_post_sell} should be ~{expected_remaining} (had {shares_at_address} - sold {sell_amount})"
    );

    // Refresh all wallets before final verification
    truthcoin_nodes.refresh_all_wallets().await?;
    sleep(std::time::Duration::from_millis(500)).await;

    // Trade on Market D (2x2)
    truthcoin_nodes.refresh_all_wallets().await?;
    truthcoin_nodes
        .voter_3
        .rpc_client
        .market_buy(MarketBuyRequest {
            market_id: market_d_id.clone(),
            outcome_index: 0,
            shares_amount: 25000,
            max_cost: Some(10_000_000), // Large buffer to avoid slippage failures
            dry_run: None,
        })
        .await?;
    truthcoin_nodes
        .voter_4
        .rpc_client
        .market_buy(MarketBuyRequest {
            market_id: market_d_id.clone(),
            outcome_index: 3,
            shares_amount: 20000,
            max_cost: Some(10_000_000), // Large buffer to avoid slippage failures
            dry_run: None,
        })
        .await?;
    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(1)).await;

    // Vector trades on Market D move several outcomes in one transaction
    let voter_3_rpc = &truthcoin_nodes.voter_3.rpc_client;
    voter_3_rpc.refresh_wallet().await?;
    let mut d_holder = None;
    for address in voter_3_rpc.get_wallet_addresses().await? {
        let holdings =
            market_holdings(&truthcoin_nodes.issuer, address, &market_d_id)
                .await?;
        if holdings.get(&0).is_some_and(|shares| *shares >= 25_000) {
            d_holder = Some(address);
        }
    }
    let d_holder = d_holder
        .ok_or_else(|| anyhow::anyhow!("voter_3 holds no Market D shares"))?;
    let leg = |outcome_index, shares| ShareDelta {
        outcome_index,
        shares,
    };
    let d_trade = |deltas, max_cost, dry_run| MarketTradeRequest {
        market_id: market_d_id.clone(),
        deltas,
        trader_address: Some(d_holder),
        max_cost,
        dry_run: Some(dry_run),
    };
    assert!(
        voter_3_rpc
            .market_trade(d_trade(
                vec![leg(1, 100), leg(1, 100)],
                Some(10_000_000),
                false
            ))
            .await
            .is_err()
    );
    assert!(
        voter_3_rpc
            .market_trade(d_trade(vec![leg(0, -25_001)], Some(0), false))
            .await
            .is_err()
    );
    for deltas in [
        vec![leg(1, 5_000), leg(2, 5_000)],
        vec![leg(0, -2_000), leg(3, 1_000)],
    ] {
        truthcoin_nodes
            .settle_mempools(&mut enforcer_post_setup)
            .await?;
        let holdings_before =
            market_holdings(&truthcoin_nodes.issuer, d_holder, &market_d_id)
                .await?;
        let treasury_before = truthcoin_nodes
            .issuer
            .rpc_client
            .market_get(market_d_id.clone())
            .await?
            .ok_or_else(|| anyhow::anyhow!("Market D not found"))?
            .treasury_sats;
        let quote = voter_3_rpc
            .market_trade(d_trade(deltas.clone(), None, true))
            .await?;
        let sent = voter_3_rpc
            .market_trade(d_trade(
                deltas.clone(),
                Some(quote.net_cost_sats),
                false,
            ))
            .await?;
        anyhow::ensure!(
            sent.txid.is_some() && sent.net_cost_sats == quote.net_cost_sats
        );
        sleep(std::time::Duration::from_millis(500)).await;
        truthcoin_nodes
            .settle_mempools(&mut enforcer_post_setup)
            .await?;
        let holdings_after =
            market_holdings(&truthcoin_nodes.issuer, d_holder, &market_d_id)
                .await?;
        for delta in &deltas {
            let outcome = delta.outcome_index as usize;
            anyhow::ensure!(
                holdings_after.get(&outcome).copied().unwrap_or(0)
                    == holdings_before.get(&outcome).copied().unwrap_or(0)
                        + delta.shares,
                "Market D outcome {outcome} did not move by {}",
                delta.shares
            );
        }
        let treasury_after = truthcoin_nodes
            .issuer
            .rpc_client
            .market_get(market_d_id.clone())
            .await?
            .ok_or_else(|| anyhow::anyhow!("Market D not found"))?
            .treasury_sats;
        anyhow::ensure!(
            treasury_after as i64 - treasury_before as i64
                == quote.buy_cost_sats as i64 - quote.sell_gross_sats as i64
        );
    }

    // Trade on Market F (256 outcomes)
    truthcoin_nodes.refresh_all_wallets().await?;
    for (voter, outcome_idx) in [
        (&truthcoin_nodes.voter_5, 0usize),
        (&truthcoin_nodes.voter_6, 255usize),
    ] {
        voter
            .rpc_client
            .market_buy(MarketBuyRequest {
                market_id: market_f_id.clone(),
                outcome_index: outcome_idx,
                shares_amount: 5000,
                max_cost: Some(10_000_000), // Large buffer to avoid slippage failures
                dry_run: None,
            })
            .await?;
    }
    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(1)).await;

    // Trade on Market G
    truthcoin_nodes.voter_3.rpc_client.refresh_wallet().await?;
    truthcoin_nodes
        .voter_3
        .rpc_client
        .market_buy(MarketBuyRequest {
            market_id: market_g_id.clone(),
            outcome_index: 0,
            shares_amount: 20000,
            max_cost: Some(10_000_000), // Large buffer to avoid slippage failures
            dry_run: None,
        })
        .await?;
    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(1)).await;

    // Trade on Market H
    truthcoin_nodes.voter_4.rpc_client.refresh_wallet().await?;
    truthcoin_nodes
        .voter_4
        .rpc_client
        .market_buy(MarketBuyRequest {
            market_id: market_h_id.clone(),
            outcome_index: 3,
            shares_amount: 20000,
            max_cost: Some(10_000_000), // Large buffer to avoid slippage failures
            dry_run: None,
        })
        .await?;
    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(1)).await;

    // Trade on Market I
    truthcoin_nodes.voter_5.rpc_client.refresh_wallet().await?;
    truthcoin_nodes
        .voter_5
        .rpc_client
        .market_buy(MarketBuyRequest {
            market_id: market_i_id.clone(),
            outcome_index: 3,
            shares_amount: 20000,
            max_cost: Some(10_000_000), // Large buffer to avoid slippage failures
            dry_run: None,
        })
        .await?;
    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(1)).await;

    // Verify LMSR invariants after trading
    for (market_id, market_name) in [
        (&market_a_id, "A"),
        (&market_b_id, "B"),
        (&market_d_id, "D"),
        (&market_f_id, "F"),
        (&market_g_id, "G"),
        (&market_h_id, "H"),
        (&market_i_id, "I"),
    ] {
        let market_data = truthcoin_nodes
            .issuer
            .rpc_client
            .market_get(market_id.clone())
            .await?
            .ok_or_else(|| anyhow::anyhow!("Market {market_name} not found"))?;

        let price_sum: f64 = market_data.outcomes.iter().map(|o| o.price).sum();

        anyhow::ensure!(
            (price_sum - 1.0).abs() < expected::PRICE_SUM_TOLERANCE,
            "LMSR invariant violated for market {market_name}: prices sum to {price_sum}"
        );

        let price_history = truthcoin_nodes
            .issuer
            .rpc_client
            .market_price_history(market_id.clone())
            .await?;
        let (first_point, last_point) =
            price_history.first().zip(price_history.last()).ok_or_else(
                || anyhow::anyhow!("Market {market_name} has no price history"),
            )?;
        anyhow::ensure!(
            first_point.height == market_data.created_at_height,
            "Market {market_name} price history starts at block {}, not at creation block {}",
            first_point.height,
            market_data.created_at_height
        );
        anyhow::ensure!(
            last_point.prices.len() == market_data.outcomes.len()
                && last_point.prices.iter().zip(&market_data.outcomes).all(
                    |(price, outcome)| (price - outcome.price).abs() < 1e-9
                ),
            "Market {market_name} price history ends at {:?}, not at the market_get prices",
            last_point.prices
        );
    }

    tracing::info!("✓ Phase 11: Trading completed");

    // Advance to voting period and submit votes

    // Advance to voting period for our test period (need to mine blocks)
    // Periods are 10 blocks each: Period N voting happens in blocks N*10 to N*10+9
    let current_height =
        truthcoin_nodes.issuer.rpc_client.getblockcount().await?;
    let voting_period_start = (test_period * 10) + 1;
    let blocks_needed = voting_period_start.saturating_sub(current_height);

    for _ in 0..blocks_needed {
        truthcoin_nodes
            .issuer
            .bmm_single(&mut enforcer_post_setup)
            .await?;
        sleep(std::time::Duration::from_millis(100)).await;
    }

    sleep(std::time::Duration::from_secs(2)).await;

    // Sync all voters to the issuer's tip before voting
    let issuer_tip = truthcoin_nodes
        .issuer
        .rpc_client
        .get_best_sidechain_block_hash()
        .await?
        .expect("Issuer should have a tip after advancing to voting period");

    for voter in [
        &truthcoin_nodes.voter_0,
        &truthcoin_nodes.voter_1,
        &truthcoin_nodes.voter_2,
        &truthcoin_nodes.voter_3,
        &truthcoin_nodes.voter_4,
        &truthcoin_nodes.voter_5,
        &truthcoin_nodes.voter_6,
    ] {
        drop(voter.rpc_client.sync_to_tip(issuer_tip).await);
        voter.rpc_client.refresh_wallet().await?;
    }
    sleep(std::time::Duration::from_secs(1)).await;

    // Verify decisions are in voting state
    let voting_decisions = truthcoin_nodes
        .issuer
        .rpc_client
        .decision_list(Some(DecisionFilter {
            period: Some(test_period),
            status: Some(DecisionState::Voting),
        }))
        .await?;

    anyhow::ensure!(
        !voting_decisions.is_empty(),
        "Expected decisions in voting state for period {test_period}"
    );

    // Prepare vote values
    let btc_min = expected_phase2::scaled::BTC_PRICE_MIN;
    let btc_max = expected_phase2::scaled::BTC_PRICE_MAX;
    let btc_range = btc_max - btc_min;

    // ETH/BTC ratio range: 0 to 100 (representing 0.00 to 0.10)
    let eth_btc_min = 0.0_f64;
    let eth_btc_max = 100.0_f64;
    let eth_btc_range = eth_btc_max - eth_btc_min;

    let vote_matrix: Vec<Vec<(String, f64)>> = vec![
        // Voter 0: BTC $152,500, ETH/BTC 0.05, Candidate A (idx 0), Ethereum (idx 0), all binary YES
        vec![
            (scaled_dec_0.clone(), btc_min + 0.75 * btc_range),
            (scaled_dec_1.clone(), eth_btc_min + 0.50 * eth_btc_range),
            (cat_dec_10.clone(), 0.0), // Candidate A (option index 0)
            (cat_dec_20.clone(), 0.0), // Ethereum (option index 0)
            (bin_dec_30.clone(), 1.0), // Inflation > 3%: YES
            (bin_dec_31.clone(), 1.0), // Fed cuts: YES
            (bin_dec_32.clone(), 1.0), // Unemployment: YES
            (bin_dec_33.clone(), 1.0), // GDP growth: YES
            (bin_dec_34.clone(), 1.0), // Housing: YES
            (bin_dec_35.clone(), 1.0), // Consumer conf: YES
            (bin_dec_36.clone(), 1.0), // Retail: YES
            (bin_dec_37.clone(), 1.0), // Manufacturing: YES
        ],
        // Voter 1: BTC $162,000, ETH/BTC 0.06, Candidate A, Ethereum
        vec![
            (scaled_dec_0.clone(), btc_min + 0.80 * btc_range),
            (scaled_dec_1.clone(), eth_btc_min + 0.60 * eth_btc_range),
            (cat_dec_10.clone(), 0.0), // Candidate A
            (cat_dec_20.clone(), 0.0), // Ethereum
            (bin_dec_30.clone(), 1.0),
            (bin_dec_31.clone(), 1.0),
            (bin_dec_32.clone(), 1.0),
            (bin_dec_33.clone(), 1.0),
            (bin_dec_34.clone(), 1.0),
            (bin_dec_35.clone(), 1.0),
            (bin_dec_36.clone(), 1.0),
            (bin_dec_37.clone(), 1.0),
        ],
        // Voter 2: BTC $143,000, ETH/BTC 0.04, Candidate A, Ethereum
        vec![
            (scaled_dec_0.clone(), btc_min + 0.70 * btc_range),
            (scaled_dec_1.clone(), eth_btc_min + 0.40 * eth_btc_range),
            (cat_dec_10.clone(), 0.0), // Candidate A
            (cat_dec_20.clone(), 0.0), // Ethereum
            (bin_dec_30.clone(), 1.0),
            (bin_dec_31.clone(), 1.0),
            (bin_dec_32.clone(), 1.0),
            (bin_dec_33.clone(), 1.0),
            (bin_dec_34.clone(), 1.0),
            (bin_dec_35.clone(), 1.0),
            (bin_dec_36.clone(), 1.0),
            (bin_dec_37.clone(), 1.0),
        ],
        // Voter 3: BTC $152,500, ETH/BTC 0.05, Candidate B (minority), Solana (minority), mixed binary
        vec![
            (scaled_dec_0.clone(), btc_min + 0.75 * btc_range),
            (scaled_dec_1.clone(), eth_btc_min + 0.50 * eth_btc_range),
            (cat_dec_10.clone(), 1.0), // Candidate B (option index 1, minority)
            (cat_dec_20.clone(), 1.0), // Solana (option index 1, minority)
            (bin_dec_30.clone(), 1.0),
            (bin_dec_31.clone(), 1.0),
            (bin_dec_32.clone(), 0.0), // NO
            (bin_dec_33.clone(), 1.0),
            (bin_dec_34.clone(), 0.0), // NO
            (bin_dec_35.clone(), 0.0), // NO
            (bin_dec_36.clone(), 0.0), // NO
            (bin_dec_37.clone(), 0.0), // NO
        ],
        // Voter 4: BTC $158,200, ETH/BTC 0.055, Candidate A, Ethereum
        vec![
            (scaled_dec_0.clone(), btc_min + 0.78 * btc_range),
            (scaled_dec_1.clone(), eth_btc_min + 0.55 * eth_btc_range),
            (cat_dec_10.clone(), 0.0), // Candidate A
            (cat_dec_20.clone(), 0.0), // Ethereum
            (bin_dec_30.clone(), 1.0),
            (bin_dec_31.clone(), 1.0),
            (bin_dec_32.clone(), 0.0), // NO
            (bin_dec_33.clone(), 1.0),
            (bin_dec_34.clone(), 0.0), // NO
            (bin_dec_35.clone(), 0.0), // NO
            (bin_dec_36.clone(), 0.0), // NO
            (bin_dec_37.clone(), 0.0), // NO
        ],
        // Voter 5: BTC $154,400, ETH/BTC 0.052, Candidate A, Ethereum
        vec![
            (scaled_dec_0.clone(), btc_min + 0.76 * btc_range),
            (scaled_dec_1.clone(), eth_btc_min + 0.52 * eth_btc_range),
            (cat_dec_10.clone(), 0.0), // Candidate A
            (cat_dec_20.clone(), 0.0), // Ethereum
            (bin_dec_30.clone(), 1.0),
            (bin_dec_31.clone(), 1.0),
            (bin_dec_32.clone(), 0.0), // NO
            (bin_dec_33.clone(), 0.0), // NO (minority on this one)
            (bin_dec_34.clone(), 0.0), // NO
            (bin_dec_35.clone(), 0.0), // NO
            (bin_dec_36.clone(), 0.0), // NO
            (bin_dec_37.clone(), 0.0), // NO
        ],
        // Voter 6: BTC $150,600, ETH/BTC 0.048, Candidate A, Ethereum
        vec![
            (scaled_dec_0.clone(), btc_min + 0.74 * btc_range),
            (scaled_dec_1.clone(), eth_btc_min + 0.48 * eth_btc_range),
            (cat_dec_10.clone(), 0.0), // Candidate A
            (cat_dec_20.clone(), 0.0), // Ethereum
            (bin_dec_30.clone(), 1.0),
            (bin_dec_31.clone(), 1.0),
            (bin_dec_32.clone(), 0.0), // NO
            (bin_dec_33.clone(), 0.0), // NO
            (bin_dec_34.clone(), 0.0), // NO
            (bin_dec_35.clone(), 0.0), // NO
            (bin_dec_36.clone(), 0.0), // NO
            (bin_dec_37.clone(), 0.0), // NO
        ],
    ];

    // Submit votes
    for (voter_idx, votes) in vote_matrix.iter().enumerate() {
        let voter = match voter_idx {
            0 => &truthcoin_nodes.voter_0,
            1 => &truthcoin_nodes.voter_1,
            2 => &truthcoin_nodes.voter_2,
            3 => &truthcoin_nodes.voter_3,
            4 => &truthcoin_nodes.voter_4,
            5 => &truthcoin_nodes.voter_5,
            6 => &truthcoin_nodes.voter_6,
            _ => unreachable!(),
        };

        let vote_items: Vec<BallotItem> = votes
            .iter()
            .map(|(decision_id, value)| BallotItem {
                decision_id: decision_id.clone(),
                vote_value: (voter_idx != 6 || *decision_id != bin_dec_30)
                    .then_some(*value),
            })
            .collect();

        voter.rpc_client.vote_submit(vote_items, None, None).await?;
    }

    let misaligned = vec![BallotItem {
        decision_id: scaled_dec_0.clone(),
        vote_value: Some(152_557.0),
    }];
    assert!(
        truthcoin_nodes
            .voter_0
            .rpc_client
            .vote_submit(misaligned, None, None)
            .await
            .is_err()
    );

    sleep(std::time::Duration::from_millis(500)).await;
    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(2)).await;

    tracing::info!("✓ Phase 12: Voting completed");

    // Close voting period, then resolve with the revealed ballots
    truthcoin_nodes
        .mine_until_revealing(&mut enforcer_post_setup, test_period)
        .await?;
    truthcoin_nodes.reveal_ballots(test_period + 1).await?;
    truthcoin_nodes.wait_for_reveals(vote_matrix.len()).await?;
    truthcoin_nodes
        .issuer
        .bmm_single(&mut enforcer_post_setup)
        .await?;
    sleep(std::time::Duration::from_secs(2)).await;

    let inconclusive_votes = truthcoin_nodes
        .issuer
        .rpc_client
        .vote_list(VoteFilter {
            voter: Some(voter_addresses[6]),
            decision_id: None,
            period_id: Some(test_period + 1),
        })
        .await?;
    anyhow::ensure!(inconclusive_votes.len() == vote_matrix[6].len());
    anyhow::ensure!(inconclusive_votes.iter().any(|vote| {
        vote.decision_id == bin_dec_30 && vote.vote_value == 0.5
    }));
    let inconclusive_outcome = truthcoin_nodes
        .issuer
        .rpc_client
        .vote_period(Some(test_period + 1))
        .await?
        .and_then(|info| info.consensus)
        .and_then(|consensus| consensus.outcomes.get(&bin_dec_30).copied());
    anyhow::ensure!(
        inconclusive_outcome == Some(expected_phase2::binary::EXPECTED_BIN_30)
    );

    // Verify consensus results for the period the decisions were voted in
    let test_period_id = test_period + 1;
    let period_info = truthcoin_nodes
        .issuer
        .rpc_client
        .vote_period(Some(test_period_id))
        .await?;
    anyhow::ensure!(
        period_info
            .as_ref()
            .is_some_and(|info| info.consensus.is_some()),
        "voting period {test_period_id} has no consensus"
    );
    check_simulation_matches(&truthcoin_nodes.issuer, test_period_id).await?;

    if let Some(info) = &period_info
        && let Some(consensus) = &info.consensus
    {
        // Verify scaled decisions
        if let Some(&outcome) = consensus.outcomes.get(&scaled_dec_0) {
            debug_helpers::assert_float_eq(
                outcome,
                btc_min
                    + expected_phase2::scaled::EXPECTED_BTC_CONSENSUS
                        * btc_range,
                expected_phase2::FLOAT_TOLERANCE,
                "Scaled BTC consensus",
            )?;
        }

        if let Some(&outcome) = consensus.outcomes.get(&scaled_dec_1) {
            debug_helpers::assert_float_eq(
                outcome,
                eth_btc_min
                    + expected_phase2::scaled::EXPECTED_ETH_BTC_CONSENSUS
                        * eth_btc_range,
                expected_phase2::FLOAT_TOLERANCE,
                "Scaled ETH/BTC consensus",
            )?;
        }

        // Verify categorical decisions (single decision per category, outcome = winning option index)
        let cat_expectations = [
            (
                &cat_dec_10,
                expected_phase2::categorical::EXPECTED_CAT_ELECTION,
                "Election",
            ),
            (
                &cat_dec_20,
                expected_phase2::categorical::EXPECTED_CAT_TVL,
                "TVL",
            ),
        ];

        for (decision_id, expected, name) in cat_expectations {
            if let Some(&outcome) = consensus.outcomes.get(decision_id) {
                debug_helpers::assert_float_eq(
                    outcome,
                    expected,
                    expected_phase2::FLOAT_TOLERANCE,
                    &format!("Categorical {name} consensus"),
                )?;
            }
        }

        // Verify binary decisions
        let bin_expectations = [
            (
                &bin_dec_30,
                expected_phase2::binary::EXPECTED_BIN_30,
                "Inflation>3%",
            ),
            (
                &bin_dec_31,
                expected_phase2::binary::EXPECTED_BIN_31,
                "Fed cuts",
            ),
            (
                &bin_dec_32,
                expected_phase2::binary::EXPECTED_BIN_32,
                "Unemployment",
            ),
            (
                &bin_dec_33,
                expected_phase2::binary::EXPECTED_BIN_33,
                "GDP growth",
            ),
            (
                &bin_dec_34,
                expected_phase2::binary::EXPECTED_BIN_34,
                "Housing",
            ),
            (
                &bin_dec_35,
                expected_phase2::binary::EXPECTED_BIN_35,
                "Consumer conf",
            ),
            (
                &bin_dec_36,
                expected_phase2::binary::EXPECTED_BIN_36,
                "Retail",
            ),
            (
                &bin_dec_37,
                expected_phase2::binary::EXPECTED_BIN_37,
                "Manufacturing",
            ),
        ];

        for (decision_id, expected, name) in bin_expectations {
            if let Some(&outcome) = consensus.outcomes.get(decision_id) {
                debug_helpers::assert_float_eq(
                    outcome,
                    expected,
                    expected_phase2::FLOAT_TOLERANCE,
                    &format!("Binary {name} consensus"),
                )?;
            }
        }
    }

    // Verify markets settled
    let market_a_data = truthcoin_nodes
        .issuer
        .rpc_client
        .market_get(market_a_id.clone())
        .await?
        .ok_or_else(|| anyhow::anyhow!("Market A not found"))?;

    debug_helpers::assert_outcome_count(
        &market_a_data,
        expected_phase2::markets::MARKET_A_OUTCOMES,
        "Market A (Scaled)",
    )?;
    debug_helpers::assert_lmsr_invariant(&market_a_data, "Market A (Scaled)")?;

    // Market B: 3-way categorical (3 outcomes)
    let market_b_data = truthcoin_nodes
        .issuer
        .rpc_client
        .market_get(market_b_id.clone())
        .await?
        .ok_or_else(|| anyhow::anyhow!("Market B not found"))?;

    debug_helpers::assert_outcome_count(
        &market_b_data,
        expected_phase2::markets::MARKET_B_OUTCOMES,
        "Market B (3-way Cat)",
    )?;
    debug_helpers::assert_lmsr_invariant(
        &market_b_data,
        "Market B (3-way Cat)",
    )?;

    // Market C: 4-way categorical (5 outcomes: 4 options + residual)
    let market_c_data = truthcoin_nodes
        .issuer
        .rpc_client
        .market_get(market_c_id.clone())
        .await?
        .ok_or_else(|| anyhow::anyhow!("Market C not found"))?;

    debug_helpers::assert_outcome_count(
        &market_c_data,
        expected_phase2::markets::MARKET_C_OUTCOMES,
        "Market C (4-way Cat)",
    )?;
    debug_helpers::assert_lmsr_invariant(
        &market_c_data,
        "Market C (4-way Cat)",
    )?;

    // Market D: 2×2 binary (4 outcomes)
    let market_d_data = truthcoin_nodes
        .issuer
        .rpc_client
        .market_get(market_d_id.clone())
        .await?
        .ok_or_else(|| anyhow::anyhow!("Market D not found"))?;

    debug_helpers::assert_outcome_count(
        &market_d_data,
        expected_phase2::markets::MARKET_D_OUTCOMES,
        "Market D (2×2 Binary)",
    )?;
    debug_helpers::assert_lmsr_invariant(
        &market_d_data,
        "Market D (2×2 Binary)",
    )?;

    // Market E: 2×2×2 binary (8 outcomes)
    let market_e_data = truthcoin_nodes
        .issuer
        .rpc_client
        .market_get(market_e_id.clone())
        .await?
        .ok_or_else(|| anyhow::anyhow!("Market E not found"))?;

    debug_helpers::assert_outcome_count(
        &market_e_data,
        expected_phase2::markets::MARKET_E_OUTCOMES,
        "Market E (2×2×2 Binary)",
    )?;
    debug_helpers::assert_lmsr_invariant(
        &market_e_data,
        "Market E (2×2×2 Binary)",
    )?;

    // Market F: 8-dimensional binary (256 outcomes)
    let market_f_data = truthcoin_nodes
        .issuer
        .rpc_client
        .market_get(market_f_id.clone())
        .await?
        .ok_or_else(|| anyhow::anyhow!("Market F not found"))?;

    debug_helpers::assert_outcome_count(
        &market_f_data,
        expected_phase2::markets::MARKET_F_OUTCOMES,
        "Market F (8-dim Binary)",
    )?;
    debug_helpers::assert_lmsr_invariant(
        &market_f_data,
        "Market F (8-dim Binary)",
    )?;

    // Market G: Scaled × Binary (4 outcomes)
    let market_g_data = truthcoin_nodes
        .issuer
        .rpc_client
        .market_get(market_g_id.clone())
        .await?
        .ok_or_else(|| anyhow::anyhow!("Market G not found"))?;

    debug_helpers::assert_outcome_count(
        &market_g_data,
        expected_phase2::markets::MARKET_G_OUTCOMES,
        "Market G (Scaled×Binary)",
    )?;
    debug_helpers::assert_lmsr_invariant(
        &market_g_data,
        "Market G (Scaled×Binary)",
    )?;

    // Market H: Scaled × Categorical (8 outcomes)
    let market_h_data = truthcoin_nodes
        .issuer
        .rpc_client
        .market_get(market_h_id.clone())
        .await?
        .ok_or_else(|| anyhow::anyhow!("Market H not found"))?;

    debug_helpers::assert_outcome_count(
        &market_h_data,
        expected_phase2::markets::MARKET_H_OUTCOMES,
        "Market H (Scaled×Cat)",
    )?;
    debug_helpers::assert_lmsr_invariant(
        &market_h_data,
        "Market H (Scaled×Cat)",
    )?;

    // Market I: Scaled × Scaled (4 outcomes)
    let market_i_data = truthcoin_nodes
        .issuer
        .rpc_client
        .market_get(market_i_id.clone())
        .await?
        .ok_or_else(|| anyhow::anyhow!("Market I not found"))?;

    debug_helpers::assert_outcome_count(
        &market_i_data,
        expected_phase2::markets::MARKET_I_OUTCOMES,
        "Market I (Scaled×Scaled)",
    )?;
    debug_helpers::assert_lmsr_invariant(
        &market_i_data,
        "Market I (Scaled×Scaled)",
    )?;

    // Market J: Scaled × Binary × Binary × Categorical (32 outcomes)
    let market_j_data = truthcoin_nodes
        .issuer
        .rpc_client
        .market_get(market_j_id.clone())
        .await?
        .ok_or_else(|| anyhow::anyhow!("Market J not found"))?;

    debug_helpers::assert_outcome_count(
        &market_j_data,
        expected_phase2::markets::MARKET_J_OUTCOMES,
        "Market J (Ultimate Mixed)",
    )?;
    debug_helpers::assert_lmsr_invariant(
        &market_j_data,
        "Market J (Ultimate Mixed)",
    )?;

    // Verify market states and treasury
    for (market_id, market_data, _label) in [
        (&market_a_id, &market_a_data, "Market A"),
        (&market_b_id, &market_b_data, "Market B"),
        (&market_c_id, &market_c_data, "Market C"),
        (&market_d_id, &market_d_data, "Market D"),
        (&market_e_id, &market_e_data, "Market E"),
        (&market_f_id, &market_f_data, "Market F"),
        (&market_g_id, &market_g_data, "Market G"),
        (&market_h_id, &market_h_data, "Market H"),
        (&market_i_id, &market_i_data, "Market I"),
        (&market_j_id, &market_j_data, "Market J"),
    ] {
        debug_helpers::assert_treasury_zero(market_data, market_id)?;
    }

    tracing::info!("✓ Phase 13: Period resolution completed");

    // Verify reputation conservation across Phase 2 consensus
    let mut phase2_post_rep: HashMap<Address, Votecoin> = HashMap::new();
    for &voter_addr in &voter_addresses {
        let rep = truthcoin_nodes
            .issuer
            .rpc_client
            .votecoin_balance(voter_addr)
            .await?;
        phase2_post_rep.insert(voter_addr, rep);
    }
    let phase2_total: i64 =
        phase2_post_rep.values().map(|units| units.0 as i64).sum();
    anyhow::ensure!(
        (phase2_total - total_pre).abs() < expected::REPUTATION_TOLERANCE,
        "Reputation conservation violated across Phase 2 consensus: \
         initial={total_pre}, phase2_post={phase2_total}, \
         diff={}",
        (phase2_total - total_pre).abs()
    );

    // Verify no orphaned market UTXOs
    let final_utxos = truthcoin_nodes.issuer.rpc_client.list_utxos().await?;
    let remaining_treasury =
        utxo_verification::get_market_treasury_utxos(&final_utxos);
    let remaining_fees =
        utxo_verification::get_market_author_fee_utxos(&final_utxos);

    // Check that settled markets have no remaining UTXOs
    for market_id in [
        &market_a_id,
        &market_b_id,
        &market_c_id,
        &market_d_id,
        &market_e_id,
        &market_f_id,
        &market_g_id,
        &market_h_id,
        &market_i_id,
        &market_j_id,
    ] {
        let market_data = truthcoin_nodes
            .issuer
            .rpc_client
            .market_get(market_id.clone())
            .await?
            .ok_or_else(|| anyhow::anyhow!("Market not found"))?;

        if market_data.state == MarketStatus::Settled {
            anyhow::ensure!(
                !remaining_treasury.contains_key(market_id),
                "Settled market {market_id} should not have remaining treasury UTXO"
            );
            anyhow::ensure!(
                !remaining_fees.contains_key(market_id),
                "Settled market {market_id} should not have remaining fee UTXO"
            );
        }
    }

    tracing::info!("✓ All phases completed successfully");

    // ==========================================================================
    // Phase 14: Reprice exercise — drive p_period UP with sales, then DOWN
    // ==========================================================================
    //
    // Pick the latest claimable period (current_period + 19), which was
    // freshly seeded at the most recent transition with mints=1 and a
    // narrow 25-slot window. Claim ~80% of the unlocked slots: with sales
    // exceeding the 50% midpoint, the reprice formula moves p_period UP off
    // the floor. Then stop claiming and BMM across a reprice interval with
    // zero sales — p_period drops back. This is a smoke-level check that
    // both directions of the reprice curve are wired correctly; a dedicated
    // reprice test could exercise the math more thoroughly.

    truthcoin_nodes.issuer.rpc_client.refresh_wallet().await?;
    sleep(std::time::Duration::from_secs(1)).await;

    let status_pre_reprice =
        truthcoin_nodes.issuer.rpc_client.decision_status().await?;
    let exercise_period = status_pre_reprice.current_period + 19;

    let pricing_pre_exercise = truthcoin_nodes
        .issuer
        .rpc_client
        .decision_listing_fee(exercise_period)
        .await?;
    anyhow::ensure!(
        pricing_pre_exercise.period_capacity >= 5,
        "Late period {exercise_period} has period_capacity={}, \
         too small to exercise reprice",
        pricing_pre_exercise.period_capacity
    );

    let claim_count = (pricing_pre_exercise.period_capacity * 4 / 5) as u32;

    for i in 0..claim_count {
        truthcoin_nodes
            .issuer
            .rpc_client
            .decision_claim(DecisionClaimRequest {
                decision_type: "binary".to_string(),
                decisions: vec![DecisionClaimItem {
                    period_index: exercise_period,
                    header: format!("reprice exercise {i}"),
                    description: None,
                    option_0_label: None,
                    option_1_label: None,
                    option_labels: None,
                    tags: None,
                }],
                min: None,
                max: None,
                increment: None,
                fee_rate: None,
                max_listing_fee_sats: None,
            })
            .await?;
        sleep(std::time::Duration::from_millis(200)).await;
    }

    // BMM one block at a time until a reprice covers the confirmed claims
    // (REPRICE_INTERVAL=2 in testing config), and read p_period before a
    // later zero-sales reprice can pull it back down.
    let mut repriced = None;
    for _ in 0..4 {
        truthcoin_nodes
            .issuer
            .bmm_single(&mut enforcer_post_setup)
            .await?;
        sleep(std::time::Duration::from_millis(500)).await;
        let pricing = truthcoin_nodes
            .issuer
            .rpc_client
            .decision_listing_fee(exercise_period)
            .await?;
        if pricing.claimed >= u64::from(claim_count)
            && pricing.last_reprice_block
                > pricing_pre_exercise.last_reprice_block
        {
            repriced = Some(pricing);
            break;
        }
    }
    let pricing_after_claims = repriced.ok_or_else(|| {
        anyhow::anyhow!(
            "no reprice covered the claims in period {exercise_period}"
        )
    })?;
    anyhow::ensure!(
        pricing_after_claims.claimed >= u64::from(claim_count),
        "Expected at least {claim_count} claims, got {}",
        pricing_after_claims.claimed
    );
    anyhow::ensure!(
        pricing_after_claims.p_period > pricing_pre_exercise.p_period,
        "p_period should rise after sales > 50%: pre={} post={}",
        pricing_pre_exercise.p_period,
        pricing_after_claims.p_period
    );
    tracing::info!(
        "✓ Reprice up: period {exercise_period} p_period {} → {} \
         after {} sales of {}",
        pricing_pre_exercise.p_period,
        pricing_after_claims.p_period,
        pricing_after_claims.claimed,
        pricing_pre_exercise.period_capacity
    );

    // Stop claiming. BMM 4 blocks (≥2 reprice intervals) so a zero-sales
    // reprice fires and p_period drops back toward floor.
    truthcoin_nodes
        .issuer
        .bmm(&mut enforcer_post_setup, 4)
        .await?;
    sleep(std::time::Duration::from_millis(500)).await;

    let pricing_after_decay = truthcoin_nodes
        .issuer
        .rpc_client
        .decision_listing_fee(exercise_period)
        .await?;
    anyhow::ensure!(
        pricing_after_decay.p_period < pricing_after_claims.p_period
            || pricing_after_decay.p_period == pricing_after_decay.p_floor,
        "p_period should drop after zero-sales reprice (or sit at floor): \
         was {} now {} (floor={})",
        pricing_after_claims.p_period,
        pricing_after_decay.p_period,
        pricing_after_decay.p_floor
    );
    anyhow::ensure!(
        pricing_after_decay.p_period >= pricing_after_decay.p_floor,
        "Floor honored: p_period {} >= p_floor {}",
        pricing_after_decay.p_period,
        pricing_after_decay.p_floor
    );
    tracing::info!(
        "✓ Reprice down: period {exercise_period} p_period {} → {} \
         after zero-sales blocks (floor={})",
        pricing_after_claims.p_period,
        pricing_after_decay.p_period,
        pricing_after_decay.p_floor
    );

    {
        drop(truthcoin_nodes);
        drop(enforcer_post_setup.tasks);
        sleep(std::time::Duration::from_secs(1)).await;
        enforcer_post_setup.directories.base_dir.cleanup()?;
    }
    Ok(())
}

async fn roundtrip(bin_paths: BinPaths) -> anyhow::Result<()> {
    let (res_tx, mut res_rx) = mpsc::unbounded();
    let _test_task: AbortOnDrop<()> = tokio::task::spawn({
        let res_tx = res_tx.clone();
        async move {
            let res = roundtrip_task(bin_paths, res_tx.clone()).await;
            let _send_err: Result<(), _> = res_tx.unbounded_send(res);
        }
        .in_current_span()
    })
    .into();
    res_rx.next().await.ok_or_else(|| {
        anyhow::anyhow!("Unexpected end of test task result stream")
    })?
}

pub fn roundtrip_trial(
    bin_paths: BinPaths,
    file_registry: TestFileRegistry,
    failure_collector: TestFailureCollector,
) -> AsyncTrial<BoxFuture<'static, anyhow::Result<()>>> {
    AsyncTrial::new(
        "roundtrip",
        roundtrip(bin_paths).boxed(),
        file_registry,
        failure_collector,
    )
}
