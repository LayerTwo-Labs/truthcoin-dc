//! Types of the prediction market RPC methods

use serde::{Deserialize, Serialize};
use truthcoin_dc_types::{
    Address, BlockHash, ShareDelta, Txid, Votecoin, decision::DecisionType,
    market::MarketState,
};
use utoipa::ToSchema;

pub use truthcoin_dc_types::decision::DecisionState;

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct DecisionFilter {
    pub period: Option<u32>,
    pub status: Option<DecisionState>,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct DecisionListItem {
    pub decision_id_hex: String,
    pub period_index: u32,
    pub decision_index: u32,
    pub state: DecisionState,
    pub decision: Option<DecisionInfo>,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct MarketBuyRequest {
    pub market_id: String,
    pub outcome_index: usize,
    pub shares_amount: i64,
    /// The most the buy may cost, as LMSR cost plus trading fee. The miner
    /// fee, the larger of 1,000 sats and 1 sat/byte, comes on top.
    pub max_cost: Option<u64>,
    pub dry_run: Option<bool>,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct MarketAmplifyBetaRequest {
    pub market_id: String,
    pub amount_sats: u64,
}

/// Request to send shares of one outcome to another address. The sender
/// pays the market its step fee on top of the miner fee.
#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct MarketSendSharesRequest {
    pub market_id: String,
    pub outcome_index: u32,
    pub shares: u64,
    /// Address holding the shares to send
    pub sender: Address,
    pub dest: Address,
    /// Miner fee rate in sat/byte, default 1
    pub fee_rate: Option<u64>,
}

/// Request to move a market's share vector: buy and sell any of its
/// outcomes in one transaction, at the LMSR cost of the whole move
#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct MarketTradeRequest {
    pub market_id: String,
    /// Shares of each outcome to buy (positive) or sell (negative)
    pub deltas: Vec<ShareDelta>,
    /// Address of the share-holder, required when any leg sells. Otherwise
    /// the wallet's first address trades.
    pub trader_address: Option<Address>,
    /// The most the trade may cost, without the miner fee. A negative value
    /// is the least it must pay out. Required unless `dry_run`.
    pub max_cost: Option<i64>,
    pub dry_run: Option<bool>,
}

/// Cost of a share-vector trade
#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct MarketTradeResponse {
    /// Transaction ID (None for dry runs)
    pub txid: Option<String>,
    /// LMSR cost of the buy legs
    pub buy_cost_sats: u64,
    /// LMSR proceeds of the sell legs
    pub sell_gross_sats: u64,
    /// Trading fee on the gross of both, to the market author
    pub trading_fee_sats: u64,
    /// What the trader pays, or receives when negative, without the miner
    /// fee
    pub net_cost_sats: i64,
    /// Price of every outcome after the trade
    pub new_prices: Vec<f64>,
}

/// Request to build and sign (but not submit) a Trade transaction with
/// a caller-supplied `prev_block_hash`.
///
/// For a trade that sells, `trader_address` must be supplied and must own
/// the shares.
#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct CreateTradeRequest {
    pub market_id: String,
    /// Shares of each outcome to buy (positive) or sell (negative)
    pub deltas: Vec<ShareDelta>,
    /// The most the trade may cost, without the miner fee; negative is the
    /// least it must pay out
    pub max_cost: i64,
    /// Address of the share-holder (required for sells; ignored for buys,
    /// in which case the wallet's first address is used as trader).
    pub trader_address: Option<Address>,
    /// Hex-encoded block hash to bind the trade's PoW preimage and
    /// chain-recency check to.
    pub prev_block_hash: String,
}

/// Hex-encoded signed `AuthorizedTransaction` plus its txid.
#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct CreateTradeResponse {
    pub signed_tx_hex: String,
    pub txid: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct DecisionClaimItem {
    pub period_index: u32,
    pub header: String,
    pub description: Option<String>,
    pub option_0_label: Option<String>,
    pub option_1_label: Option<String>,
    pub option_labels: Option<Vec<String>>,
    pub tags: Option<Vec<String>>,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct DecisionClaimRequest {
    pub decision_type: String,
    pub decisions: Vec<DecisionClaimItem>,
    pub min: Option<f64>,
    pub max: Option<f64>,
    /// Step size for valid vote values. Honored only when
    /// `decision_type == "scaled"`. Defaults to `1.0` when omitted.
    /// `(max - min)` must be an integer multiple of `increment`.
    pub increment: Option<f64>,
    /// Miner fee rate in sat/byte, default 1
    pub fee_rate: Option<u64>,
    pub max_listing_fee_sats: Option<u64>,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct DecisionClaimResponse {
    pub txid: Txid,
    pub decision_ids: Vec<String>,
    pub listing_fee_paid_sats: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct MarketBuyResponse {
    pub txid: Option<String>,
    /// Total estimated cost in satoshis (LMSR cost + trading fee)
    pub cost_sats: u64,
    /// Trading fee that goes to market author
    pub trading_fee_sats: u64,
    pub new_price: f64,
}

/// Request to sell shares in a prediction market
#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct MarketSellRequest {
    pub market_id: String,
    pub outcome_index: usize,
    pub shares_amount: i64,
    /// Address holding the shares to sell (required)
    pub seller_address: Address,
    /// Minimum proceeds required (slippage protection)
    pub min_proceeds: Option<u64>,
    pub dry_run: Option<bool>,
}

/// Response from selling shares in a prediction market
#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct MarketSellResponse {
    /// Transaction ID for the sell transaction (None for dry runs)
    pub txid: Option<String>,
    /// Gross proceeds before trading fee (LMSR payout)
    pub proceeds_sats: u64,
    /// Trading fee deducted from proceeds
    pub trading_fee_sats: u64,
    /// Net proceeds seller will receive (proceeds_sats - trading_fee_sats)
    pub net_proceeds_sats: u64,
    pub new_price: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct VoteFilter {
    pub voter: Option<Address>,
    pub decision_id: Option<String>,
    pub period_id: Option<u32>,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct VotingPeriodFull {
    pub period_id: u32,
    pub status: String,
    pub start_height: u32,
    pub end_height: u32,
    pub start_time: u64,
    pub end_time: u64,
    pub decisions: Vec<DecisionSummary>,
    pub stats: PeriodStats,
    pub consensus: Option<ConsensusResults>,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct DecisionSummary {
    pub decision_id_hex: String,
    pub header: String,
    pub is_standard: bool,
    pub decision_type: DecisionType,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct PeriodStats {
    pub total_voters: u64,
    pub active_voters: u64,
    pub total_votes: u64,
    pub participation_rate: f64,
}

/// Results from the SVD consensus algorithm for a voting period.
#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct ConsensusResults {
    /// Final consensus outcomes for each decision (decision_id_hex -> value).
    /// For scaled decisions, values are in real units (e.g., 270 electoral votes).
    /// For binary decisions, values are 0.0 or 1.0.
    pub outcomes: std::collections::HashMap<String, f64>,
    pub first_loading: Vec<f64>,
    pub certainty: f64,
    pub score_changes: std::collections::HashMap<String, ScoreChange>,
    pub outliers: Vec<String>,
    pub vote_matrix_dimensions: (usize, usize),
    pub algorithm_version: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct VoterInfoFull {
    pub address: String,
    pub votecoin_balance: Votecoin,
    pub total_votes: u64,
    pub periods_active: u32,
    pub is_active: bool,
    pub current_period_participation: Option<ParticipationStats>,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct ParticipationStats {
    pub period_id: u32,
    pub votes_cast: u32,
    pub decisions_available: u32,
    pub participation_rate: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct DecisionDetails {
    pub decision_id_hex: String,
    pub period_index: u32,
    pub decision_index: u32,
    pub content: DecisionContentInfo,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub enum DecisionContentInfo {
    Empty,
    Decision(DecisionInfo),
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct DecisionInfo {
    pub id: String,
    pub market_maker_pubkey_hash: String,
    pub is_standard: bool,
    pub decision_type: DecisionType,
    pub header: String,
    pub description: String,
    pub tags: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct DecisionPeriodStatus {
    pub is_testing_mode: bool,
    pub blocks_per_period: u32,
    pub current_period: u32,
    pub current_period_name: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct DecisionListingFeeInfo {
    pub p_period: u64,
    pub p_floor: u64,
    pub mints: u64,
    pub tier_prices: [u64; 5],
    pub last_reprice_block: u32,
    pub period_capacity: u64,
    pub claimed: u64,
}

#[derive(
    Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, ToSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum MarketStatus {
    Trading,
    Cancelled,
    Invalid,
    Settled,
}

impl From<MarketState> for MarketStatus {
    fn from(state: MarketState) -> Self {
        match state {
            MarketState::Trading => Self::Trading,
            MarketState::Cancelled => Self::Cancelled,
            MarketState::Invalid => Self::Invalid,
            MarketState::Settled => Self::Settled,
        }
    }
}

impl std::fmt::Display for MarketStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let value = match self {
            Self::Trading => "trading",
            Self::Cancelled => "cancelled",
            Self::Invalid => "invalid",
            Self::Settled => "settled",
        };
        f.write_str(value)
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct MarketDimension {
    /// Position in the market's ordered dimension specification.
    pub dimension_index: usize,
    /// Hex-encoded decision ID backing this dimension.
    pub decision_id: String,
    /// Decision header, kept separate from outcome names.
    pub name: String,
    pub kind: MarketDimensionKind,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MarketDimensionKind {
    Binary {
        lower_label: String,
        upper_label: String,
    },
    Scaled {
        min: f64,
        max: f64,
        increment: f64,
        /// The current protocol does not carry a unit field, so this is null
        /// until one is added to the decision definition.
        unit: Option<String>,
        lower_label: String,
        upper_label: String,
    },
    Category {
        /// State labels in coordinate order.
        options: Vec<String>,
    },
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct MarketOutcome {
    /// Dense index used by market_buy and market_sell.
    pub outcome_index: usize,
    /// Human-readable description of this joint outcome.
    pub label: String,
    /// LMSR price for this outcome. For the current market implementation,
    /// this is also the outcome probability.
    pub price: f64,
    pub volume_sats: u64,
    /// Index into the full Cartesian state tensor, including non-tradeable
    /// Inconclusive coordinates.
    pub full_state_index: usize,
    /// One coordinate per ordered market dimension.
    pub coordinates: Vec<usize>,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct MarketData {
    pub market_id: String,
    pub title: String,
    pub description: String,
    pub tags: Vec<String>,
    pub creator_address: String,
    pub created_at_height: u32,
    pub expires_at_height: Option<u32>,
    /// Ordered dimension metadata. The dimension decision IDs are the
    /// authoritative decision list for this market.
    pub dimensions: Vec<MarketDimension>,
    pub outcomes: Vec<MarketOutcome>,
    pub state: MarketStatus,
    /// Effective LMSR beta used for pricing, in satoshis per share unit.
    pub beta: f64,
    /// Author-funded LMSR liquidity base, in satoshis.
    pub liquidity_base_sats: u64,
    /// Exact market treasury balance, in satoshis.
    pub treasury_sats: u64,
    pub total_volume_sats: u64,
    /// Fractional trading fee applied to buys and sells.
    pub trading_fee_rate: f64,
    /// Sats paid to the market for each `SendShares` and each step of a
    /// channel.
    pub step_fee_sats: u64,
    pub resolution: Option<MarketResolution>,
    pub tx_pow_hash_selector: u8,
    pub tx_pow_ordering: u8,
    pub tx_pow_difficulty: u8,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct MarketResolution {
    pub winning_outcomes: Vec<WinningOutcome>,
    pub summary: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct WinningOutcome {
    pub outcome_index: usize,
    pub label: String,
    pub price: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct MarketSummary {
    pub market_id: String,
    pub title: String,
    pub description: String,
    pub outcome_count: usize,
    pub state: MarketStatus,
    pub volume_sats: u64,
    pub created_at_height: u32,
}

/// Outcome prices of a market after a block of the active chain.
#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct MarketPricePoint {
    pub height: u32,
    pub block_hash: BlockHash,
    /// Unix time of the mainchain block that holds the BMM commitment.
    pub timestamp: u64,
    /// Price of each tradeable outcome, by outcome index.
    pub prices: Vec<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct SharePosition {
    pub market_id: String,
    pub outcome_index: usize,
    pub outcome_name: String,
    pub shares: i64,
    pub avg_purchase_price: f64,
    pub current_price: f64,
    pub current_value: f64,
    pub unrealized_pnl: f64,
    pub cost_basis: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct UserHoldings {
    pub address: String,
    pub positions: Vec<SharePosition>,
    pub total_value: f64,
    pub total_cost_basis: f64,
    pub total_unrealized_pnl: f64,
    pub active_markets: usize,
    pub last_updated_height: u32,
}

/// Per-dimension input for `market_create`. Each dimension is either
/// a reference to an already-claimed decision (`Existing`) or a request to
/// claim a new decision (`New`). The wallet derives the `Single` vs
/// `Categorical` `DimensionSpec` from the decision's type.
#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DimensionInput {
    /// Reuse an existing on-chain decision by ID (hex).
    Existing { id: String },
    /// Claim a new decision in this same tx.
    /// `decision_type` is "binary", "scaled", or "category".
    /// For "scaled", `min`/`max` are required; `increment` defaults to 1.0.
    /// For "category", `option_labels` (>= 2) are required.
    New {
        period_index: u32,
        decision_type: String,
        header: String,
        #[serde(default)]
        description: Option<String>,
        #[serde(default)]
        option_0_label: Option<String>,
        #[serde(default)]
        option_1_label: Option<String>,
        #[serde(default)]
        option_labels: Option<Vec<String>>,
        #[serde(default)]
        tags: Option<Vec<String>>,
        #[serde(default)]
        min: Option<f64>,
        #[serde(default)]
        max: Option<f64>,
        #[serde(default)]
        increment: Option<f64>,
    },
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct MarketCreateRequest {
    pub title: String,
    pub description: String,
    pub dimensions: Vec<DimensionInput>,
    pub beta: Option<f64>,
    pub trading_fee: Option<f64>,
    /// Sats paid to the market for each `SendShares` and each step of a
    /// channel. Defaults to the protocol's step fee.
    pub step_fee_sats: Option<u64>,
    pub initial_liquidity: Option<u64>,
    pub tx_pow_hash_selector: Option<u8>,
    pub tx_pow_ordering: Option<u8>,
    pub tx_pow_difficulty: Option<u8>,
    /// Miner fee rate in sat/byte, default 1
    pub fee_rate: Option<u64>,
    /// Optional cap on the total listing fee paid for new claims.
    /// If the computed total exceeds this, the RPC errors before broadcasting.
    pub max_listing_fee_sats: Option<u64>,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct ClaimedDecisionInfo {
    pub id: String,
    pub period_index: u32,
    pub listing_fee_paid_sats: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct MarketCreateResponse {
    pub txid: Txid,
    pub market_id: String,
    pub claimed_decisions: Vec<ClaimedDecisionInfo>,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct PeriodPricingSummary {
    pub period_index: u32,
    /// Sats charged for the next claim if dropped into this period
    /// (cheapest available unlocked slot's tier price).
    pub cheapest_available_slot_sats: u64,
    /// Tier index (0..=4) of the cheapest available slot.
    pub cheapest_available_tier: u8,
    /// Remaining unlocked slots per tier (length 5).
    pub slots_available_by_tier: Vec<u32>,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct SimulatedVoter {
    pub reputation: Votecoin,
    /// Block that the ballot was revealed in. Defaults to 1.
    pub reveal_height: Option<u32>,
}

/// A made-up voting period. Voter reputations must sum to all votecoin.
#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct VoteSimulateRequest {
    pub voters: Vec<SimulatedVoter>,
    pub decisions: Vec<DecisionType>,
    /// One row per voter and one value per decision, in real units as
    /// `vote_submit` takes them. `None` casts no vote.
    pub votes: Vec<Vec<Option<f64>>>,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct SimulatedDecision {
    /// In real units. 0.5 when the decision took no votes.
    pub outcome: f64,
    pub categorical_winner: Option<u16>,
    pub had_votes: bool,
    /// Reputation-weighted mean of the votes on the 0 to 1 scale, before it
    /// is caught to 0, 0.5 or 1. None for a categorical decision.
    pub weighted_mean: Option<f64>,
    /// Share of reputation that voted the outcome
    pub certainty: Option<f64>,
    /// Both sides voted and the reputation before the period sat between
    /// them
    pub deadlocked: bool,
}

/// How the reputation of one voter was made, in shares of all reputation
#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct SimulatedVoterTrace {
    /// Score on the first principal component
    pub first_score: f64,
    /// Reputation from the scores alone
    pub raw_reputation: f64,
    /// Raw reputation blended with the reputation before the period
    pub smooth_reputation: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct VoteSimulateResponse {
    pub decisions: Vec<SimulatedDecision>,
    /// One per voter, in request order
    pub score_changes: Vec<ScoreChange>,
    pub first_loading: Vec<f64>,
    pub certainty: f64,
    /// One per voter, in request order. Empty when no reputation was scored.
    pub voter_traces: Vec<SimulatedVoterTrace>,
    /// Width of the band around 0.5 in which a binary decision stays
    /// unresolved
    pub catch_tolerance: f64,
    pub algorithm_version: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct CalculateInitialLiquidityRequest {
    pub beta: f64,
    /// Dimension specification in bracket notation (alternative to num_outcomes)
    pub dimensions: Option<String>,
    /// Number of outcomes (alternative to dimensions)
    pub num_outcomes: Option<usize>,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct InitialLiquidityCalculation {
    pub beta: f64,
    pub num_outcomes: usize,
    pub initial_liquidity_sats: u64,
    pub min_treasury_sats: u64,
    pub market_config: String,
    pub outcome_breakdown: String,
}

/// A single vote in a ballot submission.
#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct BallotItem {
    pub decision_id: String,
    /// The vote value in real units (e.g., 270 for electoral votes).
    /// For scaled decisions, the value must equal `min + k * increment`
    /// for some non-negative integer `k`, with `vote_value <= max`.
    /// For binary decisions, use 0.0 (No), 1.0 (Yes) or 0.5 (Inconclusive).
    /// `None` votes Inconclusive: 0.5 on a binary decision, the range
    /// midpoint on a scaled one, and the Inconclusive option on a
    /// categorical one. Prefer `None` to typing a scaled midpoint, which
    /// float rounding can push off 0.5.
    pub vote_value: Option<f64>,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct VoterInfo {
    pub address: String,
    pub votecoin_balance: Votecoin,
    pub total_votes: u64,
    pub is_active: bool,
}

/// Information about a recorded vote.
#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct VoteInfo {
    pub voter_address: String,
    pub decision_id: String,
    /// The vote value in real units (e.g., 270 for electoral votes).
    /// For scaled decisions, the denormalized value aligned to the
    /// decision's increment. For binary decisions, this is 0.0 or 1.0.
    pub vote_value: f64,
    pub period_id: u32,
    pub block_height: u32,
    pub txid: String,
    pub is_batch_vote: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct ScoreChange {
    pub old_score: Votecoin,
    pub new_score: Votecoin,
}
