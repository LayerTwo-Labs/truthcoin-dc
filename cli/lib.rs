use std::{io, marker::PhantomData, path::PathBuf, time::Duration};

use clap::{Parser, Subcommand};
use http::HeaderMap;
use jsonrpsee::{core::client::ClientT, http_client::HttpClientBuilder};

use tracing_subscriber::layer::SubscriberExt as _;
use truthcoin_dc_app_rpc_api::{
    node::{PrivateRpcClient as _, RpcClient as _, get_block::RpcClient as _},
    typewit::const_marker::Bool,
    wallet::RpcClient as _,
};
use truthcoin_dc_types::wallet::TransferDests;
use truthcoin_dc_types::{
    Address, Authorization, EncryptionPubKey, M6id, OfferId, Txid,
    VerifyingKey, Votecoin,
    authorization::{Dst, Signature},
    channel::{
        ChannelBalance, ChannelId, ChannelState, ChannelTrade,
        SignedChannelState,
    },
    net::PeerAddress,
};

/// Trade legs parsed from "outcome:shares,outcome:shares"
#[derive(Clone, Debug)]
pub struct ShareDeltas(Vec<truthcoin_dc_types::ShareDelta>);

fn parse_share_deltas(s: &str) -> Result<ShareDeltas, String> {
    s.split(',')
        .map(|leg| {
            let (outcome_index, shares) = leg
                .trim()
                .split_once(':')
                .ok_or_else(|| format!("leg `{leg}` is not outcome:shares"))?;
            Ok(truthcoin_dc_types::ShareDelta {
                outcome_index: outcome_index
                    .trim()
                    .parse()
                    .map_err(|err| format!("outcome in `{leg}`: {err}"))?,
                shares: shares
                    .trim()
                    .parse()
                    .map_err(|err| format!("shares in `{leg}`: {err}"))?,
            })
        })
        .collect::<Result<_, _>>()
        .map(ShareDeltas)
}

struct JsonParser<T>(PhantomData<T>);

impl<T> JsonParser<T> {
    fn parse(s: &str) -> anyhow::Result<T>
    where
        T: serde::de::DeserializeOwned,
    {
        let mut deserializer = serde_json::Deserializer::from_str(s);
        let value = serde_path_to_error::deserialize(&mut deserializer)?;
        deserializer.end()?;
        Ok(value)
    }
}

/// A vote value, or `None` for "inconclusive"
fn parse_vote_value(value: &str) -> anyhow::Result<Option<f64>> {
    match value.trim() {
        word if word.eq_ignore_ascii_case("inconclusive") => Ok(None),
        number => number
            .parse::<f64>()
            .ok()
            .filter(|value| value.is_finite())
            .map(Some)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "invalid vote value {number:?}: expected a number or \
                     \"inconclusive\""
                )
            }),
    }
}

/// Parse a batch ballot "id1:val1,id2:inconclusive", rejecting any
/// malformed entry
fn parse_ballot(
    batch: &str,
) -> anyhow::Result<Vec<truthcoin_dc_app_rpc_api::markets::BallotItem>> {
    batch
        .split(',')
        .map(|pair| {
            let (decision_id, value) =
                pair.trim().split_once(':').ok_or_else(|| {
                    anyhow::anyhow!(
                        "invalid ballot entry {pair:?}: expected id:value"
                    )
                })?;
            Ok(truthcoin_dc_app_rpc_api::markets::BallotItem {
                decision_id: decision_id.trim().to_string(),
                vote_value: parse_vote_value(value)?,
            })
        })
        .collect()
}

pub fn json_response<T>(data: &T) -> anyhow::Result<String>
where
    T: serde::Serialize,
{
    Ok(serde_json::to_string_pretty(data)?)
}

fn render_period_slot_grid(
    period: u32,
    info: &truthcoin_dc_app_rpc_api::markets::DecisionListingFeeInfo,
    claimed_indexes: &[u32],
) -> String {
    use std::collections::HashSet;
    use std::fmt::Write as _;
    const SLOTS_PER_TIER_PER_MINT: u64 = 5;

    let mut out = String::new();
    let _ = writeln!(
        out,
        "Period {period}\np_period: {} sats   mints: {}/20   last reprice: block {}",
        info.p_period, info.mints, info.last_reprice_block
    );
    let cells_per_tier = (info.mints * SLOTS_PER_TIER_PER_MINT) as usize;
    let claimed_set: HashSet<u32> = claimed_indexes.iter().copied().collect();
    let max_label_width = info
        .tier_prices
        .iter()
        .map(|p| format_with_commas(*p).len())
        .max()
        .unwrap_or(0);
    let _ = writeln!(
        out,
        "{:>width$}   {:cells$}      claimed",
        "sats",
        "slots",
        width = max_label_width,
        cells = cells_per_tier,
    );
    for tier in 0..5u32 {
        let price = info.tier_prices[tier as usize];
        let mut row = String::new();
        let mut claimed_in_tier = 0u64;
        for pos in 0..cells_per_tier as u32 {
            let idx = tier * 100 + pos;
            if claimed_set.contains(&idx) {
                row.push('\u{2588}');
                claimed_in_tier += 1;
            } else {
                row.push('\u{2591}');
            }
        }
        let _ = writeln!(
            out,
            "{:>width$}   {row}      {claimed_in_tier}/{cells_per_tier}",
            format_with_commas(price),
            width = max_label_width,
        );
    }
    let _ = writeln!(
        out,
        "\nPeriod total: {} / {}",
        info.claimed, info.period_capacity
    );
    out
}

fn format_with_commas(n: u64) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, c) in bytes.iter().enumerate() {
        let pos_from_end = bytes.len() - i;
        if i > 0 && pos_from_end.is_multiple_of(3) {
            out.push(',');
        }
        out.push(*c as char);
    }
    out
}

/// Initial liquidity of an LMSR market: `beta * ln(num_outcomes)`
fn lmsr_liquidity(beta: f64, num_outcomes: usize) -> f64 {
    if num_outcomes <= 1 {
        return 0.0;
    }
    beta * (num_outcomes as f64).ln()
}

#[derive(Clone, Debug, Subcommand)]
#[command(arg_required_else_help(true))]
pub enum Command {
    /// Get balance in sats
    Balance,
    /// Connect a block for which a BMM request was included in the specified
    /// mainchain block. The block is the JSON returned by `get-block-template`.
    ConnectBlock {
        block: String,
        main_block_hash: bitcoin::BlockHash,
    },
    /// Connect to a peer
    ConnectPeer { addr: PeerAddress },
    /// Deposit to address
    CreateDeposit {
        address: Address,
        #[arg(long)]
        value_sats: u64,
        #[arg(long)]
        fee_sats: u64,
    },
    /// Create a tx that transfers funds to the specified address
    CreateTransfer {
        dest: Address,
        #[arg(long)]
        value_sats: u64,
        /// Miner fee rate in sat/byte, default 1
        #[arg(long)]
        fee_rate: Option<u64>,
    },
    /// Create a tx that transfers funds to each address in a JSON map of
    /// address to value in sats, such as `{"<address>": 1000}`
    CreateTransferMany {
        #[arg(value_parser = JsonParser::<TransferDests>::parse)]
        dests: TransferDests,
        /// Miner fee rate in sat/byte, default 1
        #[arg(long)]
        fee_rate: Option<u64>,
    },
    /// Creates a tx that initiates a withdrawal to the specified mainchain
    /// address
    CreateWithdrawal {
        mainchain_address: bitcoin::Address<bitcoin::address::NetworkUnchecked>,
        #[arg(long)]
        amount_sats: u64,
        /// Miner fee rate in sat/byte, default 1
        #[arg(long)]
        fee_rate: Option<u64>,
        #[arg(long)]
        mainchain_fee_sats: u64,
    },
    /// Format a deposit address
    FormatDepositAddress { address: Address },
    /// Delete peer from known_peers DB.
    /// Connections to the peer are not terminated.
    ForgetPeer { addr: PeerAddress },
    /// Generate a mnemonic seed phrase
    GenerateMnemonic,
    /// Get the best mainchain block hash
    GetBestMainchainBlockHash,
    /// Get the best sidechain block hash
    GetBestSidechainBlockHash,
    /// Get the block with specified block hash, if it exists
    GetBlock {
        block_hash: truthcoin_dc_types::BlockHash,
        verbose: Option<bool>,
    },
    /// Get the current block count
    GetBlockcount,
    /// Get the block hash at the specified height in the active chain, if it
    /// exists
    GetBlockHash { height: u32 },
    /// Get the transaction facts of a block in the active chain, with the
    /// outputs that the block created or spent outside its body
    GetBlockIndex {
        block_hash: truthcoin_dc_types::BlockHash,
    },
    /// Assemble a block to blind merge mine, without requesting BMM for it
    GetBlockTemplate,
    /// Get mainchain blocks that commit to a specified block hash
    GetBmmInclusions {
        block_hash: truthcoin_dc_types::BlockHash,
    },
    /// Get a new address
    GetNewAddress,
    /// Get stxos for addresses
    GetStxos {
        #[arg(required = true)]
        addresses: Vec<Address>,
    },
    /// Get transaction by txid
    GetTransaction { txid: Txid },
    /// Get utxos for addresses
    GetUtxos {
        #[arg(required = true)]
        addresses: Vec<Address>,
    },
    /// Get the issued wallet addresses, sorted by base58 encoding
    GetWalletAddresses,
    /// Get wallet UTXOs
    GetWalletUtxos,
    /// Get the unconfirmed wallet UTXOs that the wallet may spend
    GetUnconfirmedWalletUtxos,
    /// Get withdrawal bundle by M6id
    GetWithdrawalBundle { m6id: M6id },
    /// Invalidate a block, potentially re-orging to a valid ancestor of the
    /// current tip.
    InvalidateBlock {
        block_hash: truthcoin_dc_types::BlockHash,
    },
    /// Get the height of the latest failed withdrawal bundle
    LatestFailedWithdrawalBundleHeight,
    /// List the withdrawal bundles this sidechain built, oldest first
    ListWithdrawalBundles,
    /// List peers
    ListPeers,
    /// List the transactions that the mempool holds
    ListMempool,
    /// List all UTXOs
    ListUtxos,
    /// Get the progress of the startup sync with the mainchain
    MainchainSyncProgress,
    /// Attempt to mine a sidechain block
    Mine {
        #[arg(long)]
        fee_sats: Option<u64>,
    },
    /// Get pending withdrawal bundle
    PendingWithdrawalBundle,
    /// Show OpenAPI schema
    #[command(name = "openapi-schema")]
    OpenApiSchema,
    /// Remove a tx from the mempool
    RemoveFromMempool { txid: Txid },
    /// Import a ristretto255 private key (32-byte FROST-serialized scalar,
    /// hex) into the wallet, and print its address. The seed does not back
    /// up an imported key.
    #[command(name = "import-private-key")]
    ImportPrivateKey { private_key: String },
    /// Set the wallet seed from a mnemonic seed phrase
    SetSeedFromMnemonic { mnemonic: String },
    /// Get total sidechain wealth
    SidechainWealth,
    /// Sign a transaction, and optionally broadcast it.
    SignTransaction {
        #[arg(value_parser = JsonParser::<truthcoin_dc_types::Transaction>::parse)]
        transaction: truthcoin_dc_types::Transaction,
        #[arg(default_value_t = false)]
        broadcast: bool,
    },
    /// Verify and broadcast a transaction
    SubmitTransaction {
        #[arg(
            value_parser =
                JsonParser::<truthcoin_dc_types::AuthorizedTransaction>::parse
        )]
        transaction: truthcoin_dc_types::AuthorizedTransaction,
    },
    /// Stop the node
    Stop,
    /// Get the voter address (used for reputation and voting)
    #[command(name = "get-voter-address")]
    GetVoterAddress,
    /// List unconfirmed owned UTXOs
    #[command(name = "my-unconfirmed-utxos")]
    MyUnconfirmedUtxos,
    /// Get transaction info
    #[command(name = "get-transaction-info")]
    GetTransactionInfo { txid: Txid },
    /// Get new encryption key
    #[command(name = "get-new-encryption-key")]
    GetNewEncryptionKey,
    /// Get new verifying key
    #[command(name = "get-new-verifying-key")]
    GetNewVerifyingKey,
    /// Encrypt message
    #[command(name = "encrypt-msg", alias = "encrypt")]
    EncryptMsg {
        #[arg(long)]
        encryption_pubkey: EncryptionPubKey,
        #[arg(long)]
        msg: String,
    },
    /// Decrypt message
    #[command(name = "decrypt-msg", alias = "decrypt")]
    DecryptMsg {
        #[arg(long)]
        encryption_pubkey: EncryptionPubKey,
        #[arg(long)]
        msg: String,
        #[arg(long)]
        utf8: bool,
    },
    /// Sign arbitrary message with verifying key
    #[command(name = "sign-arbitrary-msg", alias = "sign")]
    SignArbitraryMsg {
        #[arg(long)]
        verifying_key: VerifyingKey,
        #[arg(long)]
        msg: String,
    },
    /// Sign arbitrary message as address
    #[command(name = "sign-arbitrary-msg-as-addr")]
    SignArbitraryMsgAsAddr {
        #[arg(long)]
        address: Address,
        #[arg(long)]
        msg: String,
    },
    /// Verify signature
    #[command(name = "verify-signature", alias = "verify")]
    VerifySignature {
        #[arg(long)]
        signature: Signature,
        #[arg(long)]
        verifying_key: VerifyingKey,
        #[arg(long)]
        dst: Dst,
        #[arg(long)]
        msg: String,
    },
    /// Get decision system status
    #[command(name = "decision-status")]
    DecisionPeriodStatus,
    /// List decisions with optional filtering
    #[command(name = "decision-list", alias = "decisions")]
    DecisionList {
        /// Filter by period
        #[arg(long)]
        period: Option<u32>,
        /// Filter by status: available, claimed, voting, settled
        #[arg(long)]
        status: Option<String>,
    },
    /// Get decision by ID
    #[command(name = "decision-get")]
    DecisionGet {
        /// Decision ID (hex)
        decision_id: String,
    },
    /// Get listing fee info for a period
    #[command(name = "decision-fee")]
    DecisionListingFee {
        /// Period index
        period: u32,
    },
    /// Get the listing fee for a specific decision_id
    #[command(name = "decision-fee-for-id")]
    DecisionFeeForId {
        /// Decision ID (hex)
        decision_id: String,
    },
    /// Claim a decision. The application picks the cheapest available
    /// unlocked standard slot in `period_index` automatically.
    #[command(name = "decision-claim", alias = "claim")]
    DecisionClaim {
        #[arg(long)]
        period_index: u32,
        /// Decision type: "binary", "scaled", or "category"
        #[arg(long)]
        decision_type: String,
        #[arg(long)]
        header: String,
        #[arg(long)]
        description: Option<String>,
        #[arg(long)]
        min: Option<f64>,
        #[arg(long)]
        max: Option<f64>,
        /// Step size for valid scaled-vote values (default 1.0).
        /// Honored only with --decision-type scaled.
        #[arg(long)]
        increment: Option<f64>,
        #[arg(long)]
        option_0_label: Option<String>,
        #[arg(long)]
        option_1_label: Option<String>,
        #[arg(long, value_delimiter = ',')]
        option_labels: Option<Vec<String>>,
        /// Miner fee rate in sat/byte, default 1
        #[arg(long)]
        fee_rate: Option<u64>,
        /// Optional cap on the protocol-set listing fee
        #[arg(long)]
        max_listing_fee_sats: Option<u64>,
    },
    /// Create prediction market with optional new-decision claims.
    /// Pass `--dimensions-json` containing a JSON array of DimensionInput
    /// values (`{"type":"existing","id":"..."}` or
    /// `{"type":"new","period_index":N,"decision_type":"binary","header":"..."}`).
    /// Decisions tagged `type:new` are claimed in the same block.
    #[command(name = "market-create", alias = "cm")]
    MarketCreate {
        #[arg(long)]
        title: String,
        #[arg(long)]
        description: String,
        /// JSON array of dimension inputs (see command help).
        #[arg(long)]
        dimensions_json: String,
        #[arg(long)]
        beta: Option<f64>,
        #[arg(long, default_value = "0.005")]
        trading_fee: f64,
        /// Sats paid to the market for each share send and each step of a
        /// channel. Defaults to the protocol's step fee.
        #[arg(long)]
        step_fee_sats: Option<u64>,
        #[arg(long)]
        initial_liquidity: Option<u64>,
        #[arg(long)]
        tx_pow_hash_selector: Option<u8>,
        #[arg(long)]
        tx_pow_ordering: Option<u8>,
        #[arg(long)]
        tx_pow_difficulty: Option<u8>,
        /// Miner fee rate in sat/byte, default 1
        #[arg(long)]
        fee_rate: Option<u64>,
        #[arg(long)]
        max_listing_fee_sats: Option<u64>,
    },
    /// List open periods and the cheapest available slot price per period.
    #[command(name = "list-open-periods", alias = "lop")]
    ListOpenPeriods,
    /// List all markets
    #[command(name = "market-list", alias = "markets")]
    MarketList,
    /// Get market details
    #[command(name = "market-get")]
    MarketGet { market_id: String },

    /// Get the price history of a market
    #[command(name = "market-price-history")]
    MarketPriceHistory { market_id: String },
    /// Buy shares in a market
    #[command(name = "market-buy", alias = "buy")]
    MarketBuy {
        #[arg(long)]
        market_id: String,
        #[arg(long)]
        outcome_index: usize,
        #[arg(long)]
        shares_amount: i64,
        /// Most the buy may cost (sats), as LMSR cost plus trading fee. The
        /// miner fee comes on top.
        #[arg(long)]
        max_cost: u64,
    },
    /// Sell shares in a market
    #[command(name = "market-sell", alias = "sell")]
    MarketSell {
        #[arg(long)]
        market_id: String,
        #[arg(long)]
        outcome_index: usize,
        #[arg(long)]
        shares_amount: i64,
        /// Address holding the shares to sell
        #[arg(long)]
        seller_address: Address,
        /// Minimum proceeds to accept (slippage protection)
        #[arg(long, default_value = "0")]
        min_proceeds: u64,
    },
    /// Buy and sell several outcomes of a market in one transaction
    #[command(name = "market-trade", alias = "trade")]
    MarketTrade {
        #[arg(long)]
        market_id: String,
        /// Comma-separated "outcome:shares" legs, negative shares to sell,
        /// e.g. "0:10,2:-5"
        #[arg(long, value_parser = parse_share_deltas)]
        deltas: ShareDeltas,
        /// The most the trade may cost, without the miner fee; negative is
        /// the least it must pay out
        #[arg(long, allow_hyphen_values = true)]
        max_cost: Option<i64>,
        /// Address holding the shares, required when any leg sells
        #[arg(long)]
        trader_address: Option<Address>,
        #[arg(long)]
        dry_run: bool,
    },
    /// Amplify a market's LMSR beta by funding its treasury (market author only)
    #[command(name = "market-amplify-beta")]
    MarketAmplifyBeta {
        #[arg(long)]
        market_id: String,
        #[arg(long)]
        amount_sats: u64,
    },
    /// Send shares of one outcome to another address, paying the market its
    /// step fee
    #[command(name = "market-send-shares", alias = "send-shares")]
    MarketSendShares {
        #[arg(long)]
        market_id: String,
        #[arg(long)]
        outcome_index: u32,
        #[arg(long)]
        shares: u64,
        /// Address holding the shares to send
        #[arg(long)]
        sender: Address,
        #[arg(long)]
        dest: Address,
        /// Miner fee rate in sat/byte, default 1
        #[arg(long)]
        fee_rate: Option<u64>,
    },
    /// Get share positions for an address
    #[command(name = "market-positions", alias = "positions")]
    MarketPositions {
        #[arg(long)]
        address: Option<Address>,
        #[arg(long)]
        market_id: Option<String>,
    },
    /// Calculate share cost (dry run)
    #[command(name = "calculate-share-cost", alias = "calc-cost")]
    CalculateShareCost {
        #[arg(long)]
        market_id: String,
        #[arg(long)]
        outcome_index: usize,
        #[arg(long)]
        shares_amount: i64,
    },
    /// Calculate initial liquidity required
    #[command(name = "calculate-initial-liquidity")]
    CalculateInitialLiquidity {
        #[arg(long)]
        beta: f64,
        /// Dimension specification in bracket notation
        #[arg(long)]
        dimensions: Option<String>,
        /// Number of outcomes (alternative to dimensions)
        #[arg(long)]
        num_outcomes: Option<usize>,
    },
    /// Get voter information
    #[command(name = "vote-voter")]
    VoteVoter {
        /// Voter address
        address: Address,
    },
    /// List all registered voters
    #[command(name = "vote-voters", alias = "voters")]
    VoteVoters,
    /// List this wallet's addresses that hold votecoin
    #[command(name = "voter-addresses")]
    VoterAddresses,
    /// Seal a ballot covering every decision in the period - use
    /// comma-separated "id:value" for batch, "id:inconclusive" for Inconclusive
    #[command(name = "vote-submit", alias = "vote")]
    VoteSubmit {
        /// Single vote: --decision-id X --vote-value Y, or batch:
        /// --votes "id1:val1,id2:inconclusive"
        #[arg(long)]
        decision_id: Option<String>,
        /// A number, or "inconclusive"
        #[arg(long)]
        vote_value: Option<String>,
        #[arg(long)]
        votes: Option<String>,
        /// Miner fee rate in sat/byte, default 1
        #[arg(long)]
        fee_rate: Option<u64>,
        /// Defaults to the one wallet address that holds votecoin
        #[arg(long)]
        voter: Option<Address>,
    },
    /// Reveal this wallet's sealed ballot for a period after its voting
    /// closes
    #[command(name = "vote-reveal")]
    VoteReveal {
        #[arg(long)]
        period: u32,
        /// Miner fee rate in sat/byte, default 1
        #[arg(long)]
        fee_rate: Option<u64>,
        /// Defaults to the one wallet address that holds votecoin
        #[arg(long)]
        voter: Option<Address>,
    },
    /// Query votes with filters
    #[command(name = "vote-list")]
    VoteList {
        #[arg(long)]
        voter: Option<Address>,
        #[arg(long)]
        decision_id: Option<String>,
        #[arg(long)]
        period_id: Option<u32>,
    },
    /// Get voting period info (omit period_id for current)
    #[command(name = "vote-period")]
    VotePeriod {
        #[arg(long)]
        period_id: Option<u32>,
    },
    /// Resolve a made-up voting period from a JSON scenario file
    #[command(name = "vote-simulate")]
    VoteSimulate { path: PathBuf },
    /// Transfer votecoin
    #[command(name = "votecoin-transfer")]
    VotecoinTransfer {
        dest: Address,
        #[arg(long)]
        amount: Votecoin,
        /// Miner fee rate in sat/byte, default 1
        #[arg(long)]
        fee_rate: Option<u64>,
        /// Defaults to the one wallet address that holds votecoin
        #[arg(long)]
        sender: Option<Address>,
    },
    /// Get votecoin balance
    #[command(name = "votecoin-balance")]
    VotecoinBalance {
        /// Address to check
        address: Address,
    },
    /// Offer votecoin for sale on the offer board, until the current voting
    /// period ends
    #[command(name = "create-offer")]
    CreateOffer {
        #[arg(long)]
        amount: Votecoin,
        #[arg(long)]
        price_sats: u64,
        /// Defaults to the one wallet address that holds votecoin
        #[arg(long)]
        seller: Option<Address>,
        /// Defaults to the seller
        #[arg(long)]
        pay_to: Option<Address>,
    },
    /// List the votecoin offers on the board, cheapest first
    #[command(name = "list-offers")]
    ListOffers,
    /// Take an offer: pay its price and receive its votecoin
    #[command(name = "take-offer")]
    TakeOffer {
        offer_id: OfferId,
        /// Miner fee rate in sat/byte, default 1
        #[arg(long)]
        fee_rate: Option<u64>,
        /// Defaults to a new wallet address
        #[arg(long)]
        buyer: Option<Address>,
    },
    /// Cancel an offer of this wallet
    #[command(name = "cancel-offer")]
    CancelOffer {
        offer_id: OfferId,
        /// Miner fee rate in sat/byte, default 1
        #[arg(long)]
        fee_rate: Option<u64>,
    },
    /// Get a channel by its id
    #[command(name = "channel-get")]
    ChannelGet { channel_id: ChannelId },
    /// List the open channels, or those of one party
    #[command(name = "channel-list")]
    ChannelList {
        #[arg(long)]
        party: Option<Address>,
    },
    /// Open a channel funded by this wallet. Prints the transaction unsigned
    /// when another wallet must sign it with `channel-sign-actor`.
    #[command(name = "channel-open")]
    ChannelOpen {
        #[arg(long)]
        market_id: String,
        #[arg(long)]
        party_0: Address,
        #[arg(long)]
        party_1: Address,
        /// JSON: the opening balance of each party, as
        /// `[{"sats":0,"shares":[..]},{"sats":0,"shares":[..]}]`
        #[arg(
            long,
            value_parser = JsonParser::<[ChannelBalance; 2]>::parse
        )]
        opening: [ChannelBalance; 2],
        /// Waiting period after a post, in blocks
        #[arg(long)]
        window: u32,
        /// Miner fee rate in sat/byte, default 1
        #[arg(long)]
        fee_rate: Option<u64>,
    },
    /// Sign another wallet's channel opening as the party that puts shares in
    #[command(name = "channel-sign-actor")]
    ChannelSignActor {
        #[arg(
            value_parser =
                JsonParser::<Box<truthcoin_dc_types::Transaction>>::parse
        )]
        transaction: Box<truthcoin_dc_types::Transaction>,
        #[arg(long)]
        party: Address,
        /// JSON: the balance this party agrees to put in, as
        /// `{"sats":0,"shares":[..]}`
        #[arg(long, value_parser = JsonParser::<ChannelBalance>::parse)]
        balance: ChannelBalance,
    },
    /// Sign and send the opening this wallet built for a channel, with the
    /// other wallet's actor proof
    #[command(name = "channel-send-open")]
    ChannelSendOpen {
        channel_id: ChannelId,
        #[arg(value_parser = JsonParser::<Authorization>::parse)]
        actor_proof: Authorization,
    },
    /// Drop an opening this wallet built for a channel that never opened
    #[command(name = "channel-forget")]
    ChannelForget { channel_id: ChannelId },
    /// List the wallet's channels and the openings it has yet to send
    #[command(name = "channel-list-mine")]
    ChannelListMine,
    /// Print the wallet's channel records, to keep as a backup
    #[command(name = "channel-export")]
    ChannelExport,
    /// Take channel records from a file that `channel-export` printed. They
    /// are marked restored: the wallet can leave those channels and punish
    /// the other party, and neither signs nor posts in them.
    #[command(name = "channel-import")]
    ChannelImport { path: PathBuf },
    /// Build the next update of a channel for a trade, and its lock-in.
    /// Both are unsigned. A trade with its lock-in costs two step fees.
    #[command(name = "channel-propose")]
    ChannelPropose {
        channel_id: ChannelId,
        #[arg(long)]
        party: Address,
        #[arg(long)]
        outcome_index: u32,
        /// Shares the party receives, or gives when negative
        #[arg(allow_hyphen_values = true, long)]
        shares: i64,
        /// Sats the party pays, or receives when negative
        #[arg(allow_hyphen_values = true, long)]
        sats: i64,
        /// The party that bears the step fees
        #[arg(long)]
        fee_payer: Address,
    },
    /// Show what a wallet party signed, holds and posted for a channel
    #[command(name = "channel-record")]
    ChannelRecord {
        channel_id: ChannelId,
        #[arg(long)]
        party: Address,
    },
    /// Sign a channel state as a wallet party
    #[command(name = "channel-sign")]
    ChannelSign {
        #[arg(value_parser = JsonParser::<ChannelState>::parse)]
        state: ChannelState,
        #[arg(long)]
        signer: Address,
    },
    /// Check a state the other party signed and keep it
    #[command(name = "channel-store")]
    ChannelStore {
        #[arg(value_parser = JsonParser::<Box<SignedChannelState>>::parse)]
        state: Box<SignedChannelState>,
    },
    /// Post a state of a channel, or pay the channel out
    #[command(name = "channel-close")]
    ChannelClose {
        channel_id: ChannelId,
        /// The wallet party that closes
        #[arg(long)]
        closer: Address,
        /// JSON: a state signed by the other party
        #[arg(
            long,
            value_parser = JsonParser::<Box<SignedChannelState>>::parse
        )]
        state: Option<Box<SignedChannelState>>,
        /// With no state, pay out the other party's pending post at once
        #[arg(long)]
        accept: bool,
        /// Miner fee rate in sat/byte, default 1
        #[arg(long)]
        fee_rate: Option<u64>,
    },
    /// Show that a party of a channel broke its rules
    #[command(name = "channel-punish")]
    ChannelPunish {
        channel_id: ChannelId,
        /// JSON: a second state signed by the same party
        #[arg(
            long,
            value_parser = JsonParser::<Box<SignedChannelState>>::parse
        )]
        first: Option<Box<SignedChannelState>>,
        /// JSON: the state that shows the guilt
        #[arg(
            long,
            value_parser = JsonParser::<Box<SignedChannelState>>::parse
        )]
        second: Box<SignedChannelState>,
        /// Miner fee rate in sat/byte, default 1
        #[arg(long)]
        fee_rate: Option<u64>,
    },
}

#[derive(Clone, Debug, Parser)]
#[command(author, version, about, long_about = None)]
pub struct Cli {
    /// Token for wallet and node-private methods. Overrides
    /// `--rpc-cookie-file`.
    #[arg(env = "TRUTHCOIN_RPC_AUTH_TOKEN", hide_env_values = true, long)]
    pub rpc_auth_token: Option<String>,

    /// Node cookie file that holds the RPC auth token.
    /// Defaults to `.cookie` in the default node data directory.
    #[arg(long)]
    pub rpc_cookie_file: Option<PathBuf>,

    /// Base URL used for requests to the RPC server.
    #[arg(default_value = "http://localhost:6013", long)]
    pub rpc_url: url::Url,

    #[arg(long, help = "Timeout for RPC requests in seconds (default: 60)")]
    pub timeout: Option<u64>,

    #[arg(short, long, help = "Enable verbose HTTP output")]
    pub verbose: bool,

    #[command(subcommand)]
    pub command: Command,
}
/// Handle a command, returning CLI output
async fn handle_command<RpcClient>(
    rpc_client: &RpcClient,
    command: Command,
) -> anyhow::Result<String>
where
    RpcClient: ClientT + Sync,
{
    Ok(match command {
        Command::Balance => {
            let balance = rpc_client.balance().await?;
            serde_json::to_string_pretty(&balance)?
        }
        Command::ConnectBlock {
            block,
            main_block_hash,
        } => {
            let block = serde_json::from_str(&block)?;
            let accepted =
                rpc_client.connect_block(block, main_block_hash).await?;
            format!("{accepted}")
        }
        Command::GetBlockHash { height } => {
            let block_hash = rpc_client.get_block_hash(height).await?;
            serde_json::to_string_pretty(&block_hash)?
        }
        Command::GetBlockIndex { block_hash } => {
            let block_index = rpc_client.get_block_index(block_hash).await?;
            serde_json::to_string_pretty(&block_index)?
        }
        Command::ConnectPeer { addr } => {
            let () = rpc_client.connect_peer(addr).await?;
            String::default()
        }
        Command::CreateDeposit {
            address,
            value_sats,
            fee_sats,
        } => {
            let txid = rpc_client
                .create_deposit(address, value_sats, fee_sats)
                .await?;
            format!("{txid}")
        }
        Command::CreateTransfer {
            dest,
            value_sats,
            fee_rate,
        } => {
            let txid = rpc_client
                .create_transfer(dest, value_sats, fee_rate)
                .await?;
            format!("{txid}")
        }
        Command::CreateTransferMany { dests, fee_rate } => {
            let txid = rpc_client.create_transfer_many(dests, fee_rate).await?;
            format!("{txid}")
        }
        Command::CreateWithdrawal {
            mainchain_address,
            amount_sats,
            fee_rate,
            mainchain_fee_sats,
        } => {
            let txid = rpc_client
                .create_withdrawal(
                    mainchain_address,
                    amount_sats,
                    fee_rate,
                    mainchain_fee_sats,
                )
                .await?;
            format!("{txid}")
        }
        Command::FormatDepositAddress { address } => {
            rpc_client.format_deposit_address(address).await?
        }
        Command::ForgetPeer { addr } => {
            rpc_client.forget_peer(addr).await?;
            String::default()
        }
        Command::GetBestMainchainBlockHash => {
            let block_hash = rpc_client.get_best_mainchain_block_hash().await?;
            serde_json::to_string_pretty(&block_hash)?
        }
        Command::GetBestSidechainBlockHash => {
            let block_hash = rpc_client.get_best_sidechain_block_hash().await?;
            serde_json::to_string_pretty(&block_hash)?
        }
        Command::GetBlock {
            block_hash,
            verbose,
        } => match verbose {
            Some(true) => {
                let block =
                    rpc_client.get_block(block_hash, Bool::<true>).await?;
                serde_json::to_string_pretty(&block)?
            }
            Some(false) | None => {
                let block =
                    rpc_client.get_block(block_hash, Bool::<false>).await?;
                serde_json::to_string_pretty(&block)?
            }
        },
        Command::GetBlockcount => {
            let blockcount = rpc_client.getblockcount().await?;
            format!("{blockcount}")
        }
        Command::GetBlockTemplate => {
            let template = rpc_client.get_block_template().await?;
            serde_json::to_string_pretty(&template)?
        }
        Command::GetBmmInclusions { block_hash } => {
            let bmm_inclusions =
                rpc_client.get_bmm_inclusions(block_hash).await?;
            serde_json::to_string_pretty(&bmm_inclusions)?
        }
        Command::GenerateMnemonic => rpc_client.generate_mnemonic().await?,
        Command::GetNewAddress => {
            let address = rpc_client.get_new_address().await?;
            format!("{address}")
        }
        Command::GetStxos { addresses } => {
            let addresses = addresses.into_iter().collect();
            let stxos = rpc_client.get_stxos(addresses).await?;
            serde_json::to_string_pretty(&stxos)?
        }
        Command::GetTransaction { txid } => {
            let tx_info = rpc_client.get_transaction(txid).await?;
            serde_json::to_string_pretty(&tx_info)?
        }
        Command::GetUtxos { addresses } => {
            let addresses = addresses.into_iter().collect();
            let utxos = rpc_client.get_utxos(addresses).await?;
            serde_json::to_string_pretty(&utxos)?
        }
        Command::GetWalletAddresses => {
            let addresses = rpc_client.get_wallet_addresses().await?;
            serde_json::to_string_pretty(&addresses)?
        }
        Command::GetWalletUtxos => {
            let utxos = rpc_client.get_wallet_utxos().await?;
            serde_json::to_string_pretty(&utxos)?
        }
        Command::GetUnconfirmedWalletUtxos => {
            let utxos = rpc_client.get_unconfirmed_wallet_utxos().await?;
            serde_json::to_string_pretty(&utxos)?
        }
        Command::GetWithdrawalBundle { m6id } => {
            let withdrawal_bundle =
                rpc_client.get_withdrawal_bundle(m6id).await?;
            serde_json::to_string_pretty(&withdrawal_bundle)?
        }
        Command::InvalidateBlock { block_hash } => {
            let () = rpc_client.invalidate_block(block_hash).await?;
            String::default()
        }
        Command::ListWithdrawalBundles => {
            let bundles = rpc_client.list_withdrawal_bundles().await?;
            serde_json::to_string_pretty(&bundles)?
        }
        Command::LatestFailedWithdrawalBundleHeight => {
            let height =
                rpc_client.latest_failed_withdrawal_bundle_height().await?;
            serde_json::to_string_pretty(&height)?
        }
        Command::ListPeers => {
            let peers = rpc_client.list_peers().await?;
            serde_json::to_string_pretty(&peers)?
        }
        Command::ListMempool => {
            let txs = rpc_client.list_mempool().await?;
            serde_json::to_string_pretty(&txs)?
        }
        Command::ListUtxos => {
            let utxos = rpc_client.list_utxos().await?;
            serde_json::to_string_pretty(&utxos)?
        }
        Command::MainchainSyncProgress => {
            let progress = rpc_client.mainchain_sync_progress().await?;
            serde_json::to_string_pretty(&progress)?
        }
        Command::Mine { fee_sats } => {
            let () = rpc_client.mine(fee_sats).await?;
            String::default()
        }
        Command::PendingWithdrawalBundle => {
            let withdrawal_bundle =
                rpc_client.pending_withdrawal_bundle().await?;
            serde_json::to_string_pretty(&withdrawal_bundle)?
        }
        Command::OpenApiSchema => {
            use utoipa::OpenApi as _;
            let mut schema =
                truthcoin_dc_app_rpc_api::open_api::RpcDoc::openapi();
            schema.merge(truthcoin_dc_app_rpc_api::node::PrivateRpcDoc::openapi());
            schema.merge(truthcoin_dc_app_rpc_api::node::RpcDoc::openapi());
            schema.merge(truthcoin_dc_app_rpc_api::wallet::RpcDoc::openapi());
            schema.to_pretty_json()?
        }
        Command::RemoveFromMempool { txid } => {
            let () = rpc_client.remove_from_mempool(txid).await?;
            String::default()
        }
        Command::ImportPrivateKey { private_key } => {
            let address = rpc_client.import_private_key(private_key).await?;
            format!("{address}")
        }
        Command::SetSeedFromMnemonic { mnemonic } => {
            let () = rpc_client.set_seed_from_mnemonic(mnemonic).await?;
            String::default()
        }
        Command::SidechainWealth => {
            let sidechain_wealth = rpc_client.sidechain_wealth_sats().await?;
            format!("{sidechain_wealth}")
        }
        Command::SignTransaction {
            transaction,
            broadcast,
        } => {
            let authorized = rpc_client
                .sign_transaction(transaction, Some(broadcast))
                .await?;
            serde_json::to_string_pretty(&authorized)?
        }
        Command::SubmitTransaction { transaction } => {
            let txid = rpc_client.submit_transaction(transaction).await?;
            format!("{txid}")
        }
        Command::Stop => {
            let () = rpc_client.stop().await?;
            String::default()
        }
        Command::GetVoterAddress => {
            let address = rpc_client.get_voter_address().await?;
            format!("{address}")
        }
        Command::MyUnconfirmedUtxos => {
            let utxos = rpc_client.my_unconfirmed_utxos().await?;
            json_response(&utxos)?
        }
        Command::GetTransactionInfo { txid } => {
            let tx_info = rpc_client.get_transaction_info(txid).await?;
            json_response(&tx_info)?
        }
        Command::GetNewEncryptionKey => {
            let epk = rpc_client.get_new_encryption_key().await?;
            format!("{epk}")
        }
        Command::GetNewVerifyingKey => {
            let vk = rpc_client.get_new_verifying_key().await?;
            format!("{vk}")
        }
        Command::EncryptMsg {
            encryption_pubkey,
            msg,
        } => rpc_client.encrypt_msg(encryption_pubkey, msg).await?,
        Command::DecryptMsg {
            encryption_pubkey,
            msg,
            utf8,
        } => {
            let msg_hex =
                rpc_client.decrypt_msg(encryption_pubkey, msg).await?;
            if utf8 {
                let msg_bytes: Vec<u8> = const_hex::decode(msg_hex)?;
                String::from_utf8(msg_bytes)?
            } else {
                msg_hex
            }
        }
        Command::SignArbitraryMsg { verifying_key, msg } => {
            let signature =
                rpc_client.sign_arbitrary_msg(verifying_key, msg).await?;
            format!("{signature}")
        }
        Command::SignArbitraryMsgAsAddr { address, msg } => {
            let authorization =
                rpc_client.sign_arbitrary_msg_as_addr(address, msg).await?;
            serde_json::to_string_pretty(&authorization)?
        }
        Command::VerifySignature {
            signature,
            verifying_key,
            dst,
            msg,
        } => {
            let res = rpc_client
                .verify_signature(signature, verifying_key, dst, msg)
                .await?;
            format!("{res}")
        }
        Command::DecisionPeriodStatus => {
            let status = rpc_client.decision_status().await?;
            json_response(&status)?
        }
        Command::DecisionList { period, status } => {
            use truthcoin_dc_app_rpc_api::markets::{
                DecisionFilter, DecisionState,
            };
            let decision_status = status.map(|s| match s.to_lowercase().as_str() {
                "created" | "available" => Ok(DecisionState::Created),
                "claimed" => Ok(DecisionState::Claimed),
                "voting" => Ok(DecisionState::Voting),
                "resolved" | "settled" => Ok(DecisionState::Resolved),
                "invalid" => Ok(DecisionState::Invalid),
                other => Err(anyhow::anyhow!(
                    "Unrecognized decision status: '{other}'. Valid values: created, claimed, voting, resolved, invalid"
                )),
            }).transpose()?;
            let filter = if period.is_some() || decision_status.is_some() {
                Some(DecisionFilter {
                    period,
                    status: decision_status,
                })
            } else {
                None
            };
            let decisions = rpc_client.decision_list(filter).await?;
            if let Some(p) = period {
                let info = rpc_client.decision_listing_fee(p).await.ok();
                let mut out = String::new();
                if let Some(info) = info {
                    let claimed_indexes: Vec<u32> = decisions
                        .iter()
                        .filter(|d| d.period_index == p)
                        .map(|d| d.decision_index)
                        .collect();
                    out.push_str(&render_period_slot_grid(
                        p,
                        &info,
                        &claimed_indexes,
                    ));
                    out.push('\n');
                }
                out.push_str(&json_response(&decisions)?);
                out
            } else {
                json_response(&decisions)?
            }
        }
        Command::DecisionGet { decision_id } => {
            let entry = rpc_client.decision_get(decision_id).await?;
            json_response(&entry)?
        }
        Command::DecisionListingFee { period } => {
            let info = rpc_client.decision_listing_fee(period).await?;
            json_response(&info)?
        }
        Command::DecisionFeeForId { decision_id } => {
            let fee = rpc_client.decision_fee_for_id(decision_id).await?;
            format!("{fee} sats")
        }
        Command::DecisionClaim {
            period_index,
            decision_type,
            header,
            description,
            min,
            max,
            increment,
            option_0_label,
            option_1_label,
            option_labels,
            fee_rate,
            max_listing_fee_sats,
        } => {
            use truthcoin_dc_app_rpc_api::markets::{
                DecisionClaimItem, DecisionClaimRequest,
            };

            match decision_type.as_str() {
                "binary" | "scaled" | "category" => {}
                other => {
                    return Err(anyhow::anyhow!(
                        "Invalid --decision-type '{other}': must be \
                         'binary', 'scaled', or 'category'"
                    ));
                }
            }

            if let Some(ref labels) = option_labels
                && labels.len() < 2
            {
                return Err(anyhow::anyhow!(
                    "Category decisions require at least 2 option labels, got {}",
                    labels.len()
                ));
            }

            let request = DecisionClaimRequest {
                decision_type,
                decisions: vec![DecisionClaimItem {
                    period_index,
                    header,
                    description,
                    option_0_label,
                    option_1_label,
                    option_labels,
                    tags: None,
                }],
                min,
                max,
                increment,
                fee_rate,
                max_listing_fee_sats,
            };

            let resp = rpc_client.decision_claim(request).await?;
            format!(
                "Decision claimed:\n  txid: {}\n  decision_ids: {}\n  listing_fee_paid_sats: {}",
                resp.txid,
                resp.decision_ids.join(", "),
                resp.listing_fee_paid_sats
            )
        }
        Command::MarketCreate {
            title,
            description,
            dimensions_json,
            beta,
            trading_fee,
            step_fee_sats,
            initial_liquidity,
            tx_pow_hash_selector,
            tx_pow_ordering,
            tx_pow_difficulty,
            fee_rate,
            max_listing_fee_sats,
        } => {
            use truthcoin_dc_app_rpc_api::markets::{
                DimensionInput, MarketCreateRequest,
            };
            let dimensions: Vec<DimensionInput> =
                serde_json::from_str(&dimensions_json).map_err(|e| {
                    anyhow::anyhow!("failed to parse --dimensions-json: {e}")
                })?;
            let request = MarketCreateRequest {
                title: title.clone(),
                description,
                dimensions,
                beta,
                trading_fee: Some(trading_fee),
                step_fee_sats,
                initial_liquidity,
                tx_pow_hash_selector,
                tx_pow_ordering,
                tx_pow_difficulty,
                fee_rate,
                max_listing_fee_sats,
            };
            let resp = rpc_client.market_create(request).await?;
            let mut out = format!(
                "Market '{title}' created: txid={}, market_id={}",
                resp.txid, resp.market_id
            );
            if !resp.claimed_decisions.is_empty() {
                out.push_str("\nClaimed decisions:");
                for d in &resp.claimed_decisions {
                    out.push_str(&format!(
                        "\n  - id={} period={} fee_sats={}",
                        d.id, d.period_index, d.listing_fee_paid_sats
                    ));
                }
            }
            out
        }
        Command::ListOpenPeriods => {
            let periods = rpc_client.list_open_periods_with_pricing().await?;
            if periods.is_empty() {
                "No open periods.".to_string()
            } else {
                let mut out = String::from("Open periods:\n");
                for p in periods {
                    out.push_str(&format!(
                        "  period {} — cheapest: {} sats (tier {}), \
                         slots/tier {:?}\n",
                        p.period_index,
                        p.cheapest_available_slot_sats,
                        p.cheapest_available_tier,
                        p.slots_available_by_tier,
                    ));
                }
                out
            }
        }
        Command::MarketList => {
            let markets = rpc_client.market_list().await?;
            if markets.is_empty() {
                "No markets in Trading state found.".to_string()
            } else {
                let mut output = String::new();
                output.push_str("Markets in Trading State:\n");
                output.push_str("┌──────────────────┬──────────────────────────┬─────────────────────────┬──────────────┬────────────┐\n");
                output.push_str("│ Market ID        │ Title                    │ Outcomes                │ Volume       │ State      │\n");
                output.push_str("├──────────────────┼──────────────────────────┼─────────────────────────┼──────────────┼────────────┤\n");

                for market in &markets {
                    let short_id = market.market_id.clone();

                    let short_title = if market.title.len() > 22 {
                        format!("{}...", &market.title[..19])
                    } else {
                        market.title.clone()
                    };

                    let outcomes_display =
                        format!("{} outcomes", market.outcome_count);
                    let short_outcomes = if outcomes_display.len() > 21 {
                        format!("{}...", &outcomes_display[..18])
                    } else {
                        outcomes_display
                    };

                    let volume_display = format!("{}", market.volume_sats);
                    let short_volume = if volume_display.len() > 12 {
                        format!("{}...", &volume_display[..9])
                    } else {
                        volume_display
                    };

                    output.push_str(&format!(
                        "│ {:16} │ {:24} │ {:23} │ {:12} │ {:10} │\n",
                        short_id,
                        short_title,
                        short_outcomes,
                        short_volume,
                        market.state
                    ));
                }

                output.push_str("└──────────────────┴──────────────────────────┴─────────────────────────┴──────────────┴────────────┘\n");
                output.push_str(&format!("\nTotal markets: {}", markets.len()));
                output
            }
        }
        Command::MarketGet { market_id } => {
            let market = rpc_client.market_get(market_id).await?;
            json_response(&market)?
        }
        Command::MarketPriceHistory { market_id } => {
            let points = rpc_client.market_price_history(market_id).await?;
            json_response(&points)?
        }
        Command::MarketBuy {
            market_id,
            outcome_index,
            shares_amount,
            max_cost,
        } => {
            use truthcoin_dc_app_rpc_api::markets::MarketBuyRequest;
            let request = MarketBuyRequest {
                market_id: market_id.clone(),
                outcome_index,
                shares_amount,
                max_cost: Some(max_cost),
                dry_run: Some(false),
            };
            let result = rpc_client.market_buy(request).await?;
            format!(
                "Successfully submitted buy shares transaction!\n\
                Market: {}\n\
                Outcome Index: {}\n\
                Shares: {:.4}\n\
                Cost: {} sats\n\
                Transaction ID: {}",
                market_id,
                outcome_index,
                shares_amount,
                result.cost_sats,
                result.txid.unwrap_or_default()
            )
        }
        Command::MarketSell {
            market_id,
            outcome_index,
            shares_amount,
            seller_address,
            min_proceeds,
        } => {
            use truthcoin_dc_app_rpc_api::markets::MarketSellRequest;
            let request = MarketSellRequest {
                market_id: market_id.clone(),
                outcome_index,
                shares_amount,
                seller_address,
                min_proceeds: Some(min_proceeds),
                dry_run: Some(false),
            };
            let result = rpc_client.market_sell(request).await?;
            let txid_display = match &result.txid {
                Some(txid) => txid.clone(),
                None => "None (dry run)".to_string(),
            };
            format!(
                "Successfully submitted sell shares transaction!\n\
                Market: {}\n\
                Outcome Index: {}\n\
                Shares Sold: {:.4}\n\
                Gross Proceeds: {} sats\n\
                Trading Fee: {} sats\n\
                Net Proceeds: {} sats\n\
                Transaction ID: {}",
                market_id,
                outcome_index,
                shares_amount,
                result.proceeds_sats,
                result.trading_fee_sats,
                result.net_proceeds_sats,
                txid_display
            )
        }
        Command::MarketTrade {
            market_id,
            deltas,
            max_cost,
            trader_address,
            dry_run,
        } => {
            use truthcoin_dc_app_rpc_api::markets::MarketTradeRequest;
            let result = rpc_client
                .market_trade(MarketTradeRequest {
                    market_id,
                    deltas: deltas.0,
                    trader_address,
                    max_cost,
                    dry_run: Some(dry_run),
                })
                .await?;
            serde_json::to_string_pretty(&result)?
        }
        Command::MarketAmplifyBeta {
            market_id,
            amount_sats,
        } => {
            use truthcoin_dc_app_rpc_api::markets::MarketAmplifyBetaRequest;
            let request = MarketAmplifyBetaRequest {
                market_id: market_id.clone(),
                amount_sats,
            };
            let txid = rpc_client.market_amplify_beta(request).await?;
            format!("AmplifyBeta submitted for market {market_id}: {txid}")
        }
        Command::MarketSendShares {
            market_id,
            outcome_index,
            shares,
            sender,
            dest,
            fee_rate,
        } => {
            use truthcoin_dc_app_rpc_api::markets::MarketSendSharesRequest;
            let request = MarketSendSharesRequest {
                market_id: market_id.clone(),
                outcome_index,
                shares,
                sender,
                dest,
                fee_rate,
            };
            let txid = rpc_client.market_send_shares(request).await?;
            format!("Shares sent in market {market_id}: {txid}")
        }
        Command::MarketPositions { address, market_id } => {
            let addr = match address {
                Some(a) => a,
                None => rpc_client.get_new_address().await?,
            };
            let holdings = rpc_client.market_positions(addr, market_id).await?;
            json_response(&holdings)?
        }
        Command::CalculateShareCost {
            market_id,
            outcome_index,
            shares_amount,
        } => {
            use truthcoin_dc_app_rpc_api::markets::MarketBuyRequest;
            let request = MarketBuyRequest {
                market_id: market_id.clone(),
                outcome_index,
                shares_amount,
                max_cost: None,
                dry_run: Some(true),
            };
            let result = rpc_client.market_buy(request).await?;

            format!(
                "Share Purchase Cost Calculation:\n\
                Market: {}\n\
                Outcome Index: {}\n\
                Shares Amount: {:.4}\n\
                Estimated Cost: {} sats ({:.8} BTC)",
                market_id,
                outcome_index,
                shares_amount,
                result.cost_sats,
                result.cost_sats as f64 / 100_000_000.0
            )
        }
        Command::CalculateInitialLiquidity {
            beta,
            num_outcomes,
            dimensions,
        } => {
            use truthcoin_dc_app_rpc_api::markets::CalculateInitialLiquidityRequest;

            let request = CalculateInitialLiquidityRequest {
                beta,
                dimensions,
                num_outcomes,
            };

            let result =
                rpc_client.calculate_initial_liquidity(request).await?;

            format!(
                "Initial Liquidity Calculation:\n\
                ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\
                Beta Parameter:       {:.2}\n\
                Number of Outcomes:   {}\n\
                Market Configuration: {}\n\
                \n\
                Calculation Details:\n\
                {}\n\
                \n\
                Required Initial Liquidity: {} sats\n\
                Minimum Treasury:          {} sats\n\
                \n\
                Formula Used: Initial Liquidity = β × ln(Number of States)\n\
                             = {:.2} × ln({}) = {:.6} ≈ {} sats\n\
                ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
                result.beta,
                result.num_outcomes,
                result.market_config,
                result.outcome_breakdown,
                result.initial_liquidity_sats,
                result.min_treasury_sats,
                result.beta,
                result.num_outcomes,
                lmsr_liquidity(result.beta, result.num_outcomes),
                result.initial_liquidity_sats
            )
        }
        Command::VoteVoter { address } => {
            let voter = rpc_client.vote_voter(address).await?;
            json_response(&voter)?
        }
        Command::VoteVoters => {
            let voters = rpc_client.vote_voters().await?;
            json_response(&voters)?
        }
        Command::VoterAddresses => {
            let voters = rpc_client.voter_addresses().await?;
            json_response(&voters)?
        }
        Command::VoteSubmit {
            decision_id,
            vote_value,
            votes,
            fee_rate,
            voter,
        } => {
            use truthcoin_dc_app_rpc_api::markets::BallotItem;
            let vote_items = if let Some(batch) = votes {
                parse_ballot(&batch)?
            } else if let (Some(id), Some(val)) = (decision_id, vote_value) {
                vec![BallotItem {
                    decision_id: id,
                    vote_value: parse_vote_value(&val)?,
                }]
            } else {
                return Ok(
                    "Error: provide --decision-id and --vote-value, or --votes"
                        .to_string(),
                );
            };
            let txid =
                rpc_client.vote_submit(vote_items, fee_rate, voter).await?;
            format!("Vote submitted: {txid}")
        }
        Command::VoteReveal {
            period,
            fee_rate,
            voter,
        } => {
            let txid = rpc_client.vote_reveal(period, fee_rate, voter).await?;
            format!("Ballot revealed: {txid}")
        }
        Command::VoteList {
            voter,
            decision_id,
            period_id,
        } => {
            use truthcoin_dc_app_rpc_api::markets::VoteFilter;
            let filter = VoteFilter {
                voter,
                decision_id,
                period_id,
            };
            let votes = rpc_client.vote_list(filter).await?;
            json_response(&votes)?
        }
        Command::VotePeriod { period_id } => {
            let period = rpc_client.vote_period(period_id).await?;
            json_response(&period)?
        }
        Command::VoteSimulate { path } => {
            let request = serde_json::from_slice(&std::fs::read(path)?)?;
            let simulation = rpc_client.vote_simulate(request).await?;
            json_response(&simulation)?
        }
        Command::VotecoinTransfer {
            dest,
            amount,
            fee_rate,
            sender,
        } => {
            let txid = rpc_client
                .transfer_votecoin(dest, amount, fee_rate, sender)
                .await?;
            format!("Votecoin transferred: {txid}")
        }
        Command::VotecoinBalance { address } => {
            let balance = rpc_client.votecoin_balance(address).await?;
            format!("{balance}")
        }
        Command::CreateOffer {
            amount,
            price_sats,
            seller,
            pay_to,
        } => {
            let offer_id = rpc_client
                .create_offer(amount, price_sats, seller, pay_to)
                .await?;
            format!("{offer_id}")
        }
        Command::ListOffers => {
            let offers = rpc_client.list_offers().await?;
            json_response(&offers)?
        }
        Command::TakeOffer {
            offer_id,
            fee_rate,
            buyer,
        } => {
            let txid = rpc_client.take_offer(offer_id, fee_rate, buyer).await?;
            format!("Offer taken: {txid}")
        }
        Command::CancelOffer { offer_id, fee_rate } => {
            let txid = rpc_client.cancel_offer(offer_id, fee_rate).await?;
            format!("Offer cancelled: {txid}")
        }
        Command::ChannelGet { channel_id } => {
            let channel = rpc_client.channel_get(channel_id).await?;
            json_response(&channel)?
        }
        Command::ChannelList { party } => {
            let channels = rpc_client.channel_list(party).await?;
            json_response(&channels)?
        }
        Command::ChannelOpen {
            market_id,
            party_0,
            party_1,
            opening,
            window,
            fee_rate,
        } => {
            use truthcoin_dc_app_rpc_api::channels::ChannelOpenRequest;
            let request = ChannelOpenRequest {
                market_id,
                parties: [party_0, party_1],
                opening,
                window,
                fee_rate,
            };
            let response = rpc_client.channel_open(request).await?;
            json_response(&response)?
        }
        Command::ChannelSignActor {
            transaction,
            party,
            balance,
        } => {
            let actor_proof = rpc_client
                .channel_sign_actor(*transaction, party, balance)
                .await?;
            json_response(&actor_proof)?
        }
        Command::ChannelSendOpen {
            channel_id,
            actor_proof,
        } => {
            let txid = rpc_client
                .channel_send_open(channel_id, actor_proof)
                .await?;
            format!("Channel opening sent: {txid}")
        }
        Command::ChannelForget { channel_id } => {
            let () = rpc_client.channel_forget(channel_id).await?;
            "Channel forgotten".to_string()
        }
        Command::ChannelListMine => {
            json_response(&rpc_client.channel_list_mine().await?)?
        }
        Command::ChannelExport => {
            json_response(&rpc_client.channel_export().await?)?
        }
        Command::ChannelImport { path } => {
            let records =
                serde_json::from_str(&std::fs::read_to_string(path)?)?;
            let imported = rpc_client.channel_import(records).await?;
            format!("Imported {imported} channel records")
        }
        Command::ChannelPropose {
            channel_id,
            party,
            outcome_index,
            shares,
            sats,
            fee_payer,
        } => {
            let trade = ChannelTrade {
                outcome_index,
                shares,
                sats,
                fee_payer,
            };
            let states =
                rpc_client.channel_propose(channel_id, party, trade).await?;
            json_response(&states)?
        }
        Command::ChannelRecord { channel_id, party } => {
            let record = rpc_client.channel_record(channel_id, party).await?;
            json_response(&record)?
        }
        Command::ChannelSign { state, signer } => {
            let signed = rpc_client.channel_sign(state, signer).await?;
            json_response(&signed)?
        }
        Command::ChannelStore { state } => {
            if rpc_client.channel_store(*state).await? {
                "Channel state stored; the wallet holds proof of guilt"
                    .to_string()
            } else {
                "Channel state stored".to_string()
            }
        }
        Command::ChannelClose {
            channel_id,
            closer,
            state,
            accept,
            fee_rate,
        } => {
            use truthcoin_dc_app_rpc_api::channels::ChannelCloseRequest;
            let request = ChannelCloseRequest {
                channel_id,
                closer,
                state: state.map(|state| *state),
                accept,
                fee_rate,
            };
            let txid = rpc_client.channel_close(request).await?;
            format!("Channel close sent: {txid}")
        }
        Command::ChannelPunish {
            channel_id,
            first,
            second,
            fee_rate,
        } => {
            use truthcoin_dc_app_rpc_api::channels::ChannelPunishRequest;
            let request = ChannelPunishRequest {
                channel_id,
                first: first.map(|first| *first),
                second: *second,
                fee_rate,
            };
            let txid = rpc_client.channel_punish(request).await?;
            format!("Channel punish sent: {txid}")
        }
    })
}

fn set_tracing_subscriber() -> anyhow::Result<()> {
    let stdout_layer = tracing_subscriber::fmt::layer()
        .with_ansi(std::io::IsTerminal::is_terminal(&std::io::stdout()))
        .with_file(true)
        .with_line_number(true);

    let subscriber = tracing_subscriber::registry().with(stdout_layer);
    tracing::subscriber::set_global_default(subscriber)?;
    Ok(())
}

/// A missing cookie file gives no token, so public methods still work.
fn read_cookie_token(
    rpc_cookie_file: Option<PathBuf>,
) -> anyhow::Result<Option<String>> {
    let Some(path) = rpc_cookie_file.or_else(|| {
        dirs::data_dir().map(|dir| dir.join("truthcoin_dc").join(".cookie"))
    }) else {
        return Ok(None);
    };
    match std::fs::read_to_string(&path) {
        Ok(content) => Ok(Some(content.trim().to_owned())),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(anyhow::Error::new(err).context(format!(
            "failed to read RPC cookie file `{}`",
            path.display()
        ))),
    }
}

impl Cli {
    pub async fn run(self) -> anyhow::Result<String> {
        if self.verbose {
            set_tracing_subscriber()?;
        }

        const DEFAULT_TIMEOUT: u64 = 60;

        let request_id = uuid::Uuid::new_v4().as_simple().to_string();

        tracing::info!("request ID: {}", request_id);

        let mut headers = HeaderMap::from_iter([(
            http::header::HeaderName::from_static("x-request-id"),
            http::header::HeaderValue::from_str(&request_id)?,
        )]);
        let rpc_auth_token = match self.rpc_auth_token {
            Some(token) => Some(token),
            None => read_cookie_token(self.rpc_cookie_file)?,
        };
        if let Some(token) = rpc_auth_token {
            let mut value = http::header::HeaderValue::from_str(&format!(
                "Bearer {token}"
            ))?;
            value.set_sensitive(true);
            headers.insert(http::header::AUTHORIZATION, value);
        }

        let builder = HttpClientBuilder::default()
            .request_timeout(Duration::from_secs(
                self.timeout.unwrap_or(DEFAULT_TIMEOUT),
            ))
            .set_rpc_middleware(
                jsonrpsee::core::middleware::RpcServiceBuilder::new()
                    .rpc_logger(1024),
            )
            .set_headers(headers);

        let client = builder.build(self.rpc_url)?;
        let result = handle_command(&client, self.command).await?;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use clap::Parser as _;

    use super::*;

    /// Every channel command parses its arguments
    #[test]
    fn channel_commands_parse() {
        let party = Address([1u8; 20]).to_string();
        let id = ChannelId([2u8; 20]).to_string();
        let balance = r#"{"sats":5,"shares":[0,7]}"#;
        let state = format!(
            r#"{{"channel_id":"{id}","number":2,"type":"Update","balances":[{balance},{balance}]}}"#
        );
        let authorization = concat!(
            r#"{"verifying_key":"#,
            r#""ba-svk14tuzgp8977l6wdfvuzf7f247sfp48pwkf258qzg22mg65dsknqqq2wdq3n","#,
            r#""signature":"0x90a0075df67e21f6b0fd794b164e7e84aa9ec9d96572d18b1dd4e89"#,
            r#"f3b907e6f825cbce6a6d9e7fcfda80bc7c5050e88c8934e060bd376c99f6044460bf6"#,
            r#"e607"}"#
        );
        let signed =
            format!(r#"{{"state":{state},"authorization":{authorization}}}"#);
        let transaction =
            serde_json::to_string(&truthcoin_dc_types::Transaction::default())
                .unwrap();
        let opening = format!("[{balance},{balance}]");
        let commands: [&[&str]; 16] = [
            &["channel-get", &id],
            &["channel-list", "--party", &party],
            &[
                "channel-open",
                "--market-id",
                "0123456789ab",
                "--party-0",
                &party,
                "--party-1",
                &party,
                "--opening",
                &opening,
                "--window",
                "6",
            ],
            &[
                "channel-sign-actor",
                &transaction,
                "--party",
                &party,
                "--balance",
                balance,
            ],
            &["channel-send-open", &id, authorization],
            &["channel-forget", &id],
            &["channel-list-mine"],
            &["channel-export"],
            &["channel-import", "channels.json"],
            &[
                "channel-propose",
                &id,
                "--party",
                &party,
                "--outcome-index",
                "0",
                "--shares",
                "-5",
                "--sats",
                "-7",
                "--fee-payer",
                &party,
            ],
            &["channel-record", &id, "--party", &party],
            &["channel-close", &id, "--closer", &party, "--accept"],
            &["channel-sign", &state, "--signer", &party],
            &["channel-store", &signed],
            &["channel-close", &id, "--closer", &party, "--state", &signed],
            &[
                "channel-punish",
                &id,
                "--first",
                &signed,
                "--second",
                &signed,
            ],
        ];
        for command in commands {
            let args =
                std::iter::once("truthcoin-cli").chain(command.iter().copied());
            assert!(
                Cli::try_parse_from(args).is_ok(),
                "{} does not parse",
                command[0]
            );
        }
    }

    #[test]
    fn parse_create_transfer_many() {
        let address = Address([1u8; 20]);
        for suffix in ["", " \t\r\n"] {
            let cli = Cli::parse_from([
                "truthcoin-cli",
                "create-transfer-many",
                &format!("{{\"{address}\": 1000}}{suffix}"),
                "--fee-rate",
                "5",
            ]);
            let Command::CreateTransferMany { dests, fee_rate } = cli.command
            else {
                panic!("the command is not create-transfer-many");
            };
            assert_eq!(dests.0, BTreeMap::from([(address, 1000)]));
            assert_eq!(fee_rate, Some(5));
        }
    }

    #[test]
    fn refuse_a_second_transfer_map() {
        let address = Address([1u8; 20]);
        let other_address = Address([2u8; 20]);
        let result = Cli::try_parse_from([
            "truthcoin-cli",
            "create-transfer-many",
            &format!("{{\"{address}\": 1000}} {{\"{other_address}\": 2000}}"),
            "--fee-rate",
            "5",
        ]);
        assert!(result.is_err(), "the CLI accepted a second map: {result:?}");
    }

    /// Text after a transfer map is refused
    #[test]
    fn refuse_trailing_text() {
        let address = Address([1u8; 20]);
        let result = Cli::try_parse_from([
            "truthcoin-cli",
            "create-transfer-many",
            &format!("{{\"{address}\": 1000}} invalid"),
            "--fee-rate",
            "5",
        ]);
        assert!(result.is_err(), "the CLI accepted extra text: {result:?}");
    }

    /// A transfer parse error starts with the offending address path
    #[test]
    fn transfer_error_path() {
        let address = Address([1u8; 20]);
        let error = JsonParser::<TransferDests>::parse(&format!(
            "{{\"{address}\": \"invalid\"}}"
        ))
        .unwrap_err();
        assert!(error.to_string().starts_with(&format!("{address}:")));
    }

    // Without `MapPreventDuplicates`, serde keeps the last value for a
    // repeated key and drops the first payment.
    #[test]
    fn refuse_a_repeated_address() {
        let address = Address([1u8; 20]);
        let result = Cli::try_parse_from([
            "truthcoin-cli",
            "create-transfer-many",
            &format!("{{\"{address}\": 1000, \"{address}\": 5000}}"),
            "--fee-rate",
            "5",
        ]);
        assert!(result.is_err());
    }

    /// Ballots parse numbers and "inconclusive", rejecting bad entries
    #[test]
    fn ballot_parsing() {
        let items = parse_ballot("aa:1, bb :inconclusive,cc:0.5").unwrap();
        assert_eq!(
            items
                .iter()
                .map(|item| (item.decision_id.as_str(), item.vote_value))
                .collect::<Vec<_>>(),
            vec![("aa", Some(1.0)), ("bb", None), ("cc", Some(0.5))]
        );
        assert!(parse_ballot("aa:1,bb:abstain").is_err());
        assert!(parse_ballot("aa:1,bb").is_err());
        assert_eq!(parse_vote_value("Inconclusive").unwrap(), None);
        assert!(parse_vote_value("yes").is_err());
        for word in ["nan", "NaN", "inf", "-inf", "infinity"] {
            assert!(parse_vote_value(word).is_err(), "{word}");
        }
        assert!(parse_ballot("aa:1,bb:nan").is_err());
    }
}
