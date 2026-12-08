use serde::{Deserialize, Serialize};
use truthcoin_dc_types::{
    Address, Transaction, Txid,
    channel::{
        Channel, ChannelBalance, ChannelId, ChannelRecord, ChannelState,
        SignedChannelState,
    },
};
use utoipa::ToSchema;

/// A channel with its id
#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct ListedChannel {
    pub channel_id: ChannelId,
    #[serde(flatten)]
    pub channel: Channel,
}

/// What this wallet keeps for one party of a channel
#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct OwnChannel {
    pub channel_id: ChannelId,
    pub party: Address,
    /// The channel on chain. None before it opens and after it ends.
    pub channel: Option<Channel>,
    pub record: ChannelRecord,
    /// The highest state both parties signed. None while that is state 1.
    pub agreed: Option<ChannelState>,
    /// The height from which a pending close pays out
    pub window_end: Option<u32>,
}

/// One record of a backup of this wallet's channels
#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct ChannelBackup {
    pub channel_id: ChannelId,
    pub party: Address,
    pub record: ChannelRecord,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct OwnChannels {
    pub channels: Vec<OwnChannel>,
    /// Openings this wallet built that await another wallet's signature
    pub pending_opens: Vec<ChannelId>,
}

/// The two unsigned states of a trade
#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct ChannelProposal {
    /// The state that carries out the trade
    pub update: ChannelState,
    /// The same split under the next number, which makes the trade final
    pub lock_in: ChannelState,
}

/// Request to open a channel. This wallet's coins pay the two opening
/// `sats` amounts and the miner fee.
#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct ChannelOpenRequest {
    pub market_id: String,
    pub parties: [Address; 2],
    /// The opening balance of each party, in the order of `parties`
    pub opening: [ChannelBalance; 2],
    /// Waiting period after a post, in blocks
    pub window: u32,
    /// Miner fee rate in sat/byte, default 1
    pub fee_rate: Option<u64>,
}

#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct ChannelOpenResponse {
    pub channel_id: ChannelId,
    pub transaction: Transaction,
    /// Set when this wallet signed and sent the transaction. Otherwise the
    /// party that puts shares in signs it with `channel_sign_actor`, and
    /// `channel_send_open` sends it.
    pub txid: Option<Txid>,
}

/// Request to post a state of a channel, or to pay the channel out
#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct ChannelCloseRequest {
    pub channel_id: ChannelId,
    /// The wallet party that closes
    pub closer: Address,
    /// A state signed by the other party: an update to post, or a close to
    /// pay out at once
    pub state: Option<SignedChannelState>,
    /// With no `state`, pay out the other party's pending post at once. The
    /// wallet asks for this when the closer signed a state above 2, because
    /// a reorg that drops the post would turn this into a post of the
    /// opening. Waiting for the post's window to pass needs no call.
    #[serde(default)]
    pub accept: bool,
    /// Miner fee rate in sat/byte, default 1
    pub fee_rate: Option<u64>,
}

/// Request to show that a party of a channel broke its rules
#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct ChannelPunishRequest {
    pub channel_id: ChannelId,
    pub first: Option<SignedChannelState>,
    pub second: SignedChannelState,
    /// Miner fee rate in sat/byte, default 1
    pub fee_rate: Option<u64>,
}
