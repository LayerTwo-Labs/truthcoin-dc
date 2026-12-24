use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use utoipa::ToSchema;

use crate::{M6id, OutPoint, Output, WithdrawalBundle, WithdrawalBundleStatus};

/// Information we have regarding a withdrawal bundle
#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub enum WithdrawalBundleInfo {
    /// Withdrawal bundle is known
    Known(WithdrawalBundle),
    /// Withdrawal bundle is unknown but unconfirmed / failed
    Unknown,
    /// If an unknown withdrawal bundle is confirmed, ALL UTXOs are
    /// considered spent.
    UnknownConfirmed {
        spend_utxos: BTreeMap<OutPoint, Output>,
    },
}

/// What a market output that no transaction created or spent holds
#[derive(
    Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize, ToSchema,
)]
pub enum MarketUtxoReason {
    /// The market treasury
    Treasury,
    /// The fees of the market author
    AuthorFee,
    /// What a trade returns to its trader: the inputs and sell proceeds left
    /// after the buy cost and fees
    TradeChange,
    /// The payout of settled shares, to the shareholder
    SharePayout,
    /// A share of the author fees at settlement
    FeePayout,
    /// The refund to the market creator at settlement
    CreatorRefund,
    /// The pool of a period's decision listing fees
    ListingPool,
    /// A share of a listing fee pool, to a reputation holder
    ListingPayout,
    /// An output of a channel, removed when the channel pays out
    ChannelFunds,
    /// What a party receives when a channel pays out
    ChannelPayout,
}

/// An output that market code created or removed outside any transaction
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize, ToSchema)]
pub struct MarketUtxo {
    pub outpoint: OutPoint,
    pub output: Output,
    pub reason: MarketUtxoReason,
}

/// The market outputs that one block created and removed outside its body,
/// each list in the order the node applied it
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub struct MarketUtxoChanges {
    pub creates: Vec<MarketUtxo>,
    pub deletes: Vec<MarketUtxo>,
}

impl MarketUtxoChanges {
    pub fn is_empty(&self) -> bool {
        self.creates.is_empty() && self.deletes.is_empty()
    }
}

/// A withdrawal bundle this sidechain built
#[derive(Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct KnownWithdrawalBundle {
    pub m6id: M6id,
    pub bundle: WithdrawalBundle,
    /// Sidechain height at which the bundle was created
    pub height_created: u32,
    pub status: WithdrawalBundleStatus,
    /// Sidechain height at which the bundle reached its status
    pub status_height: u32,
}
