use std::{borrow::Borrow, collections::HashSet};

use bitcoin::amount::CheckedSum;
use borsh::{self, BorshSerialize};
use rustreexo::accumulator::proof::Proof as UtreexoProof;
use serde::{Deserialize, Serialize};
use utoipa::ToSchema;

use crate::{
    address::Address,
    authorization::Authorization,
    channel::{ChannelBalance, ChannelId, SignedChannelState},
    decision::DecisionType,
    error,
    hashes::{
        self, Hash, InputsMerkleRoot, M6id, OfferId, OutputsMerkleRoot,
        TxMerkleRoot, Txid, hash_with_scratch_buffer,
    },
    market::{DimensionSpec, MarketId},
    offer::{SignedOffer, VotecoinOffer},
    schema,
    votecoin::Votecoin,
};

pub mod inputs;
pub use inputs::Inputs;
pub mod outpoint;
pub use outpoint::{OutPoint, OutPointKey};
pub mod output;
pub use output::{
    Content as OutputContent, Output, Pointed as PointedOutput,
    PointedOutputRef,
};
pub mod outputs;
pub use outputs::Outputs;

pub trait GetAddress {
    fn get_address(&self) -> Address;
}

pub trait GetValue {
    fn get_value(&self) -> bitcoin::Amount;
}

/// Reference to a tx input.
#[derive(
    Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize, ToSchema,
)]
pub enum InPoint {
    /// Transaction input
    Regular {
        txid: Txid,
        // index of the spend in the inputs to spend_tx
        vin: u32,
    },
    // Created by mainchain withdrawals
    Withdrawal {
        m6id: M6id,
    },
    /// Removed from the state without a spend (wallet sync for stale UTXOs)
    Redistribution,
}

/// One leg of a trade: shares of one tradeable outcome to buy (positive) or
/// sell (negative)
#[derive(
    BorshSerialize,
    Clone,
    Copy,
    Debug,
    Deserialize,
    Eq,
    PartialEq,
    Serialize,
    ToSchema,
)]
pub struct ShareDelta {
    /// Position within the market's tradeable outcomes
    pub outcome_index: u32,
    pub shares: i64,
}

/// Struct representing a single vote in a batch vote transaction
#[derive(
    BorshSerialize,
    Clone,
    Copy,
    Debug,
    Deserialize,
    PartialEq,
    Serialize,
    ToSchema,
)]
pub struct BallotItem {
    /// 4 byte decision ID
    pub decision_id_bytes: [u8; 4],
    /// The normalized vote value: 0.0-1.0 for binary and scaled decisions,
    /// the option index for categorical ones
    #[borsh(serialize_with = "crate::util::borsh::serialize::f64")]
    pub vote_value: f64,
}

#[derive(
    BorshSerialize, Clone, Debug, Deserialize, PartialEq, Serialize, ToSchema,
)]
pub struct DecisionClaimEntry {
    pub decision_id_bytes: [u8; 4],
    pub header: String,
    pub description: String,
    pub option_0_label: Option<String>,
    pub option_1_label: Option<String>,
    pub option_labels: Option<Vec<String>>,
    pub tags: Option<Vec<String>>,
}

#[derive(
    BorshSerialize, Clone, Debug, Deserialize, PartialEq, Serialize, ToSchema,
)]
pub struct ClaimDecisionPayload {
    #[schema(value_type = String)]
    pub decision_type: DecisionType,
    pub decisions: Vec<DecisionClaimEntry>,
}

#[allow(clippy::enum_variant_names)]
#[derive(BorshSerialize, Clone, Debug, Deserialize, Serialize, ToSchema)]
#[schema(as = TxData)]
pub enum TransactionData {
    /// Claim one or more decisions.
    /// Binary: 1 entry. Scaled: 1 entry. Category: 2+ entries.
    ClaimDecision(ClaimDecisionPayload),
    /// Create a prediction market using dimension bracket notation.
    /// The initial LMSR beta is derived from the treasury output amount
    /// (`beta = treasury / ln(num_outcomes)`), so no beta field is needed.
    CreateMarket {
        title: String,
        description: String,
        #[schema(value_type = Vec<String>)]
        dimension_specs: Vec<DimensionSpec>,
        new_claims: Vec<ClaimDecisionPayload>,
        #[borsh(serialize_with = "crate::util::borsh::serialize::option_f64")]
        trading_fee: Option<f64>,
        step_fee_sats: Option<u64>,
        tx_pow_hash_selector: Option<u8>,
        tx_pow_ordering: Option<u8>,
        tx_pow_difficulty: Option<u8>,
    },
    /// Move a market's share vector: buy and sell any of its tradeable
    /// outcomes at once, at the LMSR cost of the whole move. `max_cost` bounds
    /// the net cost; a negative value is the least the trader accepts.
    Trade {
        market_id: MarketId,
        deltas: Vec<ShareDelta>,
        trader: Address,
        max_cost: i64,
        tx_pow_nonce: Option<u64>,
        prev_block_hash: hashes::BlockHash,
    },
    /// Seal a voter's one ballot for a voting period
    SubmitBallot {
        voter: Address,
        voting_period: u32,
        #[schema(value_type = Vec<u8>)]
        commitment: Hash,
    },
    /// Open a sealed ballot after its voting period closes
    RevealBallot {
        voter: Address,
        voting_period: u32,
        votes: Vec<BallotItem>,
        #[schema(value_type = Vec<u8>)]
        salt: [u8; 32],
    },
    TransferReputation {
        sender: Address,
        dest: Address,
        amount: Votecoin,
    },
    /// Amplify a market's LMSR beta by funding its treasury.
    /// Only the market author may submit this transaction.
    AmplifyBeta {
        market_id: MarketId,
        amount: u64,
        market_author: Address,
    },
    TakeOffer {
        offer: Box<SignedOffer>,
        buyer: Address,
    },
    CancelOffer {
        offer: VotecoinOffer,
    },
    /// Move shares of one outcome to another address. `step_fee_sats` is the
    /// market's step fee, paid into the market's fee pool.
    SendShares {
        market_id: MarketId,
        outcome_index: u32,
        shares: u64,
        sender: Address,
        dest: Address,
        step_fee_sats: u64,
    },
    /// Open a channel between two parties over one market's shares
    ChannelOpen {
        market_id: MarketId,
        parties: [Address; 2],
        opening: [ChannelBalance; 2],
        window: u32,
    },
    /// Post a state of a channel, or pay the channel out
    ChannelClose {
        channel_id: ChannelId,
        closer: Address,
        state: Option<Box<SignedChannelState>>,
    },
    /// Show that a party of a channel broke its rules
    ChannelPunish {
        channel_id: ChannelId,
        first: Option<Box<SignedChannelState>>,
        second: Box<SignedChannelState>,
    },
}

pub type TxData = TransactionData;

impl TxData {
    pub fn is_claim_decision(&self) -> bool {
        matches!(self, Self::ClaimDecision(_))
    }

    pub fn is_create_market(&self) -> bool {
        matches!(self, Self::CreateMarket { .. })
    }

    pub fn is_trade(&self) -> bool {
        matches!(self, Self::Trade { .. })
    }

    pub fn is_submit_ballot(&self) -> bool {
        matches!(self, Self::SubmitBallot { .. })
    }

    pub fn is_reveal_ballot(&self) -> bool {
        matches!(self, Self::RevealBallot { .. })
    }

    pub fn is_transfer_reputation(&self) -> bool {
        matches!(self, Self::TransferReputation { .. })
    }

    pub fn is_amplify_beta(&self) -> bool {
        matches!(self, Self::AmplifyBeta { .. })
    }

    pub fn is_take_offer(&self) -> bool {
        matches!(self, Self::TakeOffer { .. })
    }

    pub fn is_cancel_offer(&self) -> bool {
        matches!(self, Self::CancelOffer { .. })
    }

    pub fn is_send_shares(&self) -> bool {
        matches!(self, Self::SendShares { .. })
    }

    pub fn is_channel_open(&self) -> bool {
        matches!(self, Self::ChannelOpen { .. })
    }

    pub fn is_channel_close(&self) -> bool {
        matches!(self, Self::ChannelClose { .. })
    }

    pub fn is_channel_punish(&self) -> bool {
        matches!(self, Self::ChannelPunish { .. })
    }

    pub fn reputation_move(&self) -> Option<(Address, Address, Votecoin)> {
        match self {
            Self::TransferReputation {
                sender,
                dest,
                amount,
            } => Some((*sender, *dest, *amount)),
            Self::TakeOffer { offer, buyer } => {
                Some((offer.offer.seller, *buyer, offer.offer.amount))
            }
            Self::ClaimDecision(_)
            | Self::CreateMarket { .. }
            | Self::Trade { .. }
            | Self::SubmitBallot { .. }
            | Self::RevealBallot { .. }
            | Self::AmplifyBeta { .. }
            | Self::CancelOffer { .. }
            | Self::SendShares { .. }
            | Self::ChannelOpen { .. }
            | Self::ChannelClose { .. }
            | Self::ChannelPunish { .. } => None,
        }
    }

    /// Signed channel states the transaction carries, each one signature
    /// to verify
    pub fn channel_sigops(&self) -> usize {
        match self {
            Self::ChannelClose { state, .. } => usize::from(state.is_some()),
            Self::ChannelPunish { first, .. } => {
                1 + usize::from(first.is_some())
            }
            Self::ClaimDecision(_)
            | Self::CreateMarket { .. }
            | Self::Trade { .. }
            | Self::SubmitBallot { .. }
            | Self::RevealBallot { .. }
            | Self::TransferReputation { .. }
            | Self::AmplifyBeta { .. }
            | Self::TakeOffer { .. }
            | Self::CancelOffer { .. }
            | Self::SendShares { .. }
            | Self::ChannelOpen { .. } => 0,
        }
    }

    pub fn closed_offer_id(&self) -> Option<OfferId> {
        match self {
            Self::TakeOffer { offer, .. } => Some(offer.id()),
            Self::CancelOffer { offer } => Some(offer.id()),
            Self::ClaimDecision(_)
            | Self::CreateMarket { .. }
            | Self::Trade { .. }
            | Self::SubmitBallot { .. }
            | Self::RevealBallot { .. }
            | Self::TransferReputation { .. }
            | Self::AmplifyBeta { .. }
            | Self::SendShares { .. }
            | Self::ChannelOpen { .. }
            | Self::ChannelClose { .. }
            | Self::ChannelPunish { .. } => None,
        }
    }
}

/// Borrowed view over a `CreateMarket` transaction's data.
#[derive(Clone, Debug)]
pub struct MarketCreationView<'a> {
    pub title: &'a str,
    pub description: &'a str,
    pub dimension_specs: &'a [DimensionSpec],
    pub trading_fee: Option<f64>,
    pub step_fee_sats: Option<u64>,
    pub tx_pow_hash_selector: Option<u8>,
    pub tx_pow_ordering: Option<u8>,
    pub tx_pow_difficulty: Option<u8>,
    pub new_claims: &'a [ClaimDecisionPayload],
}

/// Struct describing a trade: the share deltas it moves a market by, each at
/// a position within the market's tradeable outcomes (an index into
/// `Market::get_valid_state_combos()`), not a full-state combo index.
#[derive(Clone, Debug, PartialEq)]
pub struct Trade {
    pub market_id: MarketId,
    pub deltas: Vec<ShareDelta>,
    pub trader: Address,
    pub max_cost: i64,
    pub tx_pow_nonce: Option<u64>,
    pub prev_block_hash: hashes::BlockHash,
}

impl Trade {
    /// Whether any leg sells shares
    pub fn sells(&self) -> bool {
        self.deltas.iter().any(|delta| delta.shares < 0)
    }
}

/// Struct describing a sealed ballot submission
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubmitBallot {
    pub voter: Address,
    pub voting_period: u32,
    pub commitment: Hash,
}

/// Struct describing a sealed ballot reveal
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct RevealBallot {
    pub voter: Address,
    pub voting_period: u32,
    pub votes: Vec<BallotItem>,
    pub salt: [u8; 32],
}

impl RevealBallot {
    pub fn commitment(&self) -> Hash {
        ballot_commitment(
            self.voter,
            self.voting_period,
            &self.votes,
            &self.salt,
        )
    }
}

pub fn ballot_commitment(
    voter: Address,
    voting_period: u32,
    votes: &[BallotItem],
    salt: &[u8; 32],
) -> Hash {
    hashes::hash(&(voter, voting_period, votes, salt))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransferReputation {
    pub sender: Address,
    pub dest: Address,
    pub amount: Votecoin,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AmplifyBeta {
    pub market_id: MarketId,
    pub amount: u64,
    pub market_author: Address,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SendShares {
    pub market_id: MarketId,
    pub outcome_index: u32,
    pub shares: u64,
    pub sender: Address,
    pub dest: Address,
    pub step_fee_sats: u64,
}

#[derive(
    BorshSerialize, Clone, Debug, Default, Deserialize, Serialize, ToSchema,
)]
pub struct Transaction {
    #[schema(value_type = Vec<(OutPoint, String)>)]
    pub inputs: Inputs<(OutPoint, Hash)>,
    /// Utreexo proof for inputs
    #[borsh(skip)]
    #[schema(value_type = schema::UtreexoProof)]
    pub proof: UtreexoProof,
    pub outputs: Outputs,
    pub data: Option<TransactionData>,
}

impl Transaction {
    pub fn txid(&self) -> Txid {
        hash_with_scratch_buffer(self).into()
    }

    /// Canonical encoding as bytes. The canonical encoding is used for hashing,
    /// but other encodings may be used at eg. networking, rpc levels.
    pub fn canonical_bytes(&self) -> borsh::io::Result<Vec<u8>> {
        borsh::to_vec(&self)
    }

    /// Canonical size in bytes. The canonical encoding is used for hashing,
    /// but other encodings may be used at eg. networking, rpc levels.
    #[inline(always)]
    pub fn canonical_size(&self) -> borsh::io::Result<u64> {
        borsh::object_length(self).map(|size| size as u64)
    }

    /// The channel a channel transaction acts on. An opening's channel is
    /// named by its first input and its terms.
    pub fn channel_id(&self) -> Option<ChannelId> {
        match &self.data {
            Some(TransactionData::ChannelOpen {
                market_id,
                parties,
                opening,
                window,
            }) => {
                let (first_input, _) = self.inputs.iter().next()?;
                ChannelId::new(
                    first_input,
                    market_id,
                    parties,
                    opening,
                    *window,
                )
                .ok()
            }
            Some(
                TransactionData::ChannelClose { channel_id, .. }
                | TransactionData::ChannelPunish { channel_id, .. },
            ) => Some(*channel_id),
            Some(
                TransactionData::ClaimDecision(_)
                | TransactionData::CreateMarket { .. }
                | TransactionData::Trade { .. }
                | TransactionData::SubmitBallot { .. }
                | TransactionData::RevealBallot { .. }
                | TransactionData::TransferReputation { .. }
                | TransactionData::AmplifyBeta { .. }
                | TransactionData::TakeOffer { .. }
                | TransactionData::CancelOffer { .. }
                | TransactionData::SendShares { .. },
            )
            | None => None,
        }
    }

    /// The outputs this transaction creates, each with its outpoint
    pub fn outputs_by_outpoint(
        &self,
    ) -> impl Iterator<Item = (OutPoint, Output)> + '_ {
        let txid = self.txid();
        self.outputs.iter().enumerate().map(move |(vout, output)| {
            (
                OutPoint::Regular {
                    txid,
                    vout: vout as u32,
                },
                output.clone(),
            )
        })
    }

    pub(crate) fn compute_merkle_root(
        &self,
    ) -> Result<TxMerkleRoot, outputs::error::ComputeMerkleRoot> {
        let Self {
            inputs,
            proof: _,
            outputs,
            data,
        } = self;
        // Borsh encoding for hashing
        #[derive(BorshSerialize)]
        struct HashComponents {
            inputs_commitment: InputsMerkleRoot,
            outputs_commitment: OutputsMerkleRoot,
            data_commitment: Hash,
        }
        let res = hash_with_scratch_buffer(&HashComponents {
            inputs_commitment: inputs.compute_merkle_root(),
            outputs_commitment: outputs.compute_merkle_root()?,
            data_commitment: hashes::hash(data),
        });
        Ok(res.into())
    }
}

/// Representation of a spent output
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize, ToSchema)]
pub struct SpentOutput {
    pub output: Output,
    pub inpoint: InPoint,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilledTransaction {
    pub transaction: Transaction,
    pub spent_utxos: Vec<Output>,
    /// Address proven by the actor proof, if any
    #[serde(default)]
    pub actor_address: Option<Address>,
}

impl FilledTransaction {
    pub fn get_value_in(
        &self,
    ) -> Result<bitcoin::Amount, error::AmountOverflow> {
        self.spent_utxos
            .iter()
            .map(GetValue::get_value)
            .checked_sum()
            .ok_or(error::AmountOverflow)
    }

    pub fn get_value_out(
        &self,
    ) -> Result<bitcoin::Amount, error::AmountOverflow> {
        self.transaction
            .outputs
            .iter()
            .map(GetValue::get_value)
            .checked_sum()
            .ok_or(error::AmountOverflow)
    }

    pub fn get_fee(&self) -> Result<bitcoin::Amount, error::ComputeFee> {
        let value_in = self
            .get_value_in()
            .map_err(error::ComputeFee::ValueInOverflow)?;
        let value_out = self
            .get_value_out()
            .map_err(error::ComputeFee::ValueOutOverflow)?;
        if value_in < value_out {
            Err(error::ComputeFee::Underfunded)
        } else {
            Ok(value_in - value_out)
        }
    }

    pub fn inputs(
        &self,
    ) -> impl DoubleEndedIterator<Item = (&OutPoint, &Hash, &Output)> {
        self.transaction.inputs.iter().zip(&self.spent_utxos).map(
            |((outpoint, utxo_hash), output)| (outpoint, utxo_hash, output),
        )
    }

    /// Accessor for tx data
    pub fn data(&self) -> &Option<TxData> {
        &self.transaction.data
    }

    /// Accessor for txid
    pub fn txid(&self) -> Txid {
        self.transaction.txid()
    }

    pub fn is_claim_decision(&self) -> bool {
        self.data().as_ref().is_some_and(TxData::is_claim_decision)
    }

    pub fn is_create_market(&self) -> bool {
        self.data().as_ref().is_some_and(TxData::is_create_market)
    }

    pub fn is_trade(&self) -> bool {
        self.data().as_ref().is_some_and(TxData::is_trade)
    }

    pub fn is_submit_ballot(&self) -> bool {
        self.data().as_ref().is_some_and(TxData::is_submit_ballot)
    }

    pub fn is_reveal_ballot(&self) -> bool {
        self.data().as_ref().is_some_and(TxData::is_reveal_ballot)
    }

    pub fn is_transfer_reputation(&self) -> bool {
        self.data()
            .as_ref()
            .is_some_and(TxData::is_transfer_reputation)
    }

    pub fn is_amplify_beta(&self) -> bool {
        self.data().as_ref().is_some_and(TxData::is_amplify_beta)
    }

    pub fn is_take_offer(&self) -> bool {
        self.data().as_ref().is_some_and(TxData::is_take_offer)
    }

    pub fn is_cancel_offer(&self) -> bool {
        self.data().as_ref().is_some_and(TxData::is_cancel_offer)
    }

    pub fn is_send_shares(&self) -> bool {
        self.data().as_ref().is_some_and(TxData::is_send_shares)
    }

    pub fn is_channel_open(&self) -> bool {
        self.data().as_ref().is_some_and(TxData::is_channel_open)
    }

    pub fn is_channel_close(&self) -> bool {
        self.data().as_ref().is_some_and(TxData::is_channel_close)
    }

    pub fn is_channel_punish(&self) -> bool {
        self.data().as_ref().is_some_and(TxData::is_channel_punish)
    }

    pub fn take_offer(&self) -> Option<(&SignedOffer, Address)> {
        match &self.transaction.data {
            Some(TransactionData::TakeOffer { offer, buyer }) => {
                Some((offer.as_ref(), *buyer))
            }
            _ => None,
        }
    }

    pub fn cancel_offer(&self) -> Option<&VotecoinOffer> {
        match &self.transaction.data {
            Some(TransactionData::CancelOffer { offer }) => Some(offer),
            _ => None,
        }
    }

    pub fn claim_decision(&self) -> Option<&ClaimDecisionPayload> {
        match &self.transaction.data {
            Some(TransactionData::ClaimDecision(payload)) => Some(payload),
            _ => None,
        }
    }

    /// If the tx is a market creation, returns a borrowed view over its data.
    pub fn as_market_creation(&self) -> Option<MarketCreationView<'_>> {
        match &self.transaction.data {
            Some(TransactionData::CreateMarket {
                title,
                description,
                dimension_specs,
                new_claims,
                trading_fee,
                step_fee_sats,
                tx_pow_hash_selector,
                tx_pow_ordering,
                tx_pow_difficulty,
            }) => Some(MarketCreationView {
                title: title.as_str(),
                description: description.as_str(),
                dimension_specs: dimension_specs.as_slice(),
                trading_fee: *trading_fee,
                step_fee_sats: *step_fee_sats,
                tx_pow_hash_selector: *tx_pow_hash_selector,
                tx_pow_ordering: *tx_pow_ordering,
                tx_pow_difficulty: *tx_pow_difficulty,
                new_claims: new_claims.as_slice(),
            }),
            _ => None,
        }
    }

    /// If the tx is a trade, returns the corresponding [`Trade`].
    pub fn trade(&self) -> Option<Trade> {
        match &self.transaction.data {
            Some(TransactionData::Trade {
                market_id,
                deltas,
                trader,
                max_cost,
                tx_pow_nonce,
                prev_block_hash,
            }) => Some(Trade {
                market_id: *market_id,
                deltas: deltas.clone(),
                trader: *trader,
                max_cost: *max_cost,
                tx_pow_nonce: *tx_pow_nonce,
                prev_block_hash: *prev_block_hash,
            }),
            _ => None,
        }
    }

    pub fn submit_ballot(&self) -> Option<SubmitBallot> {
        match &self.transaction.data {
            Some(TransactionData::SubmitBallot {
                voter,
                voting_period,
                commitment,
            }) => Some(SubmitBallot {
                voter: *voter,
                voting_period: *voting_period,
                commitment: *commitment,
            }),
            _ => None,
        }
    }

    pub fn reveal_ballot(&self) -> Option<RevealBallot> {
        match &self.transaction.data {
            Some(TransactionData::RevealBallot {
                voter,
                voting_period,
                votes,
                salt,
            }) => Some(RevealBallot {
                voter: *voter,
                voting_period: *voting_period,
                votes: votes.clone(),
                salt: *salt,
            }),
            _ => None,
        }
    }

    pub fn transfer_reputation(&self) -> Option<TransferReputation> {
        match &self.transaction.data {
            Some(TransactionData::TransferReputation {
                sender,
                dest,
                amount,
            }) => Some(TransferReputation {
                sender: *sender,
                dest: *dest,
                amount: *amount,
            }),
            _ => None,
        }
    }

    pub fn amplify_beta(&self) -> Option<AmplifyBeta> {
        match &self.transaction.data {
            Some(TransactionData::AmplifyBeta {
                market_id,
                amount,
                market_author,
            }) => Some(AmplifyBeta {
                market_id: *market_id,
                amount: *amount,
                market_author: *market_author,
            }),
            _ => None,
        }
    }

    pub fn send_shares(&self) -> Option<SendShares> {
        let Some(TransactionData::SendShares {
            market_id,
            outcome_index,
            shares,
            sender,
            dest,
            step_fee_sats,
        }) = &self.transaction.data
        else {
            return None;
        };
        Some(SendShares {
            market_id: *market_id,
            outcome_index: *outcome_index,
            shares: *shares,
            sender: *sender,
            dest: *dest,
            step_fee_sats: *step_fee_sats,
        })
    }
}

#[derive(BorshSerialize, Clone, Debug, Deserialize, Serialize, ToSchema)]
pub struct Authorized<T> {
    pub transaction: T,
    /// Authorizations are called witnesses in Bitcoin.
    pub authorizations: Vec<Authorization>,
    /// Signature of the market actor (trader, voter or sender) when no input
    /// belongs to that actor
    #[serde(default)]
    pub actor_proof: Option<Box<Authorization>>,
}

pub type AuthorizedTransaction<T = Transaction> = Authorized<T>;

impl AuthorizedTransaction {
    /// Return an iterator over all addresses relevant to the transaction
    pub fn relevant_addresses(&self) -> HashSet<Address> {
        let input_addrs =
            self.authorizations.iter().map(|auth| auth.get_address());
        let actor_addrs =
            self.actor_proof.iter().map(|auth| auth.get_address());
        let output_addrs =
            self.transaction.outputs.iter().map(|output| output.address);
        input_addrs.chain(actor_addrs).chain(output_addrs).collect()
    }
}

impl<T> Borrow<T> for Authorized<T> {
    fn borrow(&self) -> &T {
        &self.transaction
    }
}

impl From<Authorized<FilledTransaction>> for AuthorizedTransaction {
    fn from(tx: Authorized<FilledTransaction>) -> Self {
        Self {
            transaction: tx.transaction.transaction,
            authorizations: tx.authorizations,
            actor_proof: tx.actor_proof,
        }
    }
}

#[cfg(test)]
mod test {
    use crate::{
        address::Address,
        transaction::{
            FilledTransaction, GetValue, Output, OutputContent, Outputs,
            Transaction,
        },
    };

    // a float encodes as borsh encodes it, and a NaN hashes too
    #[test]
    fn float_hashing() {
        use crate::transaction::{BallotItem, TxData};

        for value in [0.0, 1.0, -2.5, f64::MAX, f64::INFINITY] {
            let item = BallotItem {
                decision_id_bytes: [1; 4],
                vote_value: value,
            };
            assert_eq!(
                borsh::to_vec(&item).unwrap(),
                borsh::to_vec(&([1u8; 4], value)).unwrap(),
            );
        }
        let transaction = Transaction {
            data: Some(TxData::RevealBallot {
                voter: Address::ALL_ZEROS,
                voting_period: 2,
                votes: vec![BallotItem {
                    decision_id_bytes: [1; 4],
                    vote_value: f64::NAN,
                }],
                salt: [0; 32],
            }),
            ..Default::default()
        };
        let _ = transaction.txid();
        let market = Transaction {
            data: Some(TxData::CreateMarket {
                title: String::new(),
                description: String::new(),
                dimension_specs: Vec::new(),
                new_claims: Vec::new(),
                trading_fee: Some(f64::NAN),
                step_fee_sats: None,
                tx_pow_hash_selector: None,
                tx_pow_ordering: None,
                tx_pow_difficulty: None,
            }),
            ..Default::default()
        };
        let _ = market.txid();
    }

    // a withdrawal output must be funded for both its payout and its mainchain
    // fee, since both leave the treasury
    #[test]
    fn withdrawal_main_fee() {
        let value = bitcoin::Amount::from_sat(1000);
        let main_fee = bitcoin::Amount::from_sat(300);
        let main_address = "1BvBMSEYstWetqTFn5Au4m4GFg7xJaNVN2"
            .parse::<bitcoin::Address<bitcoin::address::NetworkUnchecked>>()
            .unwrap();
        let withdrawal = Output {
            address: Address::ALL_ZEROS,
            content: OutputContent::Withdrawal {
                value,
                main_fee,
                main_address,
            },
        };
        assert_eq!(withdrawal.get_value(), value + main_fee);

        let value_output = |amount| Output {
            address: Address::ALL_ZEROS,
            content: OutputContent::Value(amount),
        };
        let withdrawal_tx = |funding| FilledTransaction {
            transaction: Transaction {
                outputs: Outputs(vec![withdrawal.clone()]),
                ..Default::default()
            },
            spent_utxos: vec![value_output(funding)],
            actor_address: None,
        };

        // inputs covering only the payout are insufficient
        assert!(withdrawal_tx(value).get_fee().is_err());
        // inputs covering payout plus mainchain fee fully fund it
        assert_eq!(
            withdrawal_tx(value + main_fee).get_fee().unwrap(),
            bitcoin::Amount::ZERO
        );
    }

    #[test]
    fn claim_decision_wire_format() -> anyhow::Result<()> {
        use crate::{
            decision::DecisionType,
            transaction::{
                ClaimDecisionPayload, DecisionClaimEntry, TransactionData,
            },
        };

        let payload = ClaimDecisionPayload {
            decision_type: DecisionType::Binary,
            decisions: vec![DecisionClaimEntry {
                decision_id_bytes: [0x01, 0x02, 0x03, 0x04],
                header: "h".to_string(),
                description: "d".to_string(),
                option_0_label: None,
                option_1_label: None,
                option_labels: None,
                tags: None,
            }],
        };

        let payload_bytes = borsh::to_vec(&payload)?;
        let variant_bytes =
            borsh::to_vec(&TransactionData::ClaimDecision(payload.clone()))?;

        anyhow::ensure!(
            !variant_bytes.is_empty(),
            "variant encoding must not be empty"
        );
        anyhow::ensure!(
            variant_bytes[0] == 0u8,
            "ClaimDecision must be variant index 0 (got {})",
            variant_bytes[0]
        );
        anyhow::ensure!(
            &variant_bytes[1..] == payload_bytes.as_slice(),
            "tuple-variant body must equal raw payload encoding"
        );

        Ok(())
    }
}
