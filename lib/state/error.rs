use std::path::PathBuf;

use sneed::{db::error as db, env::error as env, rwtxn::error as rwtxn};
use thiserror::Error;
use transitive::Transitive;

use crate::types::{
    AmountOverflowError, AmountUnderflowError, BlockHash,
    ComputeMerkleRootError, M6id, MerkleRoot, OutPoint, Txid, UtreexoError,
    Version, WithdrawalBundleError, authorization,
};

#[derive(Debug, Error)]
#[error("utxo {outpoint} doesn't exist")]
pub struct NoUtxo {
    pub outpoint: OutPoint,
}

#[derive(Debug, Error)]
#[error("pending withdrawal bundle {0} unknown in withdrawal_bundles")]
#[repr(transparent)]
pub struct PendingWithdrawalBundleUnknown(pub M6id);

#[allow(clippy::duplicated_attributes)]
#[derive(Debug, Error, Transitive)]
#[transitive(
    from(db::Delete, db::Error),
    from(db::Put, db::Error),
    from(db::TryGet, db::Error)
)]
pub enum ConnectWithdrawalBundleSubmitted {
    #[error(
        "confirmed withdrawal bundle {} resubmitted in {}",
        .m6id,
        .event_block_hash,
    )]
    ConfirmedResubmitted {
        event_block_hash: bitcoin::BlockHash,
        m6id: M6id,
    },
    #[error(transparent)]
    Db(Box<db::Error>),
    #[error(
        "dropped withdrawal bundle {0} marked as pending in withdrawal_bundles"
    )]
    DroppedPending(M6id),
    #[error(transparent)]
    NoUtxo(#[from] NoUtxo),
    #[error(transparent)]
    PendingWithdrawalBundleUnknown(#[from] PendingWithdrawalBundleUnknown),
    #[error(
        "withdrawal bundle {} submitted in {} resubmitted in {}",
        m6id,
        submitted_block_height,
        event_block_hash
    )]
    Resubmitted {
        event_block_hash: bitcoin::BlockHash,
        m6id: M6id,
        submitted_block_height: u32,
    },
    #[error(
        "unknown confirmed withdrawal bundle {} marked as failed in {}",
        .m6id,
        .failed_block_height,
    )]
    UnknownConfirmedFailed {
        m6id: M6id,
        failed_block_height: u32,
    },
    #[error(
        "unknown withdrawal bundle {} marked as dropped in {}",
        .m6id,
        .dropped_block_height,
    )]
    UnknownDropped {
        m6id: M6id,
        dropped_block_height: u32,
    },
    #[error(
        "unknown withdrawal bundle {} marked as pending in {}",
        .m6id,
        .pending_block_height,
    )]
    UnknownPending {
        m6id: M6id,
        pending_block_height: u32,
    },
}

impl From<db::Error> for ConnectWithdrawalBundleSubmitted {
    fn from(err: db::Error) -> Self {
        Self::Db(Box::new(err))
    }
}

#[derive(Debug, Error)]
pub enum ImmatureOutPoint {
    #[error("immature coinbase outpoint")]
    Coinbase,
    #[error("immature deposit outpoint")]
    Deposit,
}

#[derive(Debug, Error)]
pub enum InvalidHeader {
    #[error("expected block hash {expected}, but computed {computed}")]
    BlockHash {
        expected: BlockHash,
        computed: BlockHash,
    },
    #[error(
        "expected previous sidechain block hash {expected:?}, but received {received:?}"
    )]
    PrevSideHash {
        expected: Option<BlockHash>,
        received: Option<BlockHash>,
    },
}

#[allow(clippy::duplicated_attributes)]
#[derive(Debug, Error, Transitive)]
#[transitive(from(db::Clear, db::Error))]
#[transitive(from(db::Delete, db::Error))]
#[transitive(from(db::Error, sneed::Error))]
#[transitive(from(db::Get, db::Error))]
#[transitive(from(db::IterInit, db::Error))]
#[transitive(from(db::IterItem, db::Error))]
#[transitive(from(db::Last, db::Error))]
#[transitive(from(db::Put, db::Error))]
#[transitive(from(db::TryGet, db::Error))]
#[transitive(from(env::CreateDb, env::Error))]
#[transitive(from(env::Error, sneed::Error))]
#[transitive(from(env::WriteTxn, env::Error))]
#[transitive(from(rwtxn::Commit, rwtxn::Error))]
#[transitive(from(rwtxn::Error, sneed::Error))]
pub enum Error {
    #[error("failed to verify authorization")]
    Authorization(#[from] authorization::Error),
    #[error(transparent)]
    Archive(Box<crate::archive::Error>),
    #[error(transparent)]
    AmountOverflow(#[from] AmountOverflowError),
    #[error(transparent)]
    AmountUnderflow(#[from] AmountUnderflowError),
    #[error("body too large")]
    BodyTooLarge,
    #[error(transparent)]
    BincodeSerialize(bincode::Error),
    #[error(transparent)]
    BorshSerialize(borsh::io::Error),
    #[error(transparent)]
    Channel(#[from] crate::state::channels::Error),
    #[error(transparent)]
    ConnectWithdrawalBundleSubmitted(#[from] ConnectWithdrawalBundleSubmitted),
    #[error(transparent)]
    ComputeMerkleRoot(#[from] ComputeMerkleRootError),
    #[error(transparent)]
    Db(#[from] sneed::Error),
    #[error(transparent)]
    ImmatureOutPoint(#[from] ImmatureOutPoint),
    #[error(
        "Incompatible DB version ({}). Please clear the DB (`{}`) and re-sync",
        .version,
        .db_path.display()
    )]
    IncompatibleVersion { version: Version, db_path: PathBuf },
    #[error(
        "invalid body: expected merkle root {expected}, but computed {computed}"
    )]
    InvalidBody {
        expected: MerkleRoot,
        computed: MerkleRoot,
    },
    #[error("invalid header: {0}")]
    InvalidHeader(InvalidHeader),
    #[error("deposit block doesn't exist")]
    NoDepositBlock,
    #[error("total fees less than coinbase value")]
    NotEnoughFees,
    #[error("no tip")]
    NoTip,
    #[error("stxo {outpoint} doesn't exist")]
    NoStxo { outpoint: OutPoint },
    #[error("value in is less than value out")]
    NotEnoughValueIn,
    #[error(transparent)]
    NoUtxo(#[from] NoUtxo),
    #[error("a transaction with no inputs cannot have outputs")]
    OutputsWithoutInputs,
    #[error("Withdrawal bundle event block doesn't exist")]
    NoWithdrawalBundleEventBlock,
    #[error(transparent)]
    PendingWithdrawalBundleUnknown(#[from] PendingWithdrawalBundleUnknown),
    #[error(transparent)]
    Utreexo(#[from] UtreexoError),
    #[error("Utreexo proof verification failed for tx {txid}")]
    UtreexoProofFailed { txid: Txid },
    #[error("Computed Utreexo roots do not match the header roots")]
    UtreexoRootsMismatch,
    #[error("utxo double spent")]
    UtxoDoubleSpent,
    #[error(
        "Computed Utxo hash ({}) for input ({}) does not match input hash ({})",
        const_hex::encode(.computed),
        .outpoint,
        const_hex::encode(.input_hash),
    )]
    UtxoHashMismatch {
        computed: crate::types::Hash,
        outpoint: OutPoint,
        input_hash: crate::types::Hash,
    },
    #[error("too many sigops")]
    TooManySigops,
    #[error(
        "protocol would be insolvent after confirming unexpected withdrawal bundle {} in {}; bundle outpoints already spent",
        .m6id,
        .event_block_hash,
    )]
    UnexpectedWithdrawalBundleConfirmed {
        event_block_hash: bitcoin::BlockHash,
        m6id: M6id,
    },
    #[error("Unknown withdrawal bundle: {m6id}")]
    UnknownWithdrawalBundle { m6id: M6id },
    #[error(
        "Unknown confirmed withdrawal bundle reconfirmed in {event_block_hash}: {m6id}"
    )]
    UnknownWithdrawalBundleReconfirmed {
        event_block_hash: bitcoin::BlockHash,
        m6id: M6id,
    },
    #[error("wrong public key for address")]
    WrongPubKeyForAddress,
    #[error(transparent)]
    WithdrawalBundle(#[from] WithdrawalBundleError),
    #[error(transparent)]
    Market(#[from] crate::state::markets::MarketError),
    #[error("bad coinbase output content")]
    BadCoinbaseOutputContent,
    #[error("invalid scaled decision: {reason}")]
    InvalidScaled { reason: String },
    #[error("invalid decision ID: {reason}")]
    InvalidDecisionId { reason: String },
    #[error("invalid decision state: {reason}")]
    InvalidDecisionState { reason: String },
    #[error("invalid transaction: {reason}")]
    InvalidTransaction { reason: String },
    #[error("invalid vote value: {reason}")]
    InvalidVoteValue { reason: String },
    #[error("decision {decision_id:?} is already claimed")]
    DecisionAlreadyClaimed {
        decision_id: crate::state::decisions::DecisionId,
    },
    #[error("decision {decision_id:?} is not available: {reason}")]
    DecisionNotAvailable {
        decision_id: crate::state::decisions::DecisionId,
        reason: String,
    },
    #[error("duplicate decision claim in block: {0:?}")]
    DuplicateDecisionClaim([u8; 4]),
    #[error("Database consistency error: {0}")]
    DatabaseError(String),
    #[error(
        "consensus not yet calculated for period {0:?} - must be calculated by protocol during block connection"
    )]
    ConsensusNotYetCalculated(crate::state::voting::types::VotingPeriodId),
    #[error(
        "consensus violated per-block reputation conservation: \
         pre_sum={pre_sum}, post_sum={post_sum}, drift={drift}"
    )]
    ConsensusConservationViolation {
        pre_sum: f64,
        post_sum: f64,
        drift: f64,
    },
    #[error(
        "reputation total drifted from anchor: \
         total={total}, anchor={anchor}, drift={drift}"
    )]
    ReputationAnchorViolation { total: f64, anchor: f64, drift: f64 },
    #[error(
        "consensus produced an invalid reputation {reputation} for {address}"
    )]
    InvalidConsensusReputation {
        address: crate::types::Address,
        reputation: f64,
    },
    #[error("votecoin total is {total} units, expected exactly 1000000")]
    VotecoinTotalViolation { total: u64 },
    #[error("mainnet genesis voter whitelist is empty")]
    EmptyGenesisVoters,
    #[error("invalid mainnet genesis voter address {address}")]
    InvalidGenesisVoter {
        address: String,
        source: crate::types::error::ParseAddress,
    },
}

impl From<crate::archive::Error> for Error {
    fn from(err: crate::archive::Error) -> Self {
        Self::Archive(Box::new(err))
    }
}

impl From<crate::types::error::InvalidDecisionId> for Error {
    fn from(err: crate::types::error::InvalidDecisionId) -> Self {
        let crate::types::error::InvalidDecisionId { reason } = err;
        Self::InvalidDecisionId { reason }
    }
}
