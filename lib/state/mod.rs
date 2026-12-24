//! Sidechain state as of the current sidechain tip

use std::collections::{HashMap, HashSet};

use fallible_iterator::FallibleIterator as _;
use heed::types::SerdeBincode;
use sneed::{
    DatabaseUnique, RoTxn, RwTxn, UnitKey,
    db::error::{self as db_error, Error as DbError},
    env::Error as EnvError,
    rwtxn::Error as RwTxnError,
};

use crate::{
    types::{
        Accumulator, AccumulatorDiff, Address, AmountOverflowError,
        AmountUnderflowError, Authorized, AuthorizedTransaction, BlockHash,
        BlockIndexEvents, Body, Coinbase, CoinbaseTxid, FilledTransaction,
        GetAddress, GetValue, Header, InPoint, M6id, MerkleRoot, OfferId,
        OutPoint, OutPointKey, Output, PointedOutput, PointedOutputRef,
        SpentOutput, Transaction, UtreexoNodeHash, UtreexoProof, VERSION,
        Version, WithdrawalBundle, WithdrawalBundleStatus,
        authorization::{self, BatchVerificationContext},
        channel::ChannelId,
        proto::mainchain::TwoWayPegData,
        state::{
            KnownWithdrawalBundle, MarketUtxoChanges, WithdrawalBundleInfo,
        },
        transaction::outpoint::{COINBASE_MATURITY, DEPOSIT_MATURITY},
    },
    util::Watchable,
    validation::DecisionValidationInterface,
};

mod block;
pub mod channels;
pub mod decisions;
mod error;
pub mod markets;
pub mod reputation;
mod rollback;
mod two_way_peg_data;
pub mod type_aliases;
pub mod undo;
pub mod voting;

pub use decisions::period_to_name;
use decisions::{Decision, DecisionId};
pub use error::Error;
pub use markets::{
    Market, MarketBuilder, MarketId, MarketState, MarketsDatabase, ShareAccount,
};
use rollback::RollBack;
pub use voting::VotingSystem;

/// Gap (in sidechain blocks) between an unsuccessful withdrawal bundle
/// (one that failed, or a stale pending bundle that was dropped without
/// being submitted) and the construction of the next bundle.
/// Also used as the submission timeout for pending bundles.
pub const WITHDRAWAL_BUNDLE_FAILURE_GAP: u32 = 4;

/// Prevalidated block data containing computed values from validation
/// to avoid redundant computation during connection
#[derive(Clone, Debug)]
pub struct PrevalidatedBlock {
    pub filled_transactions: Vec<FilledTransaction>,
    pub computed_merkle_root: MerkleRoot,
    pub total_fees: bitcoin::Amount,
    pub coinbase_value: bitcoin::Amount,
    /// Precomputed next height to avoid DB read in write txn
    pub next_height: u32,
    pub accumulator_diff: crate::types::AccumulatorDiff,
}

#[derive(Clone)]
pub struct State {
    genesis_reputation_to_miner: bool,
    deposit_maturity: u32,
    /// Coin movements that no block body carries, keyed by the height of the
    /// block that applied them
    block_index_events:
        DatabaseUnique<SerdeBincode<u32>, SerdeBincode<BlockIndexEvents>>,
    /// Sidechain heights for each coinbase txid
    pub coinbase_height:
        DatabaseUnique<SerdeBincode<CoinbaseTxid>, SerdeBincode<u32>>,
    /// deposit blocks and the height at which they were applied, keyed sequentially
    pub deposit_blocks: DatabaseUnique<
        SerdeBincode<u32>,
        SerdeBincode<(bitcoin::BlockHash, u32)>,
    >,
    /// Mainchain heights for each deposit txid
    pub deposit_mainchain_height:
        DatabaseUnique<SerdeBincode<bitcoin::Txid>, SerdeBincode<u32>>,
    /// Dropped pending withdrawal bundles (most recent last)
    dropped_withdrawal_bundles:
        DatabaseUnique<UnitKey, SerdeBincode<RollBack<M6id>>>,
    /// Current height
    height: DatabaseUnique<UnitKey, SerdeBincode<u32>>,
    /// Latest failed (known) withdrawal bundle
    latest_failed_withdrawal_bundle:
        DatabaseUnique<UnitKey, SerdeBincode<RollBack<M6id>>>,
    /// Pending withdrawal bundle. MUST exist in withdrawal_bundles
    pub pending_withdrawal_bundle: DatabaseUnique<UnitKey, SerdeBincode<M6id>>,
    pub stxos: DatabaseUnique<OutPointKey, SerdeBincode<SpentOutput>>,
    /// Current tip
    tip: DatabaseUnique<UnitKey, SerdeBincode<BlockHash>>,
    pub utreexo_accumulator: DatabaseUnique<UnitKey, SerdeBincode<Accumulator>>,
    pub utxos: DatabaseUnique<OutPointKey, SerdeBincode<Output>>,
    _version: DatabaseUnique<UnitKey, SerdeBincode<Version>>,
    /// withdrawal bundle event blocks and the height at which they were applied, keyed sequentially
    pub withdrawal_bundle_event_blocks: DatabaseUnique<
        SerdeBincode<u32>,
        SerdeBincode<(bitcoin::BlockHash, u32)>,
    >,
    /// Withdrawal bundles and their status.
    /// Some withdrawal bundles may be unknown.
    /// in which case they are `None`.
    withdrawal_bundles: DatabaseUnique<
        SerdeBincode<M6id>,
        SerdeBincode<(WithdrawalBundleInfo, RollBack<WithdrawalBundleStatus>)>,
    >,
    /// Timestamp of the mainchain block that the tip names
    mainchain_timestamp: DatabaseUnique<UnitKey, SerdeBincode<u64>>,
    /// Mainchain timestamp before each height connected, restored when that
    /// height disconnects
    mainchain_timestamp_undo:
        DatabaseUnique<SerdeBincode<u32>, SerdeBincode<u64>>,
    /// Timestamp of the mainchain block that the genesis block names
    genesis_timestamp: DatabaseUnique<UnitKey, SerdeBincode<u64>>,
    reputation: reputation::ReputationDbs,
    decisions: decisions::Dbs,
    markets: MarketsDatabase,
    voting: VotingSystem,
    settlement_undo: DatabaseUnique<
        SerdeBincode<u32>,
        SerdeBincode<undo::SettlementUndoData>,
    >,
    consensus_undo: DatabaseUnique<
        SerdeBincode<u32>,
        SerdeBincode<undo::ConsensusUndoData>,
    >,
    consolidation_undo: DatabaseUnique<
        SerdeBincode<u32>,
        SerdeBincode<undo::ConsolidationUndoData>,
    >,
    listing_pool_undo: DatabaseUnique<
        SerdeBincode<u32>,
        SerdeBincode<undo::ListingPoolUndoData>,
    >,
    minting_undo: DatabaseUnique<SerdeBincode<u32>, SerdeBincode<u32>>,
    reputation_transfer_undo: DatabaseUnique<
        SerdeBincode<u32>,
        SerdeBincode<undo::ReputationTransferUndoData>,
    >,
    skipped_tx_indices_undo:
        DatabaseUnique<SerdeBincode<u32>, SerdeBincode<Vec<u32>>>,
    /// Market outputs that no transaction created or spent, keyed by the
    /// height that applied them
    market_utxos:
        DatabaseUnique<SerdeBincode<u32>, SerdeBincode<MarketUtxoChanges>>,
    closed_offers: DatabaseUnique<SerdeBincode<OfferId>, SerdeBincode<u32>>,
    channels: DatabaseUnique<
        SerdeBincode<ChannelId>,
        SerdeBincode<channels::Channel>,
    >,
    channel_undo: DatabaseUnique<
        SerdeBincode<u32>,
        SerdeBincode<channels::ChannelUndoData>,
    >,
}

impl State {
    pub const NUM_DBS: u32 = 29
        + reputation::ReputationDbs::NUM_DBS
        + decisions::Dbs::NUM_DBS
        + MarketsDatabase::NUM_DBS
        + VotingSystem::NUM_DBS;

    pub fn new<Tls>(
        env: &sneed::Env<Tls>,
        decision_config: decisions::DecisionConfig,
        genesis_reputation_to_miner: bool,
    ) -> Result<Self, Error> {
        let mut rwtxn = env.write_txn().map_err(EnvError::from)?;
        let block_index_events =
            DatabaseUnique::create(env, &mut rwtxn, "block_index_events")
                .map_err(EnvError::from)?;
        let coinbase_height =
            DatabaseUnique::create(env, &mut rwtxn, "coinbase_height")
                .map_err(EnvError::from)?;
        let deposit_blocks =
            DatabaseUnique::create(env, &mut rwtxn, "deposit_blocks")
                .map_err(EnvError::from)?;
        let deposit_mainchain_height =
            DatabaseUnique::create(env, &mut rwtxn, "deposit_mainchain_height")
                .map_err(EnvError::from)?;
        let dropped_withdrawal_bundles = DatabaseUnique::create(
            env,
            &mut rwtxn,
            "dropped_withdrawal_bundles",
        )
        .map_err(EnvError::from)?;
        let height = DatabaseUnique::create(env, &mut rwtxn, "height")
            .map_err(EnvError::from)?;
        let latest_failed_withdrawal_bundle = DatabaseUnique::create(
            env,
            &mut rwtxn,
            "latest_failed_withdrawal_bundle",
        )
        .map_err(EnvError::from)?;
        let pending_withdrawal_bundle = DatabaseUnique::create(
            env,
            &mut rwtxn,
            "pending_withdrawal_bundle",
        )
        .map_err(EnvError::from)?;
        let stxos = DatabaseUnique::create(env, &mut rwtxn, "stxos")
            .map_err(EnvError::from)?;
        let tip = DatabaseUnique::create(env, &mut rwtxn, "tip")
            .map_err(EnvError::from)?;
        let utreexo_accumulator =
            DatabaseUnique::create(env, &mut rwtxn, "utreexo_accumulator")
                .map_err(EnvError::from)?;
        let utxos = DatabaseUnique::create(env, &mut rwtxn, "utxos")
            .map_err(EnvError::from)?;
        let version = DatabaseUnique::create(env, &mut rwtxn, "state_version")
            .map_err(EnvError::from)?;
        match version.try_get(&rwtxn, &())? {
            Some(db_version)
                if db_version
                    < Version {
                        major: 1,
                        minor: 0,
                        patch: 0,
                    } =>
            {
                return Err(Error::IncompatibleVersion {
                    version: db_version,
                    db_path: env.path().to_path_buf(),
                });
            }
            Some(_) => (),
            None => version.put(&mut rwtxn, &(), &*VERSION)?,
        };
        let withdrawal_bundle_event_blocks = DatabaseUnique::create(
            env,
            &mut rwtxn,
            "withdrawal_bundle_event_blocks",
        )
        .map_err(EnvError::from)?;
        let withdrawal_bundles =
            DatabaseUnique::create(env, &mut rwtxn, "withdrawal_bundles")
                .map_err(EnvError::from)?;
        let mainchain_timestamp =
            DatabaseUnique::create(env, &mut rwtxn, "mainchain_timestamp")?;
        let mainchain_timestamp_undo = DatabaseUnique::create(
            env,
            &mut rwtxn,
            "mainchain_timestamp_undo",
        )?;
        let genesis_timestamp =
            DatabaseUnique::create(env, &mut rwtxn, "genesis_timestamp")?;
        let reputation = reputation::ReputationDbs::new(env, &mut rwtxn)?;
        let decisions =
            decisions::Dbs::new_with_config(env, &mut rwtxn, decision_config)?;
        let markets = MarketsDatabase::new(env, &mut rwtxn)?;
        let voting = VotingSystem::new(env, &mut rwtxn)?;
        let settlement_undo =
            DatabaseUnique::create(env, &mut rwtxn, "settlement_undo")?;
        let consensus_undo =
            DatabaseUnique::create(env, &mut rwtxn, "consensus_undo")?;
        let consolidation_undo =
            DatabaseUnique::create(env, &mut rwtxn, "consolidation_undo")?;
        let listing_pool_undo =
            DatabaseUnique::create(env, &mut rwtxn, "listing_pool_undo")?;
        let minting_undo =
            DatabaseUnique::create(env, &mut rwtxn, "minting_undo")?;
        let reputation_transfer_undo = DatabaseUnique::create(
            env,
            &mut rwtxn,
            "reputation_transfer_undo",
        )?;
        let skipped_tx_indices_undo =
            DatabaseUnique::create(env, &mut rwtxn, "skipped_tx_indices_undo")?;
        let market_utxos =
            DatabaseUnique::create(env, &mut rwtxn, "market_utxos")?;
        let closed_offers =
            DatabaseUnique::create(env, &mut rwtxn, "closed_offers")?;
        let channels = DatabaseUnique::create(env, &mut rwtxn, "channels")?;
        let channel_undo =
            DatabaseUnique::create(env, &mut rwtxn, "channel_undo")?;
        rwtxn.commit().map_err(RwTxnError::from)?;
        Ok(Self {
            genesis_reputation_to_miner,
            deposit_maturity: DEPOSIT_MATURITY,
            block_index_events,
            coinbase_height,
            deposit_blocks,
            deposit_mainchain_height,
            dropped_withdrawal_bundles,
            height,
            latest_failed_withdrawal_bundle,
            pending_withdrawal_bundle,
            stxos,
            tip,
            utreexo_accumulator,
            utxos,
            _version: version,
            withdrawal_bundle_event_blocks,
            withdrawal_bundles,
            mainchain_timestamp,
            mainchain_timestamp_undo,
            genesis_timestamp,
            reputation,
            decisions,
            markets,
            voting,
            settlement_undo,
            consensus_undo,
            consolidation_undo,
            listing_pool_undo,
            minting_undo,
            reputation_transfer_undo,
            skipped_tx_indices_undo,
            market_utxos,
            closed_offers,
            channels,
            channel_undo,
        })
    }

    pub fn with_deposit_maturity(self, deposit_maturity: u32) -> Self {
        Self {
            deposit_maturity,
            ..self
        }
    }

    pub fn deposit_maturity(&self) -> u32 {
        self.deposit_maturity
    }

    pub fn reputation(&self) -> &reputation::ReputationDbs {
        &self.reputation
    }

    pub fn decisions(&self) -> &decisions::Dbs {
        &self.decisions
    }

    pub fn markets(&self) -> &MarketsDatabase {
        &self.markets
    }

    pub fn voting(&self) -> &VotingSystem {
        &self.voting
    }

    pub fn try_get_mainchain_timestamp(
        &self,
        rotxn: &RoTxn,
    ) -> Result<Option<u64>, Error> {
        let timestamp = self.mainchain_timestamp.try_get(rotxn, &())?;
        Ok(timestamp)
    }

    pub fn try_get_genesis_timestamp(
        &self,
        rotxn: &RoTxn,
    ) -> Result<Option<u64>, Error> {
        let timestamp = self.genesis_timestamp.try_get(rotxn, &())?;
        Ok(timestamp)
    }

    pub fn current_period(&self, rotxn: &RoTxn) -> Result<u32, Error> {
        let block_height = self.try_get_height(rotxn)?;
        let genesis_ts = self.try_get_genesis_timestamp(rotxn)?.unwrap_or(0);
        let mainchain_ts =
            self.try_get_mainchain_timestamp(rotxn)?.unwrap_or(0);
        self.decisions().get_current_period(
            mainchain_ts,
            block_height,
            genesis_ts,
        )
    }

    pub fn is_offer_closed(
        &self,
        rotxn: &RoTxn,
        offer_id: &OfferId,
    ) -> Result<bool, Error> {
        Ok(self.closed_offers.try_get(rotxn, offer_id)?.is_some())
    }

    pub fn try_get_channel(
        &self,
        rotxn: &RoTxn,
        channel_id: &ChannelId,
    ) -> Result<Option<channels::Channel>, Error> {
        Ok(self.channels.try_get(rotxn, channel_id)?)
    }

    /// The channel with this id. An error if there is none.
    pub fn get_channel(
        &self,
        rotxn: &RoTxn,
        channel_id: &ChannelId,
    ) -> Result<channels::Channel, Error> {
        self.try_get_channel(rotxn, channel_id)?
            .ok_or_else(|| channels::Error::UnknownChannel(*channel_id).into())
    }

    /// The open channels, or those `party` is a party of
    pub fn get_channels(
        &self,
        rotxn: &RoTxn,
        party: Option<Address>,
    ) -> Result<Vec<(ChannelId, channels::Channel)>, Error> {
        let channels = self
            .channels
            .iter(rotxn)
            .map_err(DbError::from)?
            .filter(|(_, channel)| {
                Ok(party.is_none_or(|party| channel.parties.contains(&party)))
            })
            .collect()
            .map_err(DbError::from)?;
        Ok(channels)
    }

    #[cfg(test)]
    pub(crate) fn put_timestamps_for_test(
        &self,
        rwtxn: &mut RwTxn,
        genesis_ts: u64,
        mainchain_ts: u64,
    ) -> Result<(), Error> {
        self.genesis_timestamp.put(rwtxn, &(), &genesis_ts)?;
        self.mainchain_timestamp.put(rwtxn, &(), &mainchain_ts)?;
        Ok(())
    }

    pub fn get_mempool_shares(
        &self,
        rotxn: &RoTxn,
        market_id: &MarketId,
    ) -> Result<Option<ndarray::Array1<i64>>, Error> {
        self.markets.get_mempool_shares(rotxn, market_id)
    }

    pub fn put_mempool_shares(
        &self,
        rwtxn: &mut RwTxn,
        market_id: &MarketId,
        shares: &ndarray::Array1<i64>,
    ) -> Result<(), Error> {
        self.markets.put_mempool_shares(rwtxn, market_id, shares)
    }

    pub fn clear_mempool_shares(
        &self,
        rwtxn: &mut RwTxn,
        market_id: &MarketId,
    ) -> Result<(), Error> {
        self.markets.clear_mempool_shares(rwtxn, market_id)
    }

    /// Coin movements that the block at `height` applied outside its body
    pub fn get_block_index_events(
        &self,
        rotxn: &RoTxn,
        height: u32,
    ) -> Result<BlockIndexEvents, Error> {
        let events = self
            .block_index_events
            .try_get(rotxn, &height)?
            .unwrap_or_default();
        Ok(events)
    }

    /// Add `events` after the events already stored for the block at
    /// `height`
    pub(crate) fn record_block_index_events(
        &self,
        rwtxn: &mut RwTxn,
        height: u32,
        events: BlockIndexEvents,
    ) -> Result<(), Error> {
        if events.is_empty() {
            return Ok(());
        }
        let mut stored = self.get_block_index_events(rwtxn, height)?;
        stored.extend(events);
        self.block_index_events.put(rwtxn, &height, &stored)?;
        Ok(())
    }

    /// Delete the events stored for the block at `height`
    pub(crate) fn delete_block_index_events(
        &self,
        rwtxn: &mut RwTxn,
        height: u32,
    ) -> Result<(), Error> {
        self.block_index_events.delete(rwtxn, &height)?;
        Ok(())
    }

    /// Market outputs that the block at this height created and removed
    /// outside its body
    pub fn get_market_utxos(
        &self,
        rotxn: &RoTxn,
        height: u32,
    ) -> Result<MarketUtxoChanges, Error> {
        let market_utxos = self
            .market_utxos
            .try_get(rotxn, &height)?
            .unwrap_or_default();
        Ok(market_utxos)
    }

    /// Body indices of the trades that the block at this height skipped,
    /// in ascending order
    pub fn get_skipped_tx_indices(
        &self,
        rotxn: &RoTxn,
        height: u32,
    ) -> Result<Vec<u32>, Error> {
        let indices = self
            .skipped_tx_indices_undo
            .try_get(rotxn, &height)?
            .unwrap_or_default();
        Ok(indices)
    }

    pub fn try_get_tip(
        &self,
        rotxn: &RoTxn,
    ) -> Result<Option<BlockHash>, Error> {
        let tip = self.tip.try_get(rotxn, &())?;
        Ok(tip)
    }

    pub fn try_get_height(&self, rotxn: &RoTxn) -> Result<Option<u32>, Error> {
        let height = self.height.try_get(rotxn, &())?;
        Ok(height)
    }

    pub fn get_stxos_by_addresses(
        &self,
        rotxn: &RoTxn,
        addresses: &HashSet<Address>,
    ) -> Result<HashMap<OutPoint, SpentOutput>, db_error::Iter> {
        let stxos: HashMap<OutPoint, _> = self
            .stxos
            .iter(rotxn)?
            .filter_map(|(key, output)| {
                if addresses.contains(&output.output.address) {
                    Ok(Some((key.into(), output)))
                } else {
                    Ok(None)
                }
            })
            .collect()?;
        Ok(stxos)
    }

    pub fn get_utxos(
        &self,
        rotxn: &RoTxn,
    ) -> Result<HashMap<OutPoint, Output>, db_error::Iter> {
        let utxos: HashMap<OutPoint, Output> = self
            .utxos
            .iter(rotxn)?
            .map(|(key, output)| Ok((key.into(), output)))
            .collect()?;
        Ok(utxos)
    }

    pub fn get_utxos_by_addresses(
        &self,
        rotxn: &RoTxn,
        addresses: &HashSet<Address>,
    ) -> Result<HashMap<OutPoint, Output>, db_error::Iter> {
        let utxos: HashMap<OutPoint, Output> = self
            .utxos
            .iter(rotxn)?
            .filter(|(_, output)| Ok(addresses.contains(&output.address)))
            .map(|(key, output)| Ok((key.into(), output)))
            .collect()?;
        Ok(utxos)
    }

    /// Get the latest failed withdrawal bundle, and the height at which it failed
    pub fn get_latest_failed_withdrawal_bundle(
        &self,
        rotxn: &RoTxn,
    ) -> Result<Option<(u32, M6id)>, db_error::TryGet> {
        let Some(latest_failed_m6id) =
            self.latest_failed_withdrawal_bundle.try_get(rotxn, &())?
        else {
            return Ok(None);
        };
        let latest_failed_m6id = latest_failed_m6id.latest().value;
        let (_bundle, bundle_status) = self.withdrawal_bundles.try_get(rotxn, &latest_failed_m6id)?
            .unwrap_or_else(||
                panic!("Inconsistent DBs: latest failed m6id {latest_failed_m6id} should exist in withdrawal_bundles")
            );
        let failed_height = bundle_status
            .iter()
            .rev()
            .find_map(|status| match status.value {
                WithdrawalBundleStatus::Failed => Some(status.height),
                WithdrawalBundleStatus::Confirmed
                | WithdrawalBundleStatus::Dropped
                | WithdrawalBundleStatus::Pending
                | WithdrawalBundleStatus::Submitted
                | WithdrawalBundleStatus::SubmittedUnexpected => None,
            })
            .unwrap_or_else(|| {
                panic!("missing failure status for {latest_failed_m6id}")
            });
        Ok(Some((failed_height, latest_failed_m6id)))
    }

    pub fn try_get_withdrawal_bundle(
        &self,
        rotxn: &RoTxn,
        m6id: &M6id,
    ) -> Result<
        Option<(WithdrawalBundleInfo, WithdrawalBundleStatus)>,
        db_error::TryGet,
    > {
        let Some((bundle_info, bundle_status)) =
            self.withdrawal_bundles.try_get(rotxn, m6id)?
        else {
            return Ok(None);
        };
        Ok(Some((bundle_info, bundle_status.latest().value)))
    }

    /// The withdrawal bundles this sidechain built, oldest first.
    pub fn known_withdrawal_bundles(
        &self,
        rotxn: &RoTxn,
    ) -> Result<Vec<KnownWithdrawalBundle>, db_error::Iter> {
        let mut bundles: Vec<_> = self
            .withdrawal_bundles
            .iter(rotxn)?
            .filter_map(|(m6id, (info, status))| {
                let WithdrawalBundleInfo::Known(bundle) = info else {
                    return Ok(None);
                };
                let latest = status.latest();
                Ok(Some(KnownWithdrawalBundle {
                    m6id,
                    bundle,
                    height_created: status.earliest().height,
                    status: latest.value,
                    status_height: latest.height,
                }))
            })
            .collect()?;
        bundles.sort_by_key(|known| (known.height_created, known.m6id));
        Ok(bundles)
    }

    /// Get the current Utreexo accumulator
    pub fn get_accumulator(&self, rotxn: &RoTxn) -> Result<Accumulator, Error> {
        let accumulator = self
            .utreexo_accumulator
            .try_get(rotxn, &())
            .map_err(DbError::from)?
            .unwrap_or_default();
        Ok(accumulator)
    }

    /// Regenerate utreexo proof for a tx.
    ///
    /// An input that `unconfirmed` answers has no leaf in the accumulator, so
    /// it is not a proof target. The transaction that made it proves it.
    pub fn regenerate_proof(
        &self,
        rotxn: &RoTxn,
        unconfirmed: &HashMap<OutPoint, Output>,
        tx: &mut Transaction,
    ) -> Result<(), Error> {
        let accumulator = self.get_accumulator(rotxn)?;
        let targets: Vec<_> = tx
            .inputs
            .iter()
            .filter(|(outpoint, _)| !unconfirmed.contains_key(outpoint))
            .map(|(_, utxo_hash)| utxo_hash.into())
            .collect();
        tx.proof = accumulator.prove(&targets)?;
        Ok(())
    }

    /// Get a Utreexo proof for the provided utxos
    pub fn get_utreexo_proof<'a, Utxos>(
        &self,
        rotxn: &RoTxn,
        utxos: Utxos,
    ) -> Result<UtreexoProof, Error>
    where
        Utxos: IntoIterator<Item = &'a PointedOutput>,
    {
        let accumulator = self.get_accumulator(rotxn)?;
        let targets: Vec<UtreexoNodeHash> =
            utxos.into_iter().map(UtreexoNodeHash::from).collect();
        let proof = accumulator.prove(&targets)?;
        Ok(proof)
    }

    /// Fill a transaction with the outputs it spends.
    ///
    /// `unconfirmed` holds the outputs of transactions that the chain does not
    /// carry yet: the earlier transactions of a block body, or the ancestors a
    /// mempool holds. Pass an empty map to read the confirmed set alone.
    pub fn fill_transaction(
        &self,
        rotxn: &RoTxn,
        unconfirmed: &HashMap<OutPoint, Output>,
        transaction: &Transaction,
    ) -> Result<FilledTransaction, Error> {
        let mut spent_utxos = Vec::with_capacity(transaction.inputs.len());
        for (outpoint, _) in &transaction.inputs {
            let key = OutPointKey::from(outpoint);
            let utxo = match self.utxos.try_get(rotxn, &key)? {
                Some(utxo) => utxo,
                None => {
                    unconfirmed.get(outpoint).cloned().ok_or(error::NoUtxo {
                        outpoint: *outpoint,
                    })?
                }
            };
            spent_utxos.push(utxo);
        }
        Ok(FilledTransaction {
            spent_utxos,
            transaction: transaction.clone(),
            actor_address: None,
        })
    }

    /// Fill a transaction of the active chain from the STXOs it spent
    pub fn fill_transaction_from_stxos(
        &self,
        rotxn: &RoTxn,
        tx: Transaction,
    ) -> Result<FilledTransaction, Error> {
        let txid = tx.txid();
        let mut spent_utxos = Vec::with_capacity(tx.inputs.len());
        for (vin, (outpoint, _)) in tx.inputs.iter().enumerate().rev() {
            let key = OutPointKey::from(outpoint);
            let stxo =
                self.stxos.try_get(rotxn, &key)?.ok_or(Error::NoStxo {
                    outpoint: *outpoint,
                })?;
            assert_eq!(
                stxo.inpoint,
                InPoint::Regular {
                    txid,
                    vin: vin as u32
                }
            );
            spent_utxos.push(stxo.output);
        }
        spent_utxos.reverse();
        Ok(FilledTransaction {
            spent_utxos,
            transaction: tx,
            actor_address: None,
        })
    }

    pub fn fill_authorized_transaction(
        &self,
        rotxn: &RoTxn,
        unconfirmed: &HashMap<OutPoint, Output>,
        transaction: AuthorizedTransaction,
    ) -> Result<Authorized<FilledTransaction>, Error> {
        let mut filled_tx = self.fill_transaction(
            rotxn,
            unconfirmed,
            &transaction.transaction,
        )?;
        filled_tx.actor_address = transaction
            .actor_proof
            .as_ref()
            .map(|auth| auth.get_address());
        let authorizations = transaction.authorizations;
        Ok(Authorized {
            transaction: filled_tx,
            authorizations,
            actor_proof: transaction.actor_proof,
        })
    }

    /// Get pending withdrawal bundle and block height
    pub fn try_get_pending_withdrawal_bundle(
        &self,
        rotxn: &RoTxn,
    ) -> Result<Option<(WithdrawalBundle, u32)>, Error> {
        let Some(m6id) = self.pending_withdrawal_bundle.try_get(rotxn, &())?
        else {
            return Ok(None);
        };
        let (bundle_info, bundle_status) =
            self.withdrawal_bundles.get(rotxn, &m6id)?;
        let bundle = match bundle_info {
            WithdrawalBundleInfo::Known(bundle) => bundle,
            WithdrawalBundleInfo::Unknown
            | WithdrawalBundleInfo::UnknownConfirmed { spend_utxos: _ } => {
                return Err(error::PendingWithdrawalBundleUnknown(m6id).into());
            }
        };
        let height = bundle_status.latest().height;
        Ok(Some((bundle, height)))
    }

    fn validate_utxo_hashes(
        transaction: &FilledTransaction,
    ) -> Result<(), Error> {
        for (outpoint, utxo_hash, output) in transaction.inputs() {
            let outpoint = *outpoint;
            let utxo_hash = *utxo_hash;
            let computed_utxo_hash =
                crate::types::hash(&PointedOutputRef { outpoint, output });
            if utxo_hash != computed_utxo_hash {
                return Err(Error::UtxoHashMismatch {
                    computed: computed_utxo_hash,
                    outpoint,
                    input_hash: utxo_hash,
                });
            }
        }
        Ok(())
    }

    fn validate_tx_input_maturity(
        &self,
        rotxn: &RoTxn,
        main_height: u32,
        outpoint: &OutPoint,
    ) -> Result<(), Error> {
        match outpoint {
            OutPoint::Coinbase { txid, vout: _ } => {
                let coinbase_height = self.coinbase_height.get(rotxn, txid)?;
                let spend_height =
                    self.try_get_height(rotxn)?.map_or(0, |height| height + 1);
                if let Some(height_diff) =
                    spend_height.checked_sub(coinbase_height)
                    && height_diff >= COINBASE_MATURITY
                {
                    Ok(())
                } else {
                    Err(error::ImmatureOutPoint::Coinbase.into())
                }
            }
            OutPoint::Deposit(bitcoin::OutPoint { txid, vout: _ }) => {
                let deposit_height =
                    self.deposit_mainchain_height.get(rotxn, txid)?;
                if let Some(height_diff) =
                    main_height.checked_sub(deposit_height)
                    && height_diff >= self.deposit_maturity
                {
                    Ok(())
                } else {
                    Err(error::ImmatureOutPoint::Deposit.into())
                }
            }
            OutPoint::Regular { .. }
            | OutPoint::MarketFunds { .. }
            | OutPoint::Payout { .. }
            | OutPoint::UnsuccessfulWithdrawal { .. }
            | OutPoint::ListingFees { .. } => Ok(()),
        }
    }

    pub fn validate_filled_transaction(
        &self,
        rotxn: &RoTxn,
        main_height: u32,
        transaction: &FilledTransaction,
        archive: &crate::archive::Archive,
        override_height: Option<u32>,
    ) -> Result<bitcoin::Amount, Error> {
        // Each copy of a transaction with no inputs has the same txid, so its
        // outputs get the same outpoints.
        if transaction.transaction.inputs.is_empty()
            && !transaction.transaction.outputs.is_empty()
        {
            return Err(Error::OutputsWithoutInputs);
        }
        let () = Self::validate_utxo_hashes(transaction)?;
        let mut value_in = bitcoin::Amount::ZERO;
        let mut value_out = bitcoin::Amount::ZERO;
        for (outpoint, _, utxo) in transaction.inputs() {
            let () =
                self.validate_tx_input_maturity(rotxn, main_height, outpoint)?;
            value_in = value_in
                .checked_add(utxo.get_value())
                .ok_or(AmountOverflowError)?;
        }
        if let Some(fee) = crate::validation::validate_market_transaction(
            self,
            rotxn,
            transaction,
            archive,
            override_height,
        )? {
            return Ok(fee);
        }
        for output in &transaction.transaction.outputs {
            value_out = value_out
                .checked_add(output.get_value())
                .ok_or(AmountOverflowError)?;
        }
        if value_out > value_in {
            return Err(Error::NotEnoughValueIn);
        }
        let fee = value_in
            .checked_sub(value_out)
            .ok_or(AmountUnderflowError)?;
        let min_fee = crate::validation::min_tx_fee(
            &transaction.transaction,
            transaction.actor_address.is_some(),
        )
        .map_err(Error::BincodeSerialize)?;
        if fee < min_fee {
            return Err(Error::InvalidTransaction {
                reason: format!("Fee {fee} is below the minimum {min_fee}"),
            });
        }
        Ok(fee)
    }

    pub fn validate_transaction(
        &self,
        rotxn: &RoTxn,
        batch_verification_ctxt: &BatchVerificationContext,
        unconfirmed: &HashMap<OutPoint, Output>,
        main_height: u32,
        transaction: &AuthorizedTransaction,
        archive: &crate::archive::Archive,
    ) -> Result<bitcoin::Amount, Error> {
        let mut filled_transaction = self.fill_transaction(
            rotxn,
            unconfirmed,
            &transaction.transaction,
        )?;
        filled_transaction.actor_address = transaction
            .actor_proof
            .as_ref()
            .map(|auth| auth.get_address());
        for (authorization, spent_utxo) in transaction
            .authorizations
            .iter()
            .zip(filled_transaction.spent_utxos.iter())
        {
            if authorization.get_address() != spent_utxo.address {
                return Err(Error::WrongPubKeyForAddress);
            }
        }
        let () = authorization::verify_transaction(
            batch_verification_ctxt,
            transaction,
        )?;
        let fee = self.validate_filled_transaction(
            rotxn,
            main_height,
            &filled_transaction,
            archive,
            None,
        )?;
        Ok(fee)
    }

    const LIMIT_GROWTH_EXPONENT: f64 = 1.04;

    pub fn body_sigops_limit(height: u32) -> usize {
        // Starting body size limit is 8MB = 8 * 1024 * 1024 B
        // 2 input 2 output transaction is 392 B
        // 2 * ceil(8 * 1024 * 1024 B / 392 B) = 42800
        const START: usize = 42800;
        let month = height / (6 * 24 * 30);
        if month < 120 {
            (START as f64 * Self::LIMIT_GROWTH_EXPONENT.powi(month as i32))
                .floor() as usize
        } else {
            // 1.04 ** 120 = 110.6625
            // So we are rounding up.
            START * 111
        }
    }

    /// Size in bytes of a body as P2P sends it, with the Utreexo proofs.
    pub fn body_size(body: &Body) -> Result<u64, Error> {
        bincode::serialized_size(body).map_err(Error::BincodeSerialize)
    }

    /// Bytes that one transaction adds to [`Self::body_size`]
    pub fn body_size_of_transaction(
        transaction: &AuthorizedTransaction,
    ) -> Result<u64, Error> {
        // The body holds one authorization vector for all transactions.
        let size = bincode::serialized_size(transaction)
            .map_err(Error::BincodeSerialize)?;
        Ok(size - std::mem::size_of::<u64>() as u64)
    }

    /// Largest valid [`Self::body_size`] at a block height
    pub fn body_size_limit(height: u32) -> usize {
        // 8MB starting body size limit.
        const START: usize = 8 * 1024 * 1024;
        let month = height / (6 * 24 * 30);
        if month < 120 {
            (START as f64 * Self::LIMIT_GROWTH_EXPONENT.powi(month as i32))
                .floor() as usize
        } else {
            // 1.04 ** 120 = 110.6625
            // So we are rounding up.
            START * 111
        }
    }

    pub fn get_last_deposit_block_hash(
        &self,
        rotxn: &RoTxn,
    ) -> Result<Option<bitcoin::BlockHash>, Error> {
        let block_hash = self
            .deposit_blocks
            .last(rotxn)
            .map_err(DbError::from)?
            .map(|(_, (block_hash, _))| block_hash);
        Ok(block_hash)
    }

    pub fn get_last_withdrawal_bundle_event_block_hash(
        &self,
        rotxn: &RoTxn,
    ) -> Result<Option<bitcoin::BlockHash>, Error> {
        let block_hash = self
            .withdrawal_bundle_event_blocks
            .last(rotxn)
            .map_err(DbError::from)?
            .map(|(_, (block_hash, _))| block_hash);
        Ok(block_hash)
    }

    /// Get total sidechain wealth in Bitcoin
    pub fn sidechain_wealth(
        &self,
        rotxn: &RoTxn,
    ) -> Result<bitcoin::Amount, Error> {
        // Outpoints that bring value into the sidechain: mainchain
        // deposits, and outputs recreated from unsuccessful withdrawal
        // bundles, which re-enter the sidechain's accounting there.
        fn is_inflow_outpoint(outpoint: &OutPoint) -> bool {
            matches!(
                outpoint,
                OutPoint::Deposit(_) | OutPoint::UnsuccessfulWithdrawal { .. }
            )
        }
        let mut total_inflow_utxo_value = bitcoin::Amount::ZERO;
        self.utxos
            .iter(rotxn)
            .map_err(DbError::from)?
            .map_err(|err| DbError::from(err).into())
            .for_each(|(outpoint_key, output)| {
                let outpoint: OutPoint = outpoint_key.into();
                if is_inflow_outpoint(&outpoint) {
                    total_inflow_utxo_value = total_inflow_utxo_value
                        .checked_add(output.get_value())
                        .ok_or(AmountOverflowError)?;
                }
                Ok::<_, Error>(())
            })?;
        let mut total_inflow_stxo_value = bitcoin::Amount::ZERO;
        let mut total_withdrawal_stxo_value = bitcoin::Amount::ZERO;
        self.stxos
            .iter(rotxn)
            .map_err(DbError::from)?
            .map_err(|err| DbError::from(err).into())
            .for_each(|(outpoint_key, spent_output)| {
                let outpoint: OutPoint = outpoint_key.into();
                if is_inflow_outpoint(&outpoint) {
                    total_inflow_stxo_value = total_inflow_stxo_value
                        .checked_add(spent_output.output.get_value())
                        .ok_or(AmountOverflowError)?;
                }
                if let InPoint::Withdrawal { .. } = spent_output.inpoint {
                    total_withdrawal_stxo_value = total_withdrawal_stxo_value
                        .checked_add(spent_output.output.get_value())
                        .ok_or(AmountOverflowError)?;
                }
                Ok::<_, Error>(())
            })?;

        let total_wealth: bitcoin::Amount = total_inflow_utxo_value
            .checked_add(total_inflow_stxo_value)
            .ok_or(AmountOverflowError)?
            .checked_sub(total_withdrawal_stxo_value)
            .ok_or(AmountOverflowError)?;
        Ok(total_wealth)
    }

    #[inline(always)]
    pub fn validate_block(
        &self,
        rotxn: &RoTxn,
        batch_verification_ctxt: &BatchVerificationContext,
        header: &Header,
        prev_main_height: u32,
        body: &Body,
        archive: &crate::archive::Archive,
    ) -> Result<(bitcoin::Amount, MerkleRoot), Error> {
        block::validate(
            batch_verification_ctxt,
            self,
            rotxn,
            header,
            prev_main_height,
            body,
            archive,
        )
    }

    #[cfg(test)]
    pub(crate) fn connect_block(
        &self,
        rwtxn: &mut RwTxn,
        header: &Header,
        body: &Body,
        mainchain_timestamp: u64,
    ) -> Result<MerkleRoot, Error> {
        block::connect(self, rwtxn, header, body, mainchain_timestamp)
    }

    /// Prevalidate a block under a read transaction, computing values reused on connect.
    #[inline(always)]
    pub fn prevalidate_block(
        &self,
        rotxn: &RoTxn,
        batch_verification_ctxt: &BatchVerificationContext,
        header: &Header,
        prev_main_height: u32,
        body: &Body,
        archive: &crate::archive::Archive,
    ) -> Result<PrevalidatedBlock, Error> {
        block::prevalidate(
            batch_verification_ctxt,
            self,
            rotxn,
            header,
            prev_main_height,
            body,
            archive,
        )
    }

    /// Connect a block using prevalidated data to avoid recomputation.
    #[inline(always)]
    pub fn connect_prevalidated_block(
        &self,
        rwtxn: &mut RwTxn,
        header: &Header,
        body: &Body,
        prevalidated: PrevalidatedBlock,
        mainchain_timestamp: u64,
    ) -> Result<MerkleRoot, Error> {
        block::connect_prevalidated(
            self,
            rwtxn,
            header,
            body,
            prevalidated,
            mainchain_timestamp,
        )
    }

    /// Convenience: prevalidate then connect using the same write
    /// transaction, in production order: the block's transactions, then
    /// the header, then withdrawal bundle construction.
    /// 2WPD events MUST be connected BEFORE calling this function.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_block(
        &self,
        rwtxn: &mut RwTxn,
        batch_verification_ctxt: &BatchVerificationContext,
        header: &Header,
        prev_main_height: u32,
        body: &Body,
        archive: &crate::archive::Archive,
        mainchain_timestamp: u64,
    ) -> Result<(), Error> {
        let pre = self.prevalidate_block(
            rwtxn,
            batch_verification_ctxt,
            header,
            prev_main_height,
            body,
            archive,
        )?;
        let _: MerkleRoot = self.connect_prevalidated_block(
            rwtxn,
            header,
            body,
            pre,
            mainchain_timestamp,
        )?;
        let () = self.connect_header(rwtxn, header)?;
        let () = self.maybe_create_withdrawal_bundle(rwtxn)?;
        Ok(())
    }

    /// Connect a block header: update the tip, height, and coinbase
    /// height.
    /// MUST be applied AFTER the block's transactions, and BEFORE
    /// withdrawal bundle construction.
    pub fn connect_header(
        &self,
        rwtxn: &mut RwTxn,
        header: &Header,
    ) -> Result<(), Error> {
        block::connect_header(self, rwtxn, header)
    }

    /// Disconnect the tip block's body (txs and coinbase).
    /// The tip, height, and coinbase height are NOT rolled back here;
    /// see `disconnect_tip_header`.
    pub fn disconnect_tip_body(
        &self,
        rwtxn: &mut RwTxn,
        header: &Header,
        body: &Body,
    ) -> Result<(), Error> {
        block::disconnect_tip_body(self, rwtxn, header, body)
    }

    /// Disconnect the tip block's header: roll back the coinbase
    /// height, tip, and height.
    /// MUST be applied AFTER disconnecting the block's transactions and
    /// 2WPD.
    pub fn disconnect_tip_header(
        &self,
        rwtxn: &mut RwTxn,
        header: &Header,
    ) -> Result<(), Error> {
        block::disconnect_tip_header(self, rwtxn, header)
    }

    /// Connect 2WPD events (deposits, withdrawal bundle events, and
    /// dropping stale pending bundles).
    /// MUST be applied BEFORE the block's transactions.
    pub fn connect_two_way_peg_data(
        &self,
        rwtxn: &mut RwTxn,
        two_way_peg_data: &TwoWayPegData,
    ) -> Result<(), Error> {
        two_way_peg_data::connect(self, rwtxn, two_way_peg_data)
    }

    /// Disconnect 2WPD events.
    /// MUST be applied AFTER disconnecting the block's transactions.
    pub fn disconnect_two_way_peg_data(
        &self,
        rwtxn: &mut RwTxn,
        two_way_peg_data: &TwoWayPegData,
    ) -> Result<(), Error> {
        two_way_peg_data::disconnect(self, rwtxn, two_way_peg_data)
    }

    /// Construct a new pending withdrawal bundle if due, spending the
    /// selected withdrawal outputs.
    /// MUST be applied AFTER the block's transactions.
    pub fn maybe_create_withdrawal_bundle(
        &self,
        rwtxn: &mut RwTxn,
    ) -> Result<(), Error> {
        two_way_peg_data::maybe_create_withdrawal_bundle(self, rwtxn)
    }

    /// Undo a withdrawal bundle constructed at the current height,
    /// unspending its selected outputs.
    /// MUST be applied BEFORE disconnecting the block's transactions.
    pub fn disconnect_withdrawal_bundle_creation(
        &self,
        rwtxn: &mut RwTxn,
    ) -> Result<(), Error> {
        two_way_peg_data::disconnect_withdrawal_bundle_creation(self, rwtxn)
    }

    /// Simulate withdrawal bundle construction at `block_height`:
    /// compute the accumulator diff that constructing a new bundle
    /// would produce, from the current UTXO set, the block's
    /// transactions, and coinbase.
    /// Read-only; used to compute header roots, which commit to the
    /// post-events + post-txs + post-construction accumulator.
    pub fn simulate_withdrawal_bundle_construction(
        &self,
        rotxn: &RoTxn,
        block_height: u32,
        filled_transactions: &[FilledTransaction],
        coinbase: &Coinbase,
        coinbase_txid: CoinbaseTxid,
    ) -> Result<AccumulatorDiff, Error> {
        two_way_peg_data::simulate_withdrawal_bundle_construction(
            self,
            rotxn,
            block_height,
            filled_transactions,
            coinbase,
            coinbase_txid,
        )
    }

    /// Check whether a stale pending bundle would be dropped while
    /// connecting 2WPD events at `block_height`.
    pub fn stale_pending_bundle_drop_due(
        &self,
        rotxn: &RoTxn,
        block_height: u32,
    ) -> Result<bool, Error> {
        let Some((_bundle, pending_height)) =
            self.try_get_pending_withdrawal_bundle(rotxn)?
        else {
            return Ok(false);
        };
        Ok(block_height - pending_height >= WITHDRAWAL_BUNDLE_FAILURE_GAP)
    }

    fn period_context(
        &self,
        rotxn: &RoTxn,
    ) -> Result<(u64, Option<u32>, u64), Error> {
        let current_ts = self.try_get_mainchain_timestamp(rotxn)?.unwrap_or(0);
        let current_height = self.try_get_height(rotxn)?;
        let genesis_ts = self.try_get_genesis_timestamp(rotxn)?.unwrap_or(0);
        Ok((current_ts, current_height, genesis_ts))
    }

    pub fn get_all_decision_periods(
        &self,
        rotxn: &RoTxn,
    ) -> Result<Vec<(u32, u64)>, Error> {
        let (current_ts, current_height, genesis_ts) =
            self.period_context(rotxn)?;
        self.decisions.get_active_periods(
            rotxn,
            current_ts,
            current_height,
            genesis_ts,
        )
    }

    pub fn get_decisions_for_period(
        &self,
        rotxn: &RoTxn,
        period: u32,
    ) -> Result<u64, Error> {
        let (current_ts, current_height, genesis_ts) =
            self.period_context(rotxn)?;
        self.decisions.total_for(
            rotxn,
            period,
            current_ts,
            current_height,
            genesis_ts,
        )
    }

    pub fn get_available_decisions_in_period(
        &self,
        rotxn: &RoTxn,
        period_index: u32,
    ) -> Result<Vec<crate::state::decisions::DecisionId>, Error> {
        let (current_ts, current_height, genesis_ts) =
            self.period_context(rotxn)?;
        self.decisions.get_available_decisions_in_period(
            rotxn,
            period_index,
            current_ts,
            current_height,
            genesis_ts,
        )
    }

    pub fn get_settled_decisions(
        &self,
        rotxn: &RoTxn,
    ) -> Result<Vec<crate::state::decisions::DecisionEntry>, Error> {
        let (current_ts, current_height, genesis_ts) =
            self.period_context(rotxn)?;
        self.decisions.get_settled_decisions(
            rotxn,
            current_ts,
            current_height,
            genesis_ts,
        )
    }

    pub fn is_decision_in_voting(
        &self,
        rotxn: &RoTxn,
        decision_id: crate::state::decisions::DecisionId,
    ) -> Result<bool, Error> {
        self.decisions.is_decision_in_voting(rotxn, decision_id)
    }

    pub fn get_voting_periods(
        &self,
        rotxn: &RoTxn,
    ) -> Result<Vec<(u32, u64, u64)>, Error> {
        let (current_ts, current_height, genesis_ts) =
            self.period_context(rotxn)?;
        self.decisions.get_voting_periods(
            rotxn,
            current_ts,
            current_height,
            genesis_ts,
        )
    }

    pub fn get_period_summary(
        &self,
        rotxn: &RoTxn,
    ) -> Result<type_aliases::PeriodSummary, Error> {
        let (current_ts, current_height, genesis_ts) =
            self.period_context(rotxn)?;
        self.decisions.get_period_summary(
            rotxn,
            current_ts,
            current_height,
            genesis_ts,
        )
    }

    pub fn claimed_count_in_period(
        &self,
        rotxn: &RoTxn,
        period_index: u32,
    ) -> Result<u64, Error> {
        self.decisions.claimed_count_in_period(rotxn, period_index)
    }
}

impl DecisionValidationInterface for State {
    fn validate_decision_claim(
        &self,
        rotxn: &RoTxn,
        decision_id: DecisionId,
        decision: &Decision,
        current_ts: u64,
        current_height: Option<u32>,
        genesis_ts: u64,
    ) -> Result<(), Error> {
        self.decisions().validate_decision_claim(
            rotxn,
            decision_id,
            decision,
            current_ts,
            current_height,
            genesis_ts,
        )
    }

    fn try_get_height(&self, rotxn: &RoTxn) -> Result<Option<u32>, Error> {
        self.try_get_height(rotxn)
    }

    fn try_get_genesis_timestamp(
        &self,
        rotxn: &RoTxn,
    ) -> Result<Option<u64>, Error> {
        self.try_get_genesis_timestamp(rotxn)
    }

    fn try_get_mainchain_timestamp(
        &self,
        rotxn: &RoTxn,
    ) -> Result<Option<u64>, Error> {
        self.try_get_mainchain_timestamp(rotxn)
    }

    fn get_standard_claimed_count_in_period(
        &self,
        rotxn: &RoTxn,
        period_index: u32,
    ) -> Result<u64, Error> {
        self.decisions()
            .get_standard_claimed_count_in_period(rotxn, period_index)
    }

    fn get_nonstandard_claimed_count_in_period(
        &self,
        rotxn: &RoTxn,
        period_index: u32,
    ) -> Result<u64, Error> {
        self.decisions()
            .get_nonstandard_claimed_count_in_period(rotxn, period_index)
    }

    fn get_available_decisions(
        &self,
        rotxn: &RoTxn,
        period: u32,
        current_ts: u64,
        current_height: Option<u32>,
        genesis_ts: u64,
    ) -> Result<u64, Error> {
        self.decisions().get_available_decisions(
            rotxn,
            period,
            current_ts,
            current_height,
            genesis_ts,
        )
    }

    fn fee_for_decision_id(
        &self,
        rotxn: &RoTxn,
        decision_id: DecisionId,
    ) -> Result<u64, Error> {
        DecisionValidationInterface::fee_for_decision_id(
            self.decisions(),
            rotxn,
            decision_id,
        )
    }
}

impl Watchable<()> for State {
    type WatchStream = tokio_stream::wrappers::WatchStream<()>;

    /// Get a signal that notifies whenever the tip changes
    fn watch(&self) -> Self::WatchStream {
        tokio_stream::wrappers::WatchStream::new(self.tip.watch().clone())
    }
}

#[cfg(test)]
mod test {
    use std::collections::HashMap;

    use crate::{
        state::State,
        types::{
            Address, InPoint, OutPoint, OutPointKey, Output, OutputContent,
            SpentOutput, Transaction,
        },
    };

    fn temp_dir(test_name: &str) -> anyhow::Result<temp_dir::TempDir> {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let res = temp_dir::TempDir::with_prefix(format!(
            "truthcoin-{test_name}-{}-{nanos}",
            std::process::id()
        ))?;
        Ok(res)
    }

    // open a fresh state-backed env in a unique temp dir
    pub fn temp_env(
        test_name: &str,
    ) -> anyhow::Result<(temp_dir::TempDir, sneed::Env)> {
        let temp_dir = temp_dir(test_name)?;
        let mut opts = heed::EnvOpenOptions::new();
        opts.map_size(64 * 1024 * 1024)
            .max_dbs(State::NUM_DBS + crate::archive::Archive::NUM_DBS);
        let env = unsafe { sneed::Env::open(&opts, temp_dir.path()) }?;
        Ok((temp_dir, env))
    }

    pub fn fresh_state(
        test_name: &str,
    ) -> anyhow::Result<(temp_dir::TempDir, sneed::Env, State)> {
        let (temp_dir, env) = temp_env(test_name)?;
        let state = State::new(&env, Default::default(), true)?;
        Ok((temp_dir, env, state))
    }

    /// Create a value output
    pub fn value_output(addr: Address, sats: u64) -> Output {
        Output {
            address: addr,
            content: OutputContent::Value(bitcoin::Amount::from_sat(sats)),
        }
    }

    /// A body's size is the sum of its transactions' sizes.
    #[test]
    fn body_size_sums_txs() -> anyhow::Result<()> {
        use crate::types::{
            Authorization, AuthorizedTransaction, Body, Coinbase, Transaction,
            UtreexoNodeHash, UtreexoProof,
            authorization::{self, SigningKey},
        };

        let mut rng = rand::rng();
        let key = SigningKey::new(&mut rng);
        let transaction = Transaction {
            proof: UtreexoProof::new(
                vec![1, 2],
                vec![UtreexoNodeHash::Some([1; 32]); 3],
            ),
            outputs: vec![value_output(Address([1; 20]), 1)].into(),
            ..Transaction::default()
        };
        let authorization = Authorization {
            verifying_key: (&key).into(),
            signature: authorization::sign_tx(&mut rng, &key, &transaction)?,
        };
        let transactions = vec![
            AuthorizedTransaction {
                transaction: transaction.clone(),
                authorizations: vec![authorization.clone(); 2],
                actor_proof: None,
            },
            AuthorizedTransaction {
                transaction,
                authorizations: Vec::new(),
                actor_proof: Some(Box::new(authorization)),
            },
        ];
        let coinbase = Coinbase {
            memo: vec![7; 5],
            outputs: vec![value_output(Address::ALL_ZEROS, 0)].into(),
        };
        let mut expected =
            State::body_size(&Body::new(Vec::new(), coinbase.clone()))?;
        for transaction in &transactions {
            expected += State::body_size_of_transaction(transaction)?;
        }
        assert_eq!(
            State::body_size(&Body::new(transactions, coinbase))?,
            expected
        );
        Ok(())
    }

    /// Filling an authorized transaction sets its actor address.
    #[test]
    fn fill_sets_actor_address() -> anyhow::Result<()> {
        use crate::types::authorization::{SigningKey, authorize, get_address};

        let (_temp_dir, env, state) =
            fresh_state("fill-authorized-transaction-sets-actor-address")?;
        let key = SigningKey::from_scalar(
            curve25519_dalek::Scalar::from_bytes_mod_order([7; 32]),
        )?;
        let actor = get_address(&(&key).into());
        let mut tx =
            authorize(rand::rng(), &[(actor, &key)], Transaction::default())?;
        tx.actor_proof = tx.authorizations.pop().map(Box::new);
        let rotxn = env.read_txn()?;
        let filled =
            state.fill_authorized_transaction(&rotxn, &HashMap::new(), tx)?;
        anyhow::ensure!(filled.transaction.actor_address == Some(actor));
        Ok(())
    }

    /// A transfer paying one sat below its minimum fee is rejected, and an
    /// actor proof raises that minimum
    #[test]
    fn fee_below_floor() -> anyhow::Result<()> {
        use crate::types::{FilledTransaction, PointedOutputRef, Txid, hash};

        let (_temp_dir, env, state) = fresh_state("fee-below-floor")?;
        let archive = crate::archive::Archive::new(&env)?;
        let spent = value_output(Address([1; 20]), 10_000);
        let outpoint = OutPoint::Regular {
            txid: Txid([1; 32]),
            vout: 0,
        };
        let input_hash = hash(&PointedOutputRef {
            outpoint,
            output: &spent,
        });
        let transfer = |change| FilledTransaction {
            transaction: Transaction {
                inputs: vec![(outpoint, input_hash)].into(),
                outputs: vec![value_output(Address([2; 20]), change)].into(),
                ..Default::default()
            },
            spent_utxos: vec![spent.clone()],
            actor_address: None,
        };
        let min_fee =
            crate::validation::min_tx_fee(&transfer(0).transaction, false)?
                .to_sat();
        let rotxn = env.read_txn()?;
        let validate = |change| {
            state.validate_filled_transaction(
                &rotxn,
                0,
                &transfer(change),
                &archive,
                None,
            )
        };
        anyhow::ensure!(validate(10_000 - min_fee + 1).is_err());
        anyhow::ensure!(validate(10_000 - min_fee)?.to_sat() == min_fee);
        let mut proven = transfer(10_000 - min_fee);
        proven.actor_address = Some(Address([3; 20]));
        anyhow::ensure!(
            state
                .validate_filled_transaction(&rotxn, 0, &proven, &archive, None)
                .is_err()
        );
        Ok(())
    }

    /// A deposit waits 1 mainchain block on signet, and 50 elsewhere
    #[test]
    fn deposit_maturity_per_network() -> anyhow::Result<()> {
        use crate::types::Network;

        let deposit = bitcoin::OutPoint {
            txid: bitcoin::hashes::Hash::from_byte_array([1; 32]),
            vout: 0,
        };
        for (network, maturity) in [
            (Network::Signet, 1),
            (Network::Forknet, 50),
            (Network::Mainnet, 50),
            (Network::Regtest, 50),
        ] {
            let (_temp_dir, env, state) = fresh_state("deposit-maturity")?;
            let state = state.with_deposit_maturity(network.deposit_maturity());
            let mut rwtxn = env.write_txn()?;
            state.deposit_mainchain_height.put(
                &mut rwtxn,
                &deposit.txid,
                &100,
            )?;
            rwtxn.commit()?;
            let rotxn = env.read_txn()?;
            let validate = |main_height| {
                state.validate_tx_input_maturity(
                    &rotxn,
                    main_height,
                    &OutPoint::Deposit(deposit),
                )
            };
            anyhow::ensure!(validate(100 + maturity - 1).is_err());
            validate(100 + maturity)?;
        }
        Ok(())
    }

    #[test]
    fn sidechain_wealth() -> anyhow::Result<()> {
        use std::str::FromStr;

        use bitcoin::hashes::Hash as _;

        let (_temp_dir, env, state) = fresh_state("sidechain-wealth")?;
        {
            let mut rwtxn = env.write_txn()?;

            // One unspent DEPOSIT UTXO: 50 sats.
            let deposit_utxo_op = OutPoint::Deposit(bitcoin::OutPoint {
                txid: bitcoin::Txid::from_str(
                    "0000000000000000000000000000000000000000000000000000000000000001",
                )?,
                vout: 0,
            });
            state.utxos.put(
                &mut rwtxn,
                &OutPointKey::from(&deposit_utxo_op),
                &value_output(Address::ALL_ZEROS, 50),
            )?;

            // Two spent DEPOSIT STXOs: 100 + 100 sats.
            for (i, sats) in [(2u8, 100u64), (3u8, 100u64)] {
                let op = OutPoint::Deposit(bitcoin::OutPoint {
                    txid: bitcoin::Txid::from_byte_array([i; 32]),
                    vout: 0,
                });
                let stxo = SpentOutput {
                    output: value_output(Address::ALL_ZEROS, sats),
                    inpoint: InPoint::Regular {
                        txid: [i; 32].into(),
                        vin: 0,
                    },
                };
                state
                    .stxos
                    .put(&mut rwtxn, &OutPointKey::from(&op), &stxo)?;
            }

            // Two WITHDRAWAL STXOs: 10 + 10 sats
            for (i, sats) in [(4u8, 10u64), (5u8, 10u64)] {
                let op = OutPoint::Regular {
                    txid: [i; 32].into(),
                    vout: 0,
                };
                let stxo = SpentOutput {
                    output: value_output(Address::ALL_ZEROS, sats),
                    inpoint: InPoint::Withdrawal {
                        m6id: crate::types::M6id(
                            bitcoin::Txid::from_byte_array([i; 32]),
                        ),
                    },
                };
                state
                    .stxos
                    .put(&mut rwtxn, &OutPointKey::from(&op), &stxo)?;
            }

            // An unpaid listing fee pool: 40 sats, already counted by the
            // deposits that funded it.
            let pool_op = OutPoint::ListingFees {
                period: 2,
                block_height: 6,
            };
            state.utxos.put(
                &mut rwtxn,
                &OutPointKey::from(&pool_op),
                &value_output(Address::ALL_ZEROS, 40),
            )?;

            rwtxn.commit()?;
        }

        let rotxn = env.read_txn()?;
        let sidechain_wealth = state.sidechain_wealth(&rotxn)?;

        // Correct value: deposit UTXO 50 + deposit STXOs 200 - withdrawal
        // STXOs 20 = 230 sats.
        let expected_sidechain_wealth = bitcoin::Amount::from_sat(230);
        anyhow::ensure!(
            sidechain_wealth == expected_sidechain_wealth,
            "Expected sidechain wealth ({}), but computed ({})",
            expected_sidechain_wealth,
            sidechain_wealth,
        );
        Ok(())
    }

    #[test]
    fn state_reopens_database() -> anyhow::Result<()> {
        let (_temp_dir, env, state) = fresh_state("state-reopen")?;
        drop(state);
        State::new(&env, Default::default(), true)?;
        Ok(())
    }
}
