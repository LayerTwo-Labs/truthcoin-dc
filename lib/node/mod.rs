use std::{
    borrow::BorrowMut,
    collections::{HashMap, HashSet},
    net::SocketAddr,
    path::PathBuf,
    sync::Arc,
};

use fallible_iterator::{FallibleIterator, IteratorExt};
use futures::Stream;
use sneed::{DbError, Env, EnvError, RoTxn, RwTxn, RwTxnError};
use tokio::sync::{Mutex, broadcast};
use tonic::transport::Channel;
use truthcoin_dc_types::{
    M6id, WithdrawalBundleStatus, state::WithdrawalBundleInfo,
};

use crate::{
    archive::{self, Archive},
    math::trading,
    mempool::{self, MemPool},
    net::{DialKnownPeersHandle, Net},
    state::{
        self, State,
        markets::{
            MarketId,
            block::{TradeApplyResult, TradeSimulation},
        },
    },
    types::{
        Accumulator, Address, AmountOverflowError, Authorized,
        AuthorizedTransaction, BlockHash, BlockIndexEvents, BmmResult, Body,
        Coinbase, FilledTransaction, Header, InPoint, MainchainSyncProgress,
        Network, NodeEvent, NonZeroBitcoinBlockHash, OutPoint, OutPointKey,
        Output, OutputContent, SpentOutput, Tip, Transaction, TxIn, Txid,
        WithdrawalBundle,
        authorization::{BatchVerificationContext, rand_core::CryptoRng},
        channel::ChannelId,
        net::{Peer, PeerAddress, ResolvedPeerAddress},
        proto::{self, mainchain},
        state::MarketUtxoChanges,
    },
    util::{ErrorChain, Watchable},
};

pub(crate) mod error;
pub use error::Error;
mod events;
use events::EventsTaskHandle;
mod mainchain_task;
use mainchain_task::MainchainTaskHandle;
mod net_task;
use net_task::NetTaskHandle;

/// Sum of the miner fees of the transactions
fn template_fee(
    transactions: &[Authorized<FilledTransaction>],
) -> Result<bitcoin::Amount, state::Error> {
    let mut fee = bitcoin::Amount::ZERO;
    for transaction in transactions {
        fee = fee
            .checked_add(crate::validation::miner_fee(
                &transaction.transaction,
            )?)
            .ok_or(AmountOverflowError)?;
    }
    Ok(fee)
}

pub type FilledTransactionWithPosition =
    (Authorized<FilledTransaction>, Option<TxIn>);

#[derive(Debug)]
pub struct Config {
    pub datadir: PathBuf,
    pub bind_addr: SocketAddr,
    pub magic_bytes_override: Option<crate::net::peer_message::MagicBytes>,
    pub network: Network,
    pub add_peers: HashSet<PeerAddress>,
    pub server_names: HashSet<String>,
    /// Blocks per voting period, for a test network
    pub decision_config_testing: Option<u32>,
    /// Credit the genesis votecoin to the genesis miner, for testing
    pub genesis_reputation_to_miner: bool,
}

/// A long-running task that stopped with an error
#[derive(Debug, thiserror::Error)]
#[error("{task} task error: {err}")]
pub struct TaskError {
    pub task: &'static str,
    /// Rendered error chain
    pub err: String,
}

impl TaskError {
    pub fn new<E>(task: &'static str, err: &E) -> Self
    where
        E: std::error::Error,
    {
        Self {
            task,
            err: format!("{:#}", crate::util::ErrorChain::new(err)),
        }
    }
}

/// Receives the error of any task that stops. The node makes no progress once
/// its net or mainchain task has ended, while its RPC server keeps answering,
/// so the owner of the process should exit on the first one.
pub type FatalErrorTx = futures::channel::mpsc::UnboundedSender<TaskError>;

/// Refuse a transaction whose non-standard decision claims, with those
/// already claimed and those pending in the mempool, would exceed a period's
/// cap
pub(crate) fn check_pending_nonstandard_cap<E>(
    state: &State,
    mempool: &MemPool,
    rotxn: &RoTxn,
    transaction: &Transaction,
) -> Result<(), E>
where
    E: From<mempool::Error> + From<state::Error>,
{
    use crate::{
        math::decisions::NONSTANDARD_SLOTS_PER_PERIOD_MAX,
        state::decisions::DecisionId,
    };

    let mut claims_per_period = std::collections::BTreeMap::new();
    for decision_id_bytes in MemPool::get_claimed_decision_ids(transaction) {
        if let Ok(decision_id) = DecisionId::from_bytes(decision_id_bytes)
            && !decision_id.is_standard()
        {
            *claims_per_period
                .entry(decision_id.period_index())
                .or_insert(0u64) += 1;
        }
    }
    for (period, claims) in claims_per_period {
        let claimed = state
            .decisions()
            .get_nonstandard_claimed_count_in_period(rotxn, period)?;
        let pending = mempool.pending_nonstandard_claims(rotxn, period)?;
        if claimed.saturating_add(pending).saturating_add(claims)
            > NONSTANDARD_SLOTS_PER_PERIOD_MAX
        {
            return Err(
                mempool::Error::NonstandardCapInMempool { period }.into()
            );
        }
    }
    Ok(())
}

/// Wrap a task that must run for the life of the node, reporting on
/// `fatal_error_tx` however it ends: an error, a panic, or returning at all.
/// A panic unwinds only the task, and a return leaves nothing running in its
/// place, so both would otherwise leave the node up with a frozen tip.
/// Aborting the spawned task, as dropping the node does, reports nothing.
pub fn supervise<Fut, E>(
    task: &'static str,
    fut: Fut,
    fatal_error_tx: FatalErrorTx,
) -> impl Future<Output = ()> + Send + 'static
where
    Fut: Future<Output = Result<(), E>> + Send + 'static,
    E: std::error::Error,
{
    use futures::FutureExt as _;
    async move {
        let err = match std::panic::AssertUnwindSafe(fut).catch_unwind().await {
            Ok(Ok(())) => TaskError {
                task,
                err: "exited unexpectedly".to_owned(),
            },
            Ok(Err(err)) => TaskError::new(task, &err),
            Err(panic) => {
                let msg = panic
                    .downcast_ref::<&str>()
                    .map(|msg| (*msg).to_owned())
                    .or_else(|| panic.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "non-string payload".to_owned());
                TaskError {
                    task,
                    err: format!("panicked: {msg}"),
                }
            }
        };
        tracing::error!("{err}");
        let _send_err: Result<(), _> = fatal_error_tx.unbounded_send(err);
    }
}

/// Handles for spawned tasks / task sets
#[derive(Clone)]
struct TaskHandles {
    _dial_known_peers: Arc<DialKnownPeersHandle>,
    events: EventsTaskHandle,
    mainchain: MainchainTaskHandle,
    net: NetTaskHandle,
}

#[derive(Clone)]
pub struct Node<MainchainTransport = Channel> {
    archive: Archive,
    batch_verification_ctxt: BatchVerificationContext,
    cusf_mainchain: mainchain::ValidatorClient<MainchainTransport>,
    cusf_mainchain_block_producer:
        Option<Arc<Mutex<mainchain::BlockProducerClient<MainchainTransport>>>>,
    env: sneed::Env<heed::WithoutTls>,
    mempool: MemPool,
    net: Net,
    state: State,
    task_handles: TaskHandles,
}

impl<MainchainTransport> Node<MainchainTransport>
where
    MainchainTransport: proto::Transport,
{
    pub fn new<R>(
        config: Config,
        cusf_mainchain: mainchain::ValidatorClient<MainchainTransport>,
        cusf_mainchain_block_producer: Option<
            mainchain::BlockProducerClient<MainchainTransport>,
        >,
        rng: &mut R,
        runtime: &tokio::runtime::Runtime,
        fatal_error_tx: FatalErrorTx,
    ) -> Result<Self, Error>
    where
        mainchain::ValidatorClient<MainchainTransport>: Clone,
        MainchainTransport: Send + 'static,
        <MainchainTransport as tonic::client::GrpcService<
            tonic::body::Body,
        >>::Future: Send,
        R: CryptoRng,
{
        let Config {
            datadir,
            bind_addr,
            magic_bytes_override,
            network,
            add_peers,
            server_names,
            decision_config_testing,
            genesis_reputation_to_miner,
        } = config;
        let env_path = datadir.join("data.mdb");
        // let _ = std::fs::remove_dir_all(&env_path);
        std::fs::create_dir_all(&env_path)?;
        let env = {
            use heed::EnvFlags;
            let mut env_open_opts =
                heed::EnvOpenOptions::new().read_txn_without_tls();
            env_open_opts
                .map_size(128 * 1024 * 1024 * 1024) // 128 GB
                .max_dbs(
                    Archive::NUM_DBS
                        + MemPool::NUM_DBS
                        + Net::NUM_DBS
                        + State::NUM_DBS,
                );
            // Apply LMDB "fast" flags consistent with our benchmark setup:
            // - WRITE_MAP lets us write directly into the memory map instead of
            //   copying into LMDB's page buffer, reducing syscall overhead for
            //   write-heavy workloads.
            // - MAP_ASYNC hands dirty-page flushing to the kernel so commits do
            //   not block waiting for msync, keeping latencies tight.
            // - NO_SYNC and NO_META_SYNC skip fsync calls for data and
            //   metadata; this trades durability for throughput, which is
            //   acceptable here because the state can be reconstructed from the
            //   canonical chain if a crash occurs.
            // - NO_READ_AHEAD disables kernel readahead that would otherwise
            //   touch cold pages we immediately overwrite, improving random
            //   access behaviour on SSDs used in testing.
            // - NO_TLS stops LMDB from relying on thread-local storage for
            //   reader slots so transactions can be moved across Tokio tasks.
            // WRITE_MAP/MAP_ASYNC/NO_READ_AHEAD are gated off on Windows:
            // LMDB's writable-mmap path returns ERROR_INVALID_HANDLE on commit
            // there.
            #[cfg(not(windows))]
            let fast_flags = EnvFlags::WRITE_MAP
                | EnvFlags::MAP_ASYNC
                | EnvFlags::NO_SYNC
                | EnvFlags::NO_META_SYNC
                | EnvFlags::NO_READ_AHEAD;
            #[cfg(windows)]
            let fast_flags = EnvFlags::NO_SYNC | EnvFlags::NO_META_SYNC;
            unsafe { env_open_opts.flags(fast_flags) };
            unsafe { Env::open(&env_open_opts, &env_path) }
                .map_err(EnvError::from)?
        };
        let state = State::new(
            &env,
            state::decisions::DecisionConfig::for_network(
                network,
                decision_config_testing,
            )?,
            genesis_reputation_to_miner,
        )?
        .with_deposit_maturity(network.deposit_maturity());
        let archive = Archive::new(&env)?;
        let mempool = MemPool::new(&env)?;
        let events_task_handle = EventsTaskHandle::new(
            env.clone(),
            state.clone(),
            mempool.clone(),
            fatal_error_tx.clone(),
        );
        let (mainchain_task_handle, mainchain_task_event_rx) =
            MainchainTaskHandle::new(
                env.clone(),
                archive.clone(),
                cusf_mainchain.clone(),
                fatal_error_tx.clone(),
            );
        let batch_verification_ctxt = BatchVerificationContext::new(rng);
        let (net, peer_info_rx, dial_known_peers_handle) = Net::new(
            runtime.handle(),
            &env,
            archive.clone(),
            batch_verification_ctxt,
            magic_bytes_override,
            network,
            mempool.clone(),
            state.clone(),
            bind_addr,
            add_peers,
            server_names,
        )?;
        let net_task_handle = NetTaskHandle::new(
            runtime,
            env.clone(),
            archive.clone(),
            mainchain_task_event_rx,
            mempool.clone(),
            net.clone(),
            peer_info_rx,
            rng,
            state.clone(),
            fatal_error_tx,
        );
        let task_handles = TaskHandles {
            _dial_known_peers: Arc::new(dial_known_peers_handle),
            events: events_task_handle,
            mainchain: mainchain_task_handle,
            net: net_task_handle,
        };
        let cusf_mainchain_block_producer = cusf_mainchain_block_producer
            .map(|block_producer| Arc::new(Mutex::new(block_producer)));
        Ok(Self {
            archive,
            batch_verification_ctxt,
            cusf_mainchain,
            cusf_mainchain_block_producer,
            env,
            mempool,
            net,
            state,
            task_handles,
        })
    }

    pub fn env(&self) -> &Env<heed::WithoutTls> {
        &self.env
    }

    pub fn archive(&self) -> &Archive {
        &self.archive
    }

    /// Borrow the CUSF mainchain client
    #[inline(always)]
    pub fn with_cusf_mainchain<F, Output>(&self, f: F) -> Output
    where
        F: FnOnce(&mainchain::ValidatorClient<MainchainTransport>) -> Output,
    {
        f(&self.cusf_mainchain)
    }

    pub fn dns_resolver(&self) -> &Arc<hickory_resolver::TokioResolver> {
        &self.net.dns_resolver
    }

    /// Invalidate a block.
    /// This will delete the header and body, and mark invalid, the specified
    /// block and any descendants.
    /// The node will re-org to a previous valid block in the active chain.
    pub fn invalidate_block(&self, block_hash: BlockHash) -> Result<(), Error> {
        let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
        let Some(header) = self.archive.try_get_header(&rwtxn, block_hash)?
        else {
            return Ok(());
        };
        // check if the specified block is in the active chain
        let tip = self.state.try_get_tip(&rwtxn)?;
        let in_active_chain = if let Some(tip) = tip {
            self.archive.is_descendant(&rwtxn, block_hash, tip)?
        } else {
            false
        };
        // re-org if necessary
        if in_active_chain {
            while self.state.try_get_tip(&rwtxn)? != header.prev_side_hash {
                net_task::disconnect_tip_(
                    &mut rwtxn,
                    &self.archive,
                    &self.mempool,
                    &self.state,
                )?;
            }
        }
        // invalidate within archive
        let () = self.archive.invalidate_block(&mut rwtxn, block_hash)?;
        rwtxn.commit().map_err(RwTxnError::from)?;
        Ok(())
    }

    pub fn try_get_height(&self) -> Result<Option<u32>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        Ok(self.state.try_get_height(&rotxn)?)
    }

    pub fn try_get_best_hash(&self) -> Result<Option<BlockHash>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        Ok(self.state.try_get_tip(&rotxn)?)
    }

    /// Regenerate proofs and submit transaction
    pub fn submit_transaction<Tx>(
        &self,
        mut transaction: Tx,
    ) -> Result<(), Error>
    where
        Tx: BorrowMut<AuthorizedTransaction>,
    {
        {
            let mut rotxn = self.env.write_txn().map_err(EnvError::from)?;
            let unconfirmed = self.mempool.unconfirmed_outputs(
                &rotxn,
                &transaction.borrow().transaction,
            )?;
            self.state.regenerate_proof(
                &rotxn,
                &unconfirmed,
                &mut transaction.borrow_mut().transaction,
            )?;
            let main_tip = self
                .archive
                .side_tips()
                .get_mainchain_tip(&rotxn)
                .map_err(archive::Error::from)?;
            let main_tip_height = self
                .archive
                .get_main_height(&rotxn, main_tip.block_hash())?;
            self.state.validate_transaction(
                &rotxn,
                &self.batch_verification_ctxt,
                &unconfirmed,
                main_tip_height,
                transaction.borrow(),
                &self.archive,
            )?;
            check_pending_nonstandard_cap::<Error>(
                &self.state,
                &self.mempool,
                &rotxn,
                &transaction.borrow().transaction,
            )?;
            self.mempool.put(&mut rotxn, transaction.borrow())?;
            let () = self.update_mempool_market(
                &mut rotxn,
                &transaction.borrow().transaction,
            )?;
            rotxn.commit().map_err(RwTxnError::from)?;
        }
        self.net.push_tx(Default::default(), transaction.borrow());
        Ok(())
    }

    pub fn submit_offer(
        &self,
        offer: &crate::types::SignedOffer,
    ) -> Result<(), Error> {
        let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
        let _: bool =
            self.mempool.offers.admit(&mut rwtxn, &self.state, offer)?;
        rwtxn.commit().map_err(RwTxnError::from)?;
        self.net.push_offer(Default::default(), offer);
        Ok(())
    }

    pub fn get_offers(&self) -> Result<Vec<crate::types::SignedOffer>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        Ok(self.mempool.offers.all(&rotxn)?)
    }

    pub fn get_offer(
        &self,
        offer_id: &crate::types::OfferId,
    ) -> Result<Option<crate::types::SignedOffer>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        Ok(self.mempool.offers.get(&rotxn, offer_id)?)
    }

    pub fn get_all_utxos(&self) -> Result<HashMap<OutPoint, Output>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        self.state
            .get_utxos(&rotxn)
            .map_err(|err| DbError::from(err).into())
    }

    pub fn get_latest_failed_withdrawal_bundle_height(
        &self,
    ) -> Result<Option<u32>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let res = self
            .state
            .get_latest_failed_withdrawal_bundle(&rotxn)
            .map_err(DbError::from)?
            .map(|(height, _)| height);
        Ok(res)
    }

    pub fn get_unconfirmed_spent_utxos<'a, OutPoints>(
        &self,
        outpoints: OutPoints,
    ) -> Result<Vec<(OutPoint, InPoint)>, Error>
    where
        OutPoints: IntoIterator<Item = &'a OutPoint>,
    {
        let rotxn = self.env.read_txn()?;
        let mut spent = vec![];
        for outpoint in outpoints {
            let Some(txid) = self
                .mempool
                .spent_utxos
                .try_get(&rotxn, outpoint)
                .map_err(mempool::Error::from)?
            else {
                continue;
            };
            let tx = self
                .mempool
                .transactions
                .try_get(&rotxn, &txid)
                .map_err(mempool::Error::from)?
                .ok_or(mempool::Error::MissingTransaction(txid))?;
            if let Some(vin) = tx
                .transaction
                .inputs
                .iter()
                .position(|(spent_outpoint, _)| spent_outpoint == outpoint)
            {
                let inpoint = InPoint::Regular {
                    txid,
                    vin: vin as u32,
                };
                spent.push((*outpoint, inpoint));
            }
        }
        Ok(spent)
    }

    pub fn get_unconfirmed_utxos_by_addresses(
        &self,
        addresses: &HashSet<Address>,
    ) -> Result<HashMap<OutPoint, Output>, Error> {
        let rotxn = self.env.read_txn()?;
        let mut res = HashMap::new();
        let () = addresses.iter().try_for_each(|addr| {
            let utxos = self.mempool.get_unconfirmed_utxos(&rotxn, addr)?;
            res.extend(utxos);
            Result::<(), Error>::Ok(())
        })?;
        Ok(res)
    }

    pub fn get_spent_utxos(
        &self,
        outpoints: &[OutPoint],
    ) -> Result<Vec<(OutPoint, SpentOutput)>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let mut spent = vec![];
        for outpoint in outpoints {
            let key = OutPointKey::from(outpoint);
            if let Some(output) = self
                .state
                .stxos
                .try_get(&rotxn, &key)
                .map_err(DbError::from)?
            {
                spent.push((*outpoint, output));
            }
        }
        Ok(spent)
    }

    /// What the mempool means for a wallet: the unconfirmed outputs the
    /// wallet made on its own, and the confirmed outputs from `confirmed` that
    /// a mempool transaction already spends.
    pub fn get_mempool_view(
        &self,
        addresses: &HashSet<Address>,
        confirmed: &HashSet<OutPoint>,
    ) -> Result<(HashMap<OutPoint, Output>, HashSet<OutPoint>), Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let unconfirmed = self
            .mempool
            .own_unconfirmed_utxos(&rotxn, addresses, confirmed)?;
        let mut spent = HashSet::new();
        for outpoint in confirmed {
            if self.mempool.spender(&rotxn, outpoint)?.is_some() {
                spent.insert(*outpoint);
            }
        }
        Ok((unconfirmed, spent))
    }

    pub fn get_stxos_by_addresses(
        &self,
        addresses: &HashSet<Address>,
    ) -> Result<HashMap<OutPoint, SpentOutput>, Error> {
        let rotxn = self.env.read_txn()?;
        let stxos = self
            .state
            .get_stxos_by_addresses(&rotxn, addresses)
            .map_err(DbError::from)?;
        Ok(stxos)
    }

    pub fn get_utxos_by_addresses(
        &self,
        addresses: &HashSet<Address>,
    ) -> Result<HashMap<OutPoint, Output>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let utxos = self
            .state
            .get_utxos_by_addresses(&rotxn, addresses)
            .map_err(DbError::from)?;
        Ok(utxos)
    }

    pub fn try_get_tip(&self) -> Result<Option<BlockHash>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let tip = self.state.try_get_tip(&rotxn)?;
        Ok(tip)
    }

    pub fn deposit_maturity(&self) -> u32 {
        self.state.deposit_maturity()
    }

    pub fn try_get_mainchain_tip_height(&self) -> Result<Option<u32>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let mainchain_tip = self
            .archive
            .side_tips()
            .get_mainchain_tip(&rotxn)
            .map_err(archive::Error::from)?;
        let height = mainchain_tip.tip_info.map(|info| info.height);
        Ok(height)
    }

    pub fn get_tip_accumulator(&self) -> Result<Accumulator, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        Ok(self.state.get_accumulator(&rotxn)?)
    }

    pub fn regenerate_proof(&self, tx: &mut Transaction) -> Result<(), Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let unconfirmed = self.mempool.unconfirmed_outputs(&rotxn, tx)?;
        let () = self.state.regenerate_proof(&rotxn, &unconfirmed, tx)?;
        Ok(())
    }

    pub fn try_get_accumulator(
        &self,
        block_hash: BlockHash,
    ) -> Result<Option<Accumulator>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        Ok(self.archive.try_get_accumulator(&rotxn, block_hash)?)
    }

    pub fn get_accumulator(
        &self,
        block_hash: BlockHash,
    ) -> Result<Accumulator, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        Ok(self.archive.get_accumulator(&rotxn, block_hash)?)
    }

    pub fn try_get_header(
        &self,
        block_hash: BlockHash,
    ) -> Result<Option<Header>, Error> {
        let txn = self.env.read_txn().map_err(EnvError::from)?;
        Ok(self.archive.try_get_header(&txn, block_hash)?)
    }

    pub fn get_header(&self, block_hash: BlockHash) -> Result<Header, Error> {
        let txn = self.env.read_txn().map_err(EnvError::from)?;
        Ok(self.archive.get_header(&txn, block_hash)?)
    }

    fn try_get_block_hash_in(
        &self,
        rotxn: &RoTxn,
        height: u32,
    ) -> Result<Option<BlockHash>, Error> {
        let Some(tip) = self.state.try_get_tip(rotxn)? else {
            return Ok(None);
        };
        let Some(tip_height) = self.state.try_get_height(rotxn)? else {
            return Ok(None);
        };
        if tip_height >= height {
            self.archive
                .ancestors(rotxn, tip)
                .nth((tip_height - height) as usize)
                .map_err(Error::from)
        } else {
            Ok(None)
        }
    }

    /// Get the block hash at the specified height in the active chain,
    /// if it exists
    pub fn try_get_block_hash(
        &self,
        height: u32,
    ) -> Result<Option<BlockHash>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        self.try_get_block_hash_in(&rotxn, height)
    }

    /// Height of a block in the active chain
    fn get_active_height(
        &self,
        rotxn: &RoTxn,
        block_hash: BlockHash,
    ) -> Result<u32, Error> {
        let height = self.archive.get_height(rotxn, block_hash)?;
        // State keys its block records by height, so a block off the active
        // chain would read the records of another block.
        if self.try_get_block_hash_in(rotxn, height)? != Some(block_hash) {
            return Err(Error::NotInActiveChain { block_hash });
        }
        Ok(height)
    }

    /// Get the market outputs that a block created and removed outside its
    /// body
    pub fn get_market_utxos(
        &self,
        block_hash: BlockHash,
    ) -> Result<MarketUtxoChanges, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let height = self.get_active_height(&rotxn, block_hash)?;
        Ok(self.state.get_market_utxos(&rotxn, height)?)
    }

    /// Get the body indices of the trades that a block skipped, in ascending
    /// order
    pub fn get_skipped_tx_indices(
        &self,
        block_hash: BlockHash,
    ) -> Result<Vec<u32>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let height = self.get_active_height(&rotxn, block_hash)?;
        Ok(self.state.get_skipped_tx_indices(&rotxn, height)?)
    }

    /// Get the body of a block in the active chain, with the coin movements
    /// that the block applied outside its body
    pub fn get_block_index(
        &self,
        block_hash: BlockHash,
    ) -> Result<(Body, BlockIndexEvents), Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let height = self.archive.get_height(&rotxn, block_hash)?;
        // The events are keyed by height, so a block off the active chain
        // would read the events of another block.
        if self.try_get_block_hash_in(&rotxn, height)? != Some(block_hash) {
            return Err(Error::NotInActiveChain { block_hash });
        }
        let body = self.archive.get_body(&rotxn, block_hash)?;
        let events = self.state.get_block_index_events(&rotxn, height)?;
        Ok((body, events))
    }

    pub fn try_get_body(
        &self,
        block_hash: BlockHash,
    ) -> Result<Option<Body>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        Ok(self.archive.try_get_body(&rotxn, block_hash)?)
    }

    pub fn get_body(&self, block_hash: BlockHash) -> Result<Body, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        Ok(self.archive.get_body(&rotxn, block_hash)?)
    }

    pub fn get_best_main_verification(
        &self,
        hash: BlockHash,
    ) -> Result<bitcoin::BlockHash, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let hash = self.archive.get_best_main_verification(&rotxn, hash)?;
        Ok(hash.get())
    }

    pub fn get_bmm_inclusions(
        &self,
        block_hash: BlockHash,
    ) -> Result<Vec<bitcoin::BlockHash>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let bmm_inclusions = self
            .archive
            .get_bmm_results(&rotxn, block_hash)?
            .into_iter()
            .filter_map(|(block_hash, bmm_res)| match bmm_res {
                BmmResult::Verified => Some(block_hash.get()),
                BmmResult::Failed => None,
            })
            .collect();
        Ok(bmm_inclusions)
    }

    pub fn get_all_transactions(
        &self,
    ) -> Result<Vec<AuthorizedTransaction>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let transactions = self.mempool.take_all(&rotxn)?;
        Ok(transactions)
    }

    /// Get total sidechain wealth in Bitcoin
    pub fn get_sidechain_wealth(&self) -> Result<bitcoin::Amount, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        Ok(self.state.sidechain_wealth(&rotxn)?)
    }

    pub fn get_transactions(
        &self,
        number: usize,
    ) -> Result<(Vec<Authorized<FilledTransaction>>, bitcoin::Amount), Error>
    {
        let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
        // Take ballot reveals first, then non-trade txs, a parent before its
        // child, then trade txs in insertion order. Order the whole mempool,
        // so a reveal is never cut before it moves to the front.
        let transactions = self.mempool.topological(&rwtxn, None)?;
        let (reveals, transactions): (Vec<_>, Vec<_>) =
            transactions.into_iter().partition(|tx| {
                tx.transaction
                    .data
                    .as_ref()
                    .is_some_and(crate::types::TxData::is_reveal_ballot)
            });
        let trade_txs = self.mempool.take_trades_ordered(&rwtxn)?;
        let trade_txids: HashSet<_> =
            trade_txs.iter().map(|tx| tx.transaction.txid()).collect();
        let transactions: Vec<_> = reveals
            .into_iter()
            .chain(
                transactions
                    .into_iter()
                    .filter(|tx| !trade_txids.contains(&tx.transaction.txid())),
            )
            .chain(trade_txs)
            .take(number)
            .collect();
        let next_height =
            self.state.try_get_height(&rwtxn)?.map_or(0, |h| h + 1);
        let sigops_limit = State::body_sigops_limit(next_height);
        let mut sigops = 0;
        let size_limit = State::body_size_limit(next_height) as u64;
        // The block template uses at most one value output and no memo.
        let mut body_size = State::body_size(&Body::new(
            Vec::new(),
            Coinbase {
                memo: Vec::new(),
                outputs: vec![Output {
                    address: Address::ALL_ZEROS,
                    content: OutputContent::Value(bitcoin::Amount::ZERO),
                }]
                .into(),
            },
        ))?;
        let mut returned_transactions = vec![];
        let mut spent_utxos = HashSet::new();
        let mut selected_votes = HashSet::new();
        let mut sealing_voters = HashSet::new();
        let mut selected_channels = HashSet::new();
        let mut transfer_parties = HashSet::new();
        let mut trades = TradeSimulation::default();
        let mut reputation = HashMap::new();
        // Outputs the transactions already taken for this block make.
        let mut block_outputs = HashMap::<OutPoint, Output>::new();
        let main_tip_height = {
            let main_tip = self
                .archive
                .side_tips()
                .get_mainchain_tip(&rwtxn)
                .map_err(archive::Error::from)?;
            self.archive
                .get_main_height(&rwtxn, main_tip.block_hash())?
        };
        for transaction in transactions {
            let transaction_sigops = transaction.authorizations.len()
                + usize::from(transaction.actor_proof.is_some())
                + transaction
                    .transaction
                    .data
                    .as_ref()
                    .map_or(0, crate::types::TxData::channel_sigops);
            if sigops + transaction_sigops > sigops_limit {
                continue;
            }
            // The body has one authorization vector for all transactions.
            let transaction_size =
                State::body_size_of_transaction(&transaction)?;
            if body_size + transaction_size > size_limit {
                continue;
            }
            let ballot_key =
                crate::validation::vote::ballot_key(&transaction.transaction);
            if ballot_key.is_some_and(|key| selected_votes.contains(&key)) {
                continue;
            }
            let channel_id = transaction.transaction.channel_id();
            if channel_id.is_some_and(|id| selected_channels.contains(&id)) {
                continue;
            }
            let sealing_voter = match ballot_key {
                Some((_, voter, false)) => Some(voter),
                Some((_, _, true)) | None => None,
            };
            let reputation_move = transaction
                .transaction
                .data
                .as_ref()
                .and_then(crate::types::TxData::reputation_move);
            let transfer =
                reputation_move.map(|(sender, dest, _)| [sender, dest]);
            if sealing_voter
                .is_some_and(|voter| transfer_parties.contains(&voter))
                || transfer.is_some_and(|parties| {
                    parties.iter().any(|party| sealing_voters.contains(party))
                })
            {
                continue;
            }
            let inputs: HashSet<_> =
                transaction.transaction.inputs.iter().copied().collect();
            if !spent_utxos.is_disjoint(&inputs) {
                // UTXO double spent
                self.mempool
                    .delete(&mut rwtxn, transaction.transaction.txid())?;
                continue;
            }
            // A child whose parent this block does not carry waits for a
            // later block
            if !self
                .mempool
                .unconfirmed_outputs(&rwtxn, &transaction.transaction)?
                .keys()
                .all(|outpoint| block_outputs.contains_key(outpoint))
            {
                continue;
            }
            if self
                .state
                .validate_transaction(
                    &rwtxn,
                    &self.batch_verification_ctxt,
                    &block_outputs,
                    main_tip_height,
                    &transaction,
                    &self.archive,
                )
                .is_err()
            {
                self.mempool
                    .delete(&mut rwtxn, transaction.transaction.txid())?;
                continue;
            }
            let filled_transaction = self.state.fill_authorized_transaction(
                &rwtxn,
                &block_outputs,
                transaction,
            )?;
            let trade_result = match trades.apply(
                &self.state,
                &self.archive,
                &rwtxn,
                &filled_transaction.transaction,
            ) {
                Ok(result) => result,
                // Invalid candidates leave pending trade state unchanged.
                Err(state::Error::InvalidTransaction { reason }) => {
                    TradeApplyResult::Skipped { reason }
                }
                Err(err) => return Err(err.into()),
            };
            match trade_result {
                TradeApplyResult::Applied => (),
                TradeApplyResult::Skipped { reason } => {
                    tracing::debug!(
                        txid = %filled_transaction.transaction.txid(),
                        %reason,
                        "Skip trade for this block"
                    );
                    continue;
                }
            }
            if let Some((sender, dest, amount)) = reputation_move {
                let sender_rep = match reputation.get(&sender) {
                    Some(&value) => value,
                    None => self
                        .state
                        .reputation()
                        .get_reputation(&rwtxn, &sender)?,
                };
                let receiver_rep = match reputation.get(&dest) {
                    Some(&value) => value,
                    None => {
                        self.state.reputation().get_reputation(&rwtxn, &dest)?
                    }
                };
                let Ok((sender_after, receiver_after)) =
                    crate::validation::VoteValidator::balances_after_transfer(
                        sender_rep,
                        receiver_rep,
                        amount,
                    )
                else {
                    continue;
                };
                reputation.insert(sender, sender_after);
                reputation.insert(dest, receiver_after);
            }
            block_outputs.extend(
                filled_transaction
                    .transaction
                    .transaction
                    .outputs_by_outpoint(),
            );
            spent_utxos.extend(
                filled_transaction
                    .transaction
                    .transaction
                    .inputs
                    .iter()
                    .cloned(),
            );
            selected_votes.extend(ballot_key);
            selected_channels.extend(channel_id);
            sealing_voters.extend(sealing_voter);
            transfer_parties.extend(transfer.into_iter().flatten());
            returned_transactions.push(filled_transaction);
            sigops += transaction_sigops;
            body_size += transaction_size;
        }
        rwtxn.commit().map_err(RwTxnError::from)?;
        let (returned_transactions, dropped_txids) =
            self.drop_unconnectable_transactions(returned_transactions)?;
        if !dropped_txids.is_empty() {
            let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
            for txid in dropped_txids {
                self.mempool.delete(&mut rwtxn, txid)?;
            }
            rwtxn.commit().map_err(RwTxnError::from)?;
        }
        let fee = template_fee(&returned_transactions)?;
        Ok((returned_transactions, fee))
    }

    /// Remove each transaction that block connect rejects after the
    /// transactions before it. Also remove each transaction that spends an
    /// output of a removed transaction. Returns the kept transactions and
    /// the txids of the removed ones.
    fn drop_unconnectable_transactions(
        &self,
        mut transactions: Vec<Authorized<FilledTransaction>>,
    ) -> Result<(Vec<Authorized<FilledTransaction>>, Vec<Txid>), Error> {
        // The first `connects` transactions connect as one block.
        let mut connects = 0;
        let mut empty_connects = false;
        let mut all_dropped = Vec::new();
        loop {
            let Err(err) = self.connect_template(&transactions)? else {
                return Ok((transactions, all_dropped));
            };
            if !empty_connects {
                if let Err(err) = self.connect_template(&[])? {
                    return Err(err.into());
                }
                empty_connects = true;
            }
            let mut rejects = transactions.len();
            let mut reject_err = err;
            while rejects - connects > 1 {
                let middle = connects + (rejects - connects) / 2;
                match self.connect_template(&transactions[..middle])? {
                    Ok(()) => connects = middle,
                    Err(err) => {
                        rejects = middle;
                        reject_err = err;
                    }
                }
            }
            let dropped = transactions.remove(connects);
            tracing::debug!(
                txid = %dropped.transaction.txid(),
                err = %reject_err,
                "Drop transaction that does not connect in this block"
            );
            let mut dropped_txids = HashSet::from([dropped.transaction.txid()]);
            transactions.retain(|transaction| {
                let spends_dropped =
                    transaction.transaction.transaction.inputs.iter().any(
                        |(outpoint, _)| {
                            matches!(outpoint, OutPoint::Regular { txid, .. }
                                if dropped_txids.contains(txid))
                        },
                    );
                if spends_dropped {
                    dropped_txids.insert(transaction.transaction.txid());
                }
                !spends_dropped
            });
            all_dropped.extend(dropped_txids);
        }
    }

    /// Connect the transactions as the next block in a write txn, then abort
    /// the txn. The inner error is the reason that block connect rejects the
    /// transactions.
    fn connect_template(
        &self,
        transactions: &[Authorized<FilledTransaction>],
    ) -> Result<Result<(), state::Error>, Error> {
        let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
        let res = self.connect_template_in(&mut rwtxn, transactions);
        rwtxn.abort();
        match res {
            Ok(()) => Ok(Ok(())),
            Err(
                err @ (state::Error::Db(_)
                | state::Error::Archive(_)
                | state::Error::BorshSerialize(_)
                | state::Error::IncompatibleVersion { .. }),
            ) => Err(err.into()),
            Err(err) => Ok(Err(err)),
        }
    }

    fn connect_template_in(
        &self,
        rwtxn: &mut RwTxn,
        transactions: &[Authorized<FilledTransaction>],
    ) -> Result<(), state::Error> {
        let fee = template_fee(transactions)?;
        let coinbase = Coinbase {
            memo: Vec::new(),
            outputs: if fee == bitcoin::Amount::ZERO {
                Vec::new()
            } else {
                vec![Output {
                    address: Address::ALL_ZEROS,
                    content: OutputContent::Value(fee),
                }]
            }
            .into(),
        };
        let mainchain_tip =
            self.archive.side_tips().get_mainchain_tip(rwtxn)?;
        let main_tip_hash = mainchain_tip.block_hash();
        let main_tip_height =
            self.archive.get_main_height(rwtxn, main_tip_hash)?;
        // A block connects the 2WPD of its mainchain parent before its
        // transactions, so the proofs follow the accumulator after the 2WPD.
        let pre_roots = self.state.get_accumulator(rwtxn)?.get_roots();
        let two_way_peg_data =
            self.pending_two_way_peg_data(rwtxn, main_tip_hash)?;
        let () = self
            .state
            .connect_two_way_peg_data(rwtxn, &two_way_peg_data)?;
        let mut transactions = transactions.to_vec();
        if self.state.get_accumulator(rwtxn)?.get_roots() != pre_roots {
            let mut body_outputs = HashMap::new();
            for tx in &mut transactions {
                let transaction = &mut tx.transaction.transaction;
                let () = self.state.regenerate_proof(
                    rwtxn,
                    &body_outputs,
                    transaction,
                )?;
                body_outputs.extend(transaction.outputs_by_outpoint());
            }
        }
        let body = Body::new(
            transactions.iter().cloned().map(Into::into).collect(),
            coinbase,
        );
        let mut header = Header {
            merkle_root: Body::compute_merkle_root(
                &body.coinbase,
                &transactions,
                &body.authorizations,
                &body.actor_proofs,
            )?,
            prev_side_hash: self.state.try_get_tip(rwtxn)?,
            prev_main_hash: main_tip_hash,
            roots: Vec::new(),
        };
        let coinbase_txid = header.compute_coinbase_txid();
        let mut accumulator = self.state.get_accumulator(rwtxn)?;
        let () = Body::modify_memforest(
            coinbase_txid,
            body.coinbase.outputs.as_slice(),
            &transactions,
            &mut accumulator.0,
        )?;
        let filled_transactions: Vec<FilledTransaction> = transactions
            .iter()
            .map(|tx| tx.transaction.clone())
            .collect();
        let next_height = self
            .state
            .try_get_height(rwtxn)?
            .map_or(0, |height| height + 1);
        let construction_diff =
            self.state.simulate_withdrawal_bundle_construction(
                rwtxn,
                next_height,
                &filled_transactions,
                &body.coinbase,
                coinbase_txid,
            )?;
        let () = accumulator.apply_diff(construction_diff)?;
        header.roots = accumulator.get_roots();
        // The template builds on the mainchain tip. Without one, as before the
        // first block, fall back to the stored mainchain timestamp.
        let mainchain_timestamp = match mainchain_tip.tip_info {
            Some(tip) => tip.timestamp,
            None => self.state.try_get_mainchain_timestamp(rwtxn)?.unwrap_or(0),
        };
        self.state.apply_block(
            rwtxn,
            &self.batch_verification_ctxt,
            &header,
            main_tip_height,
            &body,
            &self.archive,
            mainchain_timestamp,
        )
    }

    /// Get a transaction if it exists in the active chain or mempool.
    /// Returns the transaction and the block it was included in, if it exists
    /// in the active chain.
    pub fn try_get_transaction(
        &self,
        txid: Txid,
    ) -> Result<Option<(Transaction, Option<BlockHash>)>, Error> {
        let rotxn = self.env.read_txn()?;
        let tip = self.state.try_get_tip(&rotxn)?;
        if let Some(tip) = tip
            && let Some((block_hash, txin)) = self
                .archive
                .get_tx_inclusions(&rotxn, txid)?
                .into_iter()
                .map(Ok)
                .transpose_into_fallible()
                .find(|(block_hash, _idx)| {
                    self.archive.is_descendant(&rotxn, *block_hash, tip)
                })?
        {
            let body = self.archive.get_body(&rotxn, block_hash)?;
            let tx = body.transactions.into_iter().nth(txin as usize).unwrap();
            Ok(Some((tx, Some(block_hash))))
        } else if let Some(auth_tx) = self
            .mempool
            .transactions
            .try_get(&rotxn, &txid)
            .map_err(mempool::Error::from)?
        {
            Ok(Some((auth_tx.transaction, None)))
        } else {
            Ok(None)
        }
    }

    pub fn try_get_withdrawal_bundle(
        &self,
        m6id: &M6id,
    ) -> Result<Option<(WithdrawalBundleInfo, WithdrawalBundleStatus)>, Error>
    {
        let rotxn = self.env.read_txn()?;
        let res = self
            .state
            .try_get_withdrawal_bundle(&rotxn, m6id)
            .map_err(state::Error::from)?;
        Ok(res)
    }

    pub fn try_get_filled_transaction(
        &self,
        txid: Txid,
    ) -> Result<Option<FilledTransactionWithPosition>, Error> {
        let rotxn = self.env.read_txn()?;
        let tip = self.state.try_get_tip(&rotxn)?;
        let inclusions = self.archive.get_tx_inclusions(&rotxn, txid)?;
        if let Some((block_hash, idx)) = inclusions
            .into_iter()
            .map(Ok)
            .transpose_into_fallible()
            .find(|(block_hash, _)| {
                if let Some(tip) = tip {
                    self.archive.is_descendant(&rotxn, *block_hash, tip)
                } else {
                    Ok(true)
                }
            })?
        {
            let body = self.archive.get_body(&rotxn, block_hash)?;
            let auth_txs = body.authorized_transactions();
            let auth_tx =
                auth_txs.into_iter().nth(idx as usize).ok_or_else(|| {
                    Error::State(Box::new(state::Error::InvalidTransaction {
                        reason: format!(
                            "tx index {idx} out of bounds in \
                                 block {block_hash}"
                        ),
                    }))
                })?;
            let filled_tx = self
                .state
                .fill_transaction_from_stxos(&rotxn, auth_tx.transaction)?;
            let auth_tx = Authorized {
                transaction: filled_tx,
                authorizations: auth_tx.authorizations,
                actor_proof: auth_tx.actor_proof,
            };
            let txin = TxIn { block_hash, idx };
            let res = (auth_tx, Some(txin));
            return Ok(Some(res));
        }
        if let Some(auth_tx) = self
            .mempool
            .transactions
            .try_get(&rotxn, &txid)
            .map_err(mempool::Error::from)?
        {
            let unconfirmed = self
                .mempool
                .unconfirmed_outputs(&rotxn, &auth_tx.transaction)?;
            match self.state.fill_authorized_transaction(
                &rotxn,
                &unconfirmed,
                auth_tx,
            ) {
                Ok(filled_tx) => {
                    let res = (filled_tx, None);
                    Ok(Some(res))
                }
                Err(state::Error::NoUtxo { .. }) => Ok(None),
                Err(err) => Err(err.into()),
            }
        } else {
            Ok(None)
        }
    }

    pub fn try_get_pending_withdrawal_bundle(
        &self,
    ) -> Result<Option<WithdrawalBundle>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let bundle = self
            .state
            .try_get_pending_withdrawal_bundle(&rotxn)?
            .map(|(bundle, _)| bundle);
        Ok(bundle)
    }

    /// Compute the 2WPD events that a block with the given
    /// `prev_main_hash` built on the current tip would connect:
    /// mainchain events in blocks after the tip's `prev_main_hash`, up
    /// to and including `prev_main_hash`.
    pub fn get_pending_two_way_peg_data(
        &self,
        prev_main_hash: bitcoin::BlockHash,
    ) -> Result<mainchain::TwoWayPegData, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        Ok(self.pending_two_way_peg_data(&rotxn, prev_main_hash)?)
    }

    fn pending_two_way_peg_data(
        &self,
        rotxn: &RoTxn,
        prev_main_hash: bitcoin::BlockHash,
    ) -> Result<mainchain::TwoWayPegData, state::Error> {
        let tip_prev_main_hash = self
            .state
            .try_get_tip(rotxn)?
            .map(|tip| self.archive.get_header(rotxn, tip))
            .transpose()?
            .map(|header| header.prev_main_hash);
        let block_infos: Vec<_> = self
            .archive
            .main_ancestors(rotxn, prev_main_hash)
            .take_while(|ancestor| Ok(Some(*ancestor) != tip_prev_main_hash))
            .filter_map(|ancestor| {
                let block_info =
                    self.archive.get_main_block_info(rotxn, &ancestor)?;
                if block_info.events.is_empty() {
                    Ok(None)
                } else {
                    let height =
                        self.archive.get_main_height(rotxn, ancestor)?;
                    let block_info = mainchain::two_way_peg_data::BlockInfo {
                        height,
                        inner: block_info,
                    };
                    Ok(Some((ancestor, block_info)))
                }
            })
            .collect()?;
        Ok(mainchain::TwoWayPegData {
            block_info: block_infos.into_iter().rev().collect(),
        })
    }

    pub fn remove_from_mempool(&self, txid: Txid) -> Result<(), Error> {
        let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
        let () = self.mempool.delete(&mut rwtxn, txid)?;
        rwtxn.commit().map_err(RwTxnError::from)?;
        Ok(())
    }

    pub fn connect_peer(&self, addr: ResolvedPeerAddress) -> Result<(), Error> {
        let peer_addr = addr.as_peer_address().to_owned();
        let () =
            self.net
                .connect_peer(self.env.clone(), addr)
                .map_err(|err| crate::net::Error::ConnectPeer {
                    peer_addr,
                    source: err,
                })?;
        Ok(())
    }

    pub fn forget_peer(&self, addr: &PeerAddress) -> Result<bool, Error> {
        let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
        let res = self.net.forget_peer(&mut rwtxn, addr)?;
        rwtxn.commit().map_err(RwTxnError::from)?;
        Ok(res)
    }

    pub fn get_active_peers(&self) -> Vec<Peer> {
        self.net.get_active_peers()
    }

    /// Get the progress of the startup sync with the mainchain
    pub fn mainchain_sync_progress(&self) -> MainchainSyncProgress {
        self.task_handles.mainchain.sync_progress()
    }

    pub async fn request_mainchain_ancestor_infos(
        &self,
        block_hash: NonZeroBitcoinBlockHash,
    ) -> Result<bool, Error> {
        let mainchain_task::Response::AncestorInfos(res): mainchain_task::Response = self
            .task_handles
            .mainchain
            .request_oneshot(mainchain_task::Request::AncestorInfos(
                block_hash,
            ))
            .map_err(|_| Error::SendMainchainTaskRequest)?
            .await
            .map_err(|_| Error::ReceiveMainchainTaskResponse)?;
        res.map_err(Error::MainchainAncestors)
    }

    /// Attempt to submit a block.
    /// Returns `Ok(true)` if the block was accepted successfully as the new tip.
    /// Returns `Ok(false)` if the block could not be submitted for some reason,
    /// or was rejected as the new tip.
    pub async fn submit_block(
        &self,
        main_block_hash: bitcoin::BlockHash,
        header: &Header,
        body: &Body,
    ) -> Result<bool, Error> {
        let block_hash = header.hash();
        let Some(main_block_hash) =
            NonZeroBitcoinBlockHash::new(main_block_hash)
        else {
            tracing::error!(
                %block_hash,
                "Rejecting block {block_hash} due to all-zero mainchain block hash",
            );
            return Ok(false);
        };
        // Store the header, if ancestors exist
        if let Some(parent) = header.prev_side_hash
            && self.try_get_header(parent)?.is_none()
        {
            tracing::error!(%block_hash,
                "Rejecting block {block_hash} due to missing ancestor headers",
            );
            return Ok(false);
        }
        // Request mainchain header/infos if they do not exist
        let mainchain_task::Response::AncestorInfos(res): mainchain_task::Response = self
            .task_handles
            .mainchain
            .request_oneshot(mainchain_task::Request::AncestorInfos(
                main_block_hash,
            ))
            .map_err(|_| Error::SendMainchainTaskRequest)?
            .await
            .map_err(|_| Error::ReceiveMainchainTaskResponse)?;
        if !res.map_err(Error::MainchainAncestors)? {
            return Ok(false);
        };
        // Write header
        tracing::trace!("Storing header: {block_hash}");
        {
            let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
            let () = self.archive.put_header(&mut rwtxn, header)?;
            rwtxn.commit().map_err(RwTxnError::from)?;
        }
        tracing::trace!("Stored header: {block_hash}");
        // Check BMM
        {
            let rotxn = self.env.read_txn().map_err(EnvError::from)?;
            match self.archive.get_bmm_result(
                &rotxn,
                block_hash,
                main_block_hash,
            )? {
                BmmResult::Verified => (),
                BmmResult::Failed => {
                    tracing::error!(%block_hash,
                        "Rejecting block {block_hash} due to failing BMM verification",
                    );
                    return Ok(false);
                }
            }
        }
        // Check that ancestor bodies exist, and store body
        {
            let rotxn = self.env.read_txn().map_err(EnvError::from)?;
            let tip = self.state.try_get_tip(&rotxn)?;
            let common_ancestor = if let Some(tip) = tip {
                self.archive.last_common_ancestor(&rotxn, tip, block_hash)?
            } else {
                None
            };
            let missing_bodies = self.archive.get_missing_bodies(
                &rotxn,
                block_hash,
                common_ancestor,
            )?;
            if !(missing_bodies.is_empty()
                || missing_bodies == vec![block_hash])
            {
                tracing::error!(%block_hash,
                    "Rejecting block {block_hash} due to missing ancestor bodies",
                );
                return Ok(false);
            }
            drop(rotxn);
            if missing_bodies == vec![block_hash] {
                let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
                let () = self.archive.put_body(&mut rwtxn, block_hash, body)?;
                rwtxn.commit().map_err(RwTxnError::from)?;
            }
        }
        // Submit new tip
        let new_tip = Tip {
            block_hash,
            main_block_hash,
        };
        // The net task can connect the block from its mainchain event first.
        if !self.task_handles.net.new_tip_ready_confirm(new_tip).await?
            && self.try_get_tip()? != Some(block_hash)
        {
            tracing::warn!(%block_hash, "Not ready to reorg");
            return Ok(false);
        };
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let bundle = self.state.try_get_pending_withdrawal_bundle(&rotxn)?;
        if let Some((bundle, _)) = bundle {
            let m6id = bundle.compute_m6id();
            if let Some(cusf_mainchain_block_producer) =
                self.cusf_mainchain_block_producer.as_ref()
            {
                let broadcast_res = {
                    let mut cusf_mainchain_block_producer_lock =
                        cusf_mainchain_block_producer.lock().await;
                    cusf_mainchain_block_producer_lock
                        .propose_withdrawal_bundle(bundle.tx())
                        .await
                };
                // The new tip is already committed at this point, so a broadcast
                // failure MUST NOT be reported as a rejected block.
                // The bundle remains pending until the corresponding mainchain
                // event is connected, so it is re-broadcast on the next block.
                match broadcast_res {
                    Ok(()) => {
                        tracing::trace!(%m6id, "Proposed withdrawal bundle")
                    }
                    Err(err) => {
                        tracing::error!(
                            %m6id,
                            "Failed to broadcast withdrawal bundle; \
                            will retry on next block: {:#}",
                            ErrorChain::new(&err),
                        )
                    }
                }
            } else {
                // Without the mainchain's block producer service there is
                // nowhere to send the bundle, and it stays pending for every
                // block that follows. Say so, or the withdrawal simply never
                // completes and nothing explains why.
                tracing::warn!(
                    %m6id,
                    "Withdrawal bundle is pending, but the mainchain node \
                     does not serve BlockProducerService, so the bundle \
                     cannot be proposed and the withdrawal cannot complete",
                );
            }
        }
        Ok(true)
    }

    /// Receive each tip and mempool change after its commit.
    /// The receiver lags if it falls more than its capacity behind.
    pub fn subscribe_events(&self) -> broadcast::Receiver<NodeEvent> {
        self.task_handles.events.subscribe()
    }

    /// Get a notification whenever the tip changes
    pub fn watch_state(&self) -> impl Stream<Item = ()> {
        self.state.watch()
    }

    /// Get a notification whenever the tip, the mainchain tip or the mempool
    /// changes
    pub fn watch(&self) -> std::pin::Pin<Box<dyn Stream<Item = ()> + Send>> {
        let streams: [std::pin::Pin<Box<dyn Stream<Item = ()> + Send>>; 3] = [
            Box::pin(self.state.watch()),
            self.mempool.watch(),
            Box::pin(tokio_stream::wrappers::WatchStream::new(
                self.archive.side_tips().watch_mainchain_tip(),
            )),
        ];
        Box::pin(futures::stream::select_all(streams))
    }

    pub fn get_height(&self, block_hash: BlockHash) -> Result<u32, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        Ok(self.archive.get_height(&rotxn, block_hash)?)
    }

    /// Get UTXOs for addresses along with their mempool spent status.
    /// This is atomic - both queries use the same read transaction.
    #[allow(clippy::type_complexity)]
    pub fn get_utxos_with_mempool_status(
        &self,
        addresses: &HashSet<Address>,
    ) -> Result<(HashMap<OutPoint, Output>, Vec<(OutPoint, Txid)>), Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;

        // Get confirmed UTXOs from state
        let utxos = self
            .state
            .get_utxos_by_addresses(&rotxn, addresses)
            .map_err(DbError::from)?;

        // Check which are spent in mempool (same transaction - atomic)
        let mut spent_in_mempool = vec![];
        for outpoint in utxos.keys() {
            if let Some(txid) = self
                .mempool
                .spent_utxos
                .try_get(&rotxn, outpoint)
                .map_err(mempool::Error::from)?
            {
                spent_in_mempool.push((*outpoint, txid));
            }
        }

        Ok((utxos, spent_in_mempool))
    }

    pub fn read_txn(
        &self,
    ) -> Result<sneed::RoTxn<'_, heed::WithoutTls>, Error> {
        self.env.read_txn().map_err(Into::into)
    }

    pub fn state(&self) -> &State {
        &self.state
    }

    pub fn get_mempool_shares(
        &self,
        market_id: &MarketId,
    ) -> Result<Option<ndarray::Array1<i64>>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        Ok(self.state.get_mempool_shares(&rotxn, market_id)?)
    }

    pub fn get_pending_decision_claim_ids(
        &self,
    ) -> Result<std::collections::BTreeSet<[u8; 4]>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        Ok(self.mempool.pending_decision_claim_ids(&rotxn)?)
    }

    /// Track the shares that a mempool trade moves
    fn update_mempool_market(
        &self,
        rwtxn: &mut RwTxn,
        transaction: &Transaction,
    ) -> Result<(), Error> {
        if let Some(crate::types::TxData::Trade {
            market_id, deltas, ..
        }) = transaction.data.as_ref()
        {
            self.update_mempool_trade(rwtxn, *market_id, deltas)?;
        }
        Ok(())
    }

    fn update_mempool_trade(
        &self,
        rwtxn: &mut RwTxn,
        market_id: MarketId,
        deltas: &[crate::types::ShareDelta],
    ) -> Result<(), Error> {
        use crate::state;

        let market = self
            .state
            .markets()
            .get_market(rwtxn, &market_id)?
            .ok_or_else(|| {
                Error::State(Box::new(state::Error::InvalidDecisionId {
                    reason: format!("Market {market_id:?} does not exist"),
                }))
            })?;

        if market.state() != crate::state::markets::MarketState::Trading {
            return Ok(());
        }

        let mut new_shares =
            match self.state.get_mempool_shares(rwtxn, &market_id)? {
                Some(existing_mempool_shares) => existing_mempool_shares,
                None => market.shares().clone(),
            };
        for delta in deltas {
            let shares = new_shares
                .get_mut(delta.outcome_index as usize)
                .ok_or_else(|| state::Error::InvalidTransaction {
                    reason: format!(
                        "Outcome index {} exceeds market outcomes {}",
                        delta.outcome_index,
                        market.shares().len()
                    ),
                })?;
            *shares = shares.checked_add(delta.shares).ok_or_else(|| {
                state::Error::InvalidTransaction {
                    reason: "Mempool share count overflow".to_string(),
                }
            })?;
        }

        let beta = self.derive_market_beta(&market)?;
        trading::validate_lmsr_parameters(beta, &new_shares).map_err(|e| {
            Error::State(Box::new(state::Error::InvalidDecisionId {
                reason: format!(
                    "Invalid LMSR state after mempool update: {e:?}"
                ),
            }))
        })?;

        self.state
            .put_mempool_shares(rwtxn, &market_id, &new_shares)
            .map_err(|e| Error::State(Box::new(e)))?;

        tracing::debug!(
            "Updated mempool shares for market {}: {} legs",
            const_hex::encode(market_id),
            deltas.len()
        );

        Ok(())
    }

    /// Returns the confirmed market treasury value in sats.
    pub fn get_effective_market_treasury_sats(
        &self,
        market_id: &crate::state::markets::MarketId,
    ) -> Result<u64, Error> {
        let rotxn = self.env.read_txn()?;
        self.state
            .markets()
            .get_market_funds_sats(&rotxn, &self.state, market_id, false)
            .map_err(|e| Error::State(Box::new(e)))
    }

    /// Derive the current effective LMSR beta for a market.
    /// `beta = liquidity_base_sats / ln(num_outcomes)`, i.e. the creation seed
    /// plus confirmed `AmplifyBeta` deposits (trade proceeds excluded). Pending
    /// mempool deposits are not counted until they confirm.
    fn derive_market_beta(
        &self,
        market: &crate::state::Market,
    ) -> Result<f64, Error> {
        Ok(trading::derive_beta_from_liquidity(
            market.liquidity_base_sats,
            market.shares().len(),
        ))
    }

    pub fn get_market_beta(
        &self,
        market: &crate::state::Market,
    ) -> Result<f64, Error> {
        self.derive_market_beta(market)
    }

    pub fn get_all_decision_periods(&self) -> Result<Vec<(u32, u64)>, Error> {
        let rotxn = self.env.read_txn()?;
        Ok(self.state.get_all_decision_periods(&rotxn)?)
    }

    pub fn get_decisions_for_period(&self, period: u32) -> Result<u64, Error> {
        let rotxn = self.env.read_txn()?;
        Ok(self.state.get_decisions_for_period(&rotxn, period)?)
    }

    pub fn get_genesis_timestamp(&self) -> Result<Option<u64>, Error> {
        let rotxn = self.env.read_txn()?;
        Ok(self.state.try_get_genesis_timestamp(&rotxn)?)
    }

    pub fn get_mainchain_timestamp(&self) -> Result<u64, Error> {
        let rotxn = self.env.read_txn()?;
        Ok(self.state.try_get_mainchain_timestamp(&rotxn)?.unwrap_or(0))
    }

    pub fn get_decision_entry(
        &self,
        decision_id: crate::state::decisions::DecisionId,
    ) -> Result<Option<crate::state::decisions::DecisionEntry>, Error> {
        let rotxn = self.env.read_txn()?;
        Ok(self
            .state
            .decisions()
            .get_decision_entry(&rotxn, decision_id)?)
    }

    pub fn get_available_decisions_in_period(
        &self,
        period_id: crate::state::voting::types::VotingPeriodId,
    ) -> Result<Vec<crate::state::decisions::DecisionId>, Error> {
        let rotxn = self.env.read_txn()?;
        Ok(self
            .state
            .get_available_decisions_in_period(&rotxn, period_id.as_u32())?)
    }

    pub fn get_claimed_decisions_in_period(
        &self,
        period_id: crate::state::voting::types::VotingPeriodId,
    ) -> Result<Vec<crate::state::decisions::DecisionEntry>, Error> {
        let rotxn = self.env.read_txn()?;
        Ok(self
            .state
            .decisions()
            .get_claimed_decisions_in_period(&rotxn, period_id.as_u32())?)
    }

    pub fn get_decision_state(
        &self,
        decision_id: crate::state::decisions::DecisionId,
    ) -> Result<crate::state::decisions::DecisionState, Error> {
        let rotxn = self.env.read_txn()?;
        Ok(self
            .state
            .decisions()
            .get_decision_current_state(&rotxn, decision_id)?)
    }

    pub fn get_sealed_ballot(
        &self,
        voting_period: u32,
        voter: Address,
    ) -> Result<Option<crate::state::voting::types::SealedBallot>, Error> {
        let rotxn = self.env.read_txn()?;
        Ok(self.state.voting().databases().get_sealed_ballot(
            &rotxn,
            crate::state::voting::types::VotingPeriodId::new(voting_period),
            voter,
        )?)
    }

    /// Check a ballot before sealing it. A voter seals one ballot per
    /// period, so one waiting in the mempool counts.
    pub fn prepare_ballot(
        &self,
        voting_period: u32,
        voter: Address,
        votes: &[crate::types::BallotItem],
    ) -> Result<(), Error> {
        let rotxn = self.env.read_txn()?;
        if self
            .mempool
            .pending_ballot(&rotxn, &(voting_period, voter, false))?
            .is_some()
        {
            return Err(mempool::Error::BallotAlreadyInMempool {
                voter,
                voting_period,
            }
            .into());
        }
        Ok(crate::validation::VoteValidator::prepare_ballot(
            &self.state,
            &rotxn,
            voter,
            voting_period,
            votes,
        )?)
    }

    pub fn is_decision_in_voting(
        &self,
        decision_id: crate::state::decisions::DecisionId,
    ) -> Result<bool, Error> {
        let rotxn = self.env.read_txn()?;
        Ok(self.state.is_decision_in_voting(&rotxn, decision_id)?)
    }

    pub fn get_settled_decisions(
        &self,
    ) -> Result<Vec<crate::state::decisions::DecisionEntry>, Error> {
        let rotxn = self.env.read_txn()?;
        Ok(self.state.get_settled_decisions(&rotxn)?)
    }

    pub fn get_voting_periods(&self) -> Result<Vec<(u32, u64, u64)>, Error> {
        let rotxn = self.env.read_txn()?;
        Ok(self.state.get_voting_periods(&rotxn)?)
    }

    pub fn get_period_summary(
        &self,
    ) -> Result<crate::state::type_aliases::PeriodSummary, Error> {
        let rotxn = self.env.read_txn()?;
        Ok(self.state.get_period_summary(&rotxn)?)
    }

    pub fn claimed_count_in_period(
        &self,
        period_id: crate::state::voting::types::VotingPeriodId,
    ) -> Result<u64, Error> {
        let rotxn = self.env.read_txn()?;
        Ok(self
            .state
            .claimed_count_in_period(&rotxn, period_id.as_u32())?)
    }

    pub fn get_listing_fee_info(
        &self,
        period: u32,
    ) -> Result<Option<crate::state::decisions::PeriodPricing>, Error> {
        let rotxn = self.env.read_txn()?;
        Ok(self
            .state
            .decisions()
            .get_listing_fee_info(&rotxn, period)?)
    }

    pub fn fee_for_decision_id(
        &self,
        decision_id: crate::state::decisions::DecisionId,
    ) -> Result<u64, Error> {
        let rotxn = self.env.read_txn()?;
        Ok(self
            .state
            .decisions()
            .fee_for_decision_id(&rotxn, decision_id)?)
    }

    pub fn is_decisions_testing_mode(&self) -> bool {
        self.state.decisions().is_testing_mode()
    }

    pub fn get_decisions_testing_config(&self) -> u32 {
        self.state.decisions().get_testing_blocks_per_period()
    }

    pub fn get_decision_config(
        &self,
    ) -> &crate::state::decisions::DecisionConfig {
        self.state.decisions().get_config()
    }

    pub fn get_current_period(&self) -> Result<u32, Error> {
        let rotxn = self.env.read_txn()?;
        Ok(self.state.current_period(&rotxn)?)
    }

    pub fn get_decisions_db(&self) -> &crate::state::decisions::Dbs {
        self.state.decisions()
    }

    pub fn block_height_to_testing_period(&self, block_height: u32) -> u32 {
        self.state
            .decisions()
            .block_height_to_testing_period(block_height)
    }

    pub fn get_all_markets(&self) -> Result<Vec<crate::state::Market>, Error> {
        let rotxn = self.env.read_txn()?;
        Ok(self.state.markets().get_all_markets(&rotxn)?)
    }

    pub fn get_all_markets_with_states(
        &self,
    ) -> Result<Vec<(crate::state::Market, crate::state::MarketState)>, Error>
    {
        let rotxn = self.env.read_txn()?;
        let markets = self.state.markets().get_all_markets(&rotxn)?;
        let result = markets
            .into_iter()
            .map(|market| {
                let state = market.state();
                (market, state)
            })
            .collect();
        Ok(result)
    }

    pub fn get_markets_by_state(
        &self,
        state: crate::state::MarketState,
    ) -> Result<Vec<crate::state::Market>, Error> {
        let rotxn = self.env.read_txn()?;
        Ok(self.state.markets().get_markets_by_state(&rotxn, state)?)
    }

    pub fn get_market_by_id(
        &self,
        market_id: &crate::state::MarketId,
    ) -> Result<Option<crate::state::Market>, Error> {
        let rotxn = self.env.read_txn()?;
        Ok(self.state.markets().get_market(&rotxn, market_id)?)
    }

    /// The output each input of a transaction spends, where this node
    /// knows it: an unspent confirmed output, or an output of a mempool
    /// transaction
    pub fn try_get_spent_outputs(
        &self,
        transaction: &Transaction,
    ) -> Result<Vec<Option<Output>>, Error> {
        let rotxn = self.env.read_txn()?;
        let mut unconfirmed =
            self.mempool.unconfirmed_outputs(&rotxn, transaction)?;
        transaction
            .inputs
            .iter()
            .map(|(outpoint, _)| {
                if let Some(output) = unconfirmed.remove(outpoint) {
                    return Ok(Some(output));
                }
                Ok(self
                    .state
                    .utxos
                    .try_get(&rotxn, &OutPointKey::from(outpoint))
                    .map_err(state::Error::from)?)
            })
            .collect()
    }

    /// Whether the mempool holds a transaction of a channel
    pub fn has_pending_channel_tx(
        &self,
        channel_id: &ChannelId,
    ) -> Result<bool, Error> {
        let rotxn = self.env.read_txn()?;
        Ok(self.mempool.has_pending_channel_tx(&rotxn, channel_id)?)
    }

    pub fn try_get_channel(
        &self,
        channel_id: &ChannelId,
    ) -> Result<Option<state::channels::Channel>, Error> {
        let rotxn = self.env.read_txn()?;
        Ok(self.state.try_get_channel(&rotxn, channel_id)?)
    }

    pub fn get_channels(
        &self,
        party: Option<Address>,
    ) -> Result<Vec<(ChannelId, state::channels::Channel)>, Error> {
        let rotxn = self.env.read_txn()?;
        Ok(self.state.get_channels(&rotxn, party)?)
    }

    pub fn get_market_by_id_with_state(
        &self,
        market_id: &crate::state::MarketId,
    ) -> Result<Option<(crate::state::Market, crate::state::MarketState)>, Error>
    {
        let rotxn = self.env.read_txn()?;
        if let Some(market) =
            self.state.markets().get_market(&rotxn, market_id)?
        {
            let state = market.state();
            Ok(Some((market, state)))
        } else {
            Ok(None)
        }
    }

    pub fn try_get_market_price_history(
        &self,
        market_id: &MarketId,
    ) -> Result<
        Option<Vec<state::markets::price_history::MarketPricePoint>>,
        Error,
    > {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        Ok(state::markets::price_history::try_get_market_price_history(
            &self.state,
            &self.archive,
            &rotxn,
            market_id,
        )?)
    }

    pub fn get_markets_batch(
        &self,
        market_ids: &[crate::state::MarketId],
    ) -> Result<
        std::collections::HashMap<crate::state::MarketId, crate::state::Market>,
        Error,
    > {
        let rotxn = self.env.read_txn()?;
        Ok(self.state.markets().get_markets_batch(&rotxn, market_ids)?)
    }

    pub fn get_market_decisions(
        &self,
        market: &crate::state::Market,
    ) -> Result<
        std::collections::HashMap<
            crate::state::decisions::DecisionId,
            crate::state::decisions::Decision,
        >,
        Error,
    > {
        let rotxn = self.env.read_txn()?;
        let mut decisions = std::collections::HashMap::new();

        for &decision_id in &market.decision_ids {
            if let Some(entry) = self
                .state
                .decisions()
                .get_decision_entry(&rotxn, decision_id)?
                && let Some(decision) = entry.decision
            {
                decisions.insert(decision_id, decision);
            }
        }

        Ok(decisions)
    }

    pub fn get_user_share_positions(
        &self,
        address: &crate::types::Address,
    ) -> Result<Vec<(crate::state::MarketId, u32, i64)>, Error> {
        let rotxn = self.env.read_txn()?;
        Ok(self
            .state
            .markets()
            .get_user_share_positions(&rotxn, address)?)
    }

    pub fn get_market_user_positions(
        &self,
        address: &crate::types::Address,
        market_id: &crate::state::MarketId,
    ) -> Result<Vec<(u32, i64)>, Error> {
        let rotxn = self.env.read_txn()?;
        Ok(self
            .state
            .markets()
            .get_market_user_positions(&rotxn, address, market_id)?)
    }

    /// Get share positions for multiple addresses for a specific market/outcome.
    /// Returns a map of address -> shares for addresses that have positions.
    pub fn get_wallet_positions_for_market_outcome(
        &self,
        addresses: &std::collections::HashSet<crate::types::Address>,
        market_id: &crate::state::MarketId,
        outcome_index: u32,
    ) -> Result<std::collections::HashMap<crate::types::Address, i64>, Error>
    {
        let rotxn = self.env.read_txn()?;
        Ok(self
            .state
            .markets()
            .get_wallet_positions_for_market_outcome(
                &rotxn,
                addresses,
                market_id,
                outcome_index,
            )?)
    }

    pub fn get_all_share_accounts(
        &self,
    ) -> Result<crate::state::type_aliases::AllShareAccounts, Error> {
        let rotxn = self.env.read_txn()?;
        Ok(self.state.markets().get_all_share_accounts(&rotxn)?)
    }

    pub fn get_market_treasury_sats(
        &self,
        market_id: &crate::state::MarketId,
    ) -> Result<u64, Error> {
        let rotxn = self.env.read_txn()?;
        Ok(self.state.markets().get_market_funds_sats(
            &rotxn,
            &self.state,
            market_id,
            false,
        )?)
    }

    pub fn voting_state(&self) -> &crate::state::voting::VotingSystem {
        self.state.voting()
    }

    pub fn reputation(&self) -> &crate::state::reputation::ReputationDbs {
        self.state.reputation()
    }

    pub fn get_last_block_timestamp(&self) -> Result<u64, Error> {
        self.get_mainchain_timestamp()
    }

    pub fn resolve_voting_period(
        &self,
        period_id: crate::state::voting::types::VotingPeriodId,
    ) -> Result<Vec<crate::state::voting::types::DecisionOutcome>, Error> {
        let rotxn = self.env.read_txn()?;
        let outcomes = self
            .state
            .voting()
            .resolve_period_decisions(&rotxn, period_id)?;
        Ok(outcomes)
    }

    pub fn get_consensus_outcomes(
        &self,
        period_id: crate::state::voting::types::VotingPeriodId,
    ) -> Result<
        std::collections::HashMap<crate::state::decisions::DecisionId, f64>,
        Error,
    > {
        let rotxn = self.env.read_txn()?;
        self.state
            .voting()
            .databases()
            .get_consensus_outcomes_for_period(&rotxn, period_id)
            .map_err(Into::into)
    }

    /// Trigger a sync/reorg to a specific block hash.
    /// The block must exist in the archive (received via P2P or locally mined).
    /// Returns true if reorg was successful, false if not needed or failed.
    pub async fn sync_to_tip(
        &self,
        block_hash: crate::types::BlockHash,
    ) -> Result<bool, Error> {
        // Get the new tip info synchronously, then await the reorg
        let new_tip = {
            let rotxn = self.env.read_txn()?;

            let main_block_hash = self
                .archive
                .get_best_main_verification(&rotxn, block_hash)?;

            Tip {
                block_hash,
                main_block_hash,
            }
        }; // rotxn is dropped here before the await

        // Trigger the reorg via net_task
        self.task_handles
            .net
            .new_tip_ready_confirm(new_tip)
            .await
            .map_err(Error::from)
    }
}
