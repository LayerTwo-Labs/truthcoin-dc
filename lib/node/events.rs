//! Task to publish tip and mempool changes

use std::{collections::HashSet, sync::Arc};

use fallible_iterator::FallibleIterator as _;
use futures::StreamExt as _;
use sneed::{DbError, EnvError};
use tokio::{spawn, sync::broadcast, task::JoinHandle};
use tokio_stream::wrappers::WatchStream;

use crate::{
    mempool::MemPool,
    node::{FatalErrorTx, supervise},
    state::{self, State},
    types::{BlockHash, NodeEvent, Txid},
    util::Watchable as _,
};

/// Events kept for a slow subscriber before it lags
const CHANNEL_CAPACITY: usize = 4096;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Db(#[from] DbError),
    #[error(transparent)]
    DbEnv(#[from] EnvError),
    #[error(transparent)]
    State(#[from] Box<state::Error>),
}

impl From<state::Error> for Error {
    fn from(err: state::Error) -> Self {
        Self::State(Box::new(err))
    }
}

#[derive(Default)]
struct Snapshot {
    tip: Option<(BlockHash, u32)>,
    mempool: HashSet<Txid>,
}

impl Snapshot {
    /// Read the current tip and mempool, and return the events that change
    /// `self` into them.
    fn update(
        &mut self,
        env: &sneed::Env<heed::WithoutTls>,
        state: &State,
        mempool: &MemPool,
    ) -> Result<Vec<NodeEvent>, Error> {
        let rotxn = env.read_txn().map_err(EnvError::from)?;
        let tip = state
            .try_get_tip(&rotxn)?
            .zip(state.try_get_height(&rotxn)?);
        let txids: HashSet<Txid> = mempool
            .transactions
            .iter_keys(&rotxn)
            .map_err(DbError::from)?
            .collect()
            .map_err(DbError::from)?;
        let mut events = Vec::new();
        if tip != self.tip
            && let Some((hash, height)) = tip
        {
            events.push(NodeEvent::NewTip { hash, height });
        }
        for txid in self.mempool.difference(&txids) {
            events.push(NodeEvent::MempoolRemove { txid: *txid });
        }
        for txid in txids.difference(&self.mempool) {
            let tx = mempool
                .transactions
                .get(&rotxn, txid)
                .map_err(DbError::from)?
                .transaction;
            events.push(NodeEvent::MempoolAdd {
                txid: *txid,
                tx: Box::new(tx),
            });
        }
        self.tip = tip;
        self.mempool = txids;
        Ok(events)
    }
}

async fn run(
    env: sneed::Env<heed::WithoutTls>,
    state: State,
    mempool: MemPool,
    events_tx: broadcast::Sender<NodeEvent>,
) -> Result<(), Error> {
    let mut changes = futures::stream::select(
        state.watch(),
        WatchStream::new(mempool.transactions.watch().clone()),
    );
    let mut snapshot = Snapshot::default();
    let _initial: Vec<NodeEvent> = snapshot.update(&env, &state, &mempool)?;
    while let Some(()) = changes.next().await {
        for event in snapshot.update(&env, &state, &mempool)? {
            let _no_subscribers: Result<usize, _> = events_tx.send(event);
        }
    }
    Ok(())
}

/// Task is aborted on drop.
#[derive(Clone)]
pub(super) struct EventsTaskHandle {
    task: Arc<JoinHandle<()>>,
    events_tx: broadcast::Sender<NodeEvent>,
}

impl EventsTaskHandle {
    pub fn new(
        env: sneed::Env<heed::WithoutTls>,
        state: State,
        mempool: MemPool,
        fatal_error_tx: FatalErrorTx,
    ) -> Self {
        let (events_tx, _) = broadcast::channel(CHANNEL_CAPACITY);
        let task = spawn(supervise(
            "Events",
            run(env, state, mempool, events_tx.clone()),
            fatal_error_tx,
        ));
        Self {
            task: Arc::new(task),
            events_tx,
        }
    }

    pub fn subscribe(&self) -> broadcast::Receiver<NodeEvent> {
        self.events_tx.subscribe()
    }
}

impl Drop for EventsTaskHandle {
    fn drop(&mut self) {
        if let Some(task) = Arc::get_mut(&mut self.task) {
            task.abort()
        }
    }
}

#[cfg(test)]
mod test {
    use std::{collections::HashSet, net::Ipv4Addr};

    use tokio::sync::broadcast;

    use crate::{
        node::{Config, Node},
        types::{
            Address, AuthorizedTransaction, Network, NodeEvent, Output,
            OutputContent, Transaction, Txid,
            proto::mainchain::ValidatorClient,
        },
    };

    fn transaction(sats: u64) -> AuthorizedTransaction {
        let output = Output {
            address: Address::ALL_ZEROS,
            content: OutputContent::Value(bitcoin::Amount::from_sat(sats)),
        };
        AuthorizedTransaction {
            transaction: Transaction {
                outputs: vec![output].into(),
                ..Default::default()
            },
            authorizations: Vec::new(),
            actor_proof: None,
        }
    }

    async fn next_event(
        events_rx: &mut broadcast::Receiver<NodeEvent>,
    ) -> anyhow::Result<NodeEvent> {
        let event = tokio::time::timeout(
            std::time::Duration::from_secs(10),
            events_rx.recv(),
        )
        .await??;
        Ok(event)
    }

    #[test]
    fn mempool_changes_are_listed_and_sent_in_order() -> anyhow::Result<()> {
        let runtime = tokio::runtime::Runtime::new()?;
        runtime.block_on(async {
            let temp_dir = temp_dir::TempDir::new()?;
            let channel =
                tonic::transport::Endpoint::from_static("http://127.0.0.1:1")
                    .connect_lazy();
            let (fatal_error_tx, _fatal_error_rx) =
                futures::channel::mpsc::unbounded();
            let node = Node::new(
                Config {
                    datadir: temp_dir.path().to_owned(),
                    bind_addr: (Ipv4Addr::LOCALHOST, 0).into(),
                    magic_bytes_override: None,
                    network: Network::Regtest,
                    add_peers: HashSet::new(),
                    server_names: HashSet::new(),
                    decision_config_testing: None,
                    genesis_reputation_to_miner: true,
                },
                ValidatorClient::new(channel),
                None,
                &mut rand::rng(),
                &runtime,
                fatal_error_tx,
            )?;
            let mut events_rx = node.subscribe_events();
            let tx_a = transaction(1);
            let tx_b = transaction(2);
            let txid_a = tx_a.transaction.txid();
            let txid_b = tx_b.transaction.txid();

            let mut rwtxn = node.env.write_txn()?;
            node.mempool.put(&mut rwtxn, &tx_a)?;
            rwtxn.commit()?;
            let NodeEvent::MempoolAdd { txid, tx } =
                next_event(&mut events_rx).await?
            else {
                anyhow::bail!("expected MempoolAdd");
            };
            anyhow::ensure!(txid == txid_a && tx.txid() == txid_a);

            let mut rwtxn = node.env.write_txn()?;
            node.mempool.put(&mut rwtxn, &tx_b)?;
            rwtxn.commit()?;
            let NodeEvent::MempoolAdd { txid, .. } =
                next_event(&mut events_rx).await?
            else {
                anyhow::bail!("expected MempoolAdd");
            };
            anyhow::ensure!(txid == txid_b);
            let listed: HashSet<Txid> = node
                .get_all_transactions()?
                .iter()
                .map(|tx| tx.transaction.txid())
                .collect();
            anyhow::ensure!(listed == HashSet::from([txid_a, txid_b]));

            node.remove_from_mempool(txid_a)?;
            let NodeEvent::MempoolRemove { txid } =
                next_event(&mut events_rx).await?
            else {
                anyhow::bail!("expected MempoolRemove");
            };
            anyhow::ensure!(txid == txid_a);
            let listed: Vec<Txid> = node
                .get_all_transactions()?
                .iter()
                .map(|tx| tx.transaction.txid())
                .collect();
            anyhow::ensure!(listed == vec![txid_b]);
            anyhow::ensure!(events_rx.is_empty());
            Ok(())
        })
    }
}
