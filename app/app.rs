use std::{
    borrow::BorrowMut,
    collections::{HashMap, HashSet},
    net::SocketAddr,
    path::PathBuf,
    sync::Arc,
    time::Duration,
};

use fallible_iterator::FallibleIterator as _;
use futures::StreamExt;
use parking_lot::RwLock;
use rustreexo::accumulator::proof::Proof;
use tokio::{spawn, sync::RwLock as TokioRwLock, task::JoinHandle};
use tokio_util::task::LocalPoolHandle;
use tonic_health::{
    ServingStatus,
    pb::{HealthCheckRequest, health_client::HealthClient},
};
use truthcoin_dc::{
    miner::{self, Miner},
    node::{self, FatalErrorTx, Node},
    state,
    types::{
        self, Address, Authorized, BlockHash, Coinbase, FilledTransaction,
        InPoint, NonZeroBitcoinBlockHash, OutPoint, Output, Transaction,
        channel::{ChannelId, ChannelRecord},
        proto::mainchain::{
            self,
            generated::{
                GetChainTipRequest, block_producer_service_server,
                mining_service_server,
                validator_service_client::ValidatorServiceClient,
                validator_service_server, wallet_service_server,
            },
        },
    },
    wallet::{
        self, SpendOptions, Wallet,
        channels::{ChannelTx, channel_answer},
    },
};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    ComputeMerkleRoot(#[from] truthcoin_dc::types::ComputeMerkleRootError),
    #[error("CUSF mainchain proto error")]
    CusfMainchain(#[from] truthcoin_dc::types::proto::Error),
    #[error("io error")]
    Io(#[from] std::io::Error),
    #[error("Invalid mainchain gRPC TLS config")]
    MainchainTls(#[source] tonic::transport::Error),
    #[error("miner error")]
    Miner(#[from] miner::Error),
    #[error(
        "several addresses hold votecoin, choose a voter: {}",
        .addresses
            .iter()
            .map(Address::as_base58)
            .collect::<Vec<_>>()
            .join(", ")
    )]
    MultipleVoters { addresses: Vec<Address> },
    #[error("node error")]
    Node(#[source] Box<node::Error>),
    #[error("{address} is not an address of this wallet")]
    NotWalletAddress { address: Address },
    #[error("No CUSF mainchain wallet client")]
    NoCusfMainchainWalletClient,
    #[error("Failed to request mainchain ancestor info for {block_hash}")]
    RequestMainchainAncestorInfos { block_hash: NonZeroBitcoinBlockHash },
    #[error(transparent)]
    Utreexo(#[from] truthcoin_dc::types::UtreexoError),
    #[error("Unable to verify existence of CUSF mainchain service(s) at {url}")]
    VerifyMainchainServices {
        url: Box<url::Url>,
        source: Box<tonic::Status>,
    },
    #[error("wallet error")]
    Wallet(#[from] wallet::Error),
}

impl From<node::Error> for Error {
    fn from(err: node::Error) -> Self {
        Self::Node(Box::new(err))
    }
}

/// The error stays until the config changes: a TLS error, or no gRPC service
/// at the URL path
fn mainchain_config_error(status: &tonic::Status) -> bool {
    if status.code() == tonic::Code::Unimplemented {
        return true;
    }
    let mut source = std::error::Error::source(status);
    while let Some(err) = source {
        if let Some(io_err) = err.downcast_ref::<std::io::Error>()
            && io_err.kind() == std::io::ErrorKind::InvalidData
        {
            return true;
        }
        source = err.source();
    }
    false
}

fn update_wallet(
    node: &Node<MainchainTransport>,
    wallet: &Wallet,
) -> Result<(), Error> {
    tracing::trace!("starting wallet update");
    // Coins on a lookahead address move the lookahead, and the new addresses
    // can hold coins too.
    while scan_wallet_addresses(node, wallet)? {}
    tracing::debug!("finished wallet update");
    Ok(())
}

/// Returns true if the wallet derived new addresses to scan.
fn scan_wallet_addresses(
    node: &Node<MainchainTransport>,
    wallet: &Wallet,
) -> Result<bool, Error> {
    let addresses = wallet.get_addresses()?;
    let utxos = node.get_utxos_by_addresses(&addresses)?;
    let mut coinbase_heights = HashMap::new();
    let mut deposit_main_heights = HashMap::new();
    {
        let rotxn = node.env().read_txn().map_err(node::Error::from)?;
        for outpoint in utxos.keys() {
            match outpoint {
                OutPoint::Coinbase { txid, vout: _ } => {
                    let height = node
                        .state()
                        .coinbase_height
                        .get(&rotxn, txid)
                        .map_err(|err| {
                            node::Error::from(state::Error::from(err))
                        })?;
                    coinbase_heights.insert(*txid, height);
                }
                OutPoint::Deposit(bitcoin::OutPoint { txid, vout: _ }) => {
                    let height = node
                        .state()
                        .deposit_mainchain_height
                        .get(&rotxn, txid)
                        .map_err(|err| {
                            node::Error::from(state::Error::from(err))
                        })?;
                    deposit_main_heights.insert(*txid, height);
                }
                OutPoint::Regular { .. }
                | OutPoint::MarketFunds { .. }
                | OutPoint::Payout { .. }
                | OutPoint::UnsuccessfulWithdrawal { .. }
                | OutPoint::ListingFees { .. } => (),
            }
        }
    }
    let wallet_utxos = wallet.get_utxos()?;
    // A market payout or a reputation redistribution can remove a wallet
    // UTXO from the state without a transaction.
    let redistributed: Vec<_> = wallet_utxos
        .keys()
        .filter(|outpoint| !utxos.contains_key(outpoint))
        .map(|outpoint| (*outpoint, InPoint::Redistribution))
        .collect();
    wallet.spend_utxos(&redistributed)?;
    let outpoints: Vec<_> = wallet_utxos.into_keys().collect();
    let spent: Vec<_> = node
        .get_spent_utxos(&outpoints)?
        .into_iter()
        .map(|(outpoint, spent_output)| (outpoint, spent_output.inpoint))
        .collect();
    let derived_new = wallet.sync_confirmed(
        &coinbase_heights,
        &deposit_main_heights,
        &utxos,
        &spent,
    )?;
    let confirmed: HashSet<OutPoint> =
        wallet.get_utxos()?.into_keys().collect();
    let (unconfirmed, mempool_spent) =
        node.get_mempool_view(&addresses, &confirmed)?;
    wallet.set_mempool_view(&unconfirmed, &mempool_spent)?;
    Ok(derived_new)
}

/// Update utxos & wallet
fn update(
    node: &Node<MainchainTransport>,
    utxos: &mut HashMap<OutPoint, Output>,
    unconfirmed_utxos: &mut HashMap<OutPoint, Output>,
    wallet: &Wallet,
    spend_zero_conf_change: bool,
) -> Result<(), Error> {
    tracing::trace!("Updating wallet");
    let () = update_wallet(node, wallet)?;
    *utxos =
        spendable_utxos(wallet, spend_options(node, spend_zero_conf_change)?)?;
    *unconfirmed_utxos = unspendable_unconfirmed_utxos(node, wallet, utxos)?;
    tracing::trace!("Updated wallet");
    Ok(())
}

/// Answer what the tip shows for each channel the wallet keeps a record of:
/// punish a guilty party, replace the other party's post with a state both
/// signed, and pay out a post of the wallet once it is buried past its window
fn watch_channels(
    node: &Node<MainchainTransport>,
    wallet: &Wallet,
    spend_zero_conf_change: bool,
    fee_rate: u64,
) -> Result<(), Error> {
    let options = spend_options(node, spend_zero_conf_change)?;
    for (channel_id, address) in
        wallet.discover_channels(&node.get_channels(None)?)?
    {
        tracing::info!(
            "Channel {channel_id}: found on chain for {address}, which has \
             no record of it. It can leave the channel but not trade in it."
        );
    }
    for (channel_id, address, record) in wallet.channel_records()? {
        if let Err(err) = answer_channel(
            node, wallet, options, fee_rate, channel_id, address, &record,
        ) {
            let err = anyhow::Error::from(err);
            tracing::warn!(
                "Channel {channel_id}: failed to answer for {address}: {err:#}"
            );
        }
    }
    Ok(())
}

fn answer_channel(
    node: &Node<MainchainTransport>,
    wallet: &Wallet,
    options: SpendOptions,
    fee_rate: u64,
    channel_id: ChannelId,
    address: Address,
    record: &ChannelRecord,
) -> Result<(), Error> {
    let height = options.spend_height;
    let channel = node.try_get_channel(&channel_id)?;
    let first_gone = channel.is_none() && record.gone_height.is_none();
    if first_gone {
        tracing::info!("Channel {channel_id}: not on chain, for {address}");
    }
    if first_gone
        || record.gone_expired(height)
        || (channel.is_some() && record.gone_height.is_some())
    {
        wallet.note_channel_presence(
            channel_id,
            address,
            channel.is_some(),
            height,
        )?;
    }
    let Some(channel) = channel else {
        return Ok(());
    };
    if node.has_pending_channel_tx(&channel_id)? {
        return Ok(());
    }
    let Some(party) = channel.party(address) else {
        return Ok(());
    };
    let Some(response) =
        channel_answer(&channel, channel_id, party, record, height)
    else {
        if let Some(pending) = &channel.pending
            && pending.poster != party
            && pending.height.checked_add(1) == Some(height)
        {
            tracing::info!(
                "Channel {channel_id}: the other party posted state {}, which \
                 pays out from block {} unless {address} closes the channel",
                pending.number,
                pending.height.saturating_add(channel.window),
            );
        }
        return Ok(());
    };
    let built = wallet.answer_channel(
        options, &channel, channel_id, address, response, fee_rate,
    )?;
    send_channel_tx(node, wallet, built, channel_id, address)?;
    tracing::info!("Channel {channel_id}: answered for {address}");
    update_wallet(node, wallet)
}

/// Run the channel watcher if the tip changed since it last ran
fn watch_new_tip(
    node: &Node<MainchainTransport>,
    wallet: &Wallet,
    spend_zero_conf_change: bool,
    fee_rate: u64,
    watched_tip: &mut Option<BlockHash>,
) {
    let watched = node.try_get_tip().map_err(Error::from).and_then(|tip| {
        if tip == *watched_tip {
            return Ok(());
        }
        *watched_tip = tip;
        watch_channels(node, wallet, spend_zero_conf_change, fee_rate)
    });
    if let Err(err) = watched {
        let err = anyhow::Error::from(err);
        tracing::warn!("Failed to watch channels: {err:#}");
    }
}

/// Sign and submit a close this wallet built. A post that the node refuses
/// never left it, so the wallet forgets that its party posted.
fn send_channel_tx(
    node: &Node<MainchainTransport>,
    wallet: &Wallet,
    built: ChannelTx,
    channel_id: ChannelId,
    closer: Address,
) -> Result<(), Error> {
    let sent = wallet
        .authorize(rand::rng(), built.transaction)
        .map_err(Error::from)
        .and_then(|tx| Ok(node.submit_transaction(tx)?));
    if sent.is_err() && built.posts {
        wallet.clear_channel_posted(channel_id, closer)?;
    }
    sent
}

/// The options that pick the coins for a new transaction
fn spend_options(
    node: &Node<MainchainTransport>,
    spend_zero_conf_change: bool,
) -> Result<SpendOptions, Error> {
    let spend_height = node.try_get_height()?.map_or(0, |height| height + 1);
    let main_height = node.try_get_mainchain_tip_height()?.unwrap_or(0);
    Ok(SpendOptions {
        spend_height,
        main_height,
        deposit_maturity: node.deposit_maturity(),
        spend_zero_conf_change,
    })
}

/// The coins the wallet may put in a new transaction. It matches what
/// `Wallet::select_coins` takes under the same options.
fn spendable_utxos(
    wallet: &Wallet,
    options: SpendOptions,
) -> Result<HashMap<OutPoint, Output>, Error> {
    let mut utxos = wallet.get_utxos()?;
    let spent = wallet.get_mempool_spent_utxos()?;
    if options.spend_zero_conf_change {
        utxos.extend(wallet.get_unconfirmed_utxos()?);
    }
    // A withdrawal output waits for a bundle, so `select_coins` skips it too.
    utxos.retain(|outpoint, output| {
        !spent.contains(outpoint) && !output.content.is_withdrawal()
    });
    let () = wallet.retain_mature(&mut utxos, options)?;
    Ok(utxos)
}

/// Outputs of mempool transactions that pay the wallet, and that the wallet
/// may not spend
fn unspendable_unconfirmed_utxos(
    node: &Node<MainchainTransport>,
    wallet: &Wallet,
    spendable: &HashMap<OutPoint, Output>,
) -> Result<HashMap<OutPoint, Output>, Error> {
    let addresses = wallet.get_addresses()?;
    let mut utxos = node.get_unconfirmed_utxos_by_addresses(&addresses)?;
    for (outpoint, _) in node.get_unconfirmed_spent_utxos(utxos.keys())? {
        utxos.remove(&outpoint);
    }
    utxos.retain(|outpoint, _| !spendable.contains_key(outpoint));
    Ok(utxos)
}

struct ProtoSupport {
    block_producer: bool,
    miner: bool,
    wallet: bool,
}

/// A block that is ready to be blind merged mined
pub struct BlockTemplate {
    /// Bribe to offer for this block
    pub bribe: bitcoin::Amount,
    pub header: types::Header,
    pub body: types::Body,
    /// Fees collected by the transactions in the block
    pub fees: bitcoin::Amount,
}

#[derive(Debug)]
pub struct Config {
    pub add_peers: HashSet<truthcoin_dc::types::net::PeerAddress>,
    /// Fee rate, in sat/byte, of the transactions the channel watcher sends
    pub channel_watch_fee_rate: u64,
    pub datadir: PathBuf,
    /// Blocks per voting period, for a test network
    pub decision_config_testing: Option<u32>,
    /// Credit the genesis votecoin to the genesis miner, for testing
    pub genesis_reputation_to_miner: bool,
    pub mainchain_grpc_url: url::Url,
    /// Extra CA certificate (PEM) to trust for an `https` mainchain URL
    pub mainchain_grpc_ca_cert: Option<PathBuf>,
    pub mnemonic_seed_phrase_path: Option<PathBuf>,
    pub net_addr: SocketAddr,
    pub network: truthcoin_dc::types::Network,
    pub network_magic_override:
        Option<truthcoin_dc::net::peer_message::MagicBytes>,
    pub server_names: HashSet<String>,
    pub spend_zero_conf_change: bool,
    pub wallet_dir: PathBuf,
}

/// Connection to the mainchain node
pub type MainchainTransport =
    crate::path_prefix::PathPrefix<tonic::transport::Channel>;

#[derive(Clone)]
pub struct App {
    pub node: Arc<Node<MainchainTransport>>,
    pub wallet: Wallet,
    pub miner: Option<Arc<TokioRwLock<Miner<MainchainTransport>>>>,
    pub utxos: Arc<RwLock<HashMap<OutPoint, Output>>>,
    /// Outputs of mempool transactions that pay the wallet, and that the
    /// wallet may not spend
    pub unconfirmed_utxos: Arc<RwLock<HashMap<OutPoint, Output>>>,
    pub spend_zero_conf_change: bool,
    task: Arc<JoinHandle<()>>,
    pub transaction: Arc<RwLock<Transaction>>,
    pub runtime: Arc<tokio::runtime::Runtime>,
    pub local_pool: LocalPoolHandle,
}

impl App {
    async fn task(
        node: Arc<Node<MainchainTransport>>,
        utxos: Arc<RwLock<HashMap<OutPoint, Output>>>,
        unconfirmed_utxos: Arc<RwLock<HashMap<OutPoint, Output>>>,
        wallet: Wallet,
        spend_zero_conf_change: bool,
        channel_watch_fee_rate: u64,
    ) -> Result<(), Error> {
        // The mempool signal matters as much as the tip: a payment that a peer
        // sends appears without a block, and a coin that a transaction spends
        // leaves the spendable set the moment the mempool takes it.
        let mut changes = node.watch();
        let mut watched_tip = None;
        watch_new_tip(
            &node,
            &wallet,
            spend_zero_conf_change,
            channel_watch_fee_rate,
            &mut watched_tip,
        );
        while let Some(()) = changes.next().await {
            let update_result = update(
                &node,
                &mut utxos.write(),
                &mut unconfirmed_utxos.write(),
                &wallet,
                spend_zero_conf_change,
            );
            if let Err(err) = update_result {
                let err = anyhow::Error::from(err);
                tracing::warn!("Failed to update wallet: {err:#}");
            }
            watch_new_tip(
                &node,
                &wallet,
                spend_zero_conf_change,
                channel_watch_fee_rate,
                &mut watched_tip,
            );
        }
        Ok(())
    }

    fn spawn_task(
        node: Arc<Node<MainchainTransport>>,
        utxos: Arc<RwLock<HashMap<OutPoint, Output>>>,
        unconfirmed_utxos: Arc<RwLock<HashMap<OutPoint, Output>>>,
        wallet: Wallet,
        spend_zero_conf_change: bool,
        channel_watch_fee_rate: u64,
        fatal_error_tx: FatalErrorTx,
    ) -> JoinHandle<()> {
        spawn(node::supervise(
            "Wallet",
            Self::task(
                node,
                utxos,
                unconfirmed_utxos,
                wallet,
                spend_zero_conf_change,
                channel_watch_fee_rate,
            ),
            fatal_error_tx,
        ))
    }

    async fn check_status_serving(
        client: &mut HealthClient<MainchainTransport>,
        service_name: &str,
    ) -> Result<bool, tonic::Status> {
        match client
            .check(HealthCheckRequest {
                service: service_name.to_string(),
            })
            .await
        {
            Ok(res) => {
                let expected_status = ServingStatus::Serving;
                let status = res.into_inner().status;

                let as_expected = status == expected_status as i32;
                if !as_expected {
                    tracing::warn!(
                        "Expected status {} for {}, got {}",
                        expected_status,
                        service_name,
                        status
                    );
                }
                Ok(as_expected)
            }
            Err(status) if status.code() == tonic::Code::NotFound => Ok(false),
            Err(e) => Err(e),
        }
    }

    /// Returns `Ok(_)` iff validator service is available, and error if validator
    /// service is unavailable.
    async fn check_proto_support(
        transport: MainchainTransport,
    ) -> Result<ProtoSupport, tonic::Status> {
        let mut client = HealthClient::new(transport.clone());

        let block_producer_service_name =
            block_producer_service_server::SERVICE_NAME;
        let mining_service_name = mining_service_server::SERVICE_NAME;
        let validator_service_name = validator_service_server::SERVICE_NAME;
        let wallet_service_name = wallet_service_server::SERVICE_NAME;

        // The validator service MUST exist. We therefore error out here directly.
        match Self::check_status_serving(&mut client, validator_service_name)
            .await
        {
            Ok(true) => (),
            Ok(false) => {
                return Err(tonic::Status::aborted(format!(
                    "{validator_service_name} is not supported in mainchain client",
                )));
            }
            // Some proxies expose only the CUSF services. Call the validator
            // directly instead; the optional services count as missing.
            Err(health_err)
                if health_err.code() == tonic::Code::Unimplemented =>
            {
                tracing::warn!(
                    "Mainchain health service unavailable ({health_err}), calling {validator_service_name} directly"
                );
                let _tip = ValidatorServiceClient::new(transport)
                    .get_chain_tip(GetChainTipRequest {})
                    .await?;
                tracing::info!(
                    "Verified existence of {}",
                    validator_service_name
                );
                return Ok(ProtoSupport {
                    block_producer: false,
                    miner: false,
                    wallet: false,
                });
            }
            Err(health_err) => return Err(health_err),
        }

        tracing::info!("Verified existence of {}", validator_service_name);

        // The block producer, mining and wallet services are optional.
        let has_block_producer_service = Self::check_status_serving(
            &mut client,
            block_producer_service_name,
        )
        .await?;
        let has_mining_service =
            Self::check_status_serving(&mut client, mining_service_name)
                .await?;
        let has_wallet_service =
            Self::check_status_serving(&mut client, wallet_service_name)
                .await?;

        tracing::info!(
            %has_block_producer_service,
            %has_mining_service,
            %has_wallet_service,
            "Checked existence of {}, {}, {}",
            block_producer_service_name,
            mining_service_name,
            wallet_service_name,
        );
        let res = ProtoSupport {
            block_producer: has_block_producer_service,
            miner: has_mining_service,
            wallet: has_wallet_service,
        };
        Ok(res)
    }

    /// Ask the mainchain node for its services until it answers. The node may
    /// start before the mainchain node. A config error, such as a TLS error, is
    /// returned.
    async fn wait_for_proto_support(
        transport: MainchainTransport,
        url: &url::Url,
    ) -> Result<ProtoSupport, tonic::Status> {
        const RETRY_DELAY: Duration = Duration::from_secs(5);

        loop {
            match Self::check_proto_support(transport.clone()).await {
                Ok(proto_support) => return Ok(proto_support),
                Err(status) if mainchain_config_error(&status) => {
                    return Err(status);
                }
                Err(status) => {
                    tracing::warn!(
                        %url, %status, "Waiting for CUSF mainchain service(s)"
                    );
                    tokio::time::sleep(RETRY_DELAY).await;
                }
            }
        }
    }

    pub fn new(
        config: Config,
        fatal_error_tx: FatalErrorTx,
    ) -> Result<Self, Error> {
        let mut rng = rand::rng();
        // Node launches some tokio tasks for p2p networking, that is why we need a tokio runtime
        // here.
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()?;

        let wallet = Wallet::new(&config.wallet_dir.join("wallet.mdb"))?;
        if let Some(seed_phrase_path) = &config.mnemonic_seed_phrase_path {
            let mnemonic = std::fs::read_to_string(seed_phrase_path)?;
            let () = wallet.set_seed_from_mnemonic(mnemonic.as_str())?;
        }

        tracing::info!(
            "Connecting to mainchain at {}",
            config.mainchain_grpc_url
        );
        let rt_guard = runtime.enter();
        let mut endpoint = tonic::transport::channel::Channel::from_shared(
            format!("{}", config.mainchain_grpc_url),
        )
        .unwrap()
        .concurrency_limit(256);
        if config.mainchain_grpc_url.scheme() == "https" {
            let mut tls =
                tonic::transport::ClientTlsConfig::new().with_webpki_roots();
            if let Some(path) = &config.mainchain_grpc_ca_cert {
                tls = tls.ca_certificate(
                    tonic::transport::Certificate::from_pem(std::fs::read(
                        path,
                    )?),
                );
            }
            endpoint = endpoint.tls_config(tls).map_err(Error::MainchainTls)?;
        }
        let transport = crate::path_prefix::PathPrefix::new(
            endpoint.connect_lazy(),
            config.mainchain_grpc_url.path(),
        );
        let (
            cusf_mainchain,
            cusf_mainchain_miner,
            cusf_mainchain_wallet,
            cusf_mainchain_block_producer,
        ) = {
            let ProtoSupport {
                block_producer,
                miner,
                wallet,
            } = runtime
                .block_on(Self::wait_for_proto_support(
                    transport.clone(),
                    &config.mainchain_grpc_url,
                ))
                .map_err(|err| Error::VerifyMainchainServices {
                    url: Box::new(config.mainchain_grpc_url.clone()),
                    source: Box::new(err),
                })?;
            let mining_client = if miner {
                Some(mainchain::MiningClient::new(transport.clone()))
            } else {
                None
            };
            let wallet_client = if wallet {
                Some(mainchain::WalletClient::new(transport.clone()))
            } else {
                None
            };
            let block_producer_client = if block_producer {
                Some(mainchain::BlockProducerClient::new(transport.clone()))
            } else {
                None
            };
            let validator_client = mainchain::ValidatorClient::new(transport);
            (
                validator_client,
                mining_client,
                wallet_client,
                block_producer_client,
            )
        };
        let miner = cusf_mainchain_wallet
            .clone()
            .map(|wallet| {
                Miner::new(
                    cusf_mainchain.clone(),
                    cusf_mainchain_miner.clone(),
                    wallet,
                )
            })
            .transpose()?;
        let local_pool = LocalPoolHandle::new(1);

        tracing::debug!("Instantiating node struct");
        let node = Node::new(
            truthcoin_dc::node::Config {
                add_peers: config.add_peers,
                bind_addr: config.net_addr,
                datadir: config.datadir,
                magic_bytes_override: config.network_magic_override,
                network: config.network,
                server_names: config.server_names,
                decision_config_testing: config.decision_config_testing,
                genesis_reputation_to_miner: config.genesis_reputation_to_miner,
            },
            cusf_mainchain,
            cusf_mainchain_block_producer,
            &mut rng,
            &runtime,
            fatal_error_tx.clone(),
        )?;
        let node = Arc::new(node);
        let spend_zero_conf_change = config.spend_zero_conf_change;
        let () = update_wallet(&node, &wallet)?;
        let utxos = Arc::new(RwLock::new(spendable_utxos(
            &wallet,
            spend_options(&node, spend_zero_conf_change)?,
        )?));
        let unconfirmed_utxos = Arc::new(RwLock::new(
            unspendable_unconfirmed_utxos(&node, &wallet, &utxos.read())?,
        ));
        let miner = miner.map(|miner| Arc::new(TokioRwLock::new(miner)));
        let task = Self::spawn_task(
            node.clone(),
            utxos.clone(),
            unconfirmed_utxos.clone(),
            wallet.clone(),
            spend_zero_conf_change,
            config.channel_watch_fee_rate,
            fatal_error_tx,
        );
        drop(rt_guard);
        Ok(Self {
            node,
            wallet,
            miner,
            utxos,
            unconfirmed_utxos,
            spend_zero_conf_change,
            task: Arc::new(task),
            transaction: Arc::new(RwLock::new(Transaction {
                inputs: vec![].into(),
                proof: Proof::default(),
                outputs: vec![].into(),
                data: None,
            })),
            runtime: Arc::new(runtime),
            local_pool,
        })
    }

    /// Update utxos & wallet
    pub fn update(&self) -> Result<(), Error> {
        update(
            self.node.as_ref(),
            &mut self.utxos.write(),
            &mut self.unconfirmed_utxos.write(),
            &self.wallet,
            self.spend_zero_conf_change,
        )
    }

    /// The options that pick the coins for a new transaction
    pub fn spend_options(&self) -> Result<SpendOptions, Error> {
        spend_options(&self.node, self.spend_zero_conf_change)
    }

    /// Regenerate proofs and submit transaction
    pub fn submit_transaction<Tx>(&self, tx: Tx) -> Result<(), Error>
    where
        Tx: BorrowMut<truthcoin_dc::types::AuthorizedTransaction>,
    {
        self.node.submit_transaction(tx)?;
        let () = self.update()?;
        Ok(())
    }

    /// Sign and send a close this wallet built
    pub fn send_channel_tx(
        &self,
        built: ChannelTx,
        channel_id: ChannelId,
        closer: Address,
    ) -> Result<(), Error> {
        send_channel_tx(&self.node, &self.wallet, built, channel_id, closer)?;
        self.update()
    }

    pub fn sign_and_send(&self, tx: Transaction) -> Result<(), Error> {
        let authorized_transaction = self.wallet.authorize(rand::rng(), tx)?;
        self.submit_transaction(authorized_transaction)
    }

    fn wallet_addresses(&self) -> Result<HashSet<Address>, Error> {
        let mut addresses = self.wallet.get_addresses()?;
        addresses.insert(self.wallet.voter_address()?);
        Ok(addresses)
    }

    /// The wallet's addresses that hold votecoin, with their votecoin
    pub fn voter_addresses(
        &self,
    ) -> Result<Vec<(Address, truthcoin_dc::types::Votecoin)>, Error> {
        let rotxn = self.node.read_txn()?;
        let mut holders = Vec::new();
        for address in self.wallet_addresses()? {
            let votecoin = self
                .node
                .reputation()
                .get_reputation(&rotxn, &address)
                .map_err(node::Error::from)?;
            if !votecoin.is_zero() {
                holders.push((address, votecoin));
            }
        }
        holders.sort_by_key(|(address, _)| *address);
        Ok(holders)
    }

    /// The voter to act as: `voter` if it is a wallet address, or else the
    /// one wallet address that holds votecoin, or the voter address when
    /// none does
    pub fn resolve_voter(
        &self,
        voter: Option<Address>,
    ) -> Result<Address, Error> {
        if let Some(address) = voter {
            if !self.wallet_addresses()?.contains(&address) {
                return Err(Error::NotWalletAddress { address });
            }
            return Ok(address);
        }
        match self.voter_addresses()?.as_slice() {
            [] => Ok(self.wallet.voter_address()?),
            [(address, _)] => Ok(*address),
            holders => Err(Error::MultipleVoters {
                addresses: holders
                    .iter()
                    .map(|(address, _)| *address)
                    .collect(),
            }),
        }
    }

    pub async fn get_new_main_address(
        &self,
    ) -> Result<bitcoin::Address<bitcoin::address::NetworkChecked>, Error> {
        let Some(miner) = self.miner.as_ref() else {
            return Err(Error::NoCusfMainchainWalletClient);
        };
        let mut miner_write = miner.write().await;
        let cusf_mainchain = &mut miner_write.cusf_mainchain;
        let mainchain_info = cusf_mainchain.get_chain_info().await?;
        let cusf_mainchain_wallet = &mut miner_write.cusf_mainchain_wallet;
        let res = cusf_mainchain_wallet
            .create_new_address()
            .await?
            .require_network(mainchain_info.network)
            .unwrap();
        drop(miner_write);
        Ok(res)
    }

    pub fn get_new_main_address_blocking(
        &self,
    ) -> Result<bitcoin::Address<bitcoin::address::NetworkChecked>, Error> {
        self.runtime.block_on(self.get_new_main_address())
    }

    const EMPTY_BLOCK_BMM_BRIBE: bitcoin::Amount =
        bitcoin::Amount::from_sat(1000);

    /// Assemble a block to blind merge mine, without requesting BMM for it
    async fn build_block_template(
        &self,
        fee: Option<bitcoin::Amount>,
    ) -> Result<BlockTemplate, Error> {
        let prev_main_hash = self
            .node
            .with_cusf_mainchain(|cusf_mainchain| cusf_mainchain.clone())
            .get_chain_tip()
            .await?
            .block_hash;
        let tip_hash = self.node.try_get_best_hash()?;
        // If `prev_side_hash` is not the best tip to mine on, then mine an
        // empty block.
        // This is a temporary fix, ideally we always choose the best tip to
        // mine on
        let prev_side_hash = if let Some(tip_hash) = tip_hash {
            let tip_header = self.node.get_header(tip_hash)?;
            let archive = self.node.archive();
            let prev_main_hash_header_in_archive = {
                let rotxn =
                    self.node.env().read_txn().map_err(node::Error::from)?;
                archive
                    .try_get_main_header_info(&rotxn, prev_main_hash.as_ref())
                    .map_err(node::Error::from)?
                    .is_some()
            };
            if !prev_main_hash_header_in_archive {
                // Request mainchain header info
                if !self
                    .node
                    .request_mainchain_ancestor_infos(prev_main_hash)
                    .await?
                {
                    return Err(Error::RequestMainchainAncestorInfos {
                        block_hash: prev_main_hash,
                    });
                }
            }
            let rotxn =
                self.node.env().read_txn().map_err(node::Error::from)?;
            let last_common_main_ancestor = archive
                .last_common_main_ancestor(
                    &rotxn,
                    prev_main_hash.get(),
                    tip_header.prev_main_hash,
                )
                .map_err(node::Error::from)?;
            if last_common_main_ancestor == tip_header.prev_main_hash {
                Some(tip_hash)
            } else {
                // Find a tip to mine on
                archive
                    .ancestor_headers(&rotxn, tip_hash)
                    .find_map(|(block_hash, header)| {
                        if header.prev_main_hash == last_common_main_ancestor {
                            Ok(None)
                        } else if archive.is_main_descendant(
                            &rotxn,
                            header.prev_main_hash,
                            last_common_main_ancestor,
                        )? {
                            Ok(Some(block_hash))
                        } else {
                            Ok(None)
                        }
                    })
                    .map_err(node::Error::from)?
            }
        } else {
            None
        };
        let (bribe, header, body, fees) = if prev_side_hash == tip_hash {
            const NUM_TRANSACTIONS: usize = 1000;
            let (mut txs, tx_fees) =
                self.node.get_transactions(NUM_TRANSACTIONS)?;
            let coinbase = {
                // The first coinbase output of the genesis block takes the
                // initial reputation, so the genesis block always has one.
                let is_genesis = self.node.try_get_height()?.is_none();
                let outputs = match tx_fees {
                    bitcoin::Amount::ZERO if !is_genesis => Vec::new(),
                    _ if is_genesis => vec![types::Output {
                        address: self.wallet.voter_address()?,
                        content: types::OutputContent::Value(tx_fees),
                    }],
                    // A template is built on every poll and mostly thrown
                    // away, so it must not derive an address each time.
                    _ => vec![types::Output {
                        address: self.wallet.get_or_generate_last_address()?,
                        content: types::OutputContent::Value(tx_fees),
                    }],
                };
                Coinbase {
                    memo: Vec::new(),
                    outputs: outputs.into(),
                }
            };
            let mut body = types::Body::new(
                txs.iter().cloned().map(Into::into).collect(),
                coinbase,
            );
            let merkle_root = types::Body::compute_merkle_root(
                &body.coinbase,
                &txs,
                &body.authorizations,
                &body.actor_proofs,
            )?;
            let roots = self.compute_roots(
                prev_main_hash.get(),
                prev_side_hash,
                &body.coinbase,
                &mut txs,
                merkle_root,
            )?;
            // `compute_roots` can regenerate the proofs.
            body.transactions = txs
                .into_iter()
                .map(|tx| tx.transaction.transaction)
                .collect();
            let header = types::Header {
                merkle_root,
                roots,
                prev_side_hash,
                prev_main_hash: prev_main_hash.get(),
            };
            let bribe = fee.unwrap_or_else(|| {
                if tx_fees > bitcoin::Amount::ZERO {
                    tx_fees
                } else {
                    Self::EMPTY_BLOCK_BMM_BRIBE
                }
            });
            (bribe, header, body, tx_fees)
        } else {
            let coinbase = Default::default();
            let mut txs: Vec<Authorized<FilledTransaction>> = Vec::new();
            let merkle_root =
                types::Body::compute_merkle_root(&coinbase, &txs, &[], &[])?;
            let roots = self.compute_roots(
                prev_main_hash.get(),
                prev_side_hash,
                &coinbase,
                &mut txs,
                merkle_root,
            )?;
            let body = types::Body::new(Vec::new(), coinbase);
            let header = types::Header {
                merkle_root,
                roots,
                prev_side_hash,
                prev_main_hash: prev_main_hash.get(),
            };
            let bribe = Self::EMPTY_BLOCK_BMM_BRIBE;
            (bribe, header, body, bitcoin::Amount::ZERO)
        };
        Ok(BlockTemplate {
            bribe,
            header,
            body,
            fees,
        })
    }

    /// Compute the header roots for a block template: the accumulator
    /// after 2WPD events, the block's transactions, and withdrawal
    /// bundle construction.
    fn compute_roots(
        &self,
        prev_main_hash: bitcoin::BlockHash,
        prev_side_hash: Option<types::BlockHash>,
        coinbase: &Coinbase,
        txs: &mut [Authorized<FilledTransaction>],
        merkle_root: types::MerkleRoot,
    ) -> Result<Vec<types::UtreexoNodeHash>, Error> {
        let coinbase_txid = Coinbase::compute_txid(
            &merkle_root,
            &prev_main_hash,
            prev_side_hash.as_ref(),
        );
        let two_way_peg_data =
            self.node.get_pending_two_way_peg_data(prev_main_hash)?;
        let (next_height, drop_due, tip_accumulator) = {
            let rotxn =
                self.node.env().read_txn().map_err(node::Error::from)?;
            let next_height = if let Some(prev_side_hash) = prev_side_hash {
                self.node
                    .archive()
                    .get_height(&rotxn, prev_side_hash)
                    .map_err(node::Error::from)?
                    + 1
            } else {
                0
            };
            let drop_due = self
                .node
                .state()
                .stale_pending_bundle_drop_due(&rotxn, next_height)
                .map_err(node::Error::from)?;
            let tip_accumulator = if let Some(prev_side_hash) = prev_side_hash {
                self.node
                    .archive()
                    .get_accumulator(&rotxn, prev_side_hash)
                    .map_err(node::Error::from)?
            } else {
                types::Accumulator::default()
            };
            (next_height, drop_due, tip_accumulator)
        };
        let filled_txs: Vec<FilledTransaction> =
            txs.iter().map(|tx| tx.transaction.clone()).collect();
        if two_way_peg_data.block_info.is_empty() && !drop_due {
            // Fast path: no 2WPD events and no stale-bundle drop, so
            // the post-events accumulator is the tip accumulator, and
            // tx proofs remain valid.
            let mut accumulator = tip_accumulator;
            let () = types::Body::modify_memforest(
                coinbase_txid,
                coinbase.outputs.as_slice(),
                &filled_txs,
                &mut accumulator.0,
            )?;
            let rotxn =
                self.node.env().read_txn().map_err(node::Error::from)?;
            let construction_diff = self
                .node
                .state()
                .simulate_withdrawal_bundle_construction(
                    &rotxn,
                    next_height,
                    &filled_txs,
                    coinbase,
                    coinbase_txid,
                )
                .map_err(node::Error::from)?;
            let () = accumulator.apply_diff(construction_diff)?;
            return Ok(accumulator.get_roots());
        }
        // Slow path: dry-run the full application in a scratch write
        // txn that is then aborted.
        let mut rwtxn = self
            .node
            .env()
            .write_txn()
            .map_err(|err| node::Error::DbEnv(err.into()))?;
        self.node
            .state()
            .connect_two_way_peg_data(&mut rwtxn, &two_way_peg_data)
            .map_err(node::Error::from)?;
        let mut accumulator = self
            .node
            .state()
            .get_accumulator(&rwtxn)
            .map_err(node::Error::from)?;
        // tx proofs were made against the pre-events accumulator;
        // regenerate them
        let mut body_outputs = HashMap::new();
        for tx in txs.iter_mut() {
            let transaction = &mut tx.transaction.transaction;
            self.node
                .state()
                .regenerate_proof(&rwtxn, &body_outputs, transaction)
                .map_err(node::Error::from)?;
            body_outputs.extend(transaction.outputs_by_outpoint());
        }
        let () = types::Body::modify_memforest(
            coinbase_txid,
            coinbase.outputs.as_slice(),
            &filled_txs,
            &mut accumulator.0,
        )?;
        let construction_diff = self
            .node
            .state()
            .simulate_withdrawal_bundle_construction(
                &rwtxn,
                next_height,
                &filled_txs,
                coinbase,
                coinbase_txid,
            )
            .map_err(node::Error::from)?;
        let () = accumulator.apply_diff(construction_diff)?;
        rwtxn.abort();
        Ok(accumulator.get_roots())
    }

    /// Assemble a block to blind merge mine. The caller requests BMM for
    /// `header.hash()` itself, and submits the block via `connect_block` once
    /// its BMM request is included in a mainchain block.
    pub async fn get_block_template(&self) -> Result<BlockTemplate, Error> {
        self.build_block_template(None).await
    }

    /// Connect a block for which a BMM request was included in the specified
    /// mainchain block. Returns `true` if it was accepted as the new tip.
    pub async fn connect_block(
        &self,
        block: types::Block,
        main_block_hash: bitcoin::BlockHash,
    ) -> Result<bool, Error> {
        let types::Block { header, body } = block;
        let accepted = self
            .node
            .submit_block(main_block_hash, &header, &body)
            .await?;
        if accepted {
            let () = self.update()?;
        }
        Ok(accepted)
    }

    /// Attempt to mine a sidechain block
    pub async fn mine(
        &self,
        fee: Option<bitcoin::Amount>,
    ) -> Result<(), Error> {
        let Some(miner) = self.miner.as_ref() else {
            return Err(Error::NoCusfMainchainWalletClient);
        };
        let BlockTemplate {
            bribe,
            header,
            body,
            ..
        } = self.build_block_template(fee).await?;
        let mut miner_write = miner.write().await;
        let bmm_txid = miner_write
            .attempt_bmm(bribe.to_sat(), 0, header, body)
            .await?;

        tracing::debug!(%bmm_txid, "mine: confirming BMM...");
        if let Some((main_hash, header, body)) =
            miner_write.confirm_bmm().await.inspect_err(|err| {
                tracing::error!(
                    "{:#}",
                    truthcoin_dc::util::ErrorChain::new(err)
                )
            })?
        {
            tracing::debug!(
                %main_hash, side_hash = %header.hash(), "mine: confirmed BMM, submitting block",
            );
            match self
                .node
                .submit_block(main_hash, &header, &body)
                .await
                .inspect_err(|err| {
                    tracing::error!(
                        "{:#}",
                        truthcoin_dc::util::ErrorChain::new(err)
                    )
                })? {
                true => {
                    tracing::debug!(
                         %main_hash, "mine: BMM accepted as new tip",
                    );
                }
                false => {
                    tracing::warn!(
                        %main_hash, "mine: BMM not accepted as new tip",
                    );
                }
            }
        }

        drop(miner_write);
        let () = self.update()?;

        self.node
            .regenerate_proof(&mut self.transaction.write())
            .inspect_err(|err| {
                tracing::error!("mine: unable to regenerate proof: {err:#}");
            })?;
        Ok(())
    }

    pub async fn deposit(
        &self,
        address: Address,
        amount: bitcoin::Amount,
        fee: bitcoin::Amount,
    ) -> Result<bitcoin::Txid, Error> {
        let Some(miner) = self.miner.as_ref() else {
            return Err(Error::NoCusfMainchainWalletClient);
        };
        let mut miner_write = miner.write().await;
        let txid = miner_write
            .cusf_mainchain_wallet
            .create_deposit_tx(address, amount.to_sat(), fee.to_sat())
            .await?;
        drop(miner_write);
        Ok(txid)
    }

    pub fn deposit_blocking(
        &self,
        address: Address,
        amount: bitcoin::Amount,
        fee: bitcoin::Amount,
    ) -> Result<bitcoin::Txid, Error> {
        self.runtime.block_on(self.deposit(address, amount, fee))
    }
}

impl Drop for App {
    // If only one reference exists (ie. within self), abort the wallet update
    // task. A dropped clone must not stop the task the other clones use.
    fn drop(&mut self) {
        // use `Arc::get_mut` since `Arc::into_inner` requires ownership of the
        // Arc, and cloning would increase the reference count
        if let Some(task) = Arc::get_mut(&mut self.task) {
            task.abort()
        }
    }
}

#[cfg(test)]
mod test {
    use std::{net::SocketAddr, time::Duration};

    use tokio::time::timeout;
    use tonic_health::ServingStatus;
    use truthcoin_dc::types::proto::mainchain::generated::validator_service_server;

    use crate::{
        app::{App, MainchainTransport},
        path_prefix::PathPrefix,
    };

    fn transport(addr: SocketAddr) -> MainchainTransport {
        let channel = tonic::transport::channel::Channel::from_shared(format!(
            "http://{addr}"
        ))
        .unwrap()
        .connect_lazy();
        PathPrefix::new(channel, "")
    }

    async fn serve_validator_service(addr: SocketAddr) {
        let (health_reporter, health_service) =
            tonic_health::server::health_reporter();
        let () = health_reporter
            .set_service_status(
                validator_service_server::SERVICE_NAME,
                ServingStatus::Serving,
            )
            .await;
        tokio::spawn(
            tonic::transport::Server::builder()
                .add_service(health_service)
                .serve(addr),
        );
    }

    /// The node may start before the mainchain node, so it waits for the
    /// validator service instead of an error.
    #[tokio::test]
    async fn wait_for_validator() -> anyhow::Result<()> {
        let reserved =
            reserve_port::ReservedSocketAddr::reserve_random_socket_addr()?;
        let addr = reserved.socket_addr();
        let url = format!("http://{addr}").parse()?;
        let mut proto_support =
            Box::pin(App::wait_for_proto_support(transport(addr), &url));
        assert!(
            timeout(Duration::from_secs(1), &mut proto_support)
                .await
                .is_err()
        );
        let () = serve_validator_service(addr).await;
        let proto_support =
            timeout(Duration::from_secs(30), proto_support).await??;
        assert!(!proto_support.miner);
        assert!(!proto_support.wallet);
        Ok(())
    }

    /// The host name of the mainchain node may resolve only after it starts
    #[tokio::test]
    async fn wait_for_an_unknown_host() -> anyhow::Result<()> {
        let url: url::Url = "http://mainchain.invalid:50051".parse()?;
        let channel =
            tonic::transport::channel::Channel::from_shared(url.to_string())?
                .connect_lazy();
        let proto_support = timeout(
            Duration::from_secs(10),
            App::wait_for_proto_support(PathPrefix::new(channel, ""), &url),
        )
        .await;
        assert!(proto_support.is_err());
        Ok(())
    }

    #[tokio::test]
    async fn return_a_tls_error() -> anyhow::Result<()> {
        let reserved =
            reserve_port::ReservedSocketAddr::reserve_random_socket_addr()?;
        let addr = reserved.socket_addr();
        let () = serve_validator_service(addr).await;
        let url: url::Url =
            format!("https://localhost:{}", addr.port()).parse()?;
        let channel =
            tonic::transport::channel::Channel::from_shared(url.to_string())?
                .tls_config(
                    tonic::transport::ClientTlsConfig::new()
                        .with_webpki_roots(),
                )?
                .connect_lazy();
        let res = timeout(
            Duration::from_secs(30),
            App::wait_for_proto_support(PathPrefix::new(channel, ""), &url),
        )
        .await?;
        assert!(res.is_err());
        Ok(())
    }
}
