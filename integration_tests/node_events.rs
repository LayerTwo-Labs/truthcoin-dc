//! Test that a `subscribe_events` subscriber receives mempool and tip changes

use std::time::Duration;

use bip300301_enforcer_integration_tests::{
    integration_test::{
        activate_sidechain, deposit, fund_enforcer, propose_sidechain,
    },
    setup::{
        Mode, Network, PreSetup as EnforcerPreSetup,
        SetupOpts as EnforcerSetupOpts, Sidechain as _,
    },
    util::{AbortOnDrop, AsyncTrial, TestFailureCollector, TestFileRegistry},
};
use bitcoin::Amount;
use futures::{
    FutureExt as _, StreamExt as _, channel::mpsc, future::BoxFuture,
};
use jsonrpsee::{core::client::Subscription, ws_client::WsClientBuilder};
use tokio::time::{sleep, timeout};
use tracing::Instrument as _;
use truthcoin_dc::types::{NodeEvent, transaction::outpoint::DEPOSIT_MATURITY};
use truthcoin_dc_app_rpc_api::{
    events::RpcClient as _, node::RpcClient as _, wallet::RpcClient as _,
};

use crate::{
    setup::{Init, PostSetup},
    util::BinPaths,
};

const DEPOSIT_AMOUNT: Amount = Amount::from_sat(21_000_000);
const DEPOSIT_FEE: Amount = Amount::from_sat(1_000_000);
const EVENT_TIMEOUT: Duration = Duration::from_secs(30);
const TRANSFER_AMOUNT: u64 = 1_000_000;

async fn next_event(
    events: &mut Subscription<NodeEvent>,
) -> anyhow::Result<NodeEvent> {
    let event = timeout(EVENT_TIMEOUT, events.next())
        .await?
        .ok_or_else(|| anyhow::anyhow!("the node closed the subscription"))??;
    Ok(event)
}

async fn node_events_task(
    bin_paths: BinPaths,
    res_tx: mpsc::UnboundedSender<anyhow::Result<()>>,
) -> anyhow::Result<()> {
    let mut enforcer_post_setup = {
        let enforcer_pre_setup =
            EnforcerPreSetup::new(&bin_paths.others, Network::Regtest)?;
        let setup_opts: EnforcerSetupOpts = Default::default();
        enforcer_pre_setup
            .setup(Mode::Mempool, setup_opts, res_tx.clone())
            .await?
    };
    let () = propose_sidechain::<PostSetup>(&mut enforcer_post_setup).await?;
    let () = activate_sidechain::<PostSetup>(&mut enforcer_post_setup).await?;
    let () = fund_enforcer::<PostSetup>(&mut enforcer_post_setup).await?;
    let mut sidechain = PostSetup::setup(
        Init::new(bin_paths.truthcoin()?.clone()),
        &enforcer_post_setup,
        res_tx,
    )
    .await?;
    let deposit_address = sidechain.get_deposit_address().await?;
    let () = deposit(
        &mut enforcer_post_setup,
        &mut sidechain,
        &deposit_address,
        DEPOSIT_AMOUNT,
        DEPOSIT_FEE,
    )
    .await?;
    let () = sidechain
        .bmm(&mut enforcer_post_setup, DEPOSIT_MATURITY)
        .await?;
    tracing::info!("Deposited to sidechain successfully");

    let ws_client = WsClientBuilder::default()
        .build(format!(
            "ws://127.0.0.1:{}",
            sidechain.reserved_ports.rpc.port()
        ))
        .await?;
    let mut events = ws_client.subscribe_events().await?;

    let dest = sidechain.rpc_client.get_new_address().await?;
    let txid = sidechain
        .rpc_client
        .create_transfer(dest, TRANSFER_AMOUNT, None)
        .await?;
    let NodeEvent::MempoolAdd { txid: added, tx } =
        next_event(&mut events).await?
    else {
        anyhow::bail!("expected MempoolAdd");
    };
    anyhow::ensure!(added == txid && tx.txid() == txid);
    tracing::info!(%txid, "Received the transfer as a mempool event");

    let block_count = sidechain.rpc_client.getblockcount().await?;
    let () = sidechain.bmm_single(&mut enforcer_post_setup).await?;
    let (mut new_tip, mut removed) = (false, false);
    while !(new_tip && removed) {
        match next_event(&mut events).await? {
            NodeEvent::NewTip {
                height: tip_height, ..
            } => {
                anyhow::ensure!(tip_height == block_count);
                new_tip = true;
            }
            NodeEvent::MempoolAdd { txid, .. } => {
                anyhow::bail!("unexpected MempoolAdd for {txid}")
            }
            NodeEvent::MempoolRemove { txid: removed_txid } => {
                anyhow::ensure!(removed_txid == txid);
                removed = true;
            }
        }
    }
    tracing::info!("Received the new tip and the mined transfer");

    drop(events);
    drop(ws_client);
    drop(sidechain);
    drop(enforcer_post_setup.tasks);
    // Wait for tasks to die
    sleep(Duration::from_secs(1)).await;
    enforcer_post_setup.directories.base_dir.cleanup()?;
    Ok(())
}

async fn node_events(bin_paths: BinPaths) -> anyhow::Result<()> {
    let (res_tx, mut res_rx) = mpsc::unbounded();
    let _test_task: AbortOnDrop<()> = tokio::task::spawn({
        let res_tx = res_tx.clone();
        async move {
            let res = node_events_task(bin_paths, res_tx.clone()).await;
            let _send_err: Result<(), _> = res_tx.unbounded_send(res);
        }
        .in_current_span()
    })
    .into();
    res_rx.next().await.ok_or_else(|| {
        anyhow::anyhow!("Unexpected end of test task result stream")
    })?
}

pub fn node_events_trial(
    bin_paths: BinPaths,
    file_registry: TestFileRegistry,
    failure_collector: TestFailureCollector,
) -> AsyncTrial<BoxFuture<'static, anyhow::Result<()>>> {
    AsyncTrial::new(
        "node_events",
        node_events(bin_paths).boxed(),
        file_registry,
        failure_collector,
    )
}
