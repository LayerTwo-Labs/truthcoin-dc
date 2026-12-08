//! A node opens two channels on its own chain. In one a stale post is
//! punished, the block that punished it is invalidated, and it is punished
//! again. In the other the node's own post pays out by itself. Then the node
//! adopts a longer chain without any of it.

use std::collections::HashMap;

use bip300301_enforcer_integration_tests::{
    integration_test::deposit,
    setup::Sidechain as _,
    util::{AbortOnDrop, AsyncTrial, TestFailureCollector, TestFileRegistry},
};
use futures::{
    FutureExt as _, StreamExt as _, channel::mpsc, future::BoxFuture,
};
use tokio::time::sleep;
use tracing::Instrument as _;
use truthcoin_dc::types::{
    GetValue as _, OutPoint, Output, OutputContent, Transaction, TxData,
    channel::{
        CHANNEL_PAYOUT_DEPTH, ChannelBalance, ChannelState, ChannelStateType,
        Party,
    },
    hash,
    wallet::TransferDests,
};
use truthcoin_dc_app_rpc_api::{
    channels::{ChannelCloseRequest, ChannelOpenRequest},
    markets::{DimensionInput, MarketBuyRequest, MarketCreateRequest},
    node::{PrivateRpcClient as _, RpcClient as _},
    wallet::RpcClient as _,
};

use crate::{
    ibd::{check_peer_connection, setup},
    setup::PostSetup,
    util::BinPaths,
};

const CHANNEL_SHARES: u64 = 1_000;
const CHANNEL_SATS: [u64; 2] = [2_000, 13_000];
/// Blocks of the chain that wins
const SENDER_BLOCKS: u32 = 40;
const OWN_POST_WINDOW: u32 = 6;

async fn utxo_set(
    node: &PostSetup,
) -> anyhow::Result<HashMap<OutPoint, Output>> {
    Ok(node
        .rpc_client
        .list_utxos()
        .await?
        .into_iter()
        .map(|utxo| (utxo.outpoint, utxo.output))
        .collect())
}

async fn channel_reorg_task(
    bin_paths: BinPaths,
    res_tx: mpsc::UnboundedSender<anyhow::Result<()>>,
) -> anyhow::Result<()> {
    use bitcoin::Amount;
    const DEPOSIT_AMOUNT: Amount = Amount::from_sat(21_000_000);
    const DEPOSIT_FEE: Amount = Amount::from_sat(1_000_000);

    let (mut enforcer_post_setup, mut nodes) = setup(bin_paths, res_tx).await?;

    // The node's own chain: a deposit, a market, shares bought in it
    nodes.syncer.bmm(&mut enforcer_post_setup, 1).await?;
    let deposit_address = nodes.syncer.get_deposit_address().await?;
    let () = deposit(
        &mut enforcer_post_setup,
        &mut nodes.syncer,
        &deposit_address,
        DEPOSIT_AMOUNT,
        DEPOSIT_FEE,
    )
    .await?;
    let wallet = &nodes.syncer.rpc_client;
    wallet.refresh_wallet().await?;
    let period_index = wallet.getblockcount().await? / 10 + 3;
    let market_id = wallet
        .market_create(MarketCreateRequest {
            title: "Reorged market".to_owned(),
            description: "A market on a chain that loses".to_owned(),
            dimensions: vec![DimensionInput::New {
                period_index,
                decision_type: "binary".to_owned(),
                header: "Will this chain win?".to_owned(),
                description: None,
                option_0_label: None,
                option_1_label: None,
                option_labels: None,
                tags: None,
                min: None,
                max: None,
                increment: None,
            }],
            beta: None,
            trading_fee: None,
            step_fee_sats: None,
            initial_liquidity: Some(1_000_000),
            tx_pow_hash_selector: None,
            tx_pow_ordering: None,
            tx_pow_difficulty: None,
            fee_rate: None,
            max_listing_fee_sats: None,
        })
        .await?
        .market_id;
    // A close or a punish spends confirmed coins only: one coin for each
    let mut coins = std::collections::BTreeMap::new();
    for _ in 0..4 {
        coins.insert(wallet.get_new_address().await?, 100_000);
    }
    wallet
        .create_transfer_many(TransferDests(coins), None)
        .await?;
    nodes.syncer.bmm(&mut enforcer_post_setup, 1).await?;
    wallet.refresh_wallet().await?;
    wallet
        .market_buy(MarketBuyRequest {
            market_id: market_id.clone(),
            outcome_index: 0,
            shares_amount: 10 * CHANNEL_SHARES as i64,
            max_cost: Some(10_000_000),
            dry_run: None,
        })
        .await?;
    nodes.syncer.bmm(&mut enforcer_post_setup, 1).await?;
    wallet.refresh_wallet().await?;

    // One wallet holds both parties of the channel: the share holder and a
    // new address
    let mut hub = None;
    for address in wallet.get_wallet_addresses().await? {
        let holdings = wallet
            .market_positions(address, Some(market_id.clone()))
            .await?;
        if holdings
            .positions
            .iter()
            .any(|position| position.shares > 0)
        {
            hub = Some(address);
        }
    }
    let hub = hub.ok_or_else(|| anyhow::anyhow!("no address holds shares"))?;
    let customer = wallet.get_new_address().await?;
    let outcomes = wallet
        .market_get(market_id.clone())
        .await?
        .ok_or_else(|| anyhow::anyhow!("market not found"))?
        .outcomes
        .len();
    let balances = |hub_sats, customer_sats, customer_shares| {
        let shares = |held| {
            let mut shares = vec![0; outcomes];
            shares[0] = held;
            shares
        };
        [
            ChannelBalance {
                sats: hub_sats,
                shares: shares(CHANNEL_SHARES - customer_shares),
            },
            ChannelBalance {
                sats: customer_sats,
                shares: shares(customer_shares),
            },
        ]
    };
    let opened = wallet
        .channel_open(ChannelOpenRequest {
            market_id: market_id.clone(),
            parties: [hub, customer],
            opening: balances(CHANNEL_SATS[0], CHANNEL_SATS[1], 0),
            window: 6,
            fee_rate: None,
        })
        .await?;
    anyhow::ensure!(opened.txid.is_some());
    let channel_id = opened.channel_id;
    // A second channel between the same two parties
    let own_post_id = wallet
        .channel_open(ChannelOpenRequest {
            market_id: market_id.clone(),
            parties: [hub, customer],
            opening: balances(CHANNEL_SATS[0], CHANNEL_SATS[1], 0),
            window: OWN_POST_WINDOW,
            fee_rate: None,
        })
        .await?
        .channel_id;
    nodes.syncer.bmm(&mut enforcer_post_setup, 1).await?;
    wallet.refresh_wallet().await?;
    let step_fee_sats = wallet
        .channel_get(channel_id)
        .await?
        .ok_or_else(|| anyhow::anyhow!("the channel did not open"))?
        .step_fee_sats;

    // Off chain, one trade with its lock-in. Then the customer posts the
    // opening, two behind what it signed; its wallet refuses, so the post
    // is built by hand.
    let state = |number: u64| ChannelState {
        channel_id,
        number,
        r#type: ChannelStateType::Update,
        balances: balances(
            CHANNEL_SATS[0] + 300,
            CHANNEL_SATS[1] - 300 - step_fee_sats * (number - 1),
            100,
        ),
    };
    for (number, signer) in [(2, customer), (2, hub), (3, hub), (3, customer)] {
        let signed = wallet.channel_sign(state(number), signer).await?;
        wallet.channel_store(signed).await?;
    }
    let coin = wallet
        .get_wallet_utxos()
        .await?
        .into_iter()
        .filter(|utxo| {
            matches!(utxo.outpoint, OutPoint::Regular { .. })
                && utxo.output.content.is_value()
        })
        .max_by_key(|utxo| utxo.output.get_value())
        .ok_or_else(|| anyhow::anyhow!("the wallet holds no coin"))?;
    let stale_post = Transaction {
        inputs: vec![(coin.outpoint, hash(&coin))].into(),
        outputs: vec![Output {
            address: coin.output.address,
            content: OutputContent::Value(
                coin.output.get_value() - Amount::from_sat(2_000),
            ),
        }]
        .into(),
        data: Some(TxData::ChannelClose {
            channel_id,
            closer: customer,
            state: None,
        }),
        ..Default::default()
    };
    wallet.sign_transaction(stale_post, Some(true)).await?;
    // In the second channel the hub posts the opening, having signed
    // nothing else
    wallet
        .channel_close(ChannelCloseRequest {
            channel_id: own_post_id,
            closer: hub,
            state: None,
            accept: false,
            fee_rate: None,
        })
        .await?;
    nodes.syncer.bmm(&mut enforcer_post_setup, 1).await?;
    let pending = wallet
        .channel_get(channel_id)
        .await?
        .and_then(|channel| channel.pending)
        .ok_or_else(|| anyhow::anyhow!("the stale post is not pending"))?;
    anyhow::ensure!((pending.number, pending.poster) == (1, Party::One));

    // The wallet's watcher punishes the post for the other party
    sleep(std::time::Duration::from_secs(3)).await;
    nodes.syncer.bmm(&mut enforcer_post_setup, 1).await?;
    anyhow::ensure!(
        wallet.channel_get(channel_id).await?.is_none(),
        "the watcher did not punish the stale post"
    );

    // Without the block that punished it, the post stands again, and is
    // punished again
    let punished_in = wallet
        .get_best_sidechain_block_hash()
        .await?
        .ok_or_else(|| anyhow::anyhow!("no tip"))?;
    wallet.invalidate_block(punished_in).await?;
    anyhow::ensure!(
        wallet
            .channel_get(channel_id)
            .await?
            .is_some_and(|channel| channel.pending.is_some()),
        "the post did not outlive its punishment's block"
    );
    sleep(std::time::Duration::from_secs(3)).await;
    nodes.syncer.bmm(&mut enforcer_post_setup, 1).await?;
    anyhow::ensure!(
        wallet.channel_get(channel_id).await?.is_none(),
        "the post was not punished again"
    );

    // The hub's own post pays out by itself once it is buried past its
    // window, and not a block sooner
    let own_post = wallet
        .channel_get(own_post_id)
        .await?
        .and_then(|channel| channel.pending)
        .ok_or_else(|| anyhow::anyhow!("the hub's post is not pending"))?;
    let buried = own_post.height + OWN_POST_WINDOW + CHANNEL_PAYOUT_DEPTH;
    let blocks = wallet.getblockcount().await?;
    anyhow::ensure!(blocks < buried);
    nodes
        .syncer
        .bmm(&mut enforcer_post_setup, buried - blocks)
        .await?;
    anyhow::ensure!(
        wallet.channel_get(own_post_id).await?.is_some(),
        "the hub's post paid out before it was buried"
    );
    sleep(std::time::Duration::from_secs(3)).await;
    nodes.syncer.bmm(&mut enforcer_post_setup, 1).await?;
    anyhow::ensure!(
        wallet.channel_get(own_post_id).await?.is_none(),
        "the watcher did not pay out the hub's post"
    );
    let own_blocks = wallet.getblockcount().await?;
    anyhow::ensure!(own_blocks < SENDER_BLOCKS);
    tracing::info!(%own_blocks, "Own chain built, with a punished channel");

    // A longer chain with none of it
    nodes
        .sender
        .bmm(&mut enforcer_post_setup, SENDER_BLOCKS)
        .await?;
    let () = wallet.connect_peer(nodes.sender.net_addr().into()).await?;
    sleep(std::time::Duration::from_secs(1)).await;
    let () =
        check_peer_connection(&nodes.syncer, nodes.sender.net_addr().into())
            .await?;
    let mut adopted = false;
    for _ in 0..40 {
        if wallet.get_best_sidechain_block_hash().await?
            == nodes
                .sender
                .rpc_client
                .get_best_sidechain_block_hash()
                .await?
        {
            adopted = true;
            break;
        }
        sleep(std::time::Duration::from_millis(500)).await;
    }
    anyhow::ensure!(adopted, "the node did not adopt the longer chain");

    // Every block of the channel was disconnected: no channel, no market,
    // and the same outputs as the node that never saw them
    anyhow::ensure!(wallet.channel_get(channel_id).await?.is_none());
    anyhow::ensure!(wallet.channel_list(None).await?.is_empty());
    anyhow::ensure!(wallet.market_list().await?.is_empty());
    anyhow::ensure!(
        utxo_set(&nodes.syncer).await? == utxo_set(&nodes.sender).await?,
        "the reorged node's outputs differ from the other node's"
    );
    // The mempool takes the disconnected transactions back, one per channel
    let channel_txs = wallet
        .list_mempool()
        .await?
        .into_iter()
        .filter(|tx| tx.tx.channel_id() == Some(channel_id))
        .count();
    anyhow::ensure!(
        channel_txs <= 1,
        "the mempool holds {channel_txs} transactions for one channel"
    );
    // The wallet keeps what its parties signed, and the node still mines
    anyhow::ensure!(
        wallet
            .channel_record(channel_id, hub)
            .await?
            .is_some_and(|record| record.highest_signed() == 3)
    );
    sleep(std::time::Duration::from_secs(2)).await;
    nodes.syncer.bmm(&mut enforcer_post_setup, 1).await?;
    anyhow::ensure!(wallet.getblockcount().await? == SENDER_BLOCKS + 1);

    drop(nodes.syncer);
    drop(nodes.sender);
    drop(enforcer_post_setup.tasks);
    sleep(std::time::Duration::from_secs(1)).await;
    enforcer_post_setup.directories.base_dir.cleanup()?;
    Ok(())
}

async fn channel_reorg(bin_paths: BinPaths) -> anyhow::Result<()> {
    let (res_tx, mut res_rx) = mpsc::unbounded();
    let _test_task: AbortOnDrop<()> = tokio::task::spawn({
        let res_tx = res_tx.clone();
        async move {
            let res = channel_reorg_task(bin_paths, res_tx.clone()).await;
            let _send_err: Result<(), _> = res_tx.unbounded_send(res);
        }
        .in_current_span()
    })
    .into();
    res_rx.next().await.ok_or_else(|| {
        anyhow::anyhow!("Unexpected end of test task result stream")
    })?
}

/// A reorg disconnects a channel's opening, a stale post and its punishment
pub fn channel_reorg_trial(
    bin_paths: BinPaths,
    file_registry: TestFileRegistry,
    failure_collector: TestFailureCollector,
) -> AsyncTrial<BoxFuture<'static, anyhow::Result<()>>> {
    AsyncTrial::new(
        "channel_reorg",
        channel_reorg(bin_paths).boxed(),
        file_registry,
        failure_collector,
    )
}
