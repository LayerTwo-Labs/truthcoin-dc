//! Fixtures shared by the tests of the block modules
use crate::state::markets::block::market::market_beta;
use crate::{
    math::trading,
    state::{State, markets::utxos::UtxoManager},
    types::{
        AccumulatorDiff, Address, FilledTransaction, GetValue as _, MerkleRoot,
        OutPoint, OutPointKey, Output, OutputContent, ShareDelta, TxData,
        state::MarketUtxoChanges,
    },
};
use sneed::{RoTxn, RwTxn};
use std::collections::{BTreeMap, HashMap};

pub(super) fn bitcoin_input(sats: u64) -> Output {
    Output {
        address: Address::ALL_ZEROS,
        content: OutputContent::Value(bitcoin::Amount::from_sat(sats)),
    }
}

pub(super) fn filled_tx(data: TxData, input_sats: u64) -> FilledTransaction {
    FilledTransaction {
        transaction: crate::types::Transaction {
            inputs: vec![(
                OutPoint::Regular {
                    txid: crate::types::Txid([0; 32]),
                    vout: 0,
                },
                [0; 32],
            )]
            .into(),
            data: Some(data),
            ..Default::default()
        },
        spent_utxos: vec![bitcoin_input(input_sats)],
        actor_address: None,
    }
}

pub(super) struct TradingFixture {
    pub(super) _dir: tempfile::TempDir,
    pub(super) env: sneed::Env,
    pub(super) state: State,
    pub(super) archive: crate::archive::Archive,
    pub(super) market: crate::state::Market,
    pub(super) tip: crate::types::BlockHash,
}

pub(super) fn trading_fixture() -> TradingFixture {
    use crate::archive::Archive;
    use crate::state::MarketBuilder;
    use crate::state::decisions::{Decision, DecisionId, DecisionType};
    use crate::state::markets::DimensionSpec;
    use bitcoin::hashes::Hash as _;

    let dir = tempfile::tempdir().unwrap();
    let mut opts = heed::EnvOpenOptions::new();
    opts.map_size(64 * 1024 * 1024)
        .max_dbs(State::NUM_DBS + Archive::NUM_DBS);
    let env = unsafe { sneed::Env::open(&opts, dir.path()) }.unwrap();
    let state = State::new(&env, Default::default(), true).unwrap();
    let archive = Archive::new(&env).unwrap();

    let decision_id = DecisionId::new(true, 0, 0).unwrap();
    let decision = Decision::new(
        Address::ALL_ZEROS.0,
        DecisionType::Binary,
        "Header".to_string(),
        "Desc".to_string(),
        None,
        None,
        vec![],
    )
    .unwrap();
    let mut market =
        MarketBuilder::new("Market".to_string(), Address::ALL_ZEROS)
            .with_dimensions(vec![DimensionSpec::Single(decision_id)])
            .build(0, None, &HashMap::from([(decision_id, decision)]))
            .unwrap();
    market.liquidity_base_sats = 10_000;
    market.shares = ndarray::Array1::from(vec![0, 20_000]);

    let header = crate::types::Header {
        merkle_root: MerkleRoot::default(),
        prev_side_hash: None,
        prev_main_hash: bitcoin::BlockHash::all_zeros(),
        roots: Vec::new(),
    };
    let tip = header.hash();
    let mut rwtxn = env.write_txn().unwrap();
    archive.put_header(&mut rwtxn, &header).unwrap();
    state.tip.put(&mut rwtxn, &(), &tip).unwrap();
    state.height.put(&mut rwtxn, &(), &0).unwrap();
    state.markets().add_market(&mut rwtxn, &market).unwrap();
    rwtxn.commit().unwrap();

    TradingFixture {
        _dir: dir,
        env,
        state,
        archive,
        market,
        tip,
    }
}

pub(super) fn buy_cost(market: &crate::state::Market, shares: i64) -> i64 {
    trading::quote_trade(
        &market.shares,
        &[ShareDelta {
            outcome_index: 0,
            shares,
        }],
        market_beta(market),
        market.trading_fee(),
    )
    .unwrap()
    .net_cost_sats
}

pub(super) fn utxo_set(
    state: &State,
    rotxn: &RoTxn,
) -> anyhow::Result<BTreeMap<OutPoint, Output>> {
    use fallible_iterator::FallibleIterator as _;
    let utxos = state
        .utxos
        .iter(rotxn)?
        .map(|(key, output)| Ok((OutPoint::from(key), output)))
        .collect()?;
    Ok(utxos)
}

/// The recorded creates and deletes must be exactly the change in the
/// UTXO set, so an indexer that applies them reaches the node's set
pub(super) fn ensure_changes_match(
    before: &BTreeMap<OutPoint, Output>,
    after: &BTreeMap<OutPoint, Output>,
    changes: &MarketUtxoChanges,
) -> anyhow::Result<()> {
    let mut replayed = before.clone();
    for utxo in &changes.creates {
        anyhow::ensure!(
            replayed
                .insert(utxo.outpoint, utxo.output.clone())
                .is_none(),
            "{:?} was in the UTXO set before its create",
            utxo.outpoint
        );
    }
    for utxo in &changes.deletes {
        anyhow::ensure!(
            replayed.remove(&utxo.outpoint).as_ref() == Some(&utxo.output),
            "{:?} was not in the UTXO set with its output before its \
             delete",
            utxo.outpoint
        );
    }
    anyhow::ensure!(
        &replayed == after,
        "the recorded changes do not reach the UTXO set of the node"
    );
    Ok(())
}

/// The trading fixture with `Address::ALL_ZEROS` holding the market's
/// 20 000 shares of outcome 1, and a funded treasury
pub(super) fn funded_trading_fixture(
    rwtxn: &mut RwTxn,
    state: &State,
    market: &crate::state::Market,
) -> anyhow::Result<AccumulatorDiff> {
    use crate::state::markets::generate_market_treasury_address;
    use crate::types::Txid;

    state.markets().add_shares_to_account(
        rwtxn,
        &Address::ALL_ZEROS,
        market.id,
        1,
        20_000,
        0,
    )?;
    let treasury = OutPoint::Regular {
        txid: Txid([8; 32]),
        vout: 0,
    };
    let mut diff = AccumulatorDiff::default();
    state.insert_utxo(
        rwtxn,
        &treasury,
        &Output {
            address: generate_market_treasury_address(&market.id),
            content: OutputContent::MarketFunds {
                market_id: market.id.0,
                amount: bitcoin::Amount::from_sat(40_000),
                is_fee: false,
            },
        },
        &mut diff,
    )?;
    state
        .markets()
        .set_market_funds_utxo(rwtxn, &market.id, false, &treasury)?;
    Ok(diff)
}

pub(super) fn vector_trade(
    market: &crate::state::Market,
    tip: crate::types::BlockHash,
    deltas: Vec<ShareDelta>,
    max_cost: i64,
    input_sats: u64,
) -> FilledTransaction {
    filled_tx(
        TxData::Trade {
            market_id: market.id,
            deltas,
            trader: Address::ALL_ZEROS,
            max_cost,
            tx_pow_nonce: None,
            prev_block_hash: tip,
        },
        input_sats,
    )
}

pub(super) fn sell_one_buy_zero() -> Vec<ShareDelta> {
    vec![
        ShareDelta {
            outcome_index: 0,
            shares: 1_000,
        },
        ShareDelta {
            outcome_index: 1,
            shares: -2_000,
        },
    ]
}

pub(super) fn send_shares(
    market: &crate::state::Market,
    shares: u64,
    sender: Address,
    dest: Address,
) -> FilledTransaction {
    filled_tx(
        TxData::SendShares {
            market_id: market.id,
            outcome_index: 1,
            shares,
            sender,
            dest,
            step_fee_sats: market.step_fee_sats,
        },
        1_000,
    )
}

pub(super) fn position(
    state: &State,
    rotxn: &RoTxn,
    address: &Address,
    market: &crate::state::Market,
) -> anyhow::Result<i64> {
    Ok(state
        .markets()
        .get_user_share_account(rotxn, address)?
        .and_then(|account| account.positions.get(&(market.id, 1)).copied())
        .unwrap_or(0))
}

pub(super) fn utxo(
    state: &State,
    rotxn: &RoTxn,
    outpoint: &OutPoint,
) -> Option<u64> {
    state
        .utxos
        .try_get(rotxn, &OutPointKey::from(outpoint))
        .unwrap()
        .map(|output| output.get_value().to_sat())
}
