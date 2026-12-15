//! Fixtures shared by the wallet tests

use std::{collections::HashMap, path::PathBuf};

use crate::types::{
    Accumulator, Address, GetValue, OutPoint, Output, OutputContent,
    PointedOutput, transaction::outpoint::DEPOSIT_MATURITY,
};

use crate::types::Txid;
use crate::wallet::{Error, SpendOptions, Wallet};

pub(super) fn options(spend_zero_conf_change: bool) -> SpendOptions {
    SpendOptions {
        spend_height: 0,
        main_height: 0,
        deposit_maturity: DEPOSIT_MATURITY,
        spend_zero_conf_change,
    }
}

pub(super) fn temp_wallet_dir(name: &str) -> anyhow::Result<PathBuf> {
    use std::sync::atomic::{AtomicU32, Ordering};
    // Tests run in parallel, and the clock can give two of them one value.
    static COUNTER: AtomicU32 = AtomicU32::new(0);
    let count = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    Ok(std::env::temp_dir()
        .join(format!("truthcoin_test_{name}_{nanos}_{count}")))
}

/// Issue `count` addresses from a wallet with `seed`, and return them.
pub(super) fn issue_addresses(
    seed: &[u8; 64],
    count: u32,
) -> anyhow::Result<Vec<Address>> {
    let dir = temp_wallet_dir("issuer")?;
    let wallet = Wallet::new(&dir)?;
    wallet.set_seed(seed)?;
    let addresses = (0..count)
        .map(|_| wallet.get_new_address())
        .collect::<Result<_, _>>()?;
    drop(wallet);
    std::fs::remove_dir_all(&dir)?;
    Ok(addresses)
}

pub(super) fn utxo_to(
    address: Address,
    vout: u32,
) -> HashMap<OutPoint, Output> {
    HashMap::from([(
        OutPoint::Regular {
            txid: Txid([7; 32]),
            vout,
        },
        Output {
            address,
            content: OutputContent::Value(bitcoin::Amount::from_sat(1000)),
        },
    )])
}

pub(super) fn put_utxos(
    wallet: &Wallet,
    utxos: HashMap<OutPoint, Output>,
) -> Result<bool, Error> {
    wallet.put_utxos(&HashMap::new(), &HashMap::new(), &utxos)
}

pub(super) fn funded_wallet(
    name: &str,
    values_sats: &[u64],
) -> anyhow::Result<(std::path::PathBuf, Wallet, Accumulator)> {
    use crate::types::AccumulatorDiff;

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let test_dir =
        std::env::temp_dir().join(format!("truthcoin_dc_test_{name}_{nanos}"));
    if test_dir.exists() {
        let _unused = std::fs::remove_dir_all(&test_dir);
    }
    let wallet = Wallet::new(&test_dir)?;
    wallet.set_seed(&[2u8; 64])?;

    let mut utxos = HashMap::new();
    let mut diff = AccumulatorDiff::default();
    for (index, value_sats) in values_sats.iter().enumerate() {
        let outpoint = OutPoint::Regular {
            txid: [index as u8; 32].into(),
            vout: 0,
        };
        let output = Output {
            address: wallet.get_new_address()?,
            content: OutputContent::Value(bitcoin::Amount::from_sat(
                *value_sats,
            )),
        };
        let pointed = PointedOutput {
            outpoint,
            output: output.clone(),
        };
        diff.insert((&pointed).into());
        utxos.insert(outpoint, output);
    }
    wallet.put_utxos(&HashMap::new(), &HashMap::new(), &utxos)?;
    let mut accumulator = Accumulator::default();
    accumulator.apply_diff(diff)?;
    Ok((test_dir, wallet, accumulator))
}

pub(super) fn value_of(output: &Output) -> u64 {
    output.get_value().to_sat()
}
