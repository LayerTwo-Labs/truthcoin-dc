//! The wallet's view of its outputs, coin selection and plain payments

use std::collections::{BTreeMap, HashMap, HashSet};

use byteorder::{BigEndian, ByteOrder};
use fallible_iterator::FallibleIterator as _;
use sneed::{DbError, EnvError, RwTxnError};

use crate::types::{
    Accumulator, Address, AmountOverflowError, CoinbaseTxid, GetValue, InPoint,
    OutPoint, OutPointKey, Output, OutputContent, SpentOutput, Transaction,
    transaction::outpoint::COINBASE_MATURITY, wallet::Balance,
};

use super::{
    Change, Error, Fee, RoTxn, RwTxn, SelectedCoins, SpendOptions, Wallet,
    outputs_value, proven_tx,
};

impl Wallet {
    pub fn create_withdrawal(
        &self,
        accumulator: &Accumulator,
        options: SpendOptions,
        main_address: bitcoin::Address<bitcoin::address::NetworkUnchecked>,
        value: bitcoin::Amount,
        main_fee: bitcoin::Amount,
        fee_rate: u64,
    ) -> Result<Transaction, Error> {
        tracing::trace!(
            accumulator = %accumulator.0,
            fee_rate,
            ?main_address,
            main_fee = %main_fee.display_dynamic(),
            value = %value.display_dynamic(),
            "Creating withdrawal"
        );
        let fee = Fee::rate(fee_rate)?;
        let withdrawal = Output {
            address: self.get_new_address()?,
            content: OutputContent::Withdrawal {
                value,
                main_fee,
                main_address,
            },
        };
        let cost = withdrawal.get_value();
        let (tx, ()) =
            self.fund_tx(cost, Change::NewAddress, fee, |spend| {
                let selected = self.select_coins(spend, options)?;
                let spent = selected.coins.values().cloned().collect();
                let tx =
                    proven_tx(accumulator, selected, vec![withdrawal.clone()])?;
                Ok((tx, spent, ()))
            })?;
        Ok(tx)
    }

    pub fn create_transaction(
        &self,
        accumulator: &Accumulator,
        options: SpendOptions,
        address: Address,
        value: bitcoin::Amount,
        fee_rate: u64,
    ) -> Result<Transaction, Error> {
        self.create_transaction_many(
            accumulator,
            options,
            &BTreeMap::from([(address, value)]),
            fee_rate,
        )
    }

    /// Pay each address in `dests` at `fee_rate` sat/byte, and pay the
    /// change to a new address
    pub fn create_transaction_many(
        &self,
        accumulator: &Accumulator,
        options: SpendOptions,
        dests: &BTreeMap<Address, bitcoin::Amount>,
        fee_rate: u64,
    ) -> Result<Transaction, Error> {
        if dests.is_empty() {
            return Err(Error::NoTransferDestination);
        }
        let payments: Vec<Output> = dests
            .iter()
            .map(|(address, value)| Output {
                address: *address,
                content: OutputContent::Value(*value),
            })
            .collect();
        let cost = outputs_value(&payments)?;
        let (tx, ()) = self.fund_tx(
            cost,
            Change::NewAddress,
            Fee::rate(fee_rate)?,
            |spend| {
                let selected = self.select_coins(spend, options)?;
                let spent = selected.coins.values().cloned().collect();
                let tx = proven_tx(accumulator, selected, payments.clone())?;
                Ok((tx, spent, ()))
            },
        )?;
        Ok(tx)
    }

    /// Whether the coin at `outpoint` is mature at the heights in `options`
    pub(super) fn is_mature(
        &self,
        rotxn: &RoTxn,
        outpoint: &OutPoint,
        options: SpendOptions,
    ) -> Result<bool, Error> {
        match outpoint {
            OutPoint::Coinbase { txid, vout: _ } => {
                let coinbase_height = self.coinbase_height.get(rotxn, txid)?;
                Ok(options
                    .spend_height
                    .checked_sub(coinbase_height)
                    .is_some_and(|height_diff| {
                        height_diff >= COINBASE_MATURITY
                    }))
            }
            OutPoint::Deposit(bitcoin::OutPoint { txid, vout: _ }) => {
                let deposit_height =
                    self.deposit_mainchain_height.get(rotxn, txid)?;
                Ok(options.main_height.checked_sub(deposit_height).is_some_and(
                    |height_diff| height_diff >= options.deposit_maturity,
                ))
            }
            OutPoint::Regular { .. }
            | OutPoint::MarketFunds { .. }
            | OutPoint::Payout { .. }
            | OutPoint::UnsuccessfulWithdrawal { .. }
            | OutPoint::ListingFees { .. } => Ok(true),
        }
    }

    /// Remove each coin that is not mature at the heights in `options`
    pub fn retain_mature(
        &self,
        utxos: &mut HashMap<OutPoint, Output>,
        options: SpendOptions,
    ) -> Result<(), Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let mut immature = Vec::new();
        for outpoint in utxos.keys() {
            if !self.is_mature(&rotxn, outpoint, options)? {
                immature.push(*outpoint);
            }
        }
        for outpoint in immature {
            utxos.remove(&outpoint);
        }
        Ok(())
    }

    /// Pick mature coins worth at least `value`. A confirmed coin comes
    /// first, so a chain of unconfirmed transactions only forms when the
    /// confirmed coins fall short. Bitcoin Core orders its coin selection the
    /// same way.
    pub fn select_coins(
        &self,
        value: bitcoin::Amount,
        options: SpendOptions,
    ) -> Result<SelectedCoins, Error> {
        use rayon::prelude::ParallelSliceMut;
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let mempool_spent: HashSet<OutPointKey> = self
            .mempool_spent_utxos
            .iter_keys(&rotxn)
            .map_err(DbError::from)?
            .collect()
            .map_err(DbError::from)?;
        let mut utxos: Vec<_> = self
            .utxos
            .iter(&rotxn)
            .map_err(DbError::from)?
            .collect::<Vec<_>>()
            .map_err(DbError::from)?;
        utxos.retain(|(outpoint_key, _)| !mempool_spent.contains(outpoint_key));
        utxos.par_sort_unstable_by_key(|(_, output)| {
            std::cmp::Reverse(output.get_value())
        });
        let mut unconfirmed_utxos: Vec<_> = if options.spend_zero_conf_change {
            self.unconfirmed_utxos
                .iter(&rotxn)
                .map_err(DbError::from)?
                .collect()
                .map_err(DbError::from)?
        } else {
            Vec::new()
        };
        unconfirmed_utxos.par_sort_unstable_by_key(|(_, output)| {
            std::cmp::Reverse(output.get_value())
        });
        let confirmed_count = utxos.len();

        let mut selected = HashMap::new();
        let mut unconfirmed = HashSet::new();
        let mut total = bitcoin::Amount::ZERO;
        for (index, (outpoint_key, output)) in
            utxos.iter().chain(&unconfirmed_utxos).enumerate()
        {
            let outpoint: OutPoint = outpoint_key.into();
            if output.content.is_withdrawal()
                || output.content.is_market_funds()
                || !self.is_mature(&rotxn, &outpoint, options)?
            {
                continue;
            }
            if total > bitcoin::Amount::ZERO && total >= value {
                break;
            }
            total = total
                .checked_add(output.get_value())
                .ok_or(AmountOverflowError)?;
            selected.insert(outpoint, output.clone());
            if index >= confirmed_count {
                unconfirmed.insert(outpoint);
            }
        }
        if total < value {
            return Err(Error::NotEnoughFunds);
        }
        Ok(SelectedCoins {
            total,
            coins: selected,
            unconfirmed,
        })
    }

    pub fn delete_utxos(&self, outpoints: &[OutPoint]) -> Result<(), Error> {
        let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
        for outpoint in outpoints {
            let key = OutPointKey::from(outpoint);
            if !self.utxos.delete(&mut rwtxn, &key)? {
                continue;
            };
            match outpoint {
                OutPoint::Coinbase { txid, vout: _ } => {
                    self.coinbase_height.delete(&mut rwtxn, txid)?;
                }
                OutPoint::Deposit(bitcoin::OutPoint { txid, vout: _ }) => {
                    self.deposit_mainchain_height.delete(&mut rwtxn, txid)?;
                }
                OutPoint::Regular { .. }
                | OutPoint::MarketFunds { .. }
                | OutPoint::Payout { .. }
                | OutPoint::UnsuccessfulWithdrawal { .. }
                | OutPoint::ListingFees { .. } => (),
            }
        }
        rwtxn.commit().map_err(RwTxnError::from)?;
        Ok(())
    }

    pub fn spend_utxos(
        &self,
        spent: &[(OutPoint, InPoint)],
    ) -> Result<(), Error> {
        let mut txn = self.env.write_txn().map_err(EnvError::from)?;
        for (outpoint, inpoint) in spent {
            let key = OutPointKey::from(outpoint);
            let output =
                self.utxos.try_get(&txn, &key).map_err(DbError::from)?;
            if let Some(output) = output {
                self.utxos.delete(&mut txn, &key).map_err(DbError::from)?;
                let spent_output = SpentOutput {
                    output,
                    inpoint: *inpoint,
                };
                self.stxos
                    .put(&mut txn, &key, &spent_output)
                    .map_err(DbError::from)?;
            }
        }
        txn.commit().map_err(RwTxnError::from)?;
        Ok(())
    }

    /// Make the confirmed table say what the chain says. `utxos` is every
    /// output the chain holds for this wallet, and `spent` is what a block
    /// spent since the last call. Returns true if the wallet derived new
    /// addresses, which the caller must then scan.
    ///
    /// A block that disconnects takes an output off the chain without a spend,
    /// and it takes the utreexo leaf with it. A row that stays behind reads as
    /// confirmed, so `create_transaction` makes it a proof target and every
    /// send fails. Delete such a row here, where the chain's answer is known.
    pub fn sync_confirmed(
        &self,
        coinbase_heights: &HashMap<CoinbaseTxid, u32>,
        deposit_main_heights: &HashMap<bitcoin::Txid, u32>,
        utxos: &HashMap<OutPoint, Output>,
        spent: &[(OutPoint, InPoint)],
    ) -> Result<bool, Error> {
        let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
        for (coinbase_txid, height) in coinbase_heights {
            self.coinbase_height
                .put(&mut rwtxn, coinbase_txid, height)?;
        }
        for (deposit_txid, height) in deposit_main_heights {
            self.deposit_mainchain_height.put(
                &mut rwtxn,
                deposit_txid,
                height,
            )?;
        }
        for (outpoint, output) in utxos {
            self.utxos
                .put(&mut rwtxn, &OutPointKey::from(outpoint), output)
                .map_err(DbError::from)?;
        }
        let derived_new = self.issue_used_addresses(&mut rwtxn, utxos)?;
        for (outpoint, inpoint) in spent {
            let key = OutPointKey::from(outpoint);
            let Some(output) =
                self.utxos.try_get(&rwtxn, &key).map_err(DbError::from)?
            else {
                continue;
            };
            self.utxos.delete(&mut rwtxn, &key).map_err(DbError::from)?;
            let spent_output = SpentOutput {
                output,
                inpoint: *inpoint,
            };
            self.stxos
                .put(&mut rwtxn, &key, &spent_output)
                .map_err(DbError::from)?;
        }
        let stale: Vec<OutPointKey> = self
            .utxos
            .iter_keys(&rwtxn)
            .map_err(DbError::from)?
            .filter(|key| Ok(!utxos.contains_key(&key.into())))
            .collect()
            .map_err(DbError::from)?;
        for key in &stale {
            self.utxos.delete(&mut rwtxn, key).map_err(DbError::from)?;
        }
        rwtxn.commit().map_err(RwTxnError::from)?;
        Ok(derived_new)
    }

    /// Store the utxos. An output to an address in the lookahead marks that
    /// address and each address before it as issued, and moves the lookahead
    /// forward. Returns true if the wallet derived new addresses, which the
    /// caller must then scan.
    pub fn put_utxos(
        &self,
        coinbase_heights: &HashMap<CoinbaseTxid, u32>,
        deposit_main_heights: &HashMap<bitcoin::Txid, u32>,
        utxos: &HashMap<OutPoint, Output>,
    ) -> Result<bool, Error> {
        let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
        for (coinbase_txid, height) in coinbase_heights {
            self.coinbase_height
                .put(&mut rwtxn, coinbase_txid, height)?;
        }
        for (deposit_txid, height) in deposit_main_heights {
            self.deposit_mainchain_height.put(
                &mut rwtxn,
                deposit_txid,
                height,
            )?;
        }
        for (outpoint, output) in utxos {
            let key = OutPointKey::from(outpoint);
            self.utxos
                .put(&mut rwtxn, &key, output)
                .map_err(DbError::from)?;
        }
        let derived_new = self.issue_used_addresses(&mut rwtxn, utxos)?;
        rwtxn.commit().map_err(RwTxnError::from)?;
        Ok(derived_new)
    }

    /// Mark each address that an output of `utxos` pays, and each address
    /// before it, as issued, and move the lookahead forward. Returns true if
    /// the wallet derived new addresses.
    pub(super) fn issue_used_addresses(
        &self,
        rwtxn: &mut RwTxn,
        utxos: &HashMap<OutPoint, Output>,
    ) -> Result<bool, Error> {
        let mut last_used_index = 0;
        for output in utxos.values() {
            // A new seed between the scan and this write clears the index.
            if let Some(index) = self
                .address_to_index
                .try_get(rwtxn, &output.address)
                .map_err(DbError::from)?
            {
                last_used_index =
                    last_used_index.max(BigEndian::read_u32(&index));
            }
        }
        if last_used_index
            <= self
                .last_issued_index
                .get(rwtxn, &())
                .map_err(DbError::from)?
        {
            return Ok(false);
        }
        self.last_issued_index
            .put(rwtxn, &(), &last_used_index)
            .map_err(DbError::from)?;
        self.derive_lookahead(rwtxn)
    }

    /// The value the wallet holds. A confirmed output that a mempool
    /// transaction already spends counts for nothing, because the money left.
    ///
    /// An unconfirmed output always counts toward `total` and `unconfirmed`,
    /// the way Bitcoin Core always reports such value. It counts toward
    /// `available` only when `spend_zero_conf_change` lets the wallet take it.
    pub fn get_balance(
        &self,
        spend_zero_conf_change: bool,
    ) -> Result<Balance, Error> {
        let mut balance = Balance::default();
        let txn = self.env.read_txn().map_err(EnvError::from)?;
        let () = self
            .utxos
            .iter(&txn)
            .map_err(DbError::from)?
            .map_err(|err| DbError::from(err).into())
            .for_each(|(key, utxo)| {
                if self
                    .mempool_spent_utxos
                    .try_get(&txn, &key)
                    .map_err(DbError::from)?
                    .is_some()
                {
                    return Ok(());
                }
                let value = utxo.get_value();
                balance.total = balance
                    .total
                    .checked_add(value)
                    .ok_or(AmountOverflowError)?;
                if !utxo.content.is_withdrawal() {
                    balance.available = balance
                        .available
                        .checked_add(value)
                        .ok_or(AmountOverflowError)?;
                }
                Ok::<_, Error>(())
            })?;
        let () = self
            .unconfirmed_utxos
            .iter(&txn)
            .map_err(DbError::from)?
            .map_err(|err| DbError::from(err).into())
            .for_each(|(_, utxo)| {
                let value = utxo.get_value();
                balance.total = balance
                    .total
                    .checked_add(value)
                    .ok_or(AmountOverflowError)?;
                balance.unconfirmed = balance
                    .unconfirmed
                    .checked_add(value)
                    .ok_or(AmountOverflowError)?;
                if spend_zero_conf_change && !utxo.content.is_withdrawal() {
                    balance.available = balance
                        .available
                        .checked_add(value)
                        .ok_or(AmountOverflowError)?;
                }
                Ok::<_, Error>(())
            })?;
        Ok(balance)
    }

    /// Replace what the wallet knows about the mempool: the unconfirmed
    /// outputs it may spend, and the confirmed outputs a mempool transaction
    /// already spends. The node states both on every sync, so a wholesale
    /// replacement leaves no stale row behind when a transaction drops out.
    pub fn set_mempool_view(
        &self,
        unconfirmed: &HashMap<OutPoint, Output>,
        spent: &HashSet<OutPoint>,
    ) -> Result<(), Error> {
        let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
        self.unconfirmed_utxos
            .clear(&mut rwtxn)
            .map_err(DbError::from)?;
        self.mempool_spent_utxos
            .clear(&mut rwtxn)
            .map_err(DbError::from)?;
        for (outpoint, output) in unconfirmed {
            self.unconfirmed_utxos
                .put(&mut rwtxn, &OutPointKey::from(outpoint), output)
                .map_err(DbError::from)?;
        }
        for outpoint in spent {
            self.mempool_spent_utxos
                .put(&mut rwtxn, &OutPointKey::from(outpoint), &())
                .map_err(DbError::from)?;
        }
        rwtxn.commit().map_err(RwTxnError::from)?;
        Ok(())
    }

    pub fn get_mempool_spent_utxos(&self) -> Result<HashSet<OutPoint>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let outpoints: HashSet<OutPoint> = self
            .mempool_spent_utxos
            .iter_keys(&rotxn)
            .map_err(DbError::from)?
            .map(|key| Ok((&key).into()))
            .collect()
            .map_err(DbError::from)?;
        Ok(outpoints)
    }

    pub fn get_unconfirmed_utxos(
        &self,
    ) -> Result<HashMap<OutPoint, Output>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let utxos: HashMap<OutPoint, Output> = self
            .unconfirmed_utxos
            .iter(&rotxn)
            .map_err(DbError::from)?
            .map(|(key, output)| Ok((key.into(), output)))
            .collect()
            .map_err(DbError::from)?;
        Ok(utxos)
    }

    pub fn get_utxos(&self) -> Result<HashMap<OutPoint, Output>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let utxos: HashMap<OutPoint, Output> = self
            .utxos
            .iter(&rotxn)
            .map_err(DbError::from)?
            .map(|(key, output)| Ok((key.into(), output)))
            .collect()
            .map_err(DbError::from)?;
        Ok(utxos)
    }

    pub fn get_stxos(&self) -> Result<HashMap<OutPoint, SpentOutput>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let stxos: HashMap<OutPoint, SpentOutput> = self
            .stxos
            .iter(&rotxn)
            .map_err(DbError::from)?
            .map(|(key, stxo)| Ok((key.into(), stxo)))
            .collect()
            .map_err(DbError::from)?;
        Ok(stxos)
    }

    /// Pick coins of `address` worth at least `value`. A confirmed coin comes
    /// first, the same way as in `select_coins`.
    pub(super) fn select_bitcoins_from_address(
        &self,
        value: bitcoin::Amount,
        address: Address,
        options: SpendOptions,
    ) -> Result<(bitcoin::Amount, HashMap<OutPoint, Output>), Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let mempool_spent: HashSet<OutPointKey> = self
            .mempool_spent_utxos
            .iter_keys(&rotxn)
            .map_err(DbError::from)?
            .collect()
            .map_err(DbError::from)?;

        let mut bitcoin_utxos = Vec::with_capacity(16);
        let mut iter = self.utxos.iter(&rotxn).map_err(DbError::from)?;
        while let Some((outpoint, output)) =
            iter.next().map_err(DbError::from)?
        {
            let outpoint = OutPoint::from(outpoint);
            if output.address == address
                && output.content.is_value()
                && output.get_value() > bitcoin::Amount::ZERO
                && !mempool_spent.contains(&OutPointKey::from(&outpoint))
                && self.is_mature(&rotxn, &outpoint, options)?
            {
                bitcoin_utxos.push((outpoint, output));
            }
        }

        bitcoin_utxos.sort_unstable_by_key(
            |(_, output): &(OutPoint, Output)| {
                std::cmp::Reverse(output.get_value())
            },
        );
        if options.spend_zero_conf_change {
            let mut unconfirmed_utxos = Vec::new();
            let mut iter =
                self.unconfirmed_utxos.iter(&rotxn).map_err(DbError::from)?;
            while let Some((outpoint, output)) =
                iter.next().map_err(DbError::from)?
            {
                if output.address == address
                    && output.content.is_value()
                    && output.get_value() > bitcoin::Amount::ZERO
                {
                    unconfirmed_utxos.push((OutPoint::from(outpoint), output));
                }
            }
            unconfirmed_utxos.sort_unstable_by_key(
                |(_, output): &(OutPoint, Output)| {
                    std::cmp::Reverse(output.get_value())
                },
            );
            bitcoin_utxos.extend(unconfirmed_utxos);
        }

        let mut selected = HashMap::with_capacity(bitcoin_utxos.len().min(10));
        let mut total = bitcoin::Amount::ZERO;
        for (outpoint, output) in &bitcoin_utxos {
            total = total
                .checked_add(output.get_value())
                .ok_or(AmountOverflowError)?;
            selected.insert(*outpoint, output.clone());
            if total >= value {
                return Ok((total, selected));
            }
        }

        Err(Error::NotEnoughFunds)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap, HashSet};

    use crate::types::{
        Address, CoinbaseTxid, Network, OutPoint, Output, OutputContent,
        transaction::outpoint::{
            COINBASE_MATURITY, DEPOSIT_MATURITY, SIGNET_DEPOSIT_MATURITY,
        },
    };

    use crate::wallet::test_util::{
        funded_wallet, issue_addresses, options, put_utxos, temp_wallet_dir,
        utxo_to, value_of,
    };
    use crate::wallet::{ADDRESS_LOOKAHEAD, Error, SpendOptions, Wallet};

    /// A block that disconnects takes an output off the chain without a
    /// spend, and it takes the utreexo leaf with it. The confirmed row must go
    /// too, so the output moves to the unconfirmed side, where the proof code
    /// leaves it out.
    #[test]
    fn disconnect_unconfirms_output() -> anyhow::Result<()> {
        use crate::types::OutputContent;

        let temp_dir = temp_dir::TempDir::with_prefix(format!(
            "wallet-disconnect-{}-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos(),
            std::process::id()
        ))?;
        let wallet = Wallet::new(temp_dir.path())?;
        wallet.set_seed(&[0x99; 64])?;
        let address = wallet.get_new_address()?;
        let outpoint = OutPoint::Regular {
            txid: crate::types::hash(&[0u8; 32]).into(),
            vout: 0,
        };
        let output = Output {
            address,
            content: OutputContent::Value(bitcoin::Amount::from_sat(10_000)),
        };
        let held = HashMap::from([(outpoint, output.clone())]);

        wallet.sync_confirmed(&HashMap::new(), &HashMap::new(), &held, &[])?;
        anyhow::ensure!(wallet.get_utxos()?.len() == 1);

        // The chain drops the output, and no block spends it.
        wallet.sync_confirmed(
            &HashMap::new(),
            &HashMap::new(),
            &HashMap::new(),
            &[],
        )?;
        anyhow::ensure!(
            wallet.get_utxos()?.is_empty(),
            "the confirmed row must go when the chain drops the output",
        );

        // The transaction that made it sits in the mempool again.
        wallet.set_mempool_view(&held, &HashSet::new())?;
        let balance = wallet.get_balance(true)?;
        anyhow::ensure!(
            balance.unconfirmed == bitcoin::Amount::from_sat(10_000),
            "the output reads as unconfirmed, got {balance:?}",
        );
        anyhow::ensure!(
            balance.total == bitcoin::Amount::from_sat(10_000),
            "the wallet counts the output one time, got {balance:?}",
        );
        anyhow::ensure!(
            balance.available == bitcoin::Amount::from_sat(10_000),
            "the wallet may take it, got {balance:?}",
        );

        // With the option off the value still shows, and the wallet may not
        // take it. Bitcoin Core reports such value the same way.
        let balance = wallet.get_balance(false)?;
        anyhow::ensure!(
            balance.unconfirmed == bitcoin::Amount::from_sat(10_000)
                && balance.total == bitcoin::Amount::from_sat(10_000),
            "the value stays visible, got {balance:?}",
        );
        anyhow::ensure!(
            balance.available == bitcoin::Amount::ZERO,
            "the wallet may not take it, got {balance:?}",
        );
        anyhow::ensure!(
            wallet
                .select_coins(bitcoin::Amount::from_sat(1_000), options(false))
                .is_err(),
            "coin selection must refuse the unconfirmed coin",
        );

        // With the option on the wallet takes it, and marks it unconfirmed so
        // the proof leaves it out.
        let selected = wallet
            .select_coins(bitcoin::Amount::from_sat(1_000), options(true))?;
        anyhow::ensure!(
            selected.unconfirmed.contains(&outpoint),
            "the wallet takes the coin and marks it unconfirmed",
        );
        Ok(())
    }

    #[test]
    fn restored_wallet_finds_coins_on_unissued_addresses() -> anyhow::Result<()>
    {
        let seed = [3u8; 64];
        let issued = issue_addresses(&seed, 2 * ADDRESS_LOOKAHEAD + 1)?;

        let dir = temp_wallet_dir("restore")?;
        let wallet = Wallet::new(&dir)?;
        wallet.set_seed(&seed)?;
        assert_eq!(wallet.get_num_addresses()?, 0);
        let voter = wallet.voter_address()?;
        assert_eq!(wallet.get_issued_addresses()?, vec![voter]);
        let watched = wallet.get_addresses()?;
        assert_eq!(watched.len(), ADDRESS_LOOKAHEAD as usize + 1);
        assert!(watched.contains(&voter));

        // The last lookahead address receives coins.
        let first_coins = issued[ADDRESS_LOOKAHEAD as usize - 1];
        assert!(watched.contains(&first_coins));
        let farther = issued[2 * ADDRESS_LOOKAHEAD as usize - 1];
        assert!(!watched.contains(&farther));
        assert!(put_utxos(&wallet, utxo_to(first_coins, 0))?);
        assert_eq!(wallet.get_num_addresses()?, ADDRESS_LOOKAHEAD);
        assert_eq!(
            wallet.get_addresses()?.len(),
            2 * ADDRESS_LOOKAHEAD as usize + 1
        );

        // The next scan finds coins on an address of the new lookahead.
        assert!(wallet.get_addresses()?.contains(&farther));
        assert!(put_utxos(&wallet, utxo_to(farther, 1))?);
        assert_eq!(wallet.get_num_addresses()?, 2 * ADDRESS_LOOKAHEAD);
        assert_eq!(wallet.get_balance(false)?.total.to_sat(), 2000);

        // A scan that finds nothing new derives nothing.
        assert!(!put_utxos(&wallet, utxo_to(first_coins, 0))?);

        // The wallet does not issue an address that received coins again.
        assert_eq!(
            wallet.get_new_address()?,
            issued[2 * ADDRESS_LOOKAHEAD as usize]
        );
        let mut expected = vec![voter];
        expected.extend(&issued);
        assert_eq!(wallet.get_issued_addresses()?, expected);

        drop(wallet);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn coin_selection_stops_at_value() -> anyhow::Result<()> {
        for (values, value, total, count, takes_unconfirmed) in [
            (vec![1_000], 1_000, 1_000, 1, false),
            (vec![1_000], 1_001, 3_000, 2, true),
            (vec![0, 1_000], 0, 1_000, 1, false),
        ] {
            let temp_dir = temp_dir::TempDir::new()?;
            let wallet = Wallet::new(temp_dir.path())?;
            wallet.set_seed(&[4; 64])?;
            let address = wallet.get_new_address()?;
            let utxos = values
                .into_iter()
                .enumerate()
                .map(|(index, sats)| {
                    let outpoint = OutPoint::Regular {
                        txid: [0; 32].into(),
                        vout: index as u32,
                    };
                    let output = Output {
                        address,
                        content: OutputContent::Value(
                            bitcoin::Amount::from_sat(sats),
                        ),
                    };
                    (outpoint, output)
                })
                .collect();
            wallet.put_utxos(&HashMap::new(), &HashMap::new(), &utxos)?;
            let unconfirmed = OutPoint::Regular {
                txid: [1; 32].into(),
                vout: 0,
            };
            wallet.set_mempool_view(
                &HashMap::from([(
                    unconfirmed,
                    Output {
                        address,
                        content: OutputContent::Value(
                            bitcoin::Amount::from_sat(2_000),
                        ),
                    },
                )]),
                &HashSet::new(),
            )?;

            let selected = wallet.select_coins(
                bitcoin::Amount::from_sat(value),
                options(true),
            )?;
            assert_eq!(selected.total.to_sat(), total);
            assert_eq!(selected.coins.len(), count);
            assert_eq!(
                selected.unconfirmed.contains(&unconfirmed),
                takes_unconfirmed,
            );
        }
        Ok(())
    }

    /// `create_transaction_many` pays each destination, then wallet change.
    #[test]
    fn coin_selection_waits_for_maturity() -> anyhow::Result<()> {
        let temp_dir = temp_dir::TempDir::new()?;
        let wallet = Wallet::new(temp_dir.path())?;
        wallet.set_seed(&[5; 64])?;
        let address = wallet.get_new_address()?;
        let output = Output {
            address,
            content: OutputContent::Value(bitcoin::Amount::from_sat(1_000)),
        };
        let deposit_txid =
            <bitcoin::Txid as bitcoin::hashes::Hash>::from_byte_array([6; 32]);
        let coinbase_txid = CoinbaseTxid::from([7; 32]);
        let deposit = OutPoint::Deposit(bitcoin::OutPoint {
            txid: deposit_txid,
            vout: 0,
        });
        let coinbase = OutPoint::Coinbase {
            txid: coinbase_txid,
            vout: 0,
        };
        wallet.put_utxos(
            &HashMap::from([(coinbase_txid, 10)]),
            &HashMap::from([(deposit_txid, 100)]),
            &HashMap::from([(deposit, output.clone()), (coinbase, output)]),
        )?;
        let pick = |spend_height, main_height| {
            wallet.select_coins(
                bitcoin::Amount::from_sat(1),
                SpendOptions {
                    spend_height,
                    main_height,
                    deposit_maturity: DEPOSIT_MATURITY,
                    spend_zero_conf_change: false,
                },
            )
        };
        assert!(matches!(
            pick(10 + COINBASE_MATURITY - 1, 100 + DEPOSIT_MATURITY - 1),
            Err(Error::NotEnoughFunds)
        ));
        let selected = pick(10 + COINBASE_MATURITY, 0)?;
        assert_eq!(selected.coins.keys().collect::<Vec<_>>(), [&coinbase]);
        let selected = pick(0, 100 + DEPOSIT_MATURITY)?;
        assert_eq!(selected.coins.keys().collect::<Vec<_>>(), [&deposit]);
        let selected = wallet.select_coins(
            bitcoin::Amount::from_sat(1),
            SpendOptions {
                spend_height: 0,
                main_height: 100 + SIGNET_DEPOSIT_MATURITY,
                deposit_maturity: Network::Signet.deposit_maturity(),
                spend_zero_conf_change: false,
            },
        )?;
        assert_eq!(selected.coins.keys().collect::<Vec<_>>(), [&deposit]);
        let mut utxos = wallet.get_utxos()?;
        wallet.retain_mature(
            &mut utxos,
            SpendOptions {
                spend_height: 10 + COINBASE_MATURITY,
                main_height: 100 + DEPOSIT_MATURITY - 1,
                deposit_maturity: DEPOSIT_MATURITY,
                spend_zero_conf_change: false,
            },
        )?;
        assert_eq!(utxos.keys().collect::<Vec<_>>(), [&coinbase]);
        Ok(())
    }

    #[test]
    fn test_many_pays_each_address() -> anyhow::Result<()> {
        let (test_dir, wallet, accumulator) =
            funded_wallet("transfer_many", &[10_000])?;

        let dests = BTreeMap::from([
            (Address([1u8; 20]), bitcoin::Amount::from_sat(1000)),
            (Address([2u8; 20]), bitcoin::Amount::from_sat(2000)),
            (Address([3u8; 20]), bitcoin::Amount::from_sat(3000)),
        ]);
        let tx = wallet.create_transaction_many(
            &accumulator,
            options(true),
            &dests,
            1,
        )?;
        let fee = crate::validation::min_tx_fee(&tx, false)?.to_sat();

        let outputs = tx.outputs.as_slice();
        assert_eq!(outputs.len(), 4);
        for (index, (address, value)) in dests.iter().enumerate() {
            assert_eq!(outputs[index].address, *address);
            assert_eq!(value_of(&outputs[index]), value.to_sat());
        }
        let change = &outputs[3];
        assert_eq!(value_of(change), 10_000 - 1000 - 2000 - 3000 - fee);
        assert!(wallet.get_addresses()?.contains(&change.address));

        let _unused = std::fs::remove_dir_all(&test_dir);
        Ok(())
    }

    /// `create_transaction` yields one payment output plus wallet change.
    #[test]
    fn test_one_payment_and_change() -> anyhow::Result<()> {
        let (test_dir, wallet, accumulator) =
            funded_wallet("transfer_one", &[10_000])?;

        let dest = Address([4u8; 20]);
        let tx = wallet.create_transaction(
            &accumulator,
            options(true),
            dest,
            bitcoin::Amount::from_sat(1000),
            1,
        )?;
        let fee = crate::validation::min_tx_fee(&tx, false)?.to_sat();

        let outputs = tx.outputs.as_slice();
        assert_eq!(outputs.len(), 2);
        assert_eq!(outputs[0].address, dest);
        assert_eq!(value_of(&outputs[0]), 1000);
        assert_eq!(value_of(&outputs[1]), 10_000 - 1000 - fee);
        assert!(wallet.get_addresses()?.contains(&outputs[1].address));

        let _unused = std::fs::remove_dir_all(&test_dir);
        Ok(())
    }

    /// `create_transaction_many` rejects destinations whose sum overflows.
    #[test]
    fn test_many_rejects_overflow() -> anyhow::Result<()> {
        let (test_dir, wallet, accumulator) =
            funded_wallet("transfer_overflow", &[10_000])?;

        let half = bitcoin::Amount::from_sat(bitcoin::Amount::MAX.to_sat() / 2);
        let dests = BTreeMap::from([
            (Address([1u8; 20]), half),
            (Address([2u8; 20]), half + bitcoin::Amount::from_sat(2)),
        ]);
        let result = wallet.create_transaction_many(
            &accumulator,
            options(true),
            &dests,
            1,
        );
        assert!(matches!(result, Err(Error::AmountOverflow(_))));

        let _unused = std::fs::remove_dir_all(&test_dir);
        Ok(())
    }

    /// `create_transaction_many` rejects an empty destination map.
    #[test]
    fn test_many_needs_destination() -> anyhow::Result<()> {
        let (test_dir, wallet, accumulator) =
            funded_wallet("transfer_none", &[10_000])?;

        let result = wallet.create_transaction_many(
            &accumulator,
            options(true),
            &BTreeMap::new(),
            1,
        );
        assert!(matches!(result, Err(Error::NoTransferDestination)));

        let _unused = std::fs::remove_dir_all(&test_dir);
        Ok(())
    }

    /// `create_transaction_many` selects coins by the summed destination value.
    #[test]
    fn test_many_totals_values() -> anyhow::Result<()> {
        let (test_dir, wallet, accumulator) =
            funded_wallet("transfer_total", &[1000, 1000])?;

        let dests = BTreeMap::from([
            (Address([1u8; 20]), bitcoin::Amount::from_sat(600)),
            (Address([2u8; 20]), bitcoin::Amount::from_sat(600)),
        ]);
        // Each coin alone is too small, so the sum decides the selection.
        let tx = wallet.create_transaction_many(
            &accumulator,
            options(true),
            &dests,
            1,
        )?;
        let fee = crate::validation::min_tx_fee(&tx, false)?.to_sat();
        assert_eq!(tx.inputs.len(), 2);
        assert_eq!(value_of(&tx.outputs.as_slice()[2]), 2000 - 1200 - fee);

        let result = wallet.create_transaction_many(
            &accumulator,
            options(true),
            &dests,
            10,
        );
        assert!(matches!(result, Err(Error::NotEnoughFunds)));

        let _unused = std::fs::remove_dir_all(&test_dir);
        Ok(())
    }
}
