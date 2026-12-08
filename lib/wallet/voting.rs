//! Ballots, reputation transfers and votecoin offers

use sneed::{DbError, EnvError, RwTxnError};

use crate::types::{
    Address, Hash, Output, OutputContent, RevealBallot, SignedOffer,
    Transaction, TxData, VotecoinOffer,
    authorization::{self, Authorization, Dst, rand_core::CryptoRng},
};

use super::{Change, Error, Fee, SpendOptions, Wallet, new_tx, spend_inputs};

impl Wallet {
    /// Seal a ballot. The ballot is stored before the commitment transaction
    /// is returned, so a broadcast commitment can always be revealed.
    pub fn submit_ballot<R>(
        &self,
        mut rng: R,
        voter: Address,
        votes: Vec<crate::types::BallotItem>,
        voting_period: u32,
        fee_rate: u64,
        options: SpendOptions,
    ) -> Result<Transaction, Error>
    where
        R: CryptoRng,
    {
        let mut salt = [0; 32];
        rng.fill_bytes(&mut salt);
        let ballot = RevealBallot {
            voter,
            voting_period,
            votes,
            salt,
        };
        let commitment = ballot.commitment();
        let data = TxData::SubmitBallot {
            voter: ballot.voter,
            voting_period,
            commitment,
        };
        let tx = self.fund_actor_tx(
            data,
            voter,
            bitcoin::Amount::ZERO,
            fee_rate,
            options,
        )?;
        let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
        self.sealed_ballots
            .put(&mut rwtxn, &commitment, &ballot)
            .map_err(DbError::from)?;
        rwtxn.commit().map_err(RwTxnError::from)?;
        Ok(tx)
    }

    /// Open a sealed ballot, funding its fee
    pub fn reveal_ballot(
        &self,
        ballot: RevealBallot,
        fee_rate: u64,
        options: SpendOptions,
    ) -> Result<Transaction, Error> {
        let voter = ballot.voter;
        let data = TxData::RevealBallot {
            voter,
            voting_period: ballot.voting_period,
            votes: ballot.votes,
            salt: ballot.salt,
        };
        self.fund_actor_tx(
            data,
            voter,
            bitcoin::Amount::ZERO,
            fee_rate,
            options,
        )
    }

    /// The sealed ballot with this commitment
    pub fn sealed_ballot(
        &self,
        commitment: &Hash,
    ) -> Result<Option<RevealBallot>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        Ok(self
            .sealed_ballots
            .try_get(&rotxn, commitment)
            .map_err(DbError::from)?)
    }

    pub fn transfer_reputation(
        &self,
        options: SpendOptions,
        voter_addr: Address,
        dest: Address,
        amount: crate::types::Votecoin,
        fee_rate: u64,
    ) -> Result<Transaction, Error> {
        let tx_data = crate::types::TransactionData::TransferReputation {
            sender: voter_addr,
            dest,
            amount,
        };
        self.fund_actor_tx(
            tx_data,
            voter_addr,
            bitcoin::Amount::ZERO,
            fee_rate,
            options,
        )
    }

    pub fn sign_offer<R>(
        &self,
        rng: R,
        offer: VotecoinOffer,
    ) -> Result<SignedOffer, Error>
    where
        R: CryptoRng,
    {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let signing_key =
            self.get_signing_key_for_addr(&rotxn, &offer.seller)?;
        let msg = offer.signing_message()?;
        let signature =
            authorization::sign(rng, &signing_key, Dst::VotecoinOffer, &msg);
        Ok(SignedOffer {
            offer,
            authorization: Authorization {
                verifying_key: (&signing_key).into(),
                signature,
            },
        })
    }

    pub fn take_offer(
        &self,
        offer: SignedOffer,
        buyer: Address,
        fee_rate: u64,
        options: SpendOptions,
    ) -> Result<Transaction, Error> {
        let price = offer.offer.price;
        let pay_to = offer.offer.pay_to;
        let data = TxData::TakeOffer {
            offer: Box::new(offer),
            buyer,
        };
        let payment = Output {
            address: pay_to,
            content: OutputContent::Value(price),
        };
        let (tx, ()) = self.fund_tx(
            price,
            Change::NewAddress,
            Fee::rate(fee_rate)?,
            |spend| {
                let selected = self.select_coins(spend, options)?;
                let mut tx = new_tx(
                    spend_inputs(selected.coins.clone()),
                    vec![payment.clone()],
                );
                tx.data = Some(data.clone());
                Ok((tx, selected.coins.into_values().collect(), ()))
            },
        )?;
        Ok(tx)
    }

    pub fn cancel_offer(
        &self,
        offer: VotecoinOffer,
        fee_rate: u64,
        options: SpendOptions,
    ) -> Result<Transaction, Error> {
        let seller = offer.seller;
        self.fund_actor_tx(
            TxData::CancelOffer { offer },
            seller,
            bitcoin::Amount::ZERO,
            fee_rate,
            options,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    use crate::types::{
        Address, GetValue, OutPoint, Output, OutputContent, Transaction, TxData,
    };

    use crate::wallet::test_util::options;
    use crate::wallet::{Error, Wallet};

    /// Ballot and reveal txs each pay their minimum fee; the ballot is stored.
    #[test]
    fn ballot_txs_pay_min_fee() -> anyhow::Result<()> {
        use crate::{types::BallotItem, validation::min_tx_fee};

        let temp_dir = temp_dir::TempDir::with_prefix(format!(
            "wallet-ballot-{}-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos(),
            std::process::id()
        ))?;
        let wallet = Wallet::new(temp_dir.path())?;
        wallet.set_seed(&[0x42; 64])?;
        let coin = Output {
            address: wallet.get_new_address()?,
            content: OutputContent::Value(bitcoin::Amount::from_sat(100_000)),
        };
        let outpoint = OutPoint::Regular {
            txid: crate::types::Txid([5; 32]),
            vout: 0,
        };
        wallet.put_utxos(
            &HashMap::new(),
            &HashMap::new(),
            &HashMap::from([(outpoint, coin.clone())]),
        )?;
        let fee_of = |tx: &Transaction| -> anyhow::Result<bitcoin::Amount> {
            anyhow::ensure!(tx.inputs.iter().map(|(op, _)| *op).eq([outpoint]));
            let value_out = tx
                .outputs
                .iter()
                .map(Output::get_value)
                .sum::<bitcoin::Amount>();
            Ok(coin.get_value() - value_out)
        };
        let votes = vec![BallotItem {
            decision_id_bytes: [0, 0, 0, 1],
            vote_value: 1.0,
        }];

        let voter_address = wallet.voter_address()?;
        let actor_proof = coin.address != voter_address;
        anyhow::ensure!(matches!(
            wallet.submit_ballot(
                rand::rng(),
                voter_address,
                votes.clone(),
                2,
                0,
                options(false),
            ),
            Err(Error::FeeRateBelowMinimum { .. })
        ));
        let tx = wallet.submit_ballot(
            rand::rng(),
            voter_address,
            votes.clone(),
            2,
            1,
            options(false),
        )?;
        anyhow::ensure!(fee_of(&tx)? == min_tx_fee(&tx, actor_proof)?);
        anyhow::ensure!(
            tx.outputs
                .iter()
                .all(|output| output.address == voter_address)
        );
        let Some(TxData::SubmitBallot { commitment, .. }) = tx.data else {
            anyhow::bail!("expected a sealed ballot, got {:?}", tx.data);
        };
        let ballot = wallet
            .sealed_ballot(&commitment)?
            .ok_or_else(|| anyhow::anyhow!("the sealed ballot is stored"))?;
        anyhow::ensure!(ballot.votes == votes);

        let reveal = wallet.reveal_ballot(ballot, 3, options(false))?;
        anyhow::ensure!(
            fee_of(&reveal)? == min_tx_fee(&reveal, actor_proof)? * 3
        );
        Ok(())
    }

    /// The node marks the inputs of a mempool transaction as mempool-spent.
    /// A second reputation transfer before a block must take another coin.
    #[test]
    fn reputation_transfer_skips_spent() -> anyhow::Result<()> {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let test_dir = std::env::temp_dir()
            .join(format!("truthcoin_dc_test_reputation_twice_{nanos}"));
        let wallet = Wallet::new(&test_dir)?;
        wallet.set_seed(&[3u8; 64])?;
        let voter = wallet.voter_address()?;
        let utxos: HashMap<OutPoint, Output> = [5_000, 4_000]
            .into_iter()
            .enumerate()
            .map(|(index, sats)| {
                let outpoint = OutPoint::Regular {
                    txid: [index as u8; 32].into(),
                    vout: 0,
                };
                let output = Output {
                    address: voter,
                    content: OutputContent::Value(bitcoin::Amount::from_sat(
                        sats,
                    )),
                };
                (outpoint, output)
            })
            .collect();
        wallet.put_utxos(&HashMap::new(), &HashMap::new(), &utxos)?;
        let dest = Address([5u8; 20]);

        let first = wallet.transfer_reputation(
            options(true),
            voter,
            dest,
            crate::types::Votecoin(100_000),
            1,
        )?;
        let first_inputs: HashSet<OutPoint> =
            first.inputs.iter().map(|(outpoint, _)| *outpoint).collect();
        wallet.set_mempool_view(&HashMap::new(), &first_inputs)?;
        let second = wallet.transfer_reputation(
            options(true),
            voter,
            dest,
            crate::types::Votecoin(100_000),
            1,
        )?;
        let second_inputs: HashSet<OutPoint> = second
            .inputs
            .iter()
            .map(|(outpoint, _)| *outpoint)
            .collect();
        anyhow::ensure!(
            first_inputs.is_disjoint(&second_inputs),
            "both transfers spend {:?}",
            first_inputs
                .intersection(&second_inputs)
                .collect::<Vec<_>>(),
        );

        let _unused = std::fs::remove_dir_all(&test_dir);
        Ok(())
    }
}
