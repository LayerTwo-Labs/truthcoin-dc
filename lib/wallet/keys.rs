//! Addresses, keys and signing

use std::collections::HashSet;

use bip32ish::U31;
use byteorder::{BigEndian, ByteOrder};
use fallible_iterator::FallibleIterator as _;
use sneed::{DbError, EnvError, RwTxnError};

use crate::types::{
    Address, AuthorizedTransaction, EncryptionPubKey, OutPointKey,
    THIS_SIDECHAIN, Transaction, VerifyingKey,
    authorization::{
        self, Authorization, Signature, SigningKey, get_address,
        rand_core::CryptoRng,
    },
};

use super::{
    ADDRESS_LOOKAHEAD, Error, KeyPurpose, RoTxn, RwTxn, VOTER_ADDRESS_INDEX,
    VkDoesNotExistError, Wallet, actor_to_prove,
};

impl Wallet {
    /// Get the issued addresses and the lookahead addresses.
    pub fn get_addresses(&self) -> Result<HashSet<Address>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let mut addresses: HashSet<_> = self
            .index_to_address
            .iter(&rotxn)
            .map_err(DbError::from)?
            .map(|(_, address)| Ok(address))
            .collect()
            .map_err(DbError::from)?;
        let imported: Vec<_> = self
            .imported_keys
            .iter_keys(&rotxn)
            .map_err(DbError::from)?
            .collect()
            .map_err(DbError::from)?;
        addresses.extend(imported);
        Ok(addresses)
    }

    /// Import a private key from outside the seed, and return its address.
    /// The seed does not back it up: restoring the seed elsewhere does not
    /// restore it.
    pub fn import_private_key(
        &self,
        secret: [u8; 32],
    ) -> Result<Address, Error> {
        if !self.has_seed()? {
            return Err(Error::NoSeed);
        }
        let signing_key = SigningKey::deserialize(&secret)
            .map_err(Error::InvalidPrivateKey)?;
        let address = get_address(&(&signing_key).into());
        let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
        self.imported_keys
            .put(&mut rwtxn, &address, &secret)
            .map_err(DbError::from)?;
        rwtxn.commit().map_err(RwTxnError::from)?;
        Ok(address)
    }

    pub(super) fn get_imported_signing_key(
        &self,
        rotxn: &RoTxn,
        address: &Address,
    ) -> Result<Option<SigningKey>, Error> {
        self.imported_keys
            .try_get(rotxn, address)
            .map_err(DbError::from)?
            .map(|secret| {
                SigningKey::deserialize(&secret)
                    .map_err(Error::InvalidPrivateKey)
            })
            .transpose()
    }

    pub fn authorize<R>(
        &self,
        rng: R,
        transaction: Transaction,
    ) -> Result<AuthorizedTransaction, Error>
    where
        R: CryptoRng,
    {
        self.authorize_with_actor(rng, transaction, None)
    }

    /// Sign a transaction's inputs. The actor proof is `actor_proof` when
    /// another wallet supplies it, and otherwise built from this wallet's
    /// keys.
    pub fn authorize_with_actor<R>(
        &self,
        mut rng: R,
        transaction: Transaction,
        actor_proof: Option<Authorization>,
    ) -> Result<AuthorizedTransaction, Error>
    where
        R: CryptoRng,
    {
        let txn = self.env.read_txn().map_err(EnvError::from)?;
        let mut authorizations = Vec::with_capacity(transaction.inputs.len());
        let mut input_addresses = HashSet::new();
        for (outpoint, _) in &transaction.inputs {
            let key = OutPointKey::from(outpoint);
            let spent_utxo =
                match self.utxos.try_get(&txn, &key).map_err(DbError::from)? {
                    Some(spent_utxo) => spent_utxo,
                    None => self
                        .unconfirmed_utxos
                        .try_get(&txn, &key)
                        .map_err(DbError::from)?
                        .ok_or(Error::NoUtxo)?,
                };
            input_addresses.insert(spent_utxo.address);
            let signing_key =
                self.get_signing_key_for_addr(&txn, &spent_utxo.address)?;
            let signature = crate::types::authorization::sign_tx(
                &mut rng,
                &signing_key,
                &transaction,
            )?;
            authorizations.push(Authorization {
                verifying_key: (&signing_key).into(),
                signature,
            });
        }
        let actor_proof = match actor_proof {
            Some(actor_proof) => Some(actor_proof),
            None => self.build_actor_proof(
                &mut rng,
                &txn,
                &transaction,
                &input_addresses,
            )?,
        }
        .map(Box::new);
        Ok(AuthorizedTransaction {
            authorizations,
            transaction,
            actor_proof,
        })
    }

    pub(super) fn build_actor_proof<R>(
        &self,
        rng: R,
        rotxn: &RoTxn,
        transaction: &Transaction,
        input_addresses: &std::collections::HashSet<Address>,
    ) -> Result<Option<Authorization>, Error>
    where
        R: CryptoRng,
    {
        let actor_addr = actor_to_prove(transaction, input_addresses);

        match actor_addr {
            Some(addr) => {
                let signing_key =
                    self.get_signing_key_for_addr(rotxn, &addr)?;
                let signature = crate::types::authorization::sign_tx(
                    rng,
                    &signing_key,
                    transaction,
                )?;
                Ok(Some(Authorization {
                    verifying_key: (&signing_key).into(),
                    signature,
                }))
            }
            None => Ok(None),
        }
    }

    /// Derives an address the wallet never used. A change output takes one of
    /// these, so two transactions never share a change address.
    pub fn get_new_address(&self) -> Result<Address, Error> {
        let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
        let index = self
            .last_issued_index
            .get(&rwtxn, &())
            .map_err(DbError::from)?
            + 1;
        self.last_issued_index
            .put(&mut rwtxn, &(), &index)
            .map_err(DbError::from)?;
        let _: bool = self.derive_lookahead(&mut rwtxn)?;
        let address = self
            .index_to_address
            .get(&rwtxn, &index.to_be_bytes())
            .map_err(DbError::from)?;
        rwtxn.commit().map_err(RwTxnError::from)?;
        Ok(address)
    }

    /// The address to receive at. Derives a new one only once the current one
    /// receives.
    pub fn get_receive_address(&self) -> Result<Address, Error> {
        if let Some(address) = self.try_get_last_address()? {
            let rotxn = self.env.read_txn().map_err(EnvError::from)?;
            if !self.address_received(&rotxn, &address)? {
                return Ok(address);
            }
        }
        self.get_new_address()
    }

    /// True when any output the wallet holds or held pays this address.
    pub(super) fn address_received(
        &self,
        rotxn: &RoTxn,
        address: &Address,
    ) -> Result<bool, Error> {
        let mut utxos = self.utxos.iter(rotxn).map_err(DbError::from)?;
        while let Some((_, output)) = utxos.next().map_err(DbError::from)? {
            if output.address == *address {
                return Ok(true);
            }
        }
        let mut stxos = self.stxos.iter(rotxn).map_err(DbError::from)?;
        while let Some((_, spent)) = stxos.next().map_err(DbError::from)? {
            if spent.output.address == *address {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Gets the latest issued address.
    pub fn try_get_last_address(&self) -> Result<Option<Address>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let index = self
            .last_issued_index
            .get(&rotxn, &())
            .map_err(DbError::from)?;
        if index == 0 {
            return Ok(None);
        }
        let address = self
            .index_to_address
            .get(&rotxn, &index.to_be_bytes())
            .map_err(DbError::from)?;
        Ok(Some(address))
    }

    /// Gets the latest issued address, or issues a new one if no
    /// addresses have already been issued.
    pub fn get_or_generate_last_address(&self) -> Result<Address, Error> {
        if let Some(address) = self.try_get_last_address()? {
            Ok(address)
        } else {
            self.get_new_address()
        }
    }

    /// Get the number of issued addresses.
    pub fn get_num_addresses(&self) -> Result<u32, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let index = self
            .last_issued_index
            .get(&rotxn, &())
            .map_err(DbError::from)?;
        Ok(index)
    }

    /// Get the issued addresses and the imported addresses, without the
    /// lookahead.
    pub fn get_issued_addresses(&self) -> Result<Vec<Address>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let last_issued_index = self
            .last_issued_index
            .get(&rotxn, &())
            .map_err(DbError::from)?;
        let mut addresses: Vec<_> = self
            .index_to_address
            .iter(&rotxn)
            .map_err(DbError::from)?
            .map(|(index, address)| Ok((BigEndian::read_u32(&index), address)))
            .take_while(|(index, _)| Ok(*index <= last_issued_index))
            .map(|(_, address)| Ok(address))
            .collect()
            .map_err(DbError::from)?;
        let imported: Vec<_> = self
            .imported_keys
            .iter_keys(&rotxn)
            .map_err(DbError::from)?
            .collect()
            .map_err(DbError::from)?;
        addresses.extend(imported);
        Ok(addresses)
    }

    /// Index of the last derived address, or 0 if there is none.
    pub(super) fn last_derived_index(
        &self,
        rotxn: &RoTxn,
    ) -> Result<u32, Error> {
        let last_index = self
            .index_to_address
            .last(rotxn)
            .map_err(DbError::from)?
            .map_or(0, |(index, _)| BigEndian::read_u32(&index));
        Ok(last_index)
    }

    /// Derive the xpriv at
    /// m/43'/1899'/<purpose>'/<SIDECHAIN_NUMBER>'/0'/index
    /// (m / bip43 purpose / eCash Token / purpose / sidechain number /
    /// account / index)
    pub(super) fn get_xpriv(
        &self,
        rotxn: &RoTxn,
        purpose: KeyPurpose,
        index: u32,
    ) -> Result<super::bip32::Xpriv, Error> {
        let seed = self
            .seed
            .try_get(rotxn, &0)
            .map_err(DbError::from)?
            .ok_or(Error::NoSeed)?;
        let mut xpriv = super::bip32::new_master_xpriv(seed);
        xpriv = xpriv.derive_hardened(U31::new(43).unwrap())?;
        xpriv = xpriv.derive_hardened(U31::new(1899).unwrap())?;
        xpriv = xpriv.derive_hardened(U31::new(purpose as u32).unwrap())?;
        xpriv =
            xpriv.derive_hardened(U31::new(THIS_SIDECHAIN as u32).unwrap())?;
        xpriv = xpriv.derive_hardened(U31::new(0).unwrap())?;
        match bip32ish::ChildIndex::from(index) {
            bip32ish::ChildIndex::Hardened { index } => {
                xpriv = xpriv.derive_hardened(index)?;
            }
            bip32ish::ChildIndex::NonHardened { index } => {
                xpriv = xpriv.derive_non_hardened(index)?;
            }
        }
        Ok(xpriv)
    }

    /// Derive the voter address, and each address up to `ADDRESS_LOOKAHEAD`
    /// past the last issued address. Returns true if it derived a new address.
    pub(super) fn derive_lookahead(
        &self,
        rwtxn: &mut RwTxn,
    ) -> Result<bool, Error> {
        let derive_voter = self
            .index_to_address
            .try_get(rwtxn, &VOTER_ADDRESS_INDEX.to_be_bytes())
            .map_err(DbError::from)?
            .is_none();
        if derive_voter {
            let _: Address = self.derive_address(rwtxn, VOTER_ADDRESS_INDEX)?;
        }
        let last_issued_index = self
            .last_issued_index
            .get(rwtxn, &())
            .map_err(DbError::from)?;
        let first_index = self.last_derived_index(rwtxn)? + 1;
        let last_index = last_issued_index + ADDRESS_LOOKAHEAD;
        for index in first_index..=last_index {
            let _: Address = self.derive_address(rwtxn, index)?;
        }
        Ok(derive_voter || first_index <= last_index)
    }

    pub(super) fn derive_address(
        &self,
        rwtxn: &mut RwTxn,
        index: u32,
    ) -> Result<Address, Error> {
        let signing_key = self.get_signing_key(rwtxn, index)?;
        let address = get_address(&(&signing_key).into());
        let index = index.to_be_bytes();
        self.index_to_address
            .put(rwtxn, &index, &address)
            .map_err(DbError::from)?;
        self.address_to_index
            .put(rwtxn, &address, &index)
            .map_err(DbError::from)?;
        Ok(address)
    }

    pub(super) fn get_signing_key(
        &self,
        rotxn: &RoTxn,
        index: u32,
    ) -> Result<SigningKey, Error> {
        let xpriv = self.get_xpriv(rotxn, KeyPurpose::TxSigning, index)?;
        let sk = SigningKey::from_scalar(xpriv.secret_scalar)
            .expect("expected secret scalar to be non-zero");
        Ok(sk)
    }

    /// Get the tx signing key that corresponds to the provided address
    pub(super) fn get_signing_key_for_addr(
        &self,
        rotxn: &RoTxn,
        address: &Address,
    ) -> Result<SigningKey, Error> {
        let Some(index) = self
            .address_to_index
            .try_get(rotxn, address)
            .map_err(DbError::from)?
        else {
            return self
                .get_imported_signing_key(rotxn, address)?
                .ok_or(Error::AddressDoesNotExist { address: *address });
        };
        let signing_key =
            self.get_signing_key(rotxn, BigEndian::read_u32(&index))?;
        // sanity check that signing key corresponds to address
        assert_eq!(*address, get_address(&(&signing_key).into()));
        Ok(signing_key)
    }

    pub(super) fn get_encryption_secret(
        &self,
        rotxn: &RoTxn,
        index: u32,
    ) -> Result<x25519_dalek::StaticSecret, Error> {
        let xpriv = self.get_xpriv(rotxn, KeyPurpose::Encryption, index)?;
        let secret = xpriv.secret_scalar.to_bytes().into();
        Ok(secret)
    }

    /// Get the encryption secret that corresponds to the provided encryption
    /// pubkey
    pub(super) fn get_encryption_secret_for_epk(
        &self,
        rotxn: &RoTxn,
        epk: &EncryptionPubKey,
    ) -> Result<x25519_dalek::StaticSecret, Error> {
        let epk_idx = self
            .epk_to_index
            .try_get(rotxn, epk)
            .map_err(DbError::from)?
            .ok_or(Error::EpkDoesNotExist { epk: *epk })?;
        let encryption_secret =
            self.get_encryption_secret(rotxn, BigEndian::read_u32(&epk_idx))?;
        // sanity check that encryption secret corresponds to epk
        assert_eq!(*epk, (&encryption_secret).into());
        Ok(encryption_secret)
    }

    pub(super) fn get_message_signing_key(
        &self,
        rotxn: &RoTxn,
        index: u32,
    ) -> Result<SigningKey, Error> {
        let xpriv = self.get_xpriv(rotxn, KeyPurpose::MessageSigning, index)?;
        let sk = SigningKey::from_scalar(xpriv.secret_scalar)
            .expect("expected secret scalar to be non-zero");
        Ok(sk)
    }

    /// Get the message signing key that corresponds to the provided
    /// verifying key
    pub(super) fn get_message_signing_key_for_vk(
        &self,
        rotxn: &RoTxn,
        vk: &VerifyingKey,
    ) -> Result<SigningKey, Error> {
        let Some(vk_idx) =
            self.vk_to_index.try_get(rotxn, vk).map_err(DbError::from)?
        else {
            return self
                .get_imported_signing_key(rotxn, &get_address(vk))?
                .filter(|signing_key| VerifyingKey::from(signing_key) == *vk)
                .ok_or_else(|| {
                    Box::new(VkDoesNotExistError { vk: *vk }).into()
                });
        };
        let signing_key =
            self.get_message_signing_key(rotxn, BigEndian::read_u32(&vk_idx))?;
        // sanity check that signing key corresponds to vk
        assert_eq!(*vk, (&signing_key).into());
        Ok(signing_key)
    }

    /// The address that votes and holds reputation: address index 0
    pub fn voter_address(&self) -> Result<Address, Error> {
        let mut txn = self.env.write_txn().map_err(EnvError::from)?;
        if let Some(address) = self
            .index_to_address
            .try_get(&txn, &VOTER_ADDRESS_INDEX.to_be_bytes())
            .map_err(DbError::from)?
        {
            txn.abort();
            return Ok(address);
        }
        let address = self.derive_address(&mut txn, VOTER_ADDRESS_INDEX)?;
        txn.commit().map_err(RwTxnError::from)?;
        Ok(address)
    }

    pub fn get_new_encryption_key(&self) -> Result<EncryptionPubKey, Error> {
        let mut txn = self.env.write_txn().map_err(EnvError::from)?;
        let index = match self.index_to_epk.last(&txn).map_err(DbError::from)? {
            Some((last_index, _)) => BigEndian::read_u32(&last_index) + 1,
            None => 0,
        };
        let encryption_secret = self.get_encryption_secret(&txn, index)?;
        let epk = (&encryption_secret).into();
        let index = index.to_be_bytes();
        self.index_to_epk
            .put(&mut txn, &index, &epk)
            .map_err(DbError::from)?;
        self.epk_to_index
            .put(&mut txn, &epk, &index)
            .map_err(DbError::from)?;
        txn.commit().map_err(RwTxnError::from)?;
        Ok(epk)
    }

    /// Get a new message verifying key
    pub fn get_new_verifying_key(&self) -> Result<VerifyingKey, Error> {
        let mut txn = self.env.write_txn().map_err(EnvError::from)?;
        let index = match self.index_to_vk.last(&txn).map_err(DbError::from)? {
            Some((last_index, _)) => BigEndian::read_u32(&last_index) + 1,
            None => 0,
        };
        let signing_key = self.get_message_signing_key(&txn, index)?;
        let vk = (&signing_key).into();
        let index = index.to_be_bytes();
        self.index_to_vk
            .put(&mut txn, &index, &vk)
            .map_err(DbError::from)?;
        self.vk_to_index
            .put(&mut txn, &vk, &index)
            .map_err(DbError::from)?;
        txn.commit().map_err(RwTxnError::from)?;
        Ok(vk)
    }

    pub fn sign_arbitrary_msg<R>(
        &self,
        rng: R,
        verifying_key: &VerifyingKey,
        msg: &str,
    ) -> Result<Signature, Error>
    where
        R: CryptoRng,
    {
        use authorization::{Dst, sign};
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let signing_key =
            self.get_message_signing_key_for_vk(&rotxn, verifying_key)?;
        let res = sign(rng, &signing_key, Dst::Arbitrary, msg.as_bytes());
        Ok(res)
    }

    pub fn sign_arbitrary_msg_as_addr<R>(
        &self,
        rng: R,
        address: &Address,
        msg: &str,
    ) -> Result<Authorization, Error>
    where
        R: CryptoRng,
    {
        use authorization::{Dst, sign};
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let signing_key = self.get_signing_key_for_addr(&rotxn, address)?;
        let signature = sign(rng, &signing_key, Dst::Arbitrary, msg.as_bytes());
        let verifying_key = (&signing_key).into();
        Ok(Authorization {
            verifying_key,
            signature,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use crate::types::{
        Address, OutPoint, Output, OutputContent, VerifyingKey,
        authorization::{self, SigningKey, get_address},
    };

    use crate::wallet::test_util::{issue_addresses, options, temp_wallet_dir};
    use crate::wallet::{ADDRESS_LOOKAHEAD, Error, Wallet};

    #[test]
    fn test_get_receive_address() -> anyhow::Result<()> {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let test_dir = std::env::temp_dir()
            .join(format!("truthcoin_dc_test_receive_{nanos}"));
        if test_dir.exists() {
            let _unused = std::fs::remove_dir_all(&test_dir);
        }

        let wallet = Wallet::new(&test_dir)?;
        wallet.set_seed(&[1u8; 64])?;

        // An address that never received comes back every time.
        let first = wallet.get_receive_address()?;
        for _ in 0..10 {
            assert_eq!(wallet.get_receive_address()?, first);
        }
        assert_eq!(wallet.get_num_addresses()?, 1);

        // A fresh address is still fresh, so a change output never reuses one.
        let fresh = wallet.get_new_address()?;
        assert_ne!(fresh, first);
        assert_eq!(wallet.get_num_addresses()?, 2);

        // The receive address moves on once it receives.
        let outpoint = OutPoint::Regular {
            txid: [0; 32].into(),
            vout: 0,
        };
        let output = Output {
            address: wallet.get_receive_address()?,
            content: OutputContent::Value(bitcoin::Amount::from_sat(1000)),
        };
        wallet.put_utxos(
            &HashMap::new(),
            &HashMap::new(),
            &HashMap::from([(outpoint, output)]),
        )?;
        let second = wallet.get_receive_address()?;
        assert_ne!(second, first);
        assert_eq!(wallet.get_receive_address()?, second);

        let _unused = std::fs::remove_dir_all(&test_dir);
        Ok(())
    }

    #[test]
    fn open_counts_old_addresses_as_issued() -> anyhow::Result<()> {
        let seed = [5u8; 64];
        let issued = issue_addresses(&seed, 3)?;

        // Make the DB of a wallet from before the lookahead: three issued
        // addresses and no `last_issued_index`.
        let dir = temp_wallet_dir("old")?;
        {
            let wallet = Wallet::new(&dir)?;
            wallet.set_seed(&seed)?;
            let mut rwtxn = wallet.env.write_txn()?;
            wallet.index_to_address.clear(&mut rwtxn)?;
            wallet.address_to_index.clear(&mut rwtxn)?;
            for (index, address) in (1u32..).zip(&issued) {
                let index = index.to_be_bytes();
                wallet.index_to_address.put(&mut rwtxn, &index, address)?;
                wallet.address_to_index.put(&mut rwtxn, address, &index)?;
            }
            assert!(wallet.last_issued_index.delete(&mut rwtxn, &())?);
            rwtxn.commit()?;
        }

        let wallet = Wallet::new(&dir)?;
        assert_eq!(wallet.get_num_addresses()?, 3);
        assert_eq!(wallet.try_get_last_address()?, Some(issued[2]));
        let mut expected = vec![wallet.voter_address()?];
        expected.extend(&issued);
        assert_eq!(wallet.get_issued_addresses()?, expected);
        assert_eq!(
            wallet.get_addresses()?.len(),
            3 + ADDRESS_LOOKAHEAD as usize + 1
        );

        drop(wallet);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_get_or_generate_last_address() -> anyhow::Result<()> {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let test_dir = std::env::temp_dir()
            .join(format!("truthcoin_dc_test_wallet_{nanos}"));

        // Ensure clean state
        if test_dir.exists() {
            let _unused = std::fs::remove_dir_all(&test_dir);
        }

        let wallet = Wallet::new(&test_dir)?;

        assert!(!wallet.has_seed()?);
        assert!(wallet.try_get_last_address()?.is_none());
        let seed = [1u8; 64];
        wallet.set_seed(&seed)?;
        assert!(wallet.has_seed()?);

        assert!(wallet.try_get_last_address()?.is_none());
        let addr1 = wallet.get_or_generate_last_address()?;

        let last = wallet.try_get_last_address()?;
        assert_eq!(last, Some(addr1));

        let addr2 = wallet.get_or_generate_last_address()?;
        assert_eq!(addr1, addr2);

        let addr3 = wallet.get_new_address()?;
        assert_ne!(addr1, addr3);

        let last = wallet.try_get_last_address()?;
        assert_eq!(last, Some(addr3));

        let addr4 = wallet.get_or_generate_last_address()?;
        assert_eq!(addr3, addr4);

        // Clean up
        let _unused = std::fs::remove_dir_all(&test_dir);
        Ok(())
    }

    #[test]
    fn imported_key_signs_like_a_seed_key() -> anyhow::Result<()> {
        use authorization::{BatchVerificationContext, Dst};

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let test_dir = std::env::temp_dir()
            .join(format!("truthcoin_dc_test_imported_key_{nanos}"));
        let wallet = Wallet::new(&test_dir)?;
        let signing_key = SigningKey::new(&mut rand::rng());
        let verifying_key = VerifyingKey::from(&signing_key);
        let secret: [u8; 32] = signing_key.serialize().try_into().unwrap();

        assert!(matches!(
            wallet.import_private_key(secret),
            Err(Error::NoSeed)
        ));
        wallet.set_seed(&[4u8; 64])?;
        assert!(matches!(
            wallet.import_private_key([0xff; 32]),
            Err(Error::InvalidPrivateKey(_))
        ));
        let address = wallet.import_private_key(secret)?;
        assert_eq!(address, get_address(&verifying_key));
        assert_eq!(wallet.import_private_key(secret)?, address);
        assert!(wallet.get_addresses()?.contains(&address));

        let outpoint = OutPoint::Regular {
            txid: [9; 32].into(),
            vout: 0,
        };
        wallet.put_utxos(
            &HashMap::new(),
            &HashMap::new(),
            &HashMap::from([(
                outpoint,
                Output {
                    address,
                    content: OutputContent::Value(bitcoin::Amount::from_sat(
                        5_000,
                    )),
                },
            )]),
        )?;
        let tx = wallet.transfer_reputation(
            options(true),
            address,
            Address([5u8; 20]),
            crate::types::Votecoin(100_000),
            1,
        )?;
        let authorized = wallet.authorize(rand::rng(), tx)?;
        assert!(
            authorized
                .authorizations
                .iter()
                .map(|authorization| authorization.verifying_key)
                .eq([verifying_key])
        );
        authorization::verify_transaction(
            &BatchVerificationContext::new(&mut rand::rng()),
            &authorized,
        )?;

        let signature =
            wallet.sign_arbitrary_msg(rand::rng(), &verifying_key, "msg")?;
        assert!(authorization::verify(
            signature,
            &verifying_key,
            Dst::Arbitrary,
            b"msg"
        ));

        let _unused = std::fs::remove_dir_all(&test_dir);
        Ok(())
    }
}
