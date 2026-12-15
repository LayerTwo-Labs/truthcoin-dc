use std::{
    collections::{BTreeMap, HashMap, HashSet},
    path::{Path, PathBuf},
};

use futures::{Stream, StreamExt};
use heed::types::{Bytes, SerdeBincode, U8, Unit};
use libes::EciesError;
use sneed::{
    DbError, Env, EnvError, RwTxnError, UnitKey, db::error as db_error,
};
use thiserror::Error;
use tokio_stream::{StreamMap, wrappers::WatchStream};
use transitive::Transitive;

use crate::{
    types::{
        Accumulator, Address, AmountOverflowError, AmountUnderflowError,
        CoinbaseTxid, EncryptionPubKey, GetValue, Hash, OutPoint, OutPointKey,
        Output, OutputContent, PointedOutput, RevealBallot, SpentOutput,
        Transaction, TxData, UtreexoError, UtreexoNodeHash, VERSION,
        VerifyingKey, Version,
        authorization::{self},
        channel::{ChannelId, ChannelRecord},
        hash,
        keys::Ecies,
    },
    util::Watchable,
};

pub mod bip32;
pub mod channels;
mod coins;
mod keys;
mod market;
#[cfg(test)]
mod test_util;
mod voting;

/// Inputs that spend `coins`, each with its utxo hash
fn spend_inputs(coins: HashMap<OutPoint, Output>) -> Vec<(OutPoint, Hash)> {
    coins
        .into_iter()
        .map(|(outpoint, output)| {
            let utxo_hash = hash(&PointedOutput { outpoint, output });
            (outpoint, utxo_hash)
        })
        .collect()
}

/// The outputs paying `listing_fees`, by decision period, into the listing
/// fee pools
fn listing_fee_outputs(listing_fees: &BTreeMap<u32, u64>) -> Vec<Output> {
    use crate::state::markets::payouts::generate_listing_pool_address;

    listing_fees
        .iter()
        .filter(|(_, sats)| **sats > 0)
        .map(|(&period, &sats)| Output {
            address: generate_listing_pool_address(period),
            content: OutputContent::ListingFees {
                period,
                amount: bitcoin::Amount::from_sat(sats),
            },
        })
        .collect()
}

fn outputs_value(outputs: &[Output]) -> Result<bitcoin::Amount, Error> {
    outputs
        .iter()
        .try_fold(bitcoin::Amount::ZERO, |total, output| {
            total.checked_add(output.get_value())
        })
        .ok_or_else(|| AmountOverflowError.into())
}

/// Where a funded transaction's change goes
#[derive(Clone, Copy)]
enum Change {
    /// No change output, because consensus settles the change
    Settled,
    /// A new wallet address
    NewAddress,
    To(Address),
}

/// How a funded transaction pays its miner
#[derive(Clone, Copy)]
enum Fee {
    /// `fee_rate` sat/byte of its size
    Rate(u64),
    /// The consensus fee of a trade or an amplify beta transaction
    Trade,
}

impl Fee {
    fn rate(fee_rate: u64) -> Result<Self, Error> {
        use crate::validation::MIN_FEERATE_SATS_PER_BYTE;

        if fee_rate < MIN_FEERATE_SATS_PER_BYTE {
            return Err(Error::FeeRateBelowMinimum {
                fee_rate,
                min: MIN_FEERATE_SATS_PER_BYTE,
            });
        }
        Ok(Self::Rate(fee_rate))
    }

    fn of(
        self,
        tx: &Transaction,
        actor_proof: bool,
    ) -> Result<bitcoin::Amount, Error> {
        match self {
            Self::Rate(fee_rate) => crate::validation::tx_size(tx, actor_proof)
                .map_err(Error::MeasureTx)?
                .checked_mul(fee_rate)
                .map(bitcoin::Amount::from_sat)
                .ok_or_else(|| AmountOverflowError.into()),
            Self::Trade => crate::validation::trade_miner_fee(tx, actor_proof)
                .map_err(Error::MeasureTx),
        }
    }

    /// Change below this costs more to spend than it holds
    fn dust(self) -> Result<bitcoin::Amount, Error> {
        match self {
            Self::Rate(fee_rate) => {
                let change = OutPoint::Regular {
                    txid: crate::types::Txid([0; 32]),
                    vout: 0,
                };
                crate::validation::input_size(&change)
                    .map_err(Error::MeasureTx)?
                    .checked_mul(fee_rate)
                    .map(bitcoin::Amount::from_sat)
                    .ok_or_else(|| AmountOverflowError.into())
            }
            Self::Trade => Ok(bitcoin::Amount::ZERO),
        }
    }
}

/// The address that a transaction's actor proof must prove, when no input
/// already proves it
fn actor_to_prove(
    transaction: &Transaction,
    input_addresses: &HashSet<Address>,
) -> Option<Address> {
    use crate::types::TransactionData;

    let actor = match &transaction.data {
        Some(TransactionData::Trade { trader, deltas, .. })
            if deltas.iter().any(|delta| delta.shares < 0) =>
        {
            *trader
        }
        Some(TransactionData::TransferReputation { sender, .. })
        | Some(TransactionData::SendShares { sender, .. }) => *sender,
        Some(TransactionData::ChannelClose { closer, .. }) => *closer,
        Some(TransactionData::ChannelOpen {
            parties, opening, ..
        }) => {
            *parties
                .iter()
                .zip(opening)
                .find(|(party, balance)| {
                    balance.holds_shares() && !input_addresses.contains(party)
                })?
                .0
        }
        Some(TransactionData::CancelOffer { offer }) => offer.seller,
        Some(TransactionData::SubmitBallot { voter, .. })
        | Some(TransactionData::RevealBallot { voter, .. }) => *voter,
        _ => return None,
    };
    (!input_addresses.contains(&actor)).then_some(actor)
}

/// A transaction spending `selected`, with a Utreexo proof of its confirmed
/// inputs
fn proven_tx(
    accumulator: &Accumulator,
    selected: SelectedCoins,
    outputs: Vec<Output>,
) -> Result<Transaction, Error> {
    let inputs = spend_inputs(selected.coins);
    let targets: Vec<UtreexoNodeHash> = inputs
        .iter()
        .filter(|(outpoint, _)| !selected.unconfirmed.contains(outpoint))
        .map(|(_, hash)| hash.into())
        .collect();
    let proof = accumulator.prove(&targets)?;
    Ok(Transaction {
        inputs: inputs.into(),
        proof,
        outputs: outputs.into(),
        data: None,
    })
}

/// A market transaction. The node adds the Utreexo proof on submit.
fn new_tx(inputs: Vec<(OutPoint, Hash)>, outputs: Vec<Output>) -> Transaction {
    Transaction {
        inputs: inputs.into(),
        proof: Default::default(),
        outputs: outputs.into(),
        data: None,
    }
}

/// Purpose (third path component) of each kind of wallet key
#[derive(Clone, Copy)]
#[repr(u32)]
enum KeyPurpose {
    TxSigning = 0,
    Encryption = 1,
    MessageSigning = 2,
}

#[derive(Clone, Debug)]
pub struct DecisionClaimInput {
    pub decision_type: crate::state::decisions::DecisionType,
    pub decisions: Vec<crate::types::DecisionClaimEntry>,
}

/// Input struct for creating a market.
///
/// Markets are defined using dimension bracket notation:
/// - Single binary decision: `[decision_id]`
/// - Multiple independent decisions: `[dec1,dec2,dec3]`
/// - Categorical (mutually exclusive): `[[dec1,dec2,dec3]]`
/// - Mixed dimensions: `[dec1,[dec2,dec3],dec4]`
///
/// `new_claims` lets the caller claim decisions in the same tx that
/// creates the market. Decision IDs referenced inside `dimensions` may
/// resolve to entries in `new_claims` instead of pre-existing chain state.
#[derive(Clone, Debug)]
pub struct CreateMarketInput {
    pub title: String,
    pub description: String,
    /// Dimension specification in bracket notation
    pub dimensions: String,
    /// Advanced: LMSR liquidity parameter controlling price sensitivity.
    /// Higher beta = more liquid = smaller price moves per trade.
    /// Mutually exclusive with initial_liquidity - specify one or the other.
    pub beta: Option<f64>,
    pub trading_fee: Option<f64>,
    pub step_fee_sats: Option<u64>,
    /// Initial liquidity in satoshis to fund the market (recommended).
    /// Beta is derived: β = liquidity / ln(num_outcomes)
    /// Mutually exclusive with beta - specify one or the other.
    pub initial_liquidity: Option<u64>,
    pub category_option_counts: Option<Vec<usize>>,
    pub tx_pow_hash_selector: Option<u8>,
    pub tx_pow_ordering: Option<u8>,
    pub tx_pow_difficulty: Option<u8>,
    /// Decisions to claim inside this market creation tx. Empty for
    /// markets that reuse only already-claimed decisions.
    pub new_claims: Vec<crate::types::ClaimDecisionPayload>,
}

#[derive(Debug, Error)]
#[error("Message signature verification key {vk} does not exist")]
pub struct VkDoesNotExistError {
    vk: VerifyingKey,
}

#[allow(clippy::duplicated_attributes)]
#[derive(Debug, Error, Transitive)]
#[transitive(
    from(bip32::HardenedDeriveError, bip32::Error),
    from(bip32::NonHardenedDeriveError, bip32::Error),
    from(db_error::Delete, DbError),
    from(db_error::Get, DbError),
    from(db_error::Put, DbError)
)]
pub enum Error {
    #[error("address {address} does not exist")]
    AddressDoesNotExist { address: crate::types::Address },
    #[error(transparent)]
    AmountOverflow(#[from] AmountOverflowError),
    #[error(transparent)]
    AmountUnderflow(#[from] AmountUnderflowError),
    #[error("authorization error")]
    Authorization(#[from] crate::types::error::Authorization),
    #[error("fee rate {fee_rate} sat/byte is below the minimum {min}")]
    FeeRateBelowMinimum { fee_rate: u64, min: u64 },
    #[error("bip32 error")]
    Bip32(#[from] bip32::Error),
    #[error(transparent)]
    Channel(#[from] crate::state::channels::Error),
    #[error(transparent)]
    ChannelRefused(#[from] channels::Refusal),
    #[error(transparent)]
    Db(#[from] DbError),
    #[error("Database env error")]
    DbEnv(#[from] EnvError),
    #[error("Database write error")]
    DbWrite(#[from] RwTxnError),
    #[error("ECIES error: {:?}", .0)]
    Ecies(EciesError),
    #[error("Encryption pubkey {epk} does not exist")]
    EpkDoesNotExist { epk: EncryptionPubKey },
    #[error(
        "Incompatible DB version ({}). Please clear the DB (`{}`) and re-sync",
        .version,
        .db_path.display()
    )]
    IncompatibleVersion { version: Version, db_path: PathBuf },
    #[error("invalid private key")]
    InvalidPrivateKey(#[source] authorization::SignatureError),
    #[error("io error")]
    Io(#[from] std::io::Error),
    #[error("failed to measure the transaction")]
    MeasureTx(#[source] bincode::Error),
    #[error(
        "wallet does not have a seed (set with RPC `set-seed-from-mnemonic`)"
    )]
    NoSeed,
    #[error("not enough funds")]
    NotEnoughFunds,
    #[error("no transfer destination")]
    NoTransferDestination,
    #[error("utxo does not exist")]
    NoUtxo,
    #[error("failed to parse mnemonic seed phrase")]
    ParseMnemonic(#[source] bip39::ErrorKind),
    #[error("seed has already been set")]
    SeedAlreadyExists,
    #[error(transparent)]
    Utreexo(#[from] UtreexoError),
    #[error(transparent)]
    VkDoesNotExist(#[from] Box<VkDoesNotExistError>),
    #[error("Invalid decision ID: {reason}")]
    InvalidDecisionId { reason: String },
}

/// Number of addresses that the wallet watches past the last issued address.
/// A wallet restored from a seed finds coins on these addresses.
pub const ADDRESS_LOOKAHEAD: u32 = 20;

/// Index of the voter address. Issued addresses start after it.
const VOTER_ADDRESS_INDEX: u32 = 0;

/// Marker type for Wallet Env
pub struct WalletEnv;

type DatabaseUnique<KC, DC> = sneed::DatabaseUnique<KC, DC, WalletEnv>;
type RoTxn<'a> = sneed::RoTxn<'a, heed::AnyTls, WalletEnv>;
type RwTxn<'a> = sneed::RwTxn<'a, WalletEnv>;

/// The chain heights and the option that decide which coins a wallet may pick
#[derive(Clone, Copy, Debug)]
pub struct SpendOptions {
    /// Height of the sidechain block that will include the transaction
    pub spend_height: u32,
    /// Height of the mainchain tip
    pub main_height: u32,
    /// Mainchain blocks on top of a deposit before it is spendable
    pub deposit_maturity: u32,
    /// Lets the wallet pick its own unconfirmed change
    pub spend_zero_conf_change: bool,
}

/// The coins a wallet picked for a transaction.
pub struct SelectedCoins {
    pub total: bitcoin::Amount,
    pub coins: HashMap<OutPoint, Output>,
    /// The picked coins that no block carries yet. The accumulator holds no
    /// leaf for them, so a proof leaves them out.
    pub unconfirmed: HashSet<OutPoint>,
}

#[derive(Clone)]
pub struct Wallet {
    env: sneed::Env<heed::WithoutTls, WalletEnv>,
    // Seed is always [u8; 64], but due to serde not implementing serialize
    // for [T; 64], use heed's `Bytes`
    // TODO: Don't store the seed in plaintext.
    seed: DatabaseUnique<U8, Bytes>,
    /// Map each address to it's index
    address_to_index:
        DatabaseUnique<SerdeBincode<Address>, SerdeBincode<[u8; 4]>>,
    /// Sidechain heights for each coinbase txid
    coinbase_height:
        DatabaseUnique<SerdeBincode<CoinbaseTxid>, SerdeBincode<u32>>,
    /// Mainchain heights for each deposit txid
    deposit_mainchain_height:
        DatabaseUnique<SerdeBincode<bitcoin::Txid>, SerdeBincode<u32>>,
    /// Map each address index to an address. Holds the issued addresses and
    /// the `ADDRESS_LOOKAHEAD` addresses after them.
    index_to_address:
        DatabaseUnique<SerdeBincode<[u8; 4]>, SerdeBincode<Address>>,
    /// Index of the last address that the wallet issued or that received an
    /// output. 0 if there is no such address, because issued indexes start
    /// at 1.
    last_issued_index: DatabaseUnique<UnitKey, SerdeBincode<u32>>,
    utxos: DatabaseUnique<OutPointKey, SerdeBincode<Output>>,
    stxos: DatabaseUnique<OutPointKey, SerdeBincode<SpentOutput>>,
    /// Unconfirmed outputs that the wallet may spend. The node fills it from
    /// the mempool on every sync.
    unconfirmed_utxos: DatabaseUnique<OutPointKey, SerdeBincode<Output>>,
    /// Confirmed outputs that a mempool transaction already spends. Picking
    /// one again would make a double spend that the mempool refuses.
    mempool_spent_utxos: DatabaseUnique<OutPointKey, Unit>,
    _version: DatabaseUnique<UnitKey, SerdeBincode<Version>>,
    /// Map each encryption pubkey to it's index
    epk_to_index:
        DatabaseUnique<SerdeBincode<EncryptionPubKey>, SerdeBincode<[u8; 4]>>,
    /// Map each encryption key index to an encryption pubkey
    index_to_epk:
        DatabaseUnique<SerdeBincode<[u8; 4]>, SerdeBincode<EncryptionPubKey>>,
    /// Map each verifying key to it's index
    vk_to_index:
        DatabaseUnique<SerdeBincode<VerifyingKey>, SerdeBincode<[u8; 4]>>,
    /// Map each message signing key index to a verifying key
    index_to_vk:
        DatabaseUnique<SerdeBincode<[u8; 4]>, SerdeBincode<VerifyingKey>>,
    /// Sealed ballots this wallet committed to, keyed by commitment, kept
    /// until they are revealed
    sealed_ballots:
        DatabaseUnique<SerdeBincode<Hash>, SerdeBincode<RevealBallot>>,
    /// Private keys imported from outside the seed, keyed by their address
    imported_keys:
        DatabaseUnique<SerdeBincode<Address>, SerdeBincode<[u8; 32]>>,
    /// What each wallet party of a channel signed and holds
    channel_records: DatabaseUnique<
        SerdeBincode<(ChannelId, Address)>,
        SerdeBincode<ChannelRecord>,
    >,
    /// Channel openings this wallet built that wait for another wallet's
    /// actor proof
    pending_opens:
        DatabaseUnique<SerdeBincode<ChannelId>, SerdeBincode<Transaction>>,
}

impl Wallet {
    pub const NUM_DBS: u32 = 19;

    pub fn new(path: &Path) -> Result<Self, Error> {
        std::fs::create_dir_all(path)?;
        // Wallet data includes the BIP39 seed in plaintext today. Restrict the
        // directory so only the node user can read it (best-effort on Unix).
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let perms = std::fs::Permissions::from_mode(0o700);
            std::fs::set_permissions(path, perms)?;
        }
        let env = {
            use heed::EnvFlags;
            let mut env_open_options =
                heed::EnvOpenOptions::new().read_txn_without_tls();
            env_open_options
                // The wallet keeps every spent output, so a node that bids
                // for every mainchain block fills 10MB in weeks.
                .map_size(1024 * 1024 * 1024) // 1GB
                .max_dbs(Self::NUM_DBS);
            // Wallet durability flags:
            // - WRITE_MAP reduces copy overhead for writes.
            // - NO_READ_AHEAD improves random access on SSDs.
            //
            // Unlike the node state DB, we deliberately do NOT set NO_SYNC /
            // NO_META_SYNC / MAP_ASYNC here. The wallet stores the BIP39 seed
            // and spendable UTXO metadata that cannot be reconstructed from
            // the public chain alone after a crash; fsync on commit is the
            // correct durability trade-off.
            //
            // TODO: Don't store the seed in plaintext (encrypt at rest).
            #[cfg(not(windows))]
            let durable_flags = EnvFlags::WRITE_MAP | EnvFlags::NO_READ_AHEAD;
            // With WRITE_MAP, LMDB opens no sync handle for the meta page, but
            // a Windows commit without NO_SYNC writes the meta page to it.
            #[cfg(windows)]
            let durable_flags = EnvFlags::empty();
            unsafe { env_open_options.flags(durable_flags) };
            unsafe { Env::open(&env_open_options, path) }
                .map_err(EnvError::from)?
        };
        let mut rwtxn = env.write_txn().map_err(EnvError::from)?;
        let seed_db = DatabaseUnique::create(&env, &mut rwtxn, "seed")
            .map_err(EnvError::from)?;
        let address_to_index =
            DatabaseUnique::create(&env, &mut rwtxn, "address_to_index")
                .map_err(EnvError::from)?;
        let coinbase_height =
            DatabaseUnique::create(&env, &mut rwtxn, "coinbase_height")
                .map_err(EnvError::from)?;
        let deposit_mainchain_height = DatabaseUnique::create(
            &env,
            &mut rwtxn,
            "deposit_mainchain_height",
        )
        .map_err(EnvError::from)?;
        let index_to_address =
            DatabaseUnique::create(&env, &mut rwtxn, "index_to_address")
                .map_err(EnvError::from)?;
        let last_issued_index =
            DatabaseUnique::create(&env, &mut rwtxn, "last_issued_index")
                .map_err(EnvError::from)?;
        let utxos = DatabaseUnique::create(&env, &mut rwtxn, "utxos")
            .map_err(EnvError::from)?;
        let stxos = DatabaseUnique::create(&env, &mut rwtxn, "stxos")
            .map_err(EnvError::from)?;
        let unconfirmed_utxos =
            DatabaseUnique::create(&env, &mut rwtxn, "unconfirmed_utxos")
                .map_err(EnvError::from)?;
        let mempool_spent_utxos =
            DatabaseUnique::create(&env, &mut rwtxn, "mempool_spent_utxos")
                .map_err(EnvError::from)?;
        let version = DatabaseUnique::create(&env, &mut rwtxn, "version")
            .map_err(EnvError::from)?;
        let epk_to_index =
            DatabaseUnique::create(&env, &mut rwtxn, "epk_to_index")
                .map_err(EnvError::from)?;
        let index_to_epk =
            DatabaseUnique::create(&env, &mut rwtxn, "index_to_epk")
                .map_err(EnvError::from)?;
        let vk_to_index =
            DatabaseUnique::create(&env, &mut rwtxn, "vk_to_index")
                .map_err(EnvError::from)?;
        let index_to_vk =
            DatabaseUnique::create(&env, &mut rwtxn, "index_to_vk")
                .map_err(EnvError::from)?;
        let sealed_ballots =
            DatabaseUnique::create(&env, &mut rwtxn, "sealed_ballots")
                .map_err(EnvError::from)?;
        let imported_keys =
            DatabaseUnique::create(&env, &mut rwtxn, "imported_keys")
                .map_err(EnvError::from)?;
        let channel_records =
            DatabaseUnique::create(&env, &mut rwtxn, "channel_records")
                .map_err(EnvError::from)?;
        let pending_opens =
            DatabaseUnique::create(&env, &mut rwtxn, "pending_opens")
                .map_err(EnvError::from)?;
        match version.try_get(&rwtxn, &()).map_err(DbError::from)? {
            Some(db_version)
                if db_version
                    < Version {
                        major: 1,
                        minor: 0,
                        patch: 0,
                    } =>
            {
                return Err(Error::IncompatibleVersion {
                    version: db_version,
                    db_path: env.path().to_path_buf(),
                });
            }
            Some(_) => (),
            None => version
                .put(&mut rwtxn, &(), &*VERSION)
                .map_err(DbError::from)?,
        };
        let wallet = Self {
            env: env.clone(),
            seed: seed_db,
            address_to_index,
            coinbase_height,
            deposit_mainchain_height,
            index_to_address,
            last_issued_index,
            utxos,
            stxos,
            unconfirmed_utxos,
            mempool_spent_utxos,
            _version: version,
            epk_to_index,
            index_to_epk,
            vk_to_index,
            index_to_vk,
            sealed_ballots,
            imported_keys,
            channel_records,
            pending_opens,
        };
        // A wallet from before the lookahead issued every address it holds.
        if wallet
            .last_issued_index
            .try_get(&rwtxn, &())
            .map_err(DbError::from)?
            .is_none()
        {
            let last_index = wallet.last_derived_index(&rwtxn)?;
            wallet
                .last_issued_index
                .put(&mut rwtxn, &(), &last_index)
                .map_err(DbError::from)?;
        }
        if wallet
            .seed
            .try_get(&rwtxn, &0)
            .map_err(DbError::from)?
            .is_some()
        {
            wallet.derive_lookahead(&mut rwtxn)?;
        }
        rwtxn.commit().map_err(RwTxnError::from)?;
        Ok(wallet)
    }

    /// Overwrite the seed, or set it if it does not already exist.
    pub fn overwrite_seed(&self, seed: &[u8; 64]) -> Result<(), Error> {
        let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
        self.seed.put(&mut rwtxn, &0, seed).map_err(DbError::from)?;
        self.address_to_index
            .clear(&mut rwtxn)
            .map_err(DbError::from)?;
        self.index_to_address
            .clear(&mut rwtxn)
            .map_err(DbError::from)?;
        self.last_issued_index
            .put(&mut rwtxn, &(), &0)
            .map_err(DbError::from)?;
        self.utxos.clear(&mut rwtxn).map_err(DbError::from)?;
        self.stxos.clear(&mut rwtxn).map_err(DbError::from)?;
        self.unconfirmed_utxos
            .clear(&mut rwtxn)
            .map_err(DbError::from)?;
        self.mempool_spent_utxos
            .clear(&mut rwtxn)
            .map_err(DbError::from)?;
        self.sealed_ballots
            .clear(&mut rwtxn)
            .map_err(DbError::from)?;
        self.derive_lookahead(&mut rwtxn)?;
        rwtxn.commit().map_err(RwTxnError::from)?;
        Ok(())
    }

    pub fn has_seed(&self) -> Result<bool, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        Ok(self
            .seed
            .try_get(&rotxn, &0)
            .map_err(DbError::from)?
            .is_some())
    }

    /// Set the seed, if it does not already exist
    pub fn set_seed(&self, seed: &[u8; 64]) -> Result<(), Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        match self.seed.try_get(&rotxn, &0).map_err(DbError::from)? {
            Some(current_seed) => {
                if current_seed == seed {
                    Ok(())
                } else {
                    Err(Error::SeedAlreadyExists)
                }
            }
            None => {
                drop(rotxn);
                self.overwrite_seed(seed)
            }
        }
    }

    /// Set the seed from a mnemonic seed phrase,
    /// if the seed does not already exist
    pub fn set_seed_from_mnemonic(&self, mnemonic: &str) -> Result<(), Error> {
        let mnemonic =
            bip39::Mnemonic::from_phrase(mnemonic, bip39::Language::English)
                .map_err(Error::ParseMnemonic)?;
        let seed = bip39::Seed::new(&mnemonic, "");
        let seed_bytes: [u8; 64] = seed.as_bytes().try_into().unwrap();
        self.set_seed(&seed_bytes)
    }

    pub fn decrypt_msg(
        &self,
        encryption_pubkey: &EncryptionPubKey,
        ciphertext: &[u8],
    ) -> Result<Vec<u8>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let encryption_secret =
            self.get_encryption_secret_for_epk(&rotxn, encryption_pubkey)?;
        let res = Ecies::decrypt(&encryption_secret, ciphertext)
            .map_err(Error::Ecies)?;
        Ok(res)
    }

    /// Fund a transaction that spends `cost` plus its miner fee. `build`
    /// makes the transaction without change from coins covering the amount
    /// it is given, and returns the outputs it spends. Change is added only
    /// when it is worth more than the fee to spend it; otherwise the excess
    /// goes to the miner.
    fn fund_tx<T>(
        &self,
        cost: bitcoin::Amount,
        change: Change,
        fee: Fee,
        build: impl Fn(
            bitcoin::Amount,
        ) -> Result<(Transaction, Vec<Output>, T), Error>,
    ) -> Result<(Transaction, T), Error> {
        let dust = fee.dust()?;
        let mut paid = bitcoin::Amount::ZERO;
        loop {
            let spend = cost.checked_add(paid).ok_or(AmountOverflowError)?;
            let (mut tx, spent, extra) = build(spend)?;
            let excess = outputs_value(&spent)?
                .checked_sub(cost)
                .ok_or(Error::NotEnoughFunds)?;
            let input_addresses: HashSet<Address> =
                spent.iter().map(|output| output.address).collect();
            let actor_proof = actor_to_prove(&tx, &input_addresses).is_some();
            let sized_change_address = match change {
                Change::Settled => None,
                Change::NewAddress => Some(Address::ALL_ZEROS),
                Change::To(address) => Some(address),
            };
            if let Some(address) = sized_change_address {
                let mut with_change = tx.clone();
                with_change.outputs.0.push(Output {
                    address,
                    content: OutputContent::Value(bitcoin::Amount::ZERO),
                });
                let fee_with_change = fee.of(&with_change, actor_proof)?;
                if let Some(value) = excess
                    .checked_sub(fee_with_change)
                    .filter(|value| *value > dust)
                {
                    let address = match change {
                        Change::NewAddress => self.get_new_address()?,
                        Change::Settled | Change::To(_) => address,
                    };
                    tx.outputs.0.push(Output {
                        address,
                        content: OutputContent::Value(value),
                    });
                    return Ok((tx, extra));
                }
            }
            let fee_without_change = fee.of(&tx, actor_proof)?;
            if excess >= fee_without_change {
                return Ok((tx, extra));
            }
            paid = fee_without_change;
        }
    }

    /// Fund a transaction that `actor` signs at `fee_rate` sat/byte, and
    /// that pays `cost` besides its miner fee. The actor's own coins pay
    /// first, then any wallet coin, and the change goes back to the actor,
    /// so it can pay for the actor's next transactions.
    fn fund_actor_tx(
        &self,
        data: TxData,
        actor: Address,
        cost: bitcoin::Amount,
        fee_rate: u64,
        options: SpendOptions,
    ) -> Result<Transaction, Error> {
        let (tx, ()) = self.fund_tx(
            cost,
            Change::To(actor),
            Fee::rate(fee_rate)?,
            |spend| {
                let coins = match self
                    .select_bitcoins_from_address(spend, actor, options)
                {
                    Ok((_, coins)) => coins,
                    Err(Error::NotEnoughFunds) => {
                        self.select_coins(spend, options)?.coins
                    }
                    Err(err) => return Err(err),
                };
                let spent = coins.values().cloned().collect();
                let mut tx = new_tx(spend_inputs(coins), Vec::new());
                tx.data = Some(data.clone());
                Ok((tx, spent, ()))
            },
        )?;
        Ok(tx)
    }
}

impl Watchable<()> for Wallet {
    type WatchStream = std::pin::Pin<Box<dyn Stream<Item = ()> + Send>>;

    /// Get a signal that notifies whenever the wallet changes
    fn watch(&self) -> Self::WatchStream {
        let Self {
            env: _,
            seed,
            address_to_index,
            coinbase_height: _,
            deposit_mainchain_height: _,
            index_to_address,
            last_issued_index,
            utxos,
            stxos,
            unconfirmed_utxos,
            mempool_spent_utxos,
            _version: _,
            epk_to_index,
            index_to_epk,
            vk_to_index,
            index_to_vk,
            sealed_ballots,
            imported_keys,
            channel_records,
            pending_opens,
        } = self;
        let watchables = [
            seed.watch().clone(),
            address_to_index.watch().clone(),
            index_to_address.watch().clone(),
            last_issued_index.watch().clone(),
            utxos.watch().clone(),
            stxos.watch().clone(),
            unconfirmed_utxos.watch().clone(),
            mempool_spent_utxos.watch().clone(),
            epk_to_index.watch().clone(),
            index_to_epk.watch().clone(),
            vk_to_index.watch().clone(),
            index_to_vk.watch().clone(),
            sealed_ballots.watch().clone(),
            imported_keys.watch().clone(),
            channel_records.watch().clone(),
            pending_opens.watch().clone(),
        ];
        let streams = StreamMap::from_iter(
            watchables.into_iter().map(WatchStream::new).enumerate(),
        );
        let streams_len = streams.len();
        Box::pin(streams.ready_chunks(streams_len).map(|signals| {
            assert_ne!(signals.len(), 0);
            #[allow(clippy::unused_unit)]
            ()
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::types::Address;

    use crate::wallet::test_util::{issue_addresses, temp_wallet_dir};

    #[test]
    fn wallet_reopens_its_db() -> anyhow::Result<()> {
        let temp_dir = temp_dir::TempDir::with_prefix(format!(
            "wallet-reopen-{}-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos(),
            std::process::id()
        ))?;
        drop(Wallet::new(temp_dir.path())?);
        Wallet::new(temp_dir.path())?;
        Ok(())
    }

    #[test]
    fn overwrite_seed_resets_issued_addresses() -> anyhow::Result<()> {
        let dir = temp_wallet_dir("overwrite")?;
        let wallet = Wallet::new(&dir)?;
        wallet.set_seed(&[1u8; 64])?;
        let _: Address = wallet.get_new_address()?;
        let new_seed = [2u8; 64];
        wallet.overwrite_seed(&new_seed)?;
        assert_eq!(wallet.get_num_addresses()?, 0);
        assert_eq!(wallet.try_get_last_address()?, None);
        assert_eq!(
            wallet.get_addresses()?.len(),
            ADDRESS_LOOKAHEAD as usize + 1
        );
        assert_eq!(
            wallet.get_new_address()?,
            issue_addresses(&new_seed, 1)?[0]
        );

        drop(wallet);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
