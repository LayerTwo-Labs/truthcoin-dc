use std::collections::HashSet;

use fallible_iterator::FallibleIterator as _;
use sneed::{DbError, EnvError, RwTxnError};

use super::{
    Change, Error, Fee, RoTxn, RwTxn, SpendOptions, Wallet, actor_to_prove,
    new_tx, spend_inputs,
};
use crate::{
    state::{
        channels::{Channel, CloseAction, Party, Signatures, check_opening},
        markets::MarketId,
    },
    types::{
        Address, AmountOverflowError, AuthorizedTransaction, GetAddress as _,
        Output, OutputContent, Transaction, TxData,
        authorization::{self, Authorization, Dst, rand_core::CryptoRng},
        channel::{
            CHANNEL_PAYOUT_DEPTH, ChannelBalance, ChannelId, ChannelRecord,
            ChannelState, ChannelStateType, ChannelTrade, SignedChannelState,
        },
    },
};

/// Why the wallet refuses a channel request that consensus might accept
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum Refusal {
    #[error("the wallet holds no key of a party")]
    NotAParty,
    #[error("the wallet has no record of this channel for this party")]
    NoRecord,
    #[error(
        "the record of this channel was restored, so this party neither \
         signs nor posts"
    )]
    Restored,
    #[error("the wallet has a record of this channel that was not restored")]
    RecordExists,
    #[error("the record holds a state the other party did not sign")]
    BadRecord,
    #[error("this party signed a close of the channel")]
    SignedClose,
    #[error("this party posted a state of the channel")]
    Posted,
    #[error("the channel has a pending close")]
    ClosePending,
    #[error("this party signed other contents at or above this number")]
    OtherContents,
    #[error("a close must not be numbered below a signed state")]
    CloseBelowSigned,
    #[error("this party holds other contents for this number")]
    ConflictsWithHeld,
    #[error("this party signed other contents for this number")]
    ConflictsWithSigned,
    #[error(
        "this party holds neither this number nor an agreed state of the one \
         before it"
    )]
    NotHeld,
    #[error("the state is more than one above what this party signed")]
    TooFarAhead,
    #[error("this party signed a state two or more above this post")]
    StalePost,
    #[error("not the opening of a channel")]
    NotAnOpening,
    #[error("the opening spends an output the wallet cannot see")]
    UnknownInput,
    #[error("the opening spends a coin of this wallet")]
    SpendsWalletCoin,
    #[error("the opening does not give this party the agreed balance")]
    WrongBalance,
    #[error("both parties put in shares and only one can be proven")]
    UnprovableShares,
    #[error("the other party's post is accepted only on request")]
    AcceptUnconfirmed,
    #[error("the channel has a transaction in the mempool or on chain")]
    ChannelInUse,
    #[error("the wallet built no opening for this channel")]
    NoPendingOpen,
    #[error("the actor proof is not that of the party that puts shares in")]
    BadActorProof,
}

/// What an opening needs to know of its market
#[derive(Clone, Copy, Debug)]
pub struct MarketTerms {
    /// Number of tradeable outcomes
    pub outcomes: usize,
    pub step_fee_sats: u64,
}

/// What a `ChannelOpen` fixes for the life of its channel
pub struct OpeningTerms {
    pub market_id: MarketId,
    pub parties: [Address; 2],
    /// The opening balance of each party, in the order of `parties`
    pub opening: [ChannelBalance; 2],
    /// Waiting period after a post, in blocks
    pub window: u32,
}

/// What a party asks of a `ChannelClose`
pub struct CloseTerms {
    pub closer: Address,
    /// A state signed by the other party: an update to post, or a close to
    /// pay out at once
    pub state: Option<SignedChannelState>,
    /// Pay out the other party's pending post whatever this party signed
    pub accept: bool,
}

/// A channel transaction this wallet built
pub struct ChannelTx {
    pub transaction: Transaction,
    /// Whether it posts a state for the wallet's party
    pub posts: bool,
}

/// An opening this wallet built
pub struct BuiltOpen {
    pub id: ChannelId,
    pub transaction: Transaction,
    /// The party of another wallet that must sign as the actor
    pub actor: Option<Address>,
}

/// A close or a punish may spend confirmed coins only: the mempool refuses
/// one that spends an unconfirmed output
fn confirmed_coins(options: SpendOptions) -> SpendOptions {
    SpendOptions {
        spend_zero_conf_change: false,
        ..options
    }
}

/// Keep the two entries with the highest numbers
fn keep_last_two<T>(entries: &mut Vec<T>, number: impl Fn(&T) -> u64) {
    entries.sort_by_key(|entry| std::cmp::Reverse(number(entry)));
    entries.truncate(2);
}

/// Two states of one signer that show it guilty, in the order a
/// `ChannelPunish` takes them
fn guilt_pair(
    channel: &Channel,
    id: ChannelId,
    held: &SignedChannelState,
    new: &SignedChannelState,
) -> Option<[SignedChannelState; 2]> {
    let shown = |first, second| {
        channel
            .punish_with(id, Some(first), second, Signatures::Trusted)
            .is_ok()
    };
    if shown(held, new) {
        Some([held.clone(), new.clone()])
    } else if shown(new, held) {
        Some([new.clone(), held.clone()])
    } else {
        None
    }
}

/// What a wallet party sends in answer to the state of its channel
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Answer {
    /// Show the other party guilty
    Punish {
        first: Option<Box<SignedChannelState>>,
        second: Box<SignedChannelState>,
    },
    /// Use a state above the other party's post that both parties signed:
    /// an update replaces the post, a close pays out
    Use(Box<SignedChannelState>),
    /// Pay out this party's own post, whose window has passed
    PayOut,
}

/// What `party` should send, given its record, for a channel as it stands
/// before the block at `height`. It never accepts the other party's post,
/// and never posts a state this party did not sign.
pub fn channel_answer(
    channel: &Channel,
    id: ChannelId,
    party: Party,
    record: &ChannelRecord,
    height: u32,
) -> Option<Answer> {
    if let Some(evidence) = &record.evidence {
        let [first, second] = evidence.as_ref().clone();
        return Some(Answer::Punish {
            first: Some(Box::new(first)),
            second: Box::new(second),
        });
    }
    let pending = channel.pending.as_ref()?;
    if pending.poster == party {
        let payable =
            height
                .checked_sub(CHANNEL_PAYOUT_DEPTH)
                .is_some_and(|buried| {
                    matches!(
                        channel.close_with(
                            id,
                            party,
                            None,
                            buried,
                            Signatures::Trusted
                        ),
                        Ok(CloseAction::PayOut(_))
                    )
                });
        return payable.then_some(Answer::PayOut);
    }
    let shows_guilt = |held: &&SignedChannelState| {
        channel
            .punish_with(id, None, held, Signatures::Trusted)
            .is_ok()
    };
    if let Some(second) = record.held.iter().find(shows_guilt) {
        return Some(Answer::Punish {
            first: None,
            second: Box::new(second.clone()),
        });
    }
    record
        .held
        .iter()
        .filter(|held| held.state.number > pending.number)
        .filter(|held| record.agrees(held))
        .max_by_key(|held| held.state.number)
        .map(|held| Answer::Use(Box::new(held.clone())))
}

impl Wallet {
    fn owns(&self, rotxn: &RoTxn, address: &Address) -> Result<bool, Error> {
        match self.get_signing_key_for_addr(rotxn, address) {
            Ok(_) => Ok(true),
            Err(Error::AddressDoesNotExist { .. }) => Ok(false),
            Err(err) => Err(err),
        }
    }

    /// The record this wallet keeps for each channel and party
    pub fn channel_records(
        &self,
    ) -> Result<Vec<(ChannelId, Address, ChannelRecord)>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let records = self
            .channel_records
            .iter(&rotxn)
            .map_err(DbError::from)?
            .map(|((id, party), record)| Ok((id, party, record)))
            .collect()
            .map_err(DbError::from)?;
        Ok(records)
    }

    /// Note whether the chain holds the channel of a record. The record of
    /// a channel that has been gone `CHANNEL_MAX_WINDOW` blocks is deleted.
    pub fn note_channel_presence(
        &self,
        id: ChannelId,
        party: Address,
        present: bool,
        height: u32,
    ) -> Result<(), Error> {
        let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
        let key = (id, party);
        let Some(mut record) = self
            .channel_records
            .try_get(&rwtxn, &key)
            .map_err(DbError::from)?
        else {
            return Ok(());
        };
        let gone_height = match (present, record.gone_height) {
            (true, _) => None,
            (false, None) => Some(height),
            (false, Some(gone)) => Some(gone),
        };
        record.gone_height = gone_height;
        if record.gone_expired(height) {
            self.channel_records
                .delete(&mut rwtxn, &key)
                .map_err(DbError::from)?;
        } else {
            self.channel_records
                .put(&mut rwtxn, &key, &record)
                .map_err(DbError::from)?;
        }
        rwtxn.commit().map_err(RwTxnError::from)?;
        Ok(())
    }

    /// Drop an opening this wallet built and every record of its channel.
    /// Only for a channel that is neither on chain nor in the mempool.
    pub fn forget_channel(&self, id: ChannelId) -> Result<(), Error> {
        let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
        self.pending_opens
            .delete(&mut rwtxn, &id)
            .map_err(DbError::from)?;
        let keys: Vec<(ChannelId, Address)> = self
            .channel_records
            .iter_keys(&rwtxn)
            .map_err(DbError::from)?
            .filter(|(channel_id, _)| Ok(*channel_id == id))
            .collect()
            .map_err(DbError::from)?;
        for key in keys {
            self.channel_records
                .delete(&mut rwtxn, &key)
                .map_err(DbError::from)?;
        }
        rwtxn.commit().map_err(RwTxnError::from)?;
        Ok(())
    }

    pub fn channel_record(
        &self,
        channel: ChannelId,
        party: Address,
    ) -> Result<Option<ChannelRecord>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        Ok(self
            .channel_records
            .try_get(&rotxn, &(channel, party))
            .map_err(DbError::from)?)
    }

    fn tracked_record(
        &self,
        rotxn: &RoTxn,
        id: ChannelId,
        party: Address,
    ) -> Result<ChannelRecord, Error> {
        Ok(self
            .channel_records
            .try_get(rotxn, &(id, party))
            .map_err(DbError::from)?
            .ok_or(Refusal::NoRecord)?)
    }

    /// Start the record of a party for a channel, unless it has one
    fn start_record(
        &self,
        rwtxn: &mut RwTxn,
        id: ChannelId,
        party: Address,
    ) -> Result<(), Error> {
        let key = (id, party);
        if self
            .channel_records
            .try_get(rwtxn, &key)
            .map_err(DbError::from)?
            .is_none()
        {
            self.channel_records
                .put(rwtxn, &key, &ChannelRecord::default())
                .map_err(DbError::from)?;
        }
        Ok(())
    }

    /// Start a restored record for each party of `channels` that this
    /// wallet owns and has no record of. Returns the records it started.
    pub fn discover_channels(
        &self,
        channels: &[(ChannelId, Channel)],
    ) -> Result<Vec<(ChannelId, Address)>, Error> {
        let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
        let mut found = Vec::new();
        for (id, channel) in channels {
            for party in channel.parties {
                let key = (*id, party);
                let recorded = self
                    .channel_records
                    .try_get(&rwtxn, &key)
                    .map_err(DbError::from)?
                    .is_some();
                if recorded || !self.owns(&rwtxn, &party)? {
                    continue;
                }
                let record = ChannelRecord {
                    restored: true,
                    ..ChannelRecord::default()
                };
                self.channel_records
                    .put(&mut rwtxn, &key, &record)
                    .map_err(DbError::from)?;
                found.push(key);
            }
        }
        rwtxn.commit().map_err(RwTxnError::from)?;
        Ok(found)
    }

    /// Keep a record from a backup for `party`, marked restored. Refuses
    /// contents that the channel's rules or the other party's signatures
    /// do not bear out, and refuses to replace a record that was not
    /// restored.
    pub fn import_channel_record(
        &self,
        channel: &Channel,
        id: ChannelId,
        party: Address,
        mut record: ChannelRecord,
    ) -> Result<(), Error> {
        let other = channel.party(party).ok_or(Refusal::NotAParty)?.other();
        let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
        if !self.owns(&rwtxn, &party)? {
            return Err(Refusal::NotAParty.into());
        }
        let key = (id, party);
        let live = self
            .channel_records
            .try_get(&rwtxn, &key)
            .map_err(DbError::from)?
            .is_some_and(|existing| !existing.restored);
        if live {
            return Err(Refusal::RecordExists.into());
        }
        for held in &record.held {
            if channel.check(id, held)? != other {
                return Err(Refusal::BadRecord.into());
            }
        }
        for signed in &record.signed {
            channel.check_state(id, signed)?;
        }
        if let Some(evidence) = &record.evidence {
            let [first, second] = evidence.as_ref();
            let guilty = channel.punish_with(
                id,
                Some(first),
                second,
                Signatures::Verify,
            )?;
            if guilty != other {
                return Err(Refusal::BadRecord.into());
            }
        }
        record.restored = true;
        record.gone_height = None;
        self.channel_records
            .put(&mut rwtxn, &key, &record)
            .map_err(DbError::from)?;
        rwtxn.commit().map_err(RwTxnError::from)?;
        Ok(())
    }

    /// A transaction that opens a channel over a market with `outcomes`
    /// tradeable outcomes. The coins of this wallet's party pay the funding
    /// output and the miner fee, and the channel is named by the first coin
    /// spent.
    pub fn open_channel(
        &self,
        options: SpendOptions,
        terms: OpeningTerms,
        market: MarketTerms,
        fee_rate: u64,
    ) -> Result<BuiltOpen, Error> {
        let OpeningTerms {
            market_id,
            parties,
            opening,
            window,
        } = terms;
        let owned = {
            let rotxn = self.env.read_txn().map_err(EnvError::from)?;
            let mut owned = Vec::new();
            for party in &parties {
                if self.owns(&rotxn, party)? {
                    owned.push(*party);
                }
            }
            owned
        };
        let funder = *owned.first().ok_or(Refusal::NotAParty)?;
        let funding = opening[0]
            .sats
            .checked_add(opening[1].sats)
            .map(bitcoin::Amount::from_sat)
            .ok_or(AmountOverflowError)?;
        let data = TxData::ChannelOpen {
            market_id,
            parties,
            opening: opening.clone(),
            window,
        };
        let (transaction, (id, input_addresses)) = self.fund_tx(
            funding,
            Change::NewAddress,
            Fee::rate(fee_rate)?,
            |spend| {
                let coins = match self
                    .select_bitcoins_from_address(spend, funder, options)
                {
                    Ok((_, coins)) => coins,
                    Err(Error::NotEnoughFunds) => {
                        self.select_coins(spend, options)?.coins
                    }
                    Err(err) => return Err(err),
                };
                let input_addresses: HashSet<Address> =
                    coins.values().map(|coin| coin.address).collect();
                let spent = coins.values().cloned().collect();
                let inputs = spend_inputs(coins);
                let (first_input, _) =
                    inputs.first().ok_or(Error::NotEnoughFunds)?;
                let id = ChannelId::new(
                    first_input,
                    &market_id,
                    &parties,
                    &opening,
                    window,
                )?;
                let mut tx = new_tx(
                    inputs,
                    vec![Output {
                        address: id.address(),
                        content: OutputContent::Value(funding),
                    }],
                );
                tx.data = Some(data.clone());
                Ok((tx, spent, (id, input_addresses)))
            },
        )?;
        check_opening(
            id,
            &parties,
            &opening,
            window,
            market.outcomes,
            market.step_fee_sats,
            transaction.outputs.as_slice(),
        )?;
        let mut unproven =
            parties.iter().zip(&opening).filter_map(|(party, balance)| {
                (balance.holds_shares() && !input_addresses.contains(party))
                    .then_some(*party)
            });
        let actor = match (unproven.next(), unproven.next()) {
            (Some(_), Some(_)) => {
                return Err(Refusal::UnprovableShares.into());
            }
            (actor, _) => actor.filter(|actor| !owned.contains(actor)),
        };
        let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
        for party in owned {
            self.start_record(&mut rwtxn, id, party)?;
        }
        if actor.is_some() {
            self.pending_opens
                .put(&mut rwtxn, &id, &transaction)
                .map_err(DbError::from)?;
        }
        rwtxn.commit().map_err(RwTxnError::from)?;
        Ok(BuiltOpen {
            id,
            transaction,
            actor,
        })
    }

    /// Sign another wallet's channel opening as `party`, which puts shares
    /// in without owning an input. `spent` are the outputs the opening
    /// spends, in input order. Refuses an opening that spends a coin of this
    /// wallet, because the signature would also authorize that input, and
    /// one that does not give `party` exactly `balance`.
    pub fn sign_channel_actor<R>(
        &self,
        rng: R,
        transaction: &Transaction,
        spent: &[Output],
        party: Address,
        balance: &ChannelBalance,
        market: MarketTerms,
    ) -> Result<Authorization, Error>
    where
        R: CryptoRng,
    {
        let Some(TxData::ChannelOpen {
            market_id: _,
            parties,
            opening,
            window,
        }) = &transaction.data
        else {
            return Err(Refusal::NotAnOpening.into());
        };
        let id = transaction.channel_id().ok_or(Refusal::NotAnOpening)?;
        let agreed = parties
            .iter()
            .zip(opening)
            .any(|(named, given)| *named == party && given == balance);
        if !agreed {
            return Err(Refusal::WrongBalance.into());
        }
        if spent.len() != transaction.inputs.len() {
            return Err(Refusal::UnknownInput.into());
        }
        let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
        for output in spent {
            if self.owns(&rwtxn, &output.address)? {
                return Err(Refusal::SpendsWalletCoin.into());
            }
        }
        check_opening(
            id,
            parties,
            opening,
            *window,
            market.outcomes,
            market.step_fee_sats,
            transaction.outputs.as_slice(),
        )?;
        let signing_key = self.get_signing_key_for_addr(&rwtxn, &party)?;
        self.start_record(&mut rwtxn, id, party)?;
        let signature = authorization::sign_tx(rng, &signing_key, transaction)?;
        rwtxn.commit().map_err(RwTxnError::from)?;
        Ok(Authorization {
            verifying_key: (&signing_key).into(),
            signature,
        })
    }

    /// Sign the inputs of an opening this wallet built, with the actor proof
    /// of the party that puts shares in
    pub fn authorize_channel_open<R>(
        &self,
        rng: R,
        id: ChannelId,
        actor_proof: Authorization,
    ) -> Result<AuthorizedTransaction, Error>
    where
        R: CryptoRng,
    {
        let transaction = {
            let rotxn = self.env.read_txn().map_err(EnvError::from)?;
            self.pending_opens
                .try_get(&rotxn, &id)
                .map_err(DbError::from)?
                .ok_or(Refusal::NoPendingOpen)?
        };
        let actor = actor_proof.get_address();
        let authorized =
            self.authorize_with_actor(rng, transaction, Some(actor_proof))?;
        let input_addresses: HashSet<Address> = authorized
            .authorizations
            .iter()
            .map(|authorization| authorization.get_address())
            .collect();
        if actor_to_prove(&authorized.transaction, &input_addresses)
            != Some(actor)
            || authorization::verify_actor_proof(&authorized).is_err()
        {
            return Err(Refusal::BadActorProof.into());
        }
        Ok(authorized)
    }

    /// Forget an opening this wallet built, once it is sent
    pub fn forget_channel_open(&self, id: ChannelId) -> Result<(), Error> {
        let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
        self.pending_opens
            .delete(&mut rwtxn, &id)
            .map_err(DbError::from)?;
        rwtxn.commit().map_err(RwTxnError::from)?;
        Ok(())
    }

    /// The next update of a channel that carries out `trade` for `party`,
    /// and its lock-in, on top of the last state both parties signed. It
    /// takes the number after the highest this party signed.
    pub fn propose_channel_trade(
        &self,
        channel: &Channel,
        id: ChannelId,
        party: Address,
        trade: &ChannelTrade,
    ) -> Result<[ChannelState; 2], Error> {
        let side = channel.party(party).ok_or(Refusal::NotAParty)?;
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let record = self.tracked_record(&rotxn, id, party)?;
        let opening = channel.opening_state(id);
        let base = record.agreed().unwrap_or(&opening);
        let number = record.highest_signed().saturating_add(1);
        Ok(channel.propose(id, side, base, number, trade)?)
    }

    /// The openings this wallet built that await another wallet's signature
    pub fn pending_opens(&self) -> Result<Vec<ChannelId>, Error> {
        let rotxn = self.env.read_txn().map_err(EnvError::from)?;
        let ids = self
            .pending_opens
            .iter_keys(&rotxn)
            .map_err(DbError::from)?
            .collect()
            .map_err(DbError::from)?;
        Ok(ids)
    }

    /// Sign a channel state as `signer`. The state is stored before the
    /// signature is returned. Refuses a state that could make the signer
    /// guilty, or leave it with no safe state to post.
    pub fn sign_channel_state<R>(
        &self,
        rng: R,
        channel: &Channel,
        signer: Address,
        state: ChannelState,
    ) -> Result<SignedChannelState, Error>
    where
        R: CryptoRng,
    {
        let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
        let signing_key = self.get_signing_key_for_addr(&rwtxn, &signer)?;
        let mut record =
            self.tracked_record(&rwtxn, state.channel_id, signer)?;
        if record.restored {
            return Err(Refusal::Restored.into());
        }
        if channel.pending.is_some() {
            return Err(Refusal::ClosePending.into());
        }
        if record.posted {
            return Err(Refusal::Posted.into());
        }
        if record.signed_close {
            return Err(Refusal::SignedClose.into());
        }
        let highest = record.highest_signed();
        if state.number <= highest
            && !record.signed.iter().any(|signed| {
                signed.number == state.number
                    && signed.balances == state.balances
            })
        {
            return Err(Refusal::OtherContents.into());
        }
        if state.r#type == ChannelStateType::Close && state.number < highest {
            return Err(Refusal::CloseBelowSigned.into());
        }
        if record.held.iter().any(|held| {
            held.state.number == state.number
                && held.state.balances != state.balances
        }) {
            return Err(Refusal::ConflictsWithHeld.into());
        }
        if state.number > 2
            && !record.held.iter().any(|held| {
                held.state.number == state.number
                    || (held.state.number.checked_add(1) == Some(state.number)
                        && record.agrees(held))
            })
        {
            return Err(Refusal::NotHeld.into());
        }
        channel.check_state(state.channel_id, &state)?;
        let msg = state.signing_message()?;
        let signed = SignedChannelState {
            authorization: Authorization {
                verifying_key: (&signing_key).into(),
                signature: authorization::sign(
                    rng,
                    &signing_key,
                    Dst::ChannelState,
                    &msg,
                ),
            },
            state,
        };
        record.signed_close |= signed.state.r#type == ChannelStateType::Close;
        if !record
            .signed
            .iter()
            .any(|kept| kept.number == signed.state.number)
        {
            record.signed.push(signed.state.clone());
            keep_last_two(&mut record.signed, |kept| kept.number);
        }
        self.channel_records
            .put(&mut rwtxn, &(signed.state.channel_id, signer), &record)
            .map_err(DbError::from)?;
        rwtxn.commit().map_err(RwTxnError::from)?;
        Ok(signed)
    }

    /// Check a state the other party signed and keep it for the party of
    /// this wallet. Returns whether the wallet now holds two states that
    /// show the other party guilty.
    pub fn store_channel_state(
        &self,
        channel: &Channel,
        signed: &SignedChannelState,
    ) -> Result<bool, Error> {
        let id = signed.state.channel_id;
        let signer = channel.check(id, signed)?;
        let holder = channel.parties[signer.other().index()];
        let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
        if !self.owns(&rwtxn, &holder)? {
            return Err(Refusal::NotAParty.into());
        }
        let mut record = self.tracked_record(&rwtxn, id, holder)?;
        if record.evidence.is_none() {
            record.evidence = record
                .held
                .iter()
                .find_map(|held| guilt_pair(channel, id, held, signed))
                .map(Box::new);
        }
        let conflicts = record.signed.iter().any(|own| {
            own.number == signed.state.number
                && own.balances != signed.state.balances
        });
        if conflicts && record.evidence.is_none() {
            return Err(Refusal::ConflictsWithSigned.into());
        }
        let highest = record.highest_signed();
        let shows_guilt = channel
            .punish_with(id, None, signed, Signatures::Trusted)
            .is_ok();
        let too_far = !record.restored
            && signed.state.number > highest.saturating_add(1)
            && !shows_guilt;
        if too_far && record.evidence.is_none() {
            return Err(Refusal::TooFarAhead.into());
        }
        if !too_far && !conflicts {
            let supersedes = |held: &SignedChannelState| {
                held.state.number == signed.state.number
                    && signed.state.r#type == ChannelStateType::Close
            };
            record.held.retain(|held| !supersedes(held));
            if !record
                .held
                .iter()
                .any(|held| held.state.number == signed.state.number)
            {
                record.held.push(signed.clone());
                keep_last_two(&mut record.held, |held| held.state.number);
            }
        }
        self.channel_records
            .put(&mut rwtxn, &(id, holder), &record)
            .map_err(DbError::from)?;
        rwtxn.commit().map_err(RwTxnError::from)?;
        Ok(record.evidence.is_some() || shows_guilt)
    }

    /// A transaction in which a party posts a state or pays the channel
    /// out. A post is recorded before the transaction is returned, so the
    /// party signs nothing more; `clear_channel_posted` undoes that if the node
    /// refuses the transaction. Refuses a post that is two or more behind
    /// what the party signed, or that differs from what it signed at that
    /// number. Refuses
    /// to accept the other party's post unless asked to, or unless the
    /// party signed nothing that a reorg could turn the acceptance against.
    pub fn close_channel(
        &self,
        options: SpendOptions,
        channel: &Channel,
        id: ChannelId,
        close: CloseTerms,
        fee_rate: u64,
    ) -> Result<ChannelTx, Error> {
        let CloseTerms {
            closer,
            state,
            accept,
        } = close;
        let party = channel.party(closer).ok_or(Refusal::NotAParty)?;
        let posted = match &state {
            Some(signed) if signed.state.r#type == ChannelStateType::Update => {
                Some((signed.state.number, &signed.state.balances))
            }
            Some(_) => None,
            None => channel.pending.is_none().then_some((1, &channel.opening)),
        };
        let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
        if let Some((number, balances)) = posted {
            let mut record = self.tracked_record(&rwtxn, id, closer)?;
            if record.restored {
                return Err(Refusal::Restored.into());
            }
            if record.highest_signed() > number.saturating_add(1) {
                return Err(Refusal::StalePost.into());
            }
            if record
                .signed
                .iter()
                .any(|own| own.number == number && own.balances != *balances)
            {
                return Err(Refusal::ConflictsWithSigned.into());
            }
            record.posted = true;
            self.channel_records
                .put(&mut rwtxn, &(id, closer), &record)
                .map_err(DbError::from)?;
        }
        let accepts = state.is_none()
            && channel
                .pending
                .as_ref()
                .is_some_and(|pending| pending.poster != party);
        if accepts && !accept {
            let safe =
                self.tracked_record(&rwtxn, id, closer).is_ok_and(|record| {
                    !record.restored && record.highest_signed() <= 2
                });
            if !safe {
                return Err(Refusal::AcceptUnconfirmed.into());
            }
        }
        rwtxn.commit().map_err(RwTxnError::from)?;
        let posts = posted.is_some();
        let funded = self.fund_actor_tx(
            TxData::ChannelClose {
                channel_id: id,
                closer,
                state: state.map(Box::new),
            },
            closer,
            bitcoin::Amount::ZERO,
            fee_rate,
            confirmed_coins(options),
        );
        let transaction = match funded {
            Ok(transaction) => transaction,
            Err(err) => {
                if posts {
                    self.clear_channel_posted(id, closer)?;
                }
                return Err(err);
            }
        };
        Ok(ChannelTx { transaction, posts })
    }

    /// Forget that `party` posted a state, when its transaction was refused
    /// and never left the node
    pub fn clear_channel_posted(
        &self,
        id: ChannelId,
        party: Address,
    ) -> Result<(), Error> {
        let mut rwtxn = self.env.write_txn().map_err(EnvError::from)?;
        let key = (id, party);
        if let Some(mut record) = self
            .channel_records
            .try_get(&rwtxn, &key)
            .map_err(DbError::from)?
        {
            record.posted = false;
            self.channel_records
                .put(&mut rwtxn, &key, &record)
                .map_err(DbError::from)?;
        }
        rwtxn.commit().map_err(RwTxnError::from)?;
        Ok(())
    }

    /// The transaction that carries out a response for `party`
    pub fn answer_channel(
        &self,
        options: SpendOptions,
        channel: &Channel,
        id: ChannelId,
        party: Address,
        response: Answer,
        fee_rate: u64,
    ) -> Result<ChannelTx, Error> {
        let state = match response {
            Answer::Punish { first, second } => {
                let transaction = self.punish_channel(
                    options,
                    id,
                    first.map(|first| *first),
                    *second,
                    fee_rate,
                )?;
                return Ok(ChannelTx {
                    transaction,
                    posts: false,
                });
            }
            Answer::Use(state) => Some(*state),
            Answer::PayOut => None,
        };
        let close = CloseTerms {
            closer: party,
            state,
            accept: false,
        };
        self.close_channel(options, channel, id, close, fee_rate)
    }

    /// A transaction that shows a party of a channel guilty
    pub fn punish_channel(
        &self,
        options: SpendOptions,
        id: ChannelId,
        first: Option<SignedChannelState>,
        second: SignedChannelState,
        fee_rate: u64,
    ) -> Result<Transaction, Error> {
        let data = TxData::ChannelPunish {
            channel_id: id,
            first: first.map(Box::new),
            second: Box::new(second),
        };
        let (tx, ()) = self.fund_tx(
            bitcoin::Amount::ZERO,
            Change::NewAddress,
            Fee::rate(fee_rate)?,
            |spend| {
                let selected =
                    self.select_coins(spend, confirmed_coins(options))?;
                let mut tx =
                    new_tx(spend_inputs(selected.coins.clone()), Vec::new());
                tx.data = Some(data.clone());
                Ok((tx, selected.coins.into_values().collect(), ()))
            },
        )?;
        Ok(tx)
    }
}

#[cfg(test)]
mod tests;
