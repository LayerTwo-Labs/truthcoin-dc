use borsh::{BorshDeserialize, BorshSerialize};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use utoipa::ToSchema;

use crate::{
    address::Address,
    authorization::{self, Authorization, Dst},
    hashes::MerkleRoot,
    market::MarketId,
    transaction::{GetAddress, OutPoint, Output, OutputContent},
};

/// Shortest window of a channel, in blocks
pub const CHANNEL_MIN_WINDOW: u32 = 6;

/// Longest window of a channel, in blocks
pub const CHANNEL_MAX_WINDOW: u32 = 4_320;

/// Smallest reserve of a channel
pub const CHANNEL_MIN_RESERVE_SATS: u64 = 1_000;

/// The reserve is at least the channel's capacity divided by this
pub const CHANNEL_RESERVE_DIVISOR: u64 = 100;

/// Blocks a wallet lets pass after the window of its own post before it
/// pays the post out unasked. A bare close sent sooner becomes a post of
/// state 1 if a reorg removes the post.
pub const CHANNEL_PAYOUT_DEPTH: u32 = 6;

#[derive(
    BorshDeserialize,
    BorshSerialize,
    Clone,
    Copy,
    Deserialize,
    Eq,
    Hash,
    Ord,
    PartialEq,
    PartialOrd,
    Serialize,
    ToSchema,
)]
#[schema(value_type = String)]
#[serde(transparent)]
pub struct ChannelId(
    #[serde(with = "crate::util::serde::hexstr_human_readable")] pub [u8; 20],
);

impl ChannelId {
    /// The id of the channel that a transaction spending `first_input` first
    /// opens on these terms
    pub fn new(
        first_input: &OutPoint,
        market_id: &MarketId,
        parties: &[Address; 2],
        opening: &[ChannelBalance; 2],
        window: u32,
    ) -> borsh::io::Result<Self> {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"CHANNEL");
        borsh::to_writer(
            &mut hasher,
            &(first_input, market_id, parties, opening, window),
        )?;
        let mut id = [0u8; 20];
        id.copy_from_slice(&hasher.finalize().as_bytes()[..20]);
        Ok(Self(id))
    }

    /// The address that holds the channel's sats and shares
    pub fn address(&self) -> Address {
        Address(self.0)
    }
}

impl std::fmt::Display for ChannelId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", const_hex::encode(self.0))
    }
}

impl std::fmt::Debug for ChannelId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", const_hex::encode(self.0))
    }
}

impl std::str::FromStr for ChannelId {
    type Err = const_hex::FromHexError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        const_hex::decode_to_array(s).map(Self)
    }
}

/// What one party owns inside a channel
#[derive(
    BorshSerialize,
    Clone,
    Debug,
    Deserialize,
    Eq,
    PartialEq,
    Serialize,
    ToSchema,
)]
pub struct ChannelBalance {
    pub sats: u64,
    /// One entry per tradeable outcome, in the order of the market's shares
    pub shares: Vec<u64>,
}

impl ChannelBalance {
    pub fn holds_shares(&self) -> bool {
        self.shares.iter().any(|count| *count > 0)
    }

    /// The sats plus the smallest share count: what the balance is worth
    /// whatever the market's outcome. `None` on overflow.
    pub fn guaranteed_value(&self) -> Option<u64> {
        let complete_sets = self.shares.iter().copied().min().unwrap_or(0);
        self.sats.checked_add(complete_sets)
    }
}

#[derive(
    BorshSerialize,
    Clone,
    Copy,
    Debug,
    Deserialize,
    Eq,
    PartialEq,
    Serialize,
    ToSchema,
)]
pub enum ChannelStateType {
    /// May be posted, which starts the window
    Update,
    /// Closes the channel at once
    Close,
}

#[derive(
    BorshSerialize,
    Clone,
    Debug,
    Deserialize,
    Eq,
    PartialEq,
    Serialize,
    ToSchema,
)]
pub struct ChannelState {
    pub channel_id: ChannelId,
    pub number: u64,
    pub r#type: ChannelStateType,
    pub balances: [ChannelBalance; 2],
}

impl ChannelState {
    pub fn signing_message(&self) -> borsh::io::Result<Vec<u8>> {
        borsh::to_vec(self)
    }
}

#[derive(
    BorshSerialize,
    Clone,
    Debug,
    Deserialize,
    Eq,
    PartialEq,
    Serialize,
    ToSchema,
)]
pub struct SignedChannelState {
    pub state: ChannelState,
    pub authorization: Authorization,
}

impl SignedChannelState {
    /// The address that signed the state, if the signature is valid
    pub fn signer(&self) -> Option<Address> {
        let msg = self.state.signing_message().ok()?;
        authorization::verify(
            self.authorization.signature,
            &self.authorization.verifying_key,
            Dst::ChannelState,
            &msg,
        )
        .then(|| self.authorization.get_address())
    }
}

/// What one wallet party of a channel signed, holds and posted
#[derive(
    Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize, ToSchema,
)]
pub struct ChannelRecord {
    /// The last two states this party signed
    pub signed: Vec<ChannelState>,
    pub signed_close: bool,
    /// The last two states held with the other party's signature
    pub held: Vec<SignedChannelState>,
    /// Whether this party posted a state of the channel
    pub posted: bool,
    /// The height at which the wallet first found the channel absent from
    /// the chain. The record is deleted `CHANNEL_MAX_WINDOW` blocks later.
    pub gone_height: Option<u32>,
    /// Two states that show the other party guilty, in the order a
    /// `ChannelPunish` takes them
    pub evidence: Option<Box<[SignedChannelState; 2]>>,
    /// Whether the record was rebuilt from the chain or from a backup. Such
    /// a record may miss what this party signed, so the party neither signs
    /// nor posts.
    pub restored: bool,
}

impl ChannelRecord {
    /// Whether the channel has been gone long enough, before the block at
    /// `height`, for the record to be deleted
    pub fn gone_expired(&self, height: u32) -> bool {
        self.gone_height.is_some_and(|gone| {
            gone.checked_add(CHANNEL_MAX_WINDOW)
                .is_some_and(|limit| height >= limit)
        })
    }

    /// Whether this party signed the contents of a state it holds
    pub fn agrees(&self, held: &SignedChannelState) -> bool {
        self.signed.iter().any(|own| {
            own.number == held.state.number
                && own.balances == held.state.balances
        })
    }

    /// The highest state both parties signed, if any above state 1
    pub fn agreed(&self) -> Option<&ChannelState> {
        self.held
            .iter()
            .filter(|held| self.agrees(held))
            .map(|held| &held.state)
            .max_by_key(|state| state.number)
    }

    /// The highest number this party signed. State 1 counts as signed.
    pub fn highest_signed(&self) -> u64 {
        self.signed
            .iter()
            .map(|signed| signed.number)
            .max()
            .unwrap_or(1)
    }
}

#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum Error {
    #[error("channel {0} does not exist")]
    UnknownChannel(ChannelId),
    #[error("the closer is not a party of the channel")]
    CloserNotAParty,
    #[error("state names another channel")]
    WrongChannel,
    #[error("state number {0} is below 2")]
    NumberTooLow(u64),
    #[error("a balance does not have one share count per outcome")]
    OutcomeCount,
    #[error("a share count does not fit a share account")]
    SharesTooLarge,
    #[error("shares of outcome {0} do not add up to the channel's total")]
    ShareTotal(usize),
    #[error(
        "{held} sats and a fee of {fee} do not add up to the channel's \
         {total}"
    )]
    SatsTotal { held: u64, fee: u64, total: u64 },
    #[error("amount overflow")]
    Overflow,
    #[error("the balance of party {0:?} is below the reserve")]
    BelowReserve(Party),
    #[error("state signature is invalid")]
    BadSignature,
    #[error("state is not signed by a party of the channel")]
    NotAParty,
    #[error("state must be signed by the other party")]
    NotOtherParty,
    #[error("the window of the pending close has not passed")]
    WindowOpen,
    #[error("an update cannot replace the closer's own pending close")]
    OwnPendingClose,
    #[error("update does not have a higher number than the pending close")]
    NotHigher,
    #[error("the two states are signed by different parties")]
    SignersDiffer,
    #[error("the signer has no pending close")]
    NoPendingClose,
    #[error("the states show no guilt")]
    NoGuilt,
    #[error("the two parties are the same address")]
    SameParties,
    #[error("the channel's own address cannot be a party")]
    PartyIsChannel,
    #[error(
        "window {0} is outside {CHANNEL_MIN_WINDOW} to {CHANNEL_MAX_WINDOW} \
         blocks"
    )]
    Window(u32),
    #[error("exactly one value output must fund the channel with its sats")]
    Funding,
}

/// One of the two parties of a channel, in the order the opening names them
#[derive(
    Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize, ToSchema,
)]
pub enum Party {
    Zero,
    One,
}

impl Party {
    pub const BOTH: [Self; 2] = [Self::Zero, Self::One];

    pub fn other(self) -> Self {
        match self {
            Self::Zero => Self::One,
            Self::One => Self::Zero,
        }
    }

    pub fn index(self) -> usize {
        usize::from(u8::from(self))
    }
}

impl From<Party> for u8 {
    fn from(party: Party) -> Self {
        match party {
            Party::Zero => 0,
            Party::One => 1,
        }
    }
}

/// A settlement payout that a channel's address received
#[derive(
    Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize, ToSchema,
)]
pub struct SettledPayout {
    pub outcome_index: u32,
    pub outpoint: OutPoint,
    pub sats: u64,
}

/// A posted state, paid out once its window passes
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize, ToSchema)]
pub struct PendingClose {
    pub number: u64,
    pub balances: [ChannelBalance; 2],
    /// The party that posted it
    pub poster: Party,
    /// Height of the block that holds the post
    pub height: u32,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize, ToSchema)]
pub struct Channel {
    pub market_id: MarketId,
    pub parties: [Address; 2],
    /// Waiting period after a post, in blocks
    pub window: u32,
    /// Copied from the market when the channel opens
    pub step_fee_sats: u64,
    pub reserve_sats: u64,
    /// State 1
    pub opening: [ChannelBalance; 2],
    /// The opening transaction's output that holds the channel's sats
    pub funding: OutPoint,
    /// Settlement payouts the channel received; empty while the market
    /// trades
    pub settled: Vec<SettledPayout>,
    pub pending: Option<PendingClose>,
}

/// Whether the rules verify the signature of a signed state
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Signatures {
    Verify,
    /// The signature was verified when the transaction was validated
    Trusted,
}

/// What a `ChannelClose` does
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CloseAction {
    Pend(PendingClose),
    PayOut(Ending),
}

/// How a channel ends
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Ending {
    Split {
        number: u64,
        balances: [ChannelBalance; 2],
    },
    Guilt {
        guilty: Party,
    },
}

/// What each party receives when a channel ends. `shares` are empty once the
/// market has settled. `fee_sats` goes to the market's fee pool.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Payout {
    pub sats: [u64; 2],
    pub shares: [Vec<u64>; 2],
    pub fee_sats: u64,
}

/// What the opening checks establish
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OpeningCheck {
    pub reserve_sats: u64,
    /// Index of the output that funds the channel
    pub funding_vout: u32,
}

/// A trade inside a channel, from the side of one party
#[derive(
    Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize, ToSchema,
)]
pub struct ChannelTrade {
    pub outcome_index: u32,
    /// Shares the party receives, or gives when negative
    pub shares: i64,
    /// Sats the party pays, or receives when negative
    pub sats: i64,
    /// The party that bears the step fees
    pub fee_payer: Address,
}

/// Move `amount` between the two entries of a pair: to the first when
/// positive, to the second when negative
fn shift(amount: i64, first: &mut u64, second: &mut u64) -> Result<(), Error> {
    let (to, from) = if amount >= 0 {
        (first, second)
    } else {
        (second, first)
    };
    let amount = amount.unsigned_abs();
    *from = from.checked_sub(amount).ok_or(Error::Overflow)?;
    *to = to.checked_add(amount).ok_or(Error::Overflow)?;
    Ok(())
}

/// The output a party receives when a channel pays out
pub fn payout_outpoint(id: &ChannelId, party: Party) -> OutPoint {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"CHANNEL_PAYOUT");
    hasher.update(&id.0);
    OutPoint::Payout {
        hash: MerkleRoot::from(*hasher.finalize().as_bytes()),
        vout: u32::from(u8::from(party)),
    }
}

fn sum_balances(
    balances: &[ChannelBalance; 2],
) -> Result<ChannelBalance, Error> {
    let [first, second] = balances;
    if first.shares.len() != second.shares.len() {
        return Err(Error::OutcomeCount);
    }
    let sats = first.sats.checked_add(second.sats).ok_or(Error::Overflow)?;
    let shares = first
        .shares
        .iter()
        .zip(&second.shares)
        .map(|(a, b)| a.checked_add(*b).ok_or(Error::Overflow))
        .collect::<Result<_, _>>()?;
    Ok(ChannelBalance { sats, shares })
}

fn check_reserve(
    balances: &[ChannelBalance; 2],
    reserve_sats: u64,
) -> Result<(), Error> {
    for (party, balance) in Party::BOTH.into_iter().zip(balances) {
        let value = balance.guaranteed_value().ok_or(Error::Overflow)?;
        if value < reserve_sats {
            return Err(Error::BelowReserve(party));
        }
    }
    Ok(())
}

/// The opening checks that need no database: the parties, the window, the
/// balances, the funding output and the reserve. The reserve is the largest
/// of the minimum, a share of the capacity, and one step fee of the market.
pub fn check_opening(
    id: ChannelId,
    parties: &[Address; 2],
    opening: &[ChannelBalance; 2],
    window: u32,
    outcomes: usize,
    step_fee_sats: u64,
    outputs: &[Output],
) -> Result<OpeningCheck, Error> {
    if parties[0] == parties[1] {
        return Err(Error::SameParties);
    }
    if parties.contains(&id.address()) {
        return Err(Error::PartyIsChannel);
    }
    if !(CHANNEL_MIN_WINDOW..=CHANNEL_MAX_WINDOW).contains(&window) {
        return Err(Error::Window(window));
    }
    for balance in opening {
        if balance.shares.len() != outcomes {
            return Err(Error::OutcomeCount);
        }
        if balance
            .shares
            .iter()
            .any(|count| i64::try_from(*count).is_err())
        {
            return Err(Error::SharesTooLarge);
        }
    }
    let totals = sum_balances(opening)?;
    let address = id.address();
    let mut funding = (0u32..)
        .zip(outputs)
        .filter(|(_, output)| output.address == address);
    let funding_vout = match (funding.next(), funding.next()) {
        (Some((vout, output)), None) => match output.content {
            OutputContent::Value(amount)
                if amount > bitcoin::Amount::ZERO
                    && amount.to_sat() == totals.sats =>
            {
                vout
            }
            OutputContent::Value(_)
            | OutputContent::Withdrawal { .. }
            | OutputContent::MarketFunds { .. }
            | OutputContent::ListingFees { .. } => {
                return Err(Error::Funding);
            }
        },
        (Some(_), Some(_)) | (None, _) => return Err(Error::Funding),
    };
    let capacity = totals.guaranteed_value().ok_or(Error::Overflow)?;
    let reserve_sats = CHANNEL_MIN_RESERVE_SATS
        .max(capacity / CHANNEL_RESERVE_DIVISOR)
        .max(step_fee_sats);
    check_reserve(opening, reserve_sats)?;
    Ok(OpeningCheck {
        reserve_sats,
        funding_vout,
    })
}

impl Channel {
    /// Sums of the two opening balances
    fn totals(&self) -> Result<ChannelBalance, Error> {
        sum_balances(&self.opening)
    }

    /// The fee of a state number
    pub fn fee(&self, number: u64) -> Result<u64, Error> {
        number
            .checked_sub(1)
            .and_then(|steps| self.step_fee_sats.checked_mul(steps))
            .ok_or(Error::Overflow)
    }

    /// The update numbered `number` that carries out `trade` for `party`
    /// on top of the state `base`, and the lock-in that follows it
    pub fn propose(
        &self,
        id: ChannelId,
        party: Party,
        base: &ChannelState,
        number: u64,
        trade: &ChannelTrade,
    ) -> Result<[ChannelState; 2], Error> {
        let payer = self.party(trade.fee_payer).ok_or(Error::NotAParty)?;
        let outcome = usize::try_from(trade.outcome_index)
            .map_err(|_| Error::OutcomeCount)?;
        let mut balances = base.balances.clone();
        let [first, second] = &mut balances;
        let (own, other) = match party {
            Party::Zero => (first, second),
            Party::One => (second, first),
        };
        let (Some(own_shares), Some(other_shares)) =
            (own.shares.get_mut(outcome), other.shares.get_mut(outcome))
        else {
            return Err(Error::OutcomeCount);
        };
        shift(trade.shares, own_shares, other_shares)?;
        shift(trade.sats, &mut other.sats, &mut own.sats)?;
        let mut paid = self.fee(base.number)?;
        let states = [number, number.checked_add(1).ok_or(Error::Overflow)?]
            .map(|number| {
                let fee = self.fee(number)?;
                let due = fee.checked_sub(paid).ok_or(Error::Overflow)?;
                paid = fee;
                let payer = &mut balances[payer.index()];
                payer.sats =
                    payer.sats.checked_sub(due).ok_or(Error::Overflow)?;
                let state = ChannelState {
                    channel_id: id,
                    number,
                    r#type: ChannelStateType::Update,
                    balances: balances.clone(),
                };
                self.check_state(id, &state)?;
                Ok(state)
            });
        let [update, lock_in] = states;
        Ok([update?, lock_in?])
    }

    /// The opening as a state, for a trade to build on
    pub fn opening_state(&self, id: ChannelId) -> ChannelState {
        ChannelState {
            channel_id: id,
            number: 1,
            r#type: ChannelStateType::Update,
            balances: self.opening.clone(),
        }
    }

    /// Which party of the channel an address is
    pub fn party(&self, address: Address) -> Option<Party> {
        Party::BOTH
            .into_iter()
            .zip(&self.parties)
            .find_map(|(index, party)| (*party == address).then_some(index))
    }

    /// Whether a signed state is well formed for this channel. Returns the
    /// party that signed it.
    pub fn check(
        &self,
        id: ChannelId,
        signed: &SignedChannelState,
    ) -> Result<Party, Error> {
        self.check_with(id, signed, Signatures::Verify)
    }

    /// Whether the contents of a state are well formed for this channel
    pub fn check_state(
        &self,
        id: ChannelId,
        state: &ChannelState,
    ) -> Result<(), Error> {
        if state.channel_id != id {
            return Err(Error::WrongChannel);
        }
        if state.number < 2 {
            return Err(Error::NumberTooLow(state.number));
        }
        let totals = self.totals()?;
        if state
            .balances
            .iter()
            .any(|balance| balance.shares.len() != totals.shares.len())
        {
            return Err(Error::OutcomeCount);
        }
        let held = sum_balances(&state.balances)?;
        if let Some(outcome) = held
            .shares
            .iter()
            .zip(&totals.shares)
            .position(|(held, total)| held != total)
        {
            return Err(Error::ShareTotal(outcome));
        }
        let fee = self.fee(state.number)?;
        if held.sats.checked_add(fee) != Some(totals.sats) {
            return Err(Error::SatsTotal {
                held: held.sats,
                fee,
                total: totals.sats,
            });
        }
        check_reserve(&state.balances, self.reserve_sats)
    }

    fn check_with(
        &self,
        id: ChannelId,
        signed: &SignedChannelState,
        signatures: Signatures,
    ) -> Result<Party, Error> {
        self.check_state(id, &signed.state)?;
        let signer = match signatures {
            Signatures::Verify => signed.signer().ok_or(Error::BadSignature)?,
            Signatures::Trusted => signed.authorization.get_address(),
        };
        self.party(signer).ok_or(Error::NotAParty)
    }

    /// What a `ChannelClose` by party `closer` does at `height`
    pub fn close(
        &self,
        id: ChannelId,
        closer: Party,
        state: Option<&SignedChannelState>,
        height: u32,
    ) -> Result<CloseAction, Error> {
        self.close_with(id, closer, state, height, Signatures::Verify)
    }

    /// `close`, with a choice of whether the state's signature is verified
    pub fn close_with(
        &self,
        id: ChannelId,
        closer: Party,
        state: Option<&SignedChannelState>,
        height: u32,
        signatures: Signatures,
    ) -> Result<CloseAction, Error> {
        let Some(signed) = state else {
            return match &self.pending {
                None => Ok(CloseAction::Pend(PendingClose {
                    number: 1,
                    balances: self.opening.clone(),
                    poster: closer,
                    height,
                })),
                Some(pending) => {
                    let window_end = pending
                        .height
                        .checked_add(self.window)
                        .ok_or(Error::Overflow)?;
                    if pending.poster == closer && height < window_end {
                        return Err(Error::WindowOpen);
                    }
                    Ok(CloseAction::PayOut(Ending::Split {
                        number: pending.number,
                        balances: pending.balances.clone(),
                    }))
                }
            };
        };
        if self.check_with(id, signed, signatures)? != closer.other() {
            return Err(Error::NotOtherParty);
        }
        let state = &signed.state;
        match state.r#type {
            ChannelStateType::Close => Ok(CloseAction::PayOut(Ending::Split {
                number: state.number,
                balances: state.balances.clone(),
            })),
            ChannelStateType::Update => {
                match &self.pending {
                    Some(pending) if pending.poster == closer => {
                        return Err(Error::OwnPendingClose);
                    }
                    Some(pending) if state.number <= pending.number => {
                        return Err(Error::NotHigher);
                    }
                    Some(_) | None => {}
                }
                Ok(CloseAction::Pend(PendingClose {
                    number: state.number,
                    balances: state.balances.clone(),
                    poster: closer,
                    height,
                }))
            }
        }
    }

    /// Whether the evidence shows a party guilty. Returns that party.
    pub fn punish(
        &self,
        id: ChannelId,
        first: Option<&SignedChannelState>,
        second: &SignedChannelState,
    ) -> Result<Party, Error> {
        self.punish_with(id, first, second, Signatures::Verify)
    }

    /// `punish`, with a choice of whether the signatures are verified
    pub fn punish_with(
        &self,
        id: ChannelId,
        first: Option<&SignedChannelState>,
        second: &SignedChannelState,
        signatures: Signatures,
    ) -> Result<Party, Error> {
        let guilty = self.check_with(id, second, signatures)?;
        let second = &second.state;
        let shown = match first {
            Some(first) => {
                if self.check_with(id, first, signatures)? != guilty {
                    return Err(Error::SignersDiffer);
                }
                let first = &first.state;
                let equal_numbers = first.number == second.number
                    && first.balances != second.balances;
                let low_close = first.r#type == ChannelStateType::Close
                    && second.number > first.number;
                equal_numbers || low_close
            }
            None => {
                let pending = self
                    .pending
                    .as_ref()
                    .filter(|pending| pending.poster == guilty)
                    .ok_or(Error::NoPendingClose)?;
                let equal_numbers = pending.number == second.number
                    && pending.balances != second.balances;
                let stale_post = pending
                    .number
                    .checked_add(2)
                    .is_some_and(|limit| second.number >= limit);
                equal_numbers || stale_post
            }
        };
        if !shown {
            return Err(Error::NoGuilt);
        }
        Ok(guilty)
    }

    /// What each party and the market's fee pool receive when the channel
    /// ends
    pub fn payout(
        &self,
        how: &Ending,
        market_settled: bool,
    ) -> Result<Payout, Error> {
        let totals = self.totals()?;
        match how {
            Ending::Split {
                number: _,
                balances,
            } if market_settled => {
                let [mut first, mut second] =
                    [balances[0].sats, balances[1].sats];
                for payout in &self.settled {
                    let outcome = usize::try_from(payout.outcome_index)
                        .map_err(|_| Error::Overflow)?;
                    let total =
                        totals.shares.get(outcome).copied().unwrap_or(0);
                    let held =
                        balances[0].shares.get(outcome).copied().unwrap_or(0);
                    let part = if total == 0 {
                        0
                    } else {
                        u64::try_from(
                            u128::from(payout.sats) * u128::from(held)
                                / u128::from(total),
                        )
                        .map_err(|_| Error::Overflow)?
                    };
                    let rest =
                        payout.sats.checked_sub(part).ok_or(Error::Overflow)?;
                    first = first.checked_add(part).ok_or(Error::Overflow)?;
                    second = second.checked_add(rest).ok_or(Error::Overflow)?;
                }
                Ok(Payout {
                    sats: [first, second],
                    shares: [Vec::new(), Vec::new()],
                    fee_sats: 0,
                })
            }
            Ending::Split { number, balances } => Ok(Payout {
                sats: [balances[0].sats, balances[1].sats],
                shares: [
                    balances[0].shares.clone(),
                    balances[1].shares.clone(),
                ],
                fee_sats: self.fee(*number)?,
            }),
            Ending::Guilt { guilty } => {
                let pending_fee = match &self.pending {
                    Some(pending) => self.fee(pending.number)?,
                    None => 0,
                };
                let guilt_fee = self
                    .reserve_sats
                    .checked_add(pending_fee)
                    .ok_or(Error::Overflow)?
                    .min(totals.sats);
                let mut sats = [0; 2];
                let mut shares = [Vec::new(), Vec::new()];
                let winner = guilty.other().index();
                let kept = totals
                    .sats
                    .checked_sub(guilt_fee)
                    .ok_or(Error::Overflow)?;
                if market_settled {
                    sats[winner] = self
                        .settled
                        .iter()
                        .try_fold(kept, |sum, payout| {
                            sum.checked_add(payout.sats)
                        })
                        .ok_or(Error::Overflow)?;
                } else {
                    sats[winner] = kept;
                    shares[winner] = totals.shares;
                }
                Ok(Payout {
                    sats,
                    shares,
                    fee_sats: if market_settled { 0 } else { guilt_fee },
                })
            }
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod rule_tests;
