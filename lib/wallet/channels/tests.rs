use std::collections::HashMap;

use super::{
    Answer, ChannelTx, CloseTerms, Error, MarketTerms, OpeningTerms, Refusal,
    SpendOptions, Wallet, channel_answer,
};
use crate::{
    state::{
        channels::{self, Channel, PendingClose, test_util},
        markets::MarketId,
    },
    types::{
        Address, Authorization, GetAddress as _, GetValue as _, OutPoint,
        Output, OutputContent, TxData, Txid,
        channel::{
            ChannelBalance, ChannelId, ChannelRecord, ChannelState,
            ChannelStateType,
            ChannelStateType::{Close, Update},
            SignedChannelState,
        },
        transaction::outpoint::DEPOSIT_MATURITY,
    },
};

const ID: ChannelId = ChannelId([9; 20]);
const MARKET: MarketId = MarketId([1; 6]);
const TOTAL_SATS: u64 = 15_000;
const COIN_SATS: u64 = 100_000;
const TERMS: MarketTerms = MarketTerms {
    outcomes: 2,
    step_fee_sats: 10,
};
const OPTIONS: SpendOptions = SpendOptions {
    spend_height: 0,
    main_height: 0,
    deposit_maturity: DEPOSIT_MATURITY,
    spend_zero_conf_change: false,
};

struct Party {
    _dir: tempfile::TempDir,
    wallet: Wallet,
    address: Address,
}

impl Party {
    fn coin(&self) -> Output {
        Output {
            address: self.address,
            content: OutputContent::Value(bitcoin::Amount::from_sat(COIN_SATS)),
        }
    }
}

/// A wallet with one address that holds one coin
fn party(seed: u8) -> anyhow::Result<Party> {
    let dir = tempfile::tempdir()?;
    let wallet = Wallet::new(dir.path())?;
    wallet.set_seed(&[seed; 64])?;
    let address = wallet.get_new_address()?;
    let party = Party {
        _dir: dir,
        wallet,
        address,
    };
    party.wallet.put_utxos(
        &HashMap::new(),
        &HashMap::new(),
        &HashMap::from([(
            OutPoint::Regular {
                txid: Txid([seed; 32]),
                vout: 0,
            },
            party.coin(),
        )]),
    )?;
    Ok(party)
}

/// The seed of a key outside any wallet, which signs whatever a test
/// asks
const CHEATER: u8 = 77;

fn cheater_address() -> Address {
    test_util::address(CHEATER)
}

fn forge(state: ChannelState) -> SignedChannelState {
    test_util::sign(CHEATER, state)
}

fn opening() -> [ChannelBalance; 2] {
    [
        ChannelBalance {
            sats: 2_000,
            shares: vec![0, 15_000],
        },
        ChannelBalance {
            sats: TOTAL_SATS - 2_000,
            shares: vec![0, 0],
        },
    ]
}

fn channel(parties: [Address; 2]) -> Channel {
    Channel {
        market_id: MARKET,
        parties,
        window: 6,
        step_fee_sats: 10,
        reserve_sats: 1_000,
        opening: opening(),
        funding: OutPoint::Regular {
            txid: Txid([7; 32]),
            vout: 0,
        },
        settled: Vec::new(),
        pending: None,
    }
}

/// Give a party an empty record of a channel, as its opening would
fn start_record(party: &Party) -> anyhow::Result<()> {
    let mut rwtxn = party.wallet.env.write_txn()?;
    party.wallet.start_record(&mut rwtxn, ID, party.address)?;
    rwtxn.commit()?;
    Ok(())
}

/// A channel between two wallets that both track it
fn tracked(first: &Party, second: &Party) -> anyhow::Result<Channel> {
    let channel = channel([first.address, second.address]);
    for party in [first, second] {
        start_record(party)?;
    }
    Ok(channel)
}

/// A channel between a wallet that tracks it and the cheater
fn against_cheater(victim: &Party) -> anyhow::Result<Channel> {
    let channel = channel([victim.address, cheater_address()]);
    start_record(victim)?;
    Ok(channel)
}

/// State `number`, in which party 0 holds `first_sats` and party 1 bears
/// the fee
fn state(
    number: u64,
    r#type: ChannelStateType,
    first_sats: u64,
) -> ChannelState {
    ChannelState {
        channel_id: ID,
        number,
        r#type,
        balances: [
            ChannelBalance {
                sats: first_sats,
                shares: vec![0, 14_000],
            },
            ChannelBalance {
                sats: TOTAL_SATS - first_sats - 10 * (number - 1),
                shares: vec![0, 1_000],
            },
        ],
    }
}

fn sign(
    signer: &Party,
    channel: &Channel,
    state: ChannelState,
) -> Result<SignedChannelState, Error> {
    signer.wallet.sign_channel_state(
        rand::rng(),
        channel,
        signer.address,
        state,
    )
}

/// `signer` signs a state and `holder` keeps it
fn exchange(
    signer: &Party,
    holder: &Party,
    channel: &Channel,
    state: ChannelState,
) -> anyhow::Result<()> {
    let signed = sign(signer, channel, state)?;
    holder.wallet.store_channel_state(channel, &signed)?;
    Ok(())
}

/// The victim keeps a state the cheater signed
fn hold(
    victim: &Party,
    channel: &Channel,
    state: ChannelState,
) -> anyhow::Result<SignedChannelState> {
    let signed = forge(state);
    victim.wallet.store_channel_state(channel, &signed)?;
    Ok(signed)
}

fn close(
    closer: &Party,
    channel: &Channel,
    state: Option<SignedChannelState>,
) -> Result<ChannelTx, Error> {
    close_with(closer, channel, state, false)
}

fn close_with(
    closer: &Party,
    channel: &Channel,
    state: Option<SignedChannelState>,
    accept: bool,
) -> Result<ChannelTx, Error> {
    closer.wallet.close_channel(
        OPTIONS,
        channel,
        ID,
        CloseTerms {
            closer: closer.address,
            state,
            accept,
        },
        1,
    )
}

fn refusal<T>(result: Result<T, Error>) -> Option<Refusal> {
    match result {
        Err(Error::ChannelRefused(refusal)) => Some(refusal),
        Ok(_) | Err(_) => None,
    }
}

fn posted_by(channel: &Channel, poster: channels::Party) -> Channel {
    Channel {
        pending: Some(PendingClose {
            number: 1,
            balances: opening(),
            poster,
            height: 5,
        }),
        ..channel.clone()
    }
}

/// A trade and its lock-in pass between two wallets
#[test]
fn trade_with_lock_in() -> anyhow::Result<()> {
    let (alice, bob) = (party(1)?, party(2)?);
    let channel = tracked(&alice, &bob)?;
    exchange(&alice, &bob, &channel, state(2, Update, 2_750))?;
    exchange(&bob, &alice, &channel, state(2, Update, 2_750))?;
    exchange(&bob, &alice, &channel, state(3, Update, 2_750))?;
    exchange(&alice, &bob, &channel, state(3, Update, 2_750))?;

    let record = bob.wallet.channel_record(ID, bob.address)?.unwrap();
    assert_eq!(record.highest_signed(), 3);
    let held: Vec<u64> =
        record.held.iter().map(|held| held.state.number).collect();
    assert_eq!(held, vec![3, 2]);
    sign(&alice, &channel, state(4, Update, 3_000))?;
    Ok(())
}

/// A party signs no number unless it holds that state or the one before
#[test]
fn sign_needs_held() -> anyhow::Result<()> {
    let alice = party(1)?;
    let channel = against_cheater(&alice)?;
    sign(&alice, &channel, state(2, Update, 2_750))?;
    assert_eq!(
        refusal(sign(&alice, &channel, state(3, Update, 2_750))),
        Some(Refusal::NotHeld)
    );
    Ok(())
}

/// A held proposal the party did not sign is no ground for the next
/// number
#[test]
fn proposal_is_no_ground() -> anyhow::Result<()> {
    let alice = party(1)?;
    let channel = against_cheater(&alice)?;
    hold(&alice, &channel, state(2, Update, 2_750))?;
    sign(&alice, &channel, state(2, Update, 2_750))?;
    hold(&alice, &channel, state(3, Update, 1_000))?;
    assert_eq!(
        refusal(sign(&alice, &channel, state(4, Update, 2_750))),
        Some(Refusal::NotHeld)
    );
    sign(&alice, &channel, state(3, Update, 1_000))?;
    sign(&alice, &channel, state(4, Update, 2_750))?;
    Ok(())
}

/// A party signs the same contents again, never others for one number
#[test]
fn one_contents_per_number() -> anyhow::Result<()> {
    let alice = party(1)?;
    let channel = against_cheater(&alice)?;
    sign(&alice, &channel, state(2, Update, 2_750))?;
    sign(&alice, &channel, state(2, Update, 2_750))?;
    assert_eq!(
        refusal(sign(&alice, &channel, state(2, Update, 2_800))),
        Some(Refusal::OtherContents)
    );
    Ok(())
}

/// No close below a signed state, and nothing after a close
#[test]
fn close_ends_signing() -> anyhow::Result<()> {
    let alice = party(1)?;
    let channel = against_cheater(&alice)?;
    hold(&alice, &channel, state(2, Update, 2_750))?;
    sign(&alice, &channel, state(2, Update, 2_750))?;
    sign(&alice, &channel, state(3, Update, 2_750))?;
    assert_eq!(
        refusal(sign(&alice, &channel, state(2, Close, 2_750))),
        Some(Refusal::CloseBelowSigned)
    );
    sign(&alice, &channel, state(3, Close, 2_750))?;
    assert_eq!(
        refusal(sign(&alice, &channel, state(3, Update, 2_750))),
        Some(Refusal::SignedClose)
    );
    Ok(())
}

/// A state is kept only if the other party signed it as it stands
#[test]
fn store_checks_signer() -> anyhow::Result<()> {
    let alice = party(1)?;
    let channel = against_cheater(&alice)?;
    let own = sign(&alice, &channel, state(2, Update, 2_750))?;
    assert!(alice.wallet.store_channel_state(&channel, &own).is_err());
    let mut altered = forge(state(2, Update, 2_750));
    altered.state.number = 3;
    assert!(
        alice
            .wallet
            .store_channel_state(&channel, &altered)
            .is_err()
    );
    Ok(())
}

/// Contents that differ from the party's own signature are refused
#[test]
fn conflicting_contents_refused() -> anyhow::Result<()> {
    let (alice, bob) = (party(1)?, party(2)?);
    let channel = against_cheater(&alice)?;
    let theirs = forge(state(2, Update, 2_800));
    sign(&alice, &channel, state(2, Update, 2_750))?;
    assert_eq!(
        refusal(alice.wallet.store_channel_state(&channel, &theirs)),
        Some(Refusal::ConflictsWithSigned)
    );
    assert_eq!(
        refusal(close(&alice, &channel, Some(theirs.clone()))),
        Some(Refusal::ConflictsWithSigned)
    );

    let channel = against_cheater(&bob)?;
    bob.wallet.store_channel_state(&channel, &theirs)?;
    assert_eq!(
        refusal(sign(&bob, &channel, state(2, Update, 2_750))),
        Some(Refusal::ConflictsWithHeld)
    );
    Ok(())
}

/// A party signs nothing once it posts, until the post is known refused,
/// or while a close is pending
#[test]
fn post_ends_signing() -> anyhow::Result<()> {
    let alice = party(1)?;
    let channel = against_cheater(&alice)?;
    assert_eq!(
        refusal(sign(
            &alice,
            &posted_by(&channel, channels::Party::One),
            state(2, Update, 2_750)
        )),
        Some(Refusal::ClosePending)
    );
    let held = hold(&alice, &channel, state(2, Update, 2_750))?;
    let post = close(&alice, &channel, Some(held))?;
    assert!(post.posts);
    assert!(matches!(
        post.transaction.data,
        Some(TxData::ChannelClose { closer, .. }) if closer == alice.address
    ));
    assert_eq!(
        refusal(sign(&alice, &channel, state(2, Update, 2_750))),
        Some(Refusal::Posted)
    );
    alice.wallet.clear_channel_posted(ID, alice.address)?;
    sign(&alice, &channel, state(2, Update, 2_750))?;
    Ok(())
}

/// A post may be one behind what the party signed, and not two
#[test]
fn post_near_highest() -> anyhow::Result<()> {
    let alice = party(1)?;
    let channel = against_cheater(&alice)?;
    let held = hold(&alice, &channel, state(2, Update, 2_750))?;
    sign(&alice, &channel, state(2, Update, 2_750))?;
    sign(&alice, &channel, state(3, Update, 2_750))?;
    assert_eq!(
        refusal(close(&alice, &channel, None)),
        Some(Refusal::StalePost)
    );
    close(&alice, &channel, Some(held))?;
    Ok(())
}

/// Two contents at one number from the other party are kept as proof
#[test]
fn equal_numbers_kept() -> anyhow::Result<()> {
    let alice = party(1)?;
    let channel = against_cheater(&alice)?;
    let (first, second) = (
        forge(state(2, Update, 2_750)),
        forge(state(2, Update, 2_800)),
    );
    assert!(!alice.wallet.store_channel_state(&channel, &first)?);
    assert!(alice.wallet.store_channel_state(&channel, &second)?);
    let record = alice.wallet.channel_record(ID, alice.address)?.unwrap();
    assert_eq!(record.evidence, Some(Box::new([first, second])));
    Ok(())
}

/// Other contents for a number both parties signed are kept as proof
#[test]
fn agreed_number_kept() -> anyhow::Result<()> {
    let alice = party(1)?;
    let channel = against_cheater(&alice)?;
    let first = hold(&alice, &channel, state(2, Update, 2_750))?;
    sign(&alice, &channel, state(2, Update, 2_750))?;
    let second = forge(state(2, Update, 2_800));
    assert!(alice.wallet.store_channel_state(&channel, &second)?);
    let record = alice.wallet.channel_record(ID, alice.address)?.unwrap();
    assert_eq!(record.evidence, Some(Box::new([first, second])));
    assert_eq!(record.held.len(), 1);
    Ok(())
}

/// A state far above a post of its signer is kept to punish the post
#[test]
fn far_state_kept() -> anyhow::Result<()> {
    let alice = party(1)?;
    let channel = against_cheater(&alice)?;
    let stale = posted_by(&channel, channels::Party::One);
    let far = forge(state(9, Update, 2_750));
    assert!(alice.wallet.store_channel_state(&stale, &far)?);
    assert_eq!(
        answer(&alice, &stale, 6)?,
        Some(Answer::Punish {
            first: None,
            second: Box::new(far)
        })
    );
    Ok(())
}

/// A close below a later state is kept as proof, the close first
#[test]
fn low_close_kept() -> anyhow::Result<()> {
    let alice = party(1)?;
    let channel = against_cheater(&alice)?;
    let (low_close, later) = (
        forge(state(2, Close, 2_750)),
        forge(state(9, Update, 2_750)),
    );
    assert!(!alice.wallet.store_channel_state(&channel, &low_close)?);
    assert!(alice.wallet.store_channel_state(&channel, &later)?);
    let record = alice.wallet.channel_record(ID, alice.address)?.unwrap();
    assert_eq!(record.evidence, Some(Box::new([low_close, later])));
    Ok(())
}

/// States far above what the party signed cannot crowd out its record
#[test]
fn far_states_refused() -> anyhow::Result<()> {
    let alice = party(1)?;
    let channel = against_cheater(&alice)?;
    assert_eq!(
        refusal(
            alice
                .wallet
                .store_channel_state(&channel, &forge(state(9, Update, 2_750)))
        ),
        Some(Refusal::TooFarAhead)
    );
    Ok(())
}

/// Without a record a party may only accept a post or use a close
#[test]
fn record_required() -> anyhow::Result<()> {
    let alice = party(1)?;
    let channel = channel([alice.address, cheater_address()]);
    let theirs = forge(state(2, Update, 2_750));
    assert_eq!(
        refusal(sign(&alice, &channel, state(2, Update, 2_750))),
        Some(Refusal::NoRecord)
    );
    assert_eq!(
        refusal(alice.wallet.store_channel_state(&channel, &theirs)),
        Some(Refusal::NoRecord)
    );
    assert_eq!(
        refusal(close(&alice, &channel, None)),
        Some(Refusal::NoRecord)
    );
    assert_eq!(
        refusal(close(&alice, &channel, Some(theirs))),
        Some(Refusal::NoRecord)
    );
    let their_post = posted_by(&channel, channels::Party::One);
    assert_eq!(
        refusal(close(&alice, &their_post, None)),
        Some(Refusal::AcceptUnconfirmed)
    );
    assert!(!close_with(&alice, &their_post, None, true)?.posts);
    close(&alice, &channel, Some(forge(state(2, Close, 2_750))))?;
    Ok(())
}

fn posted(channel: &Channel, poster: channels::Party, number: u64) -> Channel {
    Channel {
        pending: Some(PendingClose {
            number,
            balances: if number == 1 {
                opening()
            } else {
                state(number, Update, 2_750).balances
            },
            poster,
            height: 5,
        }),
        ..channel.clone()
    }
}

fn answer(
    victim: &Party,
    channel: &Channel,
    height: u32,
) -> anyhow::Result<Option<Answer>> {
    let record = victim.wallet.channel_record(ID, victim.address)?.unwrap();
    Ok(channel_answer(
        channel,
        ID,
        channels::Party::Zero,
        &record,
        height,
    ))
}

/// Nothing pending and no proof: nothing to send
#[test]
fn quiet_channel_no_response() -> anyhow::Result<()> {
    let alice = party(1)?;
    let channel = against_cheater(&alice)?;
    hold(&alice, &channel, state(2, Update, 2_750))?;
    assert_eq!(answer(&alice, &channel, 9)?, None);
    Ok(())
}

/// Proof held from stored states is sent whatever is pending
#[test]
fn evidence_is_sent() -> anyhow::Result<()> {
    let alice = party(1)?;
    let channel = against_cheater(&alice)?;
    let first = hold(&alice, &channel, state(2, Update, 2_750))?;
    let second = forge(state(2, Update, 2_800));
    alice.wallet.store_channel_state(&channel, &second)?;
    assert_eq!(
        answer(&alice, &channel, 9)?,
        Some(Answer::Punish {
            first: Some(Box::new(first)),
            second: Box::new(second)
        })
    );
    Ok(())
}

/// A post two behind a held state is punished; one behind is replaced
#[test]
fn stale_post_answered() -> anyhow::Result<()> {
    let alice = party(1)?;
    let channel = against_cheater(&alice)?;
    hold(&alice, &channel, state(2, Update, 2_750))?;
    sign(&alice, &channel, state(2, Update, 2_750))?;
    let third = hold(&alice, &channel, state(3, Update, 2_750))?;
    sign(&alice, &channel, state(3, Update, 2_750))?;
    let cheater = channels::Party::One;
    assert_eq!(
        answer(&alice, &posted(&channel, cheater, 1), 9)?,
        Some(Answer::Punish {
            first: None,
            second: Box::new(third.clone())
        })
    );
    assert_eq!(
        answer(&alice, &posted(&channel, cheater, 2), 9)?,
        Some(Answer::Use(Box::new(third)))
    );
    assert_eq!(answer(&alice, &posted(&channel, cheater, 3), 9)?, None);
    Ok(())
}

/// A held proposal the party never signed is not posted for it
#[test]
fn proposal_not_posted() -> anyhow::Result<()> {
    let alice = party(1)?;
    let channel = against_cheater(&alice)?;
    hold(&alice, &channel, state(2, Update, 2_750))?;
    sign(&alice, &channel, state(2, Update, 2_750))?;
    hold(&alice, &channel, state(3, Update, 1_000))?;
    assert_eq!(
        answer(&alice, &posted(&channel, channels::Party::One, 2), 9)?,
        None
    );
    Ok(())
}

/// A post that differs from the held state of its number is punished
#[test]
fn contradicted_post_answered() -> anyhow::Result<()> {
    let alice = party(1)?;
    let channel = against_cheater(&alice)?;
    let held = hold(&alice, &channel, state(2, Update, 2_800))?;
    assert_eq!(
        answer(&alice, &posted(&channel, channels::Party::One, 2), 9)?,
        Some(Answer::Punish {
            first: None,
            second: Box::new(held)
        })
    );
    Ok(())
}

/// The party's own post is paid out once it is buried past its window
#[test]
fn own_post_paid_out() -> anyhow::Result<()> {
    let alice = party(1)?;
    let channel = against_cheater(&alice)?;
    let own = posted(&channel, channels::Party::Zero, 1);
    let buried =
        5 + channel.window + crate::types::channel::CHANNEL_PAYOUT_DEPTH;
    assert_eq!(answer(&alice, &own, buried - 1)?, None);
    assert_eq!(answer(&alice, &own, buried)?, Some(Answer::PayOut));
    let tx = alice.wallet.answer_channel(
        OPTIONS,
        &own,
        ID,
        alice.address,
        Answer::PayOut,
        1,
    )?;
    assert!(!tx.posts);
    assert!(matches!(
        tx.transaction.data,
        Some(TxData::ChannelClose { state: None, .. })
    ));
    Ok(())
}

/// An acceptance needs no request only while a reorg cannot hurt
#[test]
fn accept_on_request() -> anyhow::Result<()> {
    let alice = party(1)?;
    let channel = against_cheater(&alice)?;
    let their_post = posted_by(&channel, channels::Party::One);
    hold(&alice, &channel, state(2, Update, 2_750))?;
    sign(&alice, &channel, state(2, Update, 2_750))?;
    close(&alice, &their_post, None)?;
    sign(&alice, &channel, state(3, Update, 2_750))?;
    assert_eq!(
        refusal(close(&alice, &their_post, None)),
        Some(Refusal::AcceptUnconfirmed)
    );
    close_with(&alice, &their_post, None, true)?;
    Ok(())
}

/// A record outlives its channel by the longest window, or is forgotten
#[test]
fn gone_record_pruned() -> anyhow::Result<()> {
    use crate::types::channel::CHANNEL_MAX_WINDOW;

    let alice = party(1)?;
    against_cheater(&alice)?;
    let note = |present, height| {
        alice
            .wallet
            .note_channel_presence(ID, alice.address, present, height)
    };
    let gone_height = || -> anyhow::Result<_> {
        Ok(alice
            .wallet
            .channel_record(ID, alice.address)?
            .map(|record| record.gone_height))
    };
    note(false, 10)?;
    assert_eq!(gone_height()?, Some(Some(10)));
    note(true, 11)?;
    assert_eq!(gone_height()?, Some(None));
    note(false, 12)?;
    note(false, 11 + CHANNEL_MAX_WINDOW)?;
    assert_eq!(gone_height()?, Some(Some(12)));
    note(false, 12 + CHANNEL_MAX_WINDOW)?;
    assert_eq!(gone_height()?, None);

    against_cheater(&alice)?;
    alice.wallet.forget_channel(ID)?;
    assert_eq!(gone_height()?, None);
    Ok(())
}

/// The party that puts shares in signs an opening from its own wallet
#[test]
fn open_with_second_wallet() -> anyhow::Result<()> {
    let (alice, bob) = (party(1)?, party(2)?);
    let parties = [alice.address, bob.address];
    assert_eq!(
        refusal(bob.wallet.open_channel(
            OPTIONS,
            OpeningTerms {
                market_id: MARKET,
                parties: [alice.address, cheater_address()],
                opening: opening(),
                window: 6,
            },
            TERMS,
            1,
        )),
        Some(Refusal::NotAParty)
    );
    let built = bob.wallet.open_channel(
        OPTIONS,
        OpeningTerms {
            market_id: MARKET,
            parties,
            opening: opening(),
            window: 6,
        },
        TERMS,
        1,
    )?;
    let tx = &built.transaction;
    assert_eq!(Some(built.id), tx.channel_id());
    assert_eq!(built.actor, Some(alice.address));
    let funding: Vec<u64> = tx
        .outputs
        .iter()
        .filter(|output| output.address == built.id.address())
        .map(|output| output.get_value().to_sat())
        .collect();
    assert_eq!(funding, vec![TOTAL_SATS]);

    let sign_actor = |spent: &[Output], balance: &ChannelBalance| {
        alice.wallet.sign_channel_actor(
            rand::rng(),
            tx,
            spent,
            alice.address,
            balance,
            TERMS,
        )
    };
    assert_eq!(
        refusal(sign_actor(&[alice.coin()], &opening()[0])),
        Some(Refusal::SpendsWalletCoin)
    );
    assert_eq!(
        refusal(sign_actor(&[], &opening()[0])),
        Some(Refusal::UnknownInput)
    );
    assert_eq!(
        refusal(sign_actor(&[bob.coin()], &opening()[1])),
        Some(Refusal::WrongBalance)
    );
    let actor_proof = sign_actor(&[bob.coin()], &opening()[0])?;

    let send = |proof: Authorization| {
        bob.wallet
            .authorize_channel_open(rand::rng(), built.id, proof)
    };
    let forged = Authorization {
        verifying_key: (&test_util::key(CHEATER)).into(),
        signature: actor_proof.signature,
    };
    assert_eq!(refusal(send(forged)), Some(Refusal::BadActorProof));
    let authorized = send(actor_proof)?;
    assert_eq!(
        authorized.actor_proof.map(|proof| proof.get_address()),
        Some(alice.address)
    );
    bob.wallet.forget_channel_open(built.id)?;
    assert_eq!(
        refusal(bob.wallet.authorize_channel_open(
            rand::rng(),
            built.id,
            authorized.authorizations[0].clone()
        )),
        Some(Refusal::NoPendingOpen)
    );
    Ok(())
}

/// A channel with the cheater that the wallet finds on chain, having no
/// record of it
fn restored(alice: &Party) -> anyhow::Result<Channel> {
    let channel = channel([alice.address, cheater_address()]);
    alice.wallet.discover_channels(&[(ID, channel.clone())])?;
    Ok(channel)
}

/// A wallet finds the channels it has no record of, once, and leaves a
/// record it has alone
#[test]
fn restore_finds_channels() -> anyhow::Result<()> {
    let alice = party(1)?;
    let bob = party(2)?;
    start_record(&alice)?;
    let listed = [(ID, channel([alice.address, bob.address]))];

    assert!(alice.wallet.discover_channels(&listed)?.is_empty());
    assert_eq!(
        bob.wallet.discover_channels(&listed)?,
        vec![(ID, bob.address)]
    );
    assert!(bob.wallet.discover_channels(&listed)?.is_empty());
    let restored = |party: &Party| {
        party
            .wallet
            .channel_record(ID, party.address)
            .map(|record| record.map(|record| record.restored))
    };
    assert_eq!(restored(&alice)?, Some(false));
    assert_eq!(restored(&bob)?, Some(true));
    Ok(())
}

/// A restored record signs nothing and posts nothing, and still closes
/// with a close the other party signed
#[test]
fn restored_never_signs() -> anyhow::Result<()> {
    let alice = party(1)?;
    let channel = restored(&alice)?;
    assert!(sign(&alice, &channel, state(2, Update, 2_750)).is_err());
    assert!(close(&alice, &channel, None).is_err());
    assert!(
        close(&alice, &channel, Some(forge(state(2, Update, 2_750)))).is_err()
    );
    close(&alice, &channel, Some(forge(state(2, Close, 2_750))))?;
    Ok(())
}

/// A restored record accepts the other party's post only on request
#[test]
fn restored_accept_needs_flag() -> anyhow::Result<()> {
    let alice = party(1)?;
    let channel = restored(&alice)?;
    let their_post = posted_by(&channel, channels::Party::One);
    assert!(close(&alice, &their_post, None).is_err());
    close_with(&alice, &their_post, None, true)?;
    Ok(())
}

/// A restored record punishes a post two behind a state it holds, and
/// replaces no post
#[test]
fn restored_still_punishes() -> anyhow::Result<()> {
    let alice = party(1)?;
    let channel = restored(&alice)?;
    let third = hold(&alice, &channel, state(3, Update, 2_750))?;
    let cheater = channels::Party::One;
    assert_eq!(
        answer(&alice, &posted(&channel, cheater, 1), 9)?,
        Some(Answer::Punish {
            first: None,
            second: Box::new(third)
        })
    );
    assert_eq!(answer(&alice, &posted(&channel, cheater, 2), 9)?, None);
    Ok(())
}

/// The records a wallet exports import into a wallet restored from its
/// seed, marked restored
#[test]
fn import_round_trips() -> anyhow::Result<()> {
    let alice = party(1)?;
    let channel = against_cheater(&alice)?;
    hold(&alice, &channel, state(2, Update, 2_750))?;
    sign(&alice, &channel, state(2, Update, 2_750))?;
    hold(&alice, &channel, state(3, Update, 2_750))?;
    let exported = alice.wallet.channel_records()?;

    let recovered = party(1)?;
    for (id, address, record) in exported.clone() {
        recovered
            .wallet
            .import_channel_record(&channel, id, address, record)?;
    }
    let imported = recovered.wallet.channel_records()?;
    assert_eq!(imported.len(), 1);
    for ((_, _, imported), (_, _, mut exported)) in
        imported.into_iter().zip(exported)
    {
        exported.restored = true;
        assert_eq!(imported, exported);
    }
    assert!(sign(&recovered, &channel, state(3, Update, 2_750)).is_err());
    Ok(())
}

/// An import is refused for a party of another wallet, for a held state
/// the other party did not sign, and over a record that was not restored
#[test]
fn import_rejections() -> anyhow::Result<()> {
    let alice = party(1)?;
    let bob = party(2)?;
    let channel = against_cheater(&alice)?;
    hold(&alice, &channel, state(2, Update, 2_750))?;
    let record = alice.wallet.channel_record(ID, alice.address)?.unwrap();
    let import = |wallet: &Wallet, record: ChannelRecord| {
        wallet.import_channel_record(&channel, ID, alice.address, record)
    };

    assert!(import(&bob.wallet, record.clone()).is_err());
    assert!(import(&alice.wallet, record.clone()).is_err());
    let recovered = party(1)?;
    let forged = ChannelRecord {
        held: vec![test_util::sign(CHEATER + 1, state(2, Update, 2_750))],
        ..record.clone()
    };
    assert!(import(&recovered.wallet, forged).is_err());
    import(&recovered.wallet, record)?;
    Ok(())
}
