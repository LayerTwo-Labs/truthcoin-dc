use super::{
    Channel, ChannelBalance, ChannelId, ChannelState, ChannelStateType,
    ChannelTrade, CloseAction, Ending, Error, OpeningCheck, Party,
    PendingClose, SettledPayout, Signatures, SignedChannelState, check_opening,
};
use crate::{
    Address, Authorization, OutPoint, Output, OutputContent,
    authorization::{Dst, SigningKey, get_address, sign as sign_msg},
    hashes::Txid,
    market::MarketId,
};

pub(super) fn key(seed: u8) -> SigningKey {
    let scalar = curve25519_dalek::Scalar::from_bytes_mod_order([seed; 32]);
    SigningKey::from_scalar(scalar).expect("non-zero scalar")
}

fn address(seed: u8) -> Address {
    get_address(&(&key(seed)).into())
}

fn sign(seed: u8, state: ChannelState) -> SignedChannelState {
    let key = key(seed);
    let msg = state.signing_message().unwrap();
    SignedChannelState {
        state,
        authorization: Authorization {
            verifying_key: (&key).into(),
            signature: sign_msg(rand::rng(), &key, Dst::ChannelState, &msg),
        },
    }
}

const ID: ChannelId = ChannelId([9; 20]);
const STEP_FEE: u64 = 10;
const RESERVE: u64 = 1_000;
const WINDOW: u32 = 144;
const TOTAL_SATS: u64 = 15_000;

fn balance(sats: u64, shares: [u64; 2]) -> ChannelBalance {
    ChannelBalance {
        sats,
        shares: shares.to_vec(),
    }
}

fn opening() -> [ChannelBalance; 2] {
    [balance(0, [15_000, 15_000]), balance(TOTAL_SATS, [0, 0])]
}

fn outpoint(vout: u32) -> OutPoint {
    OutPoint::Regular {
        txid: Txid::from([5; 32]),
        vout,
    }
}

/// Party `p` signs with `key(p + 1)`
fn channel() -> Channel {
    Channel {
        market_id: MarketId::new([1; 6]),
        parties: [address(1), address(2)],
        window: WINDOW,
        step_fee_sats: STEP_FEE,
        reserve_sats: RESERVE,
        opening: opening(),
        funding: outpoint(0),
        settled: Vec::new(),
        pending: None,
    }
}

/// Party 0 holds `first_sats` and has sold 1,000 of outcome 0; party 1
/// holds the rest less the fee of `number`
fn split(number: u64, first_sats: u64) -> [ChannelBalance; 2] {
    let fee = STEP_FEE * (number - 1);
    [
        balance(first_sats, [14_000, 15_000]),
        balance(TOTAL_SATS - first_sats - fee, [1_000, 0]),
    ]
}

fn signed(
    party: u8,
    number: u64,
    r#type: ChannelStateType,
    balances: [ChannelBalance; 2],
) -> SignedChannelState {
    sign(
        party + 1,
        ChannelState {
            channel_id: ID,
            number,
            r#type,
            balances,
        },
    )
}

fn update(party: u8, number: u64) -> SignedChannelState {
    signed(party, number, ChannelStateType::Update, split(number, 750))
}

fn close(party: u8, number: u64) -> SignedChannelState {
    signed(party, number, ChannelStateType::Close, split(number, 750))
}

fn pending(poster: u8, number: u64) -> Channel {
    Channel {
        pending: Some(PendingClose {
            number,
            balances: if number == 1 {
                opening()
            } else {
                split(number, 750)
            },
            poster: Party::BOTH[usize::from(poster)],
            height: 100,
        }),
        ..channel()
    }
}

fn split_ending(number: u64) -> CloseAction {
    CloseAction::PayOut(Ending::Split {
        number,
        balances: split(number, 750),
    })
}

fn value_output(address: Address, sats: u64) -> Output {
    Output {
        address,
        content: OutputContent::Value(bitcoin::Amount::from_sat(sats)),
    }
}

fn open(
    opening: &[ChannelBalance; 2],
    window: u32,
    outputs: &[Output],
) -> Result<OpeningCheck, Error> {
    check_opening(ID, &channel().parties, opening, window, 2, 10, outputs)
}

fn funding() -> Vec<Output> {
    vec![
        value_output(address(1), 77),
        value_output(ID.address(), TOTAL_SATS),
    ]
}

/// A well-formed state names the party that signed it
#[test]
fn check_names_signer() {
    assert_eq!(channel().check(ID, &update(0, 2)), Ok(Party::Zero));
    assert_eq!(channel().check(ID, &close(1, 7)), Ok(Party::One));
}

/// A state of another channel is malformed
#[test]
fn wrong_channel() {
    let mut state = update(0, 2);
    state.state.channel_id = ChannelId([8; 20]);
    assert_eq!(channel().check(ID, &state), Err(Error::WrongChannel));
}

/// Number 1 is the opening and cannot be signed
#[test]
fn number_below_two() {
    let state = signed(0, 1, ChannelStateType::Update, opening());
    assert_eq!(channel().check(ID, &state), Err(Error::NumberTooLow(1)));
}

/// Each balance needs one share count per outcome
#[test]
fn outcome_count() {
    let mut balances = split(2, 750);
    balances[1].shares.push(0);
    let state = signed(0, 2, ChannelStateType::Update, balances);
    assert_eq!(channel().check(ID, &state), Err(Error::OutcomeCount));
    let short = [0, 1].map(|party| ChannelBalance {
        sats: split(2, 750)[party].sats,
        shares: vec![7_500],
    });
    let state = signed(0, 2, ChannelStateType::Update, short);
    assert_eq!(channel().check(ID, &state), Err(Error::OutcomeCount));
}

/// Shares of each outcome must add up to the channel's total
#[test]
fn share_total() {
    let mut balances = split(2, 750);
    balances[1].shares[1] = 1;
    let state = signed(0, 2, ChannelStateType::Update, balances);
    assert_eq!(channel().check(ID, &state), Err(Error::ShareTotal(1)));
}

/// A proposed trade moves shares and sats, charges its payer a step for
/// the update and one for the lock-in, and fits the channel
#[test]
fn proposal_fits() {
    let channel = channel();
    let base = channel.opening_state(ID);
    let trade = ChannelTrade {
        outcome_index: 0,
        shares: 1_000,
        sats: 750,
        fee_payer: address(2),
    };
    let propose = |trade| channel.propose(ID, Party::One, &base, 2, &trade);
    let [update, lock_in] = propose(trade).unwrap();
    assert_eq!((update.number, lock_in.number), (2, 3));
    assert_eq!(
        update.balances,
        [
            balance(750, [14_000, 15_000]),
            balance(TOTAL_SATS - 750 - STEP_FEE, [1_000, 0])
        ]
    );
    assert_eq!(lock_in.balances[0], update.balances[0]);
    assert_eq!(lock_in.balances[1].sats, update.balances[1].sats - STEP_FEE);
    let [undone, _] = channel
        .propose(
            ID,
            Party::One,
            &lock_in,
            4,
            &ChannelTrade {
                shares: -1_000,
                sats: -750,
                ..trade
            },
        )
        .unwrap();
    assert_eq!(undone.balances[0], base.balances[0]);

    assert!(
        propose(ChannelTrade {
            shares: 16_000,
            ..trade
        })
        .is_err()
    );
    assert!(
        propose(ChannelTrade {
            outcome_index: 2,
            ..trade
        })
        .is_err()
    );
    assert!(
        propose(ChannelTrade {
            fee_payer: address(3),
            ..trade
        })
        .is_err()
    );
}

/// Sats plus the fee of the number must equal the total, with no overflow
#[test]
fn sats_total() {
    let mut balances = split(2, 750);
    balances[1].sats += STEP_FEE;
    let state = signed(0, 2, ChannelStateType::Update, balances);
    assert_eq!(
        channel().check(ID, &state),
        Err(Error::SatsTotal {
            held: TOTAL_SATS,
            fee: STEP_FEE,
            total: TOTAL_SATS
        })
    );
    let state = signed(0, 3, ChannelStateType::Update, split(2, 750));
    assert!(matches!(
        channel().check(ID, &state),
        Err(Error::SatsTotal { .. })
    ));
    let huge = [
        balance(u64::MAX, [14_000, 15_000]),
        split(2, 750)[1].clone(),
    ];
    let state = signed(0, 2, ChannelStateType::Update, huge);
    assert_eq!(channel().check(ID, &state), Err(Error::Overflow));
}

/// A guaranteed value of exactly the reserve passes; one sat less fails
#[test]
fn reserve_boundary() {
    let at_reserve = [
        balance(TOTAL_SATS - STEP_FEE - RESERVE, [15_000, 15_000]),
        balance(RESERVE, [0, 0]),
    ];
    let state = signed(0, 2, ChannelStateType::Update, at_reserve);
    assert_eq!(channel().check(ID, &state), Ok(Party::Zero));
    let below = [
        balance(TOTAL_SATS - STEP_FEE - RESERVE + 1, [15_000, 15_000]),
        balance(RESERVE - 1, [0, 0]),
    ];
    let state = signed(0, 2, ChannelStateType::Update, below);
    assert_eq!(
        channel().check(ID, &state),
        Err(Error::BelowReserve(Party::One))
    );
    let shares_count = [
        balance(TOTAL_SATS - STEP_FEE, [14_000, 14_000]),
        balance(0, [1_000, 1_000]),
    ];
    let state = signed(0, 2, ChannelStateType::Update, shares_count);
    assert_eq!(channel().check(ID, &state), Ok(Party::Zero));
}

/// A state changed after signing, or signed by a stranger, is refused
#[test]
fn signature_required() {
    let mut altered = update(0, 2);
    altered.state.r#type = ChannelStateType::Close;
    assert_eq!(channel().check(ID, &altered), Err(Error::BadSignature));
    let stranger = update(5, 2);
    assert_eq!(channel().check(ID, &stranger), Err(Error::NotAParty));
}

/// A signature that validation already checked is not checked again
#[test]
fn trusted_skips_signature() {
    let mut altered = update(1, 4);
    altered.state.balances = split(4, 800);
    assert_eq!(
        channel().close(ID, Party::Zero, Some(&altered), 60),
        Err(Error::BadSignature)
    );
    assert!(
        channel()
            .close_with(
                ID,
                Party::Zero,
                Some(&altered),
                60,
                Signatures::Trusted
            )
            .is_ok()
    );
    assert_eq!(
        channel().punish_with(
            ID,
            Some(&update(1, 4)),
            &altered,
            Signatures::Trusted
        ),
        Ok(Party::One)
    );
}

/// No state, nothing pending: the opening becomes the pending close
#[test]
fn bare_close_posts_opening() {
    assert_eq!(
        channel().close(ID, Party::One, None, 50),
        Ok(CloseAction::Pend(PendingClose {
            number: 1,
            balances: opening(),
            poster: Party::One,
            height: 50,
        }))
    );
}

/// No state, the other party's post pending: paid out at once
#[test]
fn bare_close_accepts_post() {
    assert_eq!(
        pending(0, 3).close(ID, Party::One, None, 100),
        Ok(split_ending(3))
    );
}

/// No state, the closer's own post pending: only once the window passed
#[test]
fn bare_close_waits_window() {
    let channel = pending(0, 3);
    assert_eq!(
        channel.close(ID, Party::Zero, None, 100 + WINDOW - 1),
        Err(Error::WindowOpen)
    );
    assert_eq!(
        channel.close(ID, Party::Zero, None, 100 + WINDOW),
        Ok(split_ending(3))
    );
}

/// An update with nothing pending becomes the pending close
#[test]
fn update_posts() {
    assert_eq!(
        channel().close(ID, Party::Zero, Some(&update(1, 4)), 60),
        Ok(CloseAction::Pend(PendingClose {
            number: 4,
            balances: split(4, 750),
            poster: Party::Zero,
            height: 60,
        }))
    );
}

/// An update replaces the other party's post only with a higher number
#[test]
fn update_replaces_higher() {
    let channel = pending(0, 3);
    assert_eq!(
        channel.close(ID, Party::One, Some(&update(0, 4)), 120),
        Ok(CloseAction::Pend(PendingClose {
            number: 4,
            balances: split(4, 750),
            poster: Party::One,
            height: 120,
        }))
    );
    assert_eq!(
        channel.close(ID, Party::One, Some(&update(0, 3)), 120),
        Err(Error::NotHigher)
    );
    assert_eq!(
        channel.close(ID, Party::One, Some(&update(0, 2)), 120),
        Err(Error::NotHigher)
    );
}

/// An update cannot replace the closer's own post
#[test]
fn update_over_own_post() {
    assert_eq!(
        pending(0, 3).close(ID, Party::Zero, Some(&update(1, 5)), 120),
        Err(Error::OwnPendingClose)
    );
}

/// A close pays out at once whatever is pending, even a higher post
#[test]
fn close_pays_out() {
    for channel in [channel(), pending(1, 6), pending(0, 6)] {
        assert_eq!(
            channel.close(ID, Party::Zero, Some(&close(1, 4)), 101),
            Ok(split_ending(4))
        );
    }
}

/// The state a closer uses must carry the other party's signature
#[test]
fn close_needs_other_signer() {
    for state in [update(0, 4), close(0, 4)] {
        assert_eq!(
            channel().close(ID, Party::Zero, Some(&state), 60),
            Err(Error::NotOtherParty)
        );
    }
}

/// G1: one number, two contents. The kind is not part of the contents.
#[test]
fn equal_numbers() {
    let other_contents = signed(1, 4, ChannelStateType::Update, split(4, 800));
    assert_eq!(
        channel().punish(ID, Some(&update(1, 4)), &other_contents),
        Ok(Party::One)
    );
    assert_eq!(
        channel().punish(ID, Some(&update(1, 4)), &close(1, 4)),
        Err(Error::NoGuilt)
    );
}

/// G2: a close below another signed state, of either kind
#[test]
fn low_close() {
    for higher in [update(0, 5), close(0, 5)] {
        assert_eq!(
            channel().punish(ID, Some(&close(0, 4)), &higher),
            Ok(Party::Zero)
        );
    }
    assert_eq!(
        channel().punish(ID, Some(&close(0, 4)), &update(0, 3)),
        Err(Error::NoGuilt)
    );
    assert_eq!(
        channel().punish(ID, Some(&update(0, 4)), &update(0, 5)),
        Err(Error::NoGuilt)
    );
}

/// G3: one behind the poster's own signature is safe, two behind is not
#[test]
fn stale_post() {
    let channel = pending(0, 3);
    assert_eq!(channel.punish(ID, None, &update(0, 4)), Err(Error::NoGuilt));
    assert_eq!(channel.punish(ID, None, &update(0, 5)), Ok(Party::Zero));
    assert_eq!(channel.punish(ID, None, &close(0, 5)), Ok(Party::Zero));
    assert_eq!(
        pending(1, 1).punish(ID, None, &update(1, 3)),
        Ok(Party::One)
    );
    assert_eq!(
        pending(1, 1).punish(ID, None, &update(1, 2)),
        Err(Error::NoGuilt)
    );
}

/// G1 against a post: the poster signed other contents for its number
#[test]
fn post_contradicted() {
    let channel = pending(0, 3);
    let other_contents = signed(0, 3, ChannelStateType::Update, split(3, 800));
    assert_eq!(channel.punish(ID, None, &other_contents), Ok(Party::Zero));
    assert_eq!(channel.punish(ID, None, &update(0, 3)), Err(Error::NoGuilt));
}

/// Evidence alone needs a pending close posted by its signer
#[test]
fn evidence_needs_post() {
    assert_eq!(
        channel().punish(ID, None, &update(0, 5)),
        Err(Error::NoPendingClose)
    );
    assert_eq!(
        pending(1, 3).punish(ID, None, &update(0, 5)),
        Err(Error::NoPendingClose)
    );
}

/// Both states of a pair must carry the same party's signature
#[test]
fn evidence_one_signer() {
    assert_eq!(
        channel().punish(ID, Some(&close(0, 4)), &update(1, 5)),
        Err(Error::SignersDiffer)
    );
}

/// A split while trading: balances as signed, the fee of the number
#[test]
fn split_while_trading() {
    let balances = split(3, 750);
    let payout = channel()
        .payout(
            &Ending::Split {
                number: 3,
                balances: balances.clone(),
            },
            false,
        )
        .unwrap();
    assert_eq!(payout.sats, [750, 14_230]);
    assert_eq!(payout.shares, [vec![14_000, 15_000], vec![1_000, 0]]);
    assert_eq!(payout.fee_sats, 20);
    assert_eq!(
        payout.sats[0] + payout.sats[1] + payout.fee_sats,
        TOTAL_SATS
    );
}

/// A split of state 1 returns the opening and pays no fee
#[test]
fn opening_split_free() {
    let payout = channel()
        .payout(
            &Ending::Split {
                number: 1,
                balances: opening(),
            },
            false,
        )
        .unwrap();
    assert_eq!(payout.sats, [0, TOTAL_SATS]);
    assert_eq!(payout.shares, [vec![15_000, 15_000], vec![0, 0]]);
    assert_eq!(payout.fee_sats, 0);
}

fn settled() -> Channel {
    Channel {
        settled: vec![
            SettledPayout {
                outcome_index: 0,
                outpoint: outpoint(1),
                sats: 10_000,
            },
            SettledPayout {
                outcome_index: 1,
                outpoint: outpoint(2),
                sats: 4_999,
            },
        ],
        ..channel()
    }
}

/// A split after settlement shares each payout, rounding party 0 down
#[test]
fn split_after_settlement() {
    let payout = settled()
        .payout(
            &Ending::Split {
                number: 3,
                balances: split(3, 750),
            },
            true,
        )
        .unwrap();
    let first_part = 10_000 * 14_000 / 15_000;
    assert_eq!(first_part, 9_333);
    assert_eq!(payout.sats, [750 + first_part + 4_999, 14_230 + 667]);
    assert_eq!(payout.shares, [Vec::<u64>::new(), Vec::new()]);
    assert_eq!(payout.fee_sats, 0);
    assert_eq!(
        payout.sats[0] + payout.sats[1],
        TOTAL_SATS - 20 + 10_000 + 4_999
    );
}

/// Guilt while trading costs the reserve and the pending close's fee
#[test]
fn guilt_while_trading() {
    let payout = channel()
        .payout(&Ending::Guilt { guilty: Party::One }, false)
        .unwrap();
    assert_eq!(payout.sats, [TOTAL_SATS - RESERVE, 0]);
    assert_eq!(payout.shares, [vec![15_000, 15_000], Vec::new()]);
    assert_eq!(payout.fee_sats, RESERVE);

    let payout = pending(0, 3)
        .payout(
            &Ending::Guilt {
                guilty: Party::Zero,
            },
            false,
        )
        .unwrap();
    assert_eq!(payout.sats, [0, TOTAL_SATS - RESERVE - 20]);
    assert_eq!(payout.shares, [Vec::new(), vec![15_000, 15_000]]);
    assert_eq!(payout.fee_sats, RESERVE + 20);
}

/// The guilt fee never exceeds the channel's sats
#[test]
fn guilt_fee_capped() {
    let poor = Channel {
        opening: [balance(0, [15_000, 15_000]), balance(400, [5_000, 5_000])],
        ..channel()
    };
    let payout = poor
        .payout(
            &Ending::Guilt {
                guilty: Party::Zero,
            },
            false,
        )
        .unwrap();
    assert_eq!(payout.sats, [0, 0]);
    assert_eq!(payout.shares, [Vec::new(), vec![20_000, 20_000]]);
    assert_eq!(payout.fee_sats, 400);
}

/// Guilt after settlement gives the payouts too, and burns the fee
#[test]
fn guilt_after_settlement() {
    let payout = settled()
        .payout(
            &Ending::Guilt {
                guilty: Party::Zero,
            },
            true,
        )
        .unwrap();
    assert_eq!(payout.sats, [0, TOTAL_SATS - RESERVE + 14_999]);
    assert_eq!(payout.shares, [Vec::<u64>::new(), Vec::new()]);
    assert_eq!(payout.fee_sats, 0);
}

/// A valid opening yields the reserve and the funding output
#[test]
fn opening_accepted() {
    assert_eq!(
        open(&opening(), WINDOW, &funding()),
        Ok(OpeningCheck {
            reserve_sats: RESERVE,
            funding_vout: 1,
        })
    );
}

/// Above the minimum the reserve is one hundredth of the capacity
#[test]
fn reserve_from_capacity() {
    let large = [balance(0, [500_000, 300_000]), balance(200_000, [0, 0])];
    let outputs = [value_output(ID.address(), 200_000)];
    assert_eq!(
        open(&large, WINDOW, &outputs),
        Ok(OpeningCheck {
            reserve_sats: 5_000,
            funding_vout: 0,
        })
    );
}

/// A step fee above the other terms sets the reserve
#[test]
fn reserve_covers_step_fee() {
    let open = |step_fee_sats| {
        check_opening(
            ID,
            &channel().parties,
            &opening(),
            WINDOW,
            2,
            step_fee_sats,
            &funding(),
        )
    };
    assert_eq!(
        open(TOTAL_SATS),
        Ok(OpeningCheck {
            reserve_sats: TOTAL_SATS,
            funding_vout: 1,
        })
    );
    assert_eq!(open(TOTAL_SATS + 1), Err(Error::BelowReserve(Party::Zero)));
}

/// Both opening balances must meet the reserve
#[test]
fn opening_below_reserve() {
    let thin = [balance(0, [999, 15_000]), balance(TOTAL_SATS, [0, 0])];
    assert_eq!(
        open(&thin, WINDOW, &funding()),
        Err(Error::BelowReserve(Party::Zero))
    );
}

/// The two parties must differ
#[test]
fn same_parties() {
    assert_eq!(
        check_opening(
            ID,
            &[address(1), address(1)],
            &opening(),
            WINDOW,
            2,
            10,
            &funding()
        ),
        Err(Error::SameParties)
    );
}

/// A channel's own address cannot be one of its parties
#[test]
fn channel_not_party() {
    assert_eq!(
        check_opening(
            ID,
            &[address(1), ID.address()],
            &opening(),
            WINDOW,
            2,
            10,
            &funding()
        ),
        Err(Error::PartyIsChannel)
    );
}

/// The window is bounded on both sides, bounds included
#[test]
fn window_bounds() {
    assert_eq!(open(&opening(), 5, &funding()), Err(Error::Window(5)));
    assert!(open(&opening(), 6, &funding()).is_ok());
    assert!(open(&opening(), 4_320, &funding()).is_ok());
    assert_eq!(
        open(&opening(), 4_321, &funding()),
        Err(Error::Window(4_321))
    );
}

/// OpeningCheck balances need one count per outcome, each fitting an account
#[test]
fn opening_share_counts() {
    let mut short = opening();
    short[1].shares.pop();
    assert_eq!(open(&short, WINDOW, &funding()), Err(Error::OutcomeCount));
    let mut huge = opening();
    huge[0].shares[0] = i64::MAX as u64 + 1;
    assert_eq!(open(&huge, WINDOW, &funding()), Err(Error::SharesTooLarge));
}

/// Exactly one value output, above zero, equal to the opening sats
#[test]
fn funding_output() {
    let pays = |sats| value_output(ID.address(), sats);
    let market_funds = Output {
        address: ID.address(),
        content: OutputContent::MarketFunds {
            market_id: [1; 6],
            amount: bitcoin::Amount::from_sat(TOTAL_SATS),
            is_fee: false,
        },
    };
    for outputs in [
        vec![],
        vec![value_output(address(1), TOTAL_SATS)],
        vec![pays(TOTAL_SATS - 1)],
        vec![pays(TOTAL_SATS), pays(1)],
        vec![market_funds],
    ] {
        assert_eq!(open(&opening(), WINDOW, &outputs), Err(Error::Funding));
    }
    let no_sats = [balance(0, [15_000, 15_000]), balance(0, [15_000, 15_000])];
    assert_eq!(open(&no_sats, WINDOW, &[pays(0)]), Err(Error::Funding));
}
