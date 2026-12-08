use super::{
    ChannelBalance, ChannelId, ChannelState, ChannelStateType,
    SignedChannelState, rule_tests::key,
};
use crate::{
    Address, Authorization, GetAddress, OutPoint, VerifyingKey,
    authorization::{Dst, SigningKey, sign},
    hashes::Txid,
    market::MarketId,
};

fn state(number: u64) -> ChannelState {
    ChannelState {
        channel_id: ChannelId([4; 20]),
        number,
        r#type: ChannelStateType::Update,
        balances: [
            ChannelBalance {
                sats: 5,
                shares: vec![3, 9],
            },
            ChannelBalance {
                sats: 0,
                shares: vec![],
            },
        ],
    }
}

fn signed(
    key: &SigningKey,
    state: ChannelState,
    dst: Dst,
) -> SignedChannelState {
    let msg = state.signing_message().unwrap();
    SignedChannelState {
        state,
        authorization: Authorization {
            verifying_key: VerifyingKey::from(key),
            signature: sign(rand::rng(), key, dst, &msg),
        },
    }
}

/// The id follows the first input and every term of the opening, and
/// reads back from its hex and JSON forms
#[test]
fn id_round_trips() {
    let outpoint = |vout| OutPoint::Regular {
        txid: Txid::from([1; 32]),
        vout,
    };
    let parties = [Address([1; 20]), Address([2; 20])];
    let opening = state(2).balances;
    let id_of = |outpoint, market, parties, opening, window| {
        ChannelId::new(
            &outpoint,
            &MarketId([market; 6]),
            parties,
            opening,
            window,
        )
        .unwrap()
    };
    let id = id_of(outpoint(0), 3, &parties, &opening, 6);
    let [first, second] = opening.clone();
    let others = [
        id_of(outpoint(1), 3, &parties, &opening, 6),
        id_of(outpoint(0), 4, &parties, &opening, 6),
        id_of(outpoint(0), 3, &[parties[1], parties[0]], &opening, 6),
        id_of(outpoint(0), 3, &parties, &[second, first], 6),
        id_of(outpoint(0), 3, &parties, &opening, 7),
    ];
    assert!(others.iter().all(|other| *other != id));
    assert_eq!(id.address().0, id.0);
    assert_eq!(id.to_string().parse::<ChannelId>().unwrap(), id);
    let json = serde_json::to_string(&id).unwrap();
    assert_eq!(json, format!("\"{id}\""));
    assert_eq!(serde_json::from_str::<ChannelId>(&json).unwrap(), id);
}

/// Sats plus the smallest share count, zero shares for an empty list
#[test]
fn guaranteed_value() {
    let [with_shares, empty] = state(2).balances;
    assert_eq!(with_shares.guaranteed_value(), Some(8));
    assert_eq!(empty.guaranteed_value(), Some(0));
    let overflow = ChannelBalance {
        sats: u64::MAX,
        shares: vec![1],
    };
    assert_eq!(overflow.guaranteed_value(), None);
}

/// Only a signature under the channel tag over the same state counts
#[test]
fn signer_needs_tag() {
    let key = key(7);
    let good = signed(&key, state(2), Dst::ChannelState);
    assert_eq!(good.signer(), Some(good.authorization.get_address()));

    let wrong_tag = signed(&key, state(2), Dst::VotecoinOffer);
    assert_eq!(wrong_tag.signer(), None);

    let mut altered = good;
    altered.state.number = 3;
    assert_eq!(altered.signer(), None);
}
