use serde::{Deserialize, Serialize};

pub use crate::types::channel::{
    Channel, CloseAction, Ending, Error, OpeningCheck, Party, Payout,
    PendingClose, SettledPayout, Signatures, check_opening, payout_outpoint,
};
use crate::{
    state::markets::block::TradeShareDelta, types::channel::ChannelId,
};

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ChannelUndoEntry {
    pub channel_id: ChannelId,
    /// The record before the block; `None` if the block opened the channel
    pub before: Option<Channel>,
    /// The share changes that undo the transaction's share moves
    pub(in crate::state) share_reverts: Vec<TradeShareDelta>,
}

#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub struct ChannelUndoData {
    /// One entry per channel transaction of the block
    pub txs: Vec<ChannelUndoEntry>,
    /// Records as they were before a settlement changed them
    pub settled: Vec<(ChannelId, Channel)>,
}

#[cfg(test)]
pub(crate) mod test_util {
    use crate::types::{
        Address, Authorization,
        authorization::{Dst, SigningKey, get_address, sign as sign_msg},
        channel::{ChannelState, SignedChannelState},
    };

    pub fn key(seed: u8) -> SigningKey {
        let scalar = curve25519_dalek::Scalar::from_bytes_mod_order([seed; 32]);
        SigningKey::from_scalar(scalar).expect("non-zero scalar")
    }

    pub fn address(seed: u8) -> Address {
        get_address(&(&key(seed)).into())
    }

    /// The state, signed by the key of `seed`
    pub fn sign(seed: u8, state: ChannelState) -> SignedChannelState {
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
}
