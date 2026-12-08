use sneed::RoTxn;

use crate::{
    state::{
        Error, State,
        channels::{self, CloseAction, Ending, Signatures},
        markets::block::{check_channel_end, check_channel_open},
    },
    types::{FilledTransaction, TxData},
    validation::{MarketValidator, VoteValidator},
};

pub struct ChannelValidator;

impl ChannelValidator {
    fn invalid(reason: String) -> Error {
        Error::InvalidTransaction { reason }
    }

    pub fn validate_open(
        state: &State,
        rotxn: &RoTxn,
        tx: &FilledTransaction,
    ) -> Result<(), Error> {
        let Some(TxData::ChannelOpen {
            market_id,
            parties,
            opening,
            window: _,
        }) = &tx.transaction.data
        else {
            return Err(Self::invalid("Not a channel open".to_string()));
        };
        MarketValidator::trading_market(state, rotxn, market_id)?;
        let id = tx.transaction.channel_id().ok_or_else(|| {
            Self::invalid("A channel open needs an input".to_string())
        })?;
        if state.try_get_channel(rotxn, &id)?.is_some() {
            return Err(Self::invalid(format!("Channel {id} already exists")));
        }
        parties
            .iter()
            .zip(opening)
            .filter(|(_, balance)| balance.holds_shares())
            .try_for_each(|(party, _)| {
                VoteValidator::validate_actor_identity(tx, *party)
            })?;
        check_channel_open(state, rotxn, tx)
    }

    pub fn validate_close(
        state: &State,
        rotxn: &RoTxn,
        tx: &FilledTransaction,
        override_height: Option<u32>,
    ) -> Result<(), Error> {
        let Some(TxData::ChannelClose {
            channel_id: id,
            closer,
            state: signed,
        }) = &tx.transaction.data
        else {
            return Err(Self::invalid("Not a channel close".to_string()));
        };
        let channel = state.get_channel(rotxn, id)?;
        let closer_party = channel
            .party(*closer)
            .ok_or(channels::Error::CloserNotAParty)?;
        VoteValidator::validate_actor_identity(tx, *closer)?;
        let height = match override_height {
            Some(height) => height,
            None => state
                .try_get_height(rotxn)?
                .map_or(0, |tip| tip.saturating_add(1)),
        };
        match channel.close_with(
            *id,
            closer_party,
            signed.as_deref(),
            height,
            Signatures::Verify,
        )? {
            CloseAction::PayOut(ending) => {
                check_channel_end(state, rotxn, *id, channel, &ending)
            }
            CloseAction::Pend(_) => Ok(()),
        }
    }

    pub fn validate_punish(
        state: &State,
        rotxn: &RoTxn,
        tx: &FilledTransaction,
    ) -> Result<(), Error> {
        let Some(TxData::ChannelPunish {
            channel_id: id,
            first,
            second,
        }) = &tx.transaction.data
        else {
            return Err(Self::invalid("Not a channel punish".to_string()));
        };
        let channel = state.get_channel(rotxn, id)?;
        let guilty = channel.punish_with(
            *id,
            first.as_deref(),
            second,
            Signatures::Verify,
        )?;
        check_channel_end(state, rotxn, *id, channel, &Ending::Guilt { guilty })
    }
}
