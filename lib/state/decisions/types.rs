use crate::math::decisions::SECONDS_PER_BLOCK;
use crate::math::voting::constants::BITCOIN_HIVEMIND_NEUTRAL_VALUE;
use crate::state::Error;
use crate::types::{Network, SECONDS_PER_QUARTER, Txid};
use serde::{Deserialize, Serialize};
use std::num::NonZeroU32;

pub use truthcoin_dc_types::decision::{DecisionId, DecisionType};

pub const MAX_CATEGORY_OPTIONS: usize = 256;
pub const MAX_OPTION_LABEL_BYTES: usize = 64;
pub const MAX_SCALED_STEPS: f64 = 1e9;

fn is_step_aligned(delta: f64, step: f64) -> bool {
    let steps = delta / step;
    (steps - steps.round()).abs() <= 1e-6
}

#[derive(
    Clone, Debug, Deserialize, Serialize, Eq, PartialEq, Ord, PartialOrd,
)]
pub struct Decision {
    pub market_maker_pubkey_hash: [u8; 20],
    pub decision_type: DecisionType,
    pub header: String,
    pub description: String,
    pub option_0_label: Option<String>,
    pub option_1_label: Option<String>,
    pub tags: Vec<String>,
}

impl Decision {
    pub fn new(
        market_maker_pubkey_hash: [u8; 20],
        decision_type: DecisionType,
        header: String,
        description: String,
        option_0_label: Option<String>,
        option_1_label: Option<String>,
        tags: Vec<String>,
    ) -> Result<Self, Error> {
        if header.len() > 100 {
            return Err(Error::InvalidDecisionId {
                reason: "Header must be 100 bytes or less".to_string(),
            });
        }
        if description.len() > 2000 {
            return Err(Error::InvalidDecisionId {
                reason: "Description must be 2000 bytes or less".to_string(),
            });
        }
        if tags.len() > 10 {
            return Err(Error::InvalidDecisionId {
                reason: "Maximum 10 tags allowed".to_string(),
            });
        }
        for tag in &tags {
            if tag.len() > 50 {
                return Err(Error::InvalidDecisionId {
                    reason: format!("Tag '{tag}' exceeds 50 byte limit"),
                });
            }
        }
        for label in [&option_0_label, &option_1_label].into_iter().flatten() {
            if label.len() > MAX_OPTION_LABEL_BYTES {
                return Err(Error::InvalidDecisionId {
                    reason: format!(
                        "Option label '{label}' exceeds \
                         {MAX_OPTION_LABEL_BYTES} byte limit"
                    ),
                });
            }
        }

        match &decision_type {
            DecisionType::Binary => {}
            DecisionType::Scaled {
                min,
                max,
                increment,
            } => {
                if !min.is_finite()
                    || !max.is_finite()
                    || !increment.is_finite()
                    || min >= max
                    || *increment <= 0.0
                {
                    return Err(Error::InvalidScaled {
                        reason: format!(
                            "invalid bounds: min={min}, max={max}, \
                             increment={increment}"
                        ),
                    });
                }
                if !is_step_aligned(max - min, *increment) {
                    return Err(Error::InvalidScaled {
                        reason: format!(
                            "(max - min) = {} is not an integer multiple of \
                             increment {increment}",
                            max - min
                        ),
                    });
                }
                let steps = min.abs().max(max.abs()).max(max - min) / increment;
                if steps > MAX_SCALED_STEPS {
                    return Err(Error::InvalidScaled {
                        reason: format!(
                            "bounds span {steps} increments, more than \
                             {MAX_SCALED_STEPS}"
                        ),
                    });
                }
            }
            DecisionType::Category { options } => {
                if options.len() < 2 {
                    return Err(Error::InvalidDecisionId {
                        reason: "Category decisions require \
                                 at least 2 options"
                            .to_string(),
                    });
                }
                if options.len() > MAX_CATEGORY_OPTIONS {
                    return Err(Error::InvalidDecisionId {
                        reason: format!(
                            "Category decisions permit at most \
                             {MAX_CATEGORY_OPTIONS} options"
                        ),
                    });
                }
                if let Some(option) = options
                    .iter()
                    .find(|option| option.len() > MAX_OPTION_LABEL_BYTES)
                {
                    return Err(Error::InvalidDecisionId {
                        reason: format!(
                            "Category option '{option}' exceeds \
                             {MAX_OPTION_LABEL_BYTES} byte limit"
                        ),
                    });
                }
            }
        }

        Ok(Decision {
            market_maker_pubkey_hash,
            decision_type,
            header,
            description,
            option_0_label,
            option_1_label,
            tags,
        })
    }

    pub fn is_scaled(&self) -> bool {
        matches!(self.decision_type, DecisionType::Scaled { .. })
    }

    pub fn is_categorical(&self) -> bool {
        matches!(self.decision_type, DecisionType::Category { .. })
    }

    pub fn option_count(&self) -> Option<usize> {
        match &self.decision_type {
            DecisionType::Category { options } => Some(options.len()),
            _ => None,
        }
    }

    pub fn inconclusive_index(&self) -> Option<u16> {
        self.option_count().map(|n| n as u16)
    }

    /// Rejects a normalized vote that is not an answer to this decision:
    /// binary 0, 1 or 0.5, a categorical index up to the Inconclusive
    /// option, a scaled value on the increment grid or the 0.5 midpoint
    pub fn validate_normalized(&self, vote: f64) -> Result<(), Error> {
        let reason = match &self.decision_type {
            DecisionType::Binary => {
                (![0.0, BITCOIN_HIVEMIND_NEUTRAL_VALUE, 1.0].contains(&vote))
                    .then(|| {
                        format!(
                            "Binary vote {vote} must be 0, 1 or 0.5 \
                         (Inconclusive)"
                        )
                    })
            }
            DecisionType::Scaled {
                min,
                max,
                increment,
            } => (!(0.0..=1.0).contains(&vote)
                || (vote != BITCOIN_HIVEMIND_NEUTRAL_VALUE
                    && !is_step_aligned(vote * (max - min), *increment)))
            .then(|| {
                format!(
                    "Scaled vote {} must lie in [{min}, {max}] on \
                         increment {increment}, or be the midpoint",
                    self.denormalize_value(vote)
                )
            }),
            DecisionType::Category { options } => {
                let count = options.len();
                (vote < 0.0 || vote.fract() != 0.0 || vote > count as f64).then(
                    || {
                        format!(
                            "Categorical vote {vote} must be an option \
                             index in 0..={count} ({count} = Inconclusive)"
                        )
                    },
                )
            }
        };
        reason.map_or(Ok(()), |reason| Err(Error::InvalidVoteValue { reason }))
    }

    /// The normalized Inconclusive vote: the Inconclusive option on a
    /// categorical decision, the midpoint on a binary or scaled one
    pub fn inconclusive_vote(&self) -> f64 {
        self.inconclusive_index()
            .map_or(BITCOIN_HIVEMIND_NEUTRAL_VALUE, f64::from)
    }

    pub fn get_category_labels(&self) -> Option<&[String]> {
        match &self.decision_type {
            DecisionType::Category { options } => Some(options),
            _ => None,
        }
    }

    pub fn scale_min(&self) -> Option<f64> {
        match &self.decision_type {
            DecisionType::Scaled { min, .. } => Some(*min),
            _ => None,
        }
    }

    pub fn scale_max(&self) -> Option<f64> {
        match &self.decision_type {
            DecisionType::Scaled { max, .. } => Some(*max),
            _ => None,
        }
    }

    pub fn id(&self) -> [u8; 32] {
        use crate::types::hashes;

        let hash_data = (
            &self.market_maker_pubkey_hash,
            &self.decision_type,
            &self.header,
            &self.description,
            &self.option_0_label,
            &self.option_1_label,
            &self.tags,
        );

        hashes::hash(&hash_data)
    }

    pub fn get_binary_labels(&self) -> (String, String) {
        let label0 = self.option_0_label.as_deref().unwrap_or("No").to_string();
        let label1 =
            self.option_1_label.as_deref().unwrap_or("Yes").to_string();
        (label0, label1)
    }

    pub fn normalize_value(&self, user_value: f64) -> f64 {
        if user_value.is_nan() {
            return f64::NAN;
        }

        match &self.decision_type {
            DecisionType::Scaled { min, max, .. } => {
                let range = max - min;
                if range == 0.0 {
                    return 0.5;
                }
                (user_value - min) / range
            }
            DecisionType::Binary | DecisionType::Category { .. } => user_value,
        }
    }

    pub fn denormalize_value(&self, internal_value: f64) -> f64 {
        if internal_value.is_nan() {
            return f64::NAN;
        }

        match &self.decision_type {
            DecisionType::Scaled { min, max, .. } => {
                let range = max - min;
                internal_value * range + min
            }
            DecisionType::Binary | DecisionType::Category { .. } => {
                internal_value
            }
        }
    }

    pub fn validate_and_normalize(
        &self,
        user_value: f64,
    ) -> Result<f64, Error> {
        let normalized = self.normalize_value(user_value);
        self.validate_normalized(normalized)?;
        Ok(normalized)
    }

    pub fn get_display_range(&self) -> (f64, f64) {
        match &self.decision_type {
            DecisionType::Scaled { min, max, .. } => (*min, *max),
            DecisionType::Binary => (0.0, 1.0),
            DecisionType::Category { options } => (0.0, options.len() as f64),
        }
    }
}

pub use crate::types::decision::DecisionState;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct DecisionStateHistory {
    pub state_history: Vec<(DecisionState, u32, Option<f64>)>,
}

impl DecisionStateHistory {
    pub fn new_claimed(height: u32) -> Self {
        Self {
            state_history: vec![(DecisionState::Claimed, height, None)],
        }
    }

    pub fn new(initial_height: u32) -> Self {
        Self::new_claimed(initial_height)
    }

    pub fn current_state(&self) -> DecisionState {
        self.state_history
            .last()
            .map(|(s, _, _)| *s)
            .unwrap_or(DecisionState::Created)
    }

    pub fn transition_to_voting(&mut self, height: u32) -> Result<(), Error> {
        let current = self.current_state();
        if !current.can_transition_to(DecisionState::Voting) {
            return Err(Error::InvalidDecisionState {
                reason: format!("Cannot transition to Voting from {current:?}"),
            });
        }
        self.state_history
            .push((DecisionState::Voting, height, None));
        Ok(())
    }

    pub fn transition_to_revealing(
        &mut self,
        height: u32,
    ) -> Result<(), Error> {
        let current = self.current_state();
        if !current.can_transition_to(DecisionState::Revealing) {
            return Err(Error::InvalidDecisionState {
                reason: format!(
                    "Cannot transition to Revealing from {current:?}"
                ),
            });
        }
        self.state_history
            .push((DecisionState::Revealing, height, None));
        Ok(())
    }

    pub fn transition_to_resolved(
        &mut self,
        consensus_outcome: f64,
        height: u32,
    ) -> Result<(), Error> {
        let current = self.current_state();
        if !current.can_transition_to(DecisionState::Resolved) {
            return Err(Error::InvalidDecisionState {
                reason: format!(
                    "Cannot transition to Resolved from {current:?}"
                ),
            });
        }

        if consensus_outcome < -1.0 {
            return Err(Error::InvalidDecisionState {
                reason: format!(
                    "Consensus outcome {consensus_outcome} \
                     is invalid (< -1.0)"
                ),
            });
        }

        self.state_history.push((
            DecisionState::Resolved,
            height,
            Some(consensus_outcome),
        ));
        Ok(())
    }

    pub fn can_accept_votes(&self) -> bool {
        self.current_state() == DecisionState::Voting
    }

    pub fn has_consensus(&self) -> bool {
        self.current_state().has_consensus()
    }

    pub fn consensus_outcome(&self) -> Option<f64> {
        self.state_history
            .iter()
            .find(|(s, _, _)| *s == DecisionState::Resolved)
            .and_then(|(_, _, outcome)| *outcome)
    }

    pub fn has_reached_state(&self, state: DecisionState) -> bool {
        self.state_history.iter().any(|(s, _, _)| *s == state)
    }

    pub fn state_at_height(&self, height: u32) -> DecisionState {
        self.state_history
            .iter()
            .rev()
            .find(|(_, h, _)| *h <= height)
            .map(|(s, _, _)| *s)
            .unwrap_or(DecisionState::Created)
    }

    pub fn rollback_to_height(&mut self, height: u32) {
        self.state_history.retain(|(_, h, _)| *h <= height);
    }

    pub fn get_state_height(&self, state: DecisionState) -> Option<u32> {
        self.state_history
            .iter()
            .find(|(s, _, _)| *s == state)
            .map(|(_, h, _)| *h)
    }
}

#[derive(
    Clone, Debug, Deserialize, Serialize, Eq, PartialEq, Ord, PartialOrd,
)]
pub struct DecisionEntry {
    pub decision_id: DecisionId,
    pub decision: Option<Decision>,
    /// Txid of the transaction that claimed this decision
    pub claiming_txid: Txid,
}

pub(crate) const FUTURE_PERIODS: u32 = 20;
pub(crate) const INITIAL_DECISIONS_PER_PERIOD: u64 = 500;
const SIGNET_PERIOD_SECONDS: NonZeroU32 = NonZeroU32::new(86_400).unwrap();
/// Signet periods end at 01:00 UTC, 8 pm Eastern Standard Time
const SIGNET_PERIOD_OFFSET_SECONDS: u32 = 3_600;
/// The reveal window is this fraction of a period: 7 days of a quarter
const REVEAL_WINDOW_DIVISOR: u32 = 13;

/// How a network divides time into periods. Every other period-dependent
/// length derives from [`Self::length`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum DecisionConfig {
    /// UTC calendar quarters
    #[default]
    Quarters,
    /// Periods of `length` seconds, cut at multiples of `length` plus
    /// `offset` in UTC
    Seconds { length: NonZeroU32, offset: u32 },
    /// Periods of a number of sidechain blocks
    Blocks(NonZeroU32),
}

impl DecisionConfig {
    /// The schedule of a network. `testing_blocks` is accepted on regtest
    /// only.
    pub fn for_network(
        network: Network,
        testing_blocks: Option<u32>,
    ) -> Result<Self, Error> {
        let Some(blocks) = testing_blocks else {
            return Ok(match network {
                Network::Forknet | Network::Mainnet | Network::Regtest => {
                    Self::Quarters
                }
                Network::Signet => Self::Seconds {
                    length: SIGNET_PERIOD_SECONDS,
                    offset: SIGNET_PERIOD_OFFSET_SECONDS,
                },
            });
        };
        match network {
            Network::Regtest => NonZeroU32::new(blocks)
                .map(Self::Blocks)
                .ok_or_else(|| Error::InvalidTransaction {
                    reason: "decision_config_testing blocks_per_period \
                             must be > 0"
                        .into(),
                }),
            Network::Forknet | Network::Mainnet | Network::Signet => {
                Err(Error::InvalidTransaction {
                    reason: "decision_config_testing is for regtest only"
                        .into(),
                })
            }
        }
    }

    pub fn is_blocks_mode(&self) -> bool {
        match self {
            Self::Blocks(_) => true,
            Self::Quarters | Self::Seconds { .. } => false,
        }
    }

    /// Nominal length of a period: blocks in blocks mode, seconds otherwise
    pub fn length(&self) -> u32 {
        match self {
            Self::Quarters => SECONDS_PER_QUARTER as u32,
            Self::Seconds { length, offset: _ } => length.get(),
            Self::Blocks(blocks) => blocks.get(),
        }
    }

    /// Length of the reveal window, in the unit of [`Self::length`]
    pub fn reveal_window(&self) -> u32 {
        (self.length() / REVEAL_WINDOW_DIVISOR).max(1)
    }

    pub fn blocks_per_period(&self) -> Option<u32> {
        self.is_blocks_mode().then(|| self.length())
    }

    /// Nominal number of sidechain blocks in a period
    pub fn nominal_blocks(&self) -> u32 {
        self.blocks_per_period().unwrap_or_else(|| {
            (u64::from(self.length()) / SECONDS_PER_BLOCK) as u32
        })
    }

    /// The value periods are measured against: the height in blocks mode,
    /// the mainchain timestamp otherwise
    pub fn clock(&self, timestamp: u64, block_height: Option<u32>) -> u64 {
        if self.is_blocks_mode() {
            u64::from(block_height.unwrap_or(0))
        } else {
            timestamp
        }
    }
}

/// Convert period index to human-readable name (single source of truth).
/// Returns "Genesis" for period 0, otherwise "Q{quarter} Y{year}" for the
/// calendar quarter of the period, counting the quarter of `genesis_ts` as
/// period 1.
#[inline]
pub fn period_to_name(period: u32, genesis_ts: u64) -> String {
    if period == 0 {
        return "Genesis".to_string();
    }
    let quarter =
        crate::state::voting::period_calculator::utc_quarter(genesis_ts)
            + u64::from(period)
            - 1;
    let year = 1970 + quarter / 4;
    let quarter_of_year = quarter % 4 + 1;
    format!("Q{quarter_of_year} Y{year}")
}

pub fn period_to_string(
    period_idx: u32,
    config: &DecisionConfig,
    genesis_ts: u64,
) -> String {
    match config {
        DecisionConfig::Quarters => period_to_name(period_idx, genesis_ts),
        DecisionConfig::Seconds { .. } => format!("Period {period_idx}"),
        DecisionConfig::Blocks(_) => format!("Testing Period {period_idx}"),
    }
}
