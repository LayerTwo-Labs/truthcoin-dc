use super::types::{Decision, DecisionId, DecisionType};

fn make_binary_decision() -> Decision {
    Decision {
        market_maker_pubkey_hash: [0u8; 20],
        header: "Test binary".to_string(),
        description: String::new(),
        decision_type: DecisionType::Binary,
        option_0_label: None,
        option_1_label: None,
        tags: Vec::new(),
    }
}

fn make_scaled_decision(min: f64, max: f64, increment: f64) -> Decision {
    Decision {
        market_maker_pubkey_hash: [0u8; 20],
        header: "Test scaled".to_string(),
        description: String::new(),
        decision_type: DecisionType::Scaled {
            min,
            max,
            increment,
        },
        option_0_label: None,
        option_1_label: None,
        tags: Vec::new(),
    }
}

#[test]
fn test_binary_passthrough() {
    let decision = make_binary_decision();

    // Binary decisions pass through unchanged
    assert_eq!(decision.normalize_value(0.0), 0.0);
    assert_eq!(decision.normalize_value(1.0), 1.0);
    assert_eq!(decision.normalize_value(0.5), 0.5);

    assert_eq!(decision.denormalize_value(0.0), 0.0);
    assert_eq!(decision.denormalize_value(1.0), 1.0);
    assert_eq!(decision.denormalize_value(0.5), 0.5);
}

#[test]
fn test_scaled_normalize() {
    // Electoral votes: 0-538
    let decision = make_scaled_decision(0.0, 538.0, 1.0);

    // 0 -> 0.0, 538 -> 1.0, 269 -> 0.5
    assert!((decision.normalize_value(0.0) - 0.0).abs() < 1e-10);
    assert!((decision.normalize_value(538.0) - 1.0).abs() < 1e-10);
    assert!((decision.normalize_value(269.0) - 0.5).abs() < 1e-10);
    assert!((decision.normalize_value(270.0) - (270.0 / 538.0)).abs() < 1e-10);
}

#[test]
fn test_scaled_denormalize() {
    // Electoral votes: 0-538
    let decision = make_scaled_decision(0.0, 538.0, 1.0);

    // 0.0 -> 0, 1.0 -> 538, 0.5 -> 269
    assert!((decision.denormalize_value(0.0) - 0.0).abs() < 1e-10);
    assert!((decision.denormalize_value(1.0) - 538.0).abs() < 1e-10);
    assert!((decision.denormalize_value(0.5) - 269.0).abs() < 1e-10);
}

#[test]
fn test_scaled_offset() {
    // Score: 50 to 150 (range of 100)
    let decision = make_scaled_decision(50.0, 150.0, 1.0);

    // 50 -> 0.0, 150 -> 1.0, 100 -> 0.5
    assert!((decision.normalize_value(50.0) - 0.0).abs() < 1e-10);
    assert!((decision.normalize_value(150.0) - 1.0).abs() < 1e-10);
    assert!((decision.normalize_value(100.0) - 0.5).abs() < 1e-10);

    // Inverse
    assert!((decision.denormalize_value(0.0) - 50.0).abs() < 1e-10);
    assert!((decision.denormalize_value(1.0) - 150.0).abs() < 1e-10);
    assert!((decision.denormalize_value(0.5) - 100.0).abs() < 1e-10);
}

#[test]
fn test_roundtrip_normalization() {
    let decision = make_scaled_decision(100.0, 200.0, 1.0);

    for value in [100.0, 125.0, 150.0, 175.0, 200.0] {
        let normalized = decision.normalize_value(value);
        let denormalized = decision.denormalize_value(normalized);
        assert!(
            (denormalized - value).abs() < 1e-10,
            "Roundtrip failed for {value}"
        );
    }
}

#[test]
fn test_validate_in_range() {
    let decision = make_scaled_decision(0.0, 100.0, 1.0);

    // Valid values
    assert!(decision.validate_and_normalize(0.0).is_ok());
    assert!(decision.validate_and_normalize(50.0).is_ok());
    assert!(decision.validate_and_normalize(100.0).is_ok());

    // Check the normalized value
    let normalized = decision.validate_and_normalize(50.0).unwrap();
    assert!((normalized - 0.5).abs() < 1e-10);
}

#[test]
fn test_validate_out_of_range() {
    let decision = make_scaled_decision(0.0, 100.0, 1.0);

    // Out of bounds
    assert!(decision.validate_and_normalize(-1.0).is_err());
    assert!(decision.validate_and_normalize(101.0).is_err());
}

/// A NaN vote is rejected on every decision type
#[test]
fn nan_vote_rejected() {
    let scaled = make_scaled_decision(0.0, 100.0, 1.0);
    assert!(scaled.validate_and_normalize(f64::NAN).is_err());
    assert!(
        make_binary_decision()
            .validate_and_normalize(f64::NAN)
            .is_err()
    );
}

#[test]
fn test_get_display_range_scaled() {
    let decision = make_scaled_decision(0.0, 538.0, 1.0);
    let (min, max) = decision.get_display_range();
    assert!((min - 0.0).abs() < 1e-10);
    assert!((max - 538.0).abs() < 1e-10);
}

#[test]
fn test_get_display_range_binary() {
    let decision = make_binary_decision();
    let (min, max) = decision.get_display_range();
    assert!((min - 0.0).abs() < 1e-10);
    assert!((max - 1.0).abs() < 1e-10);
}

#[test]
fn test_nan_handling() {
    let decision = make_scaled_decision(0.0, 100.0, 1.0);

    // NaN input returns NaN
    assert!(decision.normalize_value(f64::NAN).is_nan());
    assert!(decision.denormalize_value(f64::NAN).is_nan());
}

#[test]
fn test_zero_range() {
    let decision = make_scaled_decision(50.0, 50.0, 1.0);
    assert!((decision.normalize_value(50.0) - 0.5).abs() < 1e-10);
    assert!((decision.denormalize_value(0.5) - 50.0).abs() < 1e-10);
}

fn try_new_scaled(
    min: f64,
    max: f64,
    increment: f64,
) -> Result<Decision, crate::state::Error> {
    Decision::new(
        [0u8; 20],
        DecisionType::Scaled {
            min,
            max,
            increment,
        },
        "Test scaled".to_string(),
        String::new(),
        None,
        None,
        Vec::new(),
    )
}

/// Scaled claims reject bad bounds, non-positive or unaligned increments
#[test]
fn test_scaled_rejects_invalid() {
    use crate::state::Error::InvalidScaled;
    assert!(matches!(
        try_new_scaled(0.0, 10.0, 0.0),
        Err(InvalidScaled { .. })
    ));
    assert!(matches!(
        try_new_scaled(0.0, 10.0, -1.0),
        Err(InvalidScaled { .. })
    ));
    assert!(matches!(
        try_new_scaled(10.0, 10.0, 1.0),
        Err(InvalidScaled { .. })
    ));
    assert!(matches!(
        try_new_scaled(0.0, f64::INFINITY, 1.0),
        Err(InvalidScaled { .. })
    ));
    assert!(matches!(
        try_new_scaled(f64::NAN, 10.0, 1.0),
        Err(InvalidScaled { .. })
    ));
    assert!(matches!(
        try_new_scaled(0.0, 10.0, 3.0),
        Err(InvalidScaled { .. })
    ));
}

/// Scaled bounds may span at most `MAX_SCALED_STEPS` increments
#[test]
fn scaled_step_cap() {
    use crate::state::Error::InvalidScaled;
    assert!(try_new_scaled(0.0, 1e9, 1.0).is_ok());
    assert!(matches!(
        try_new_scaled(0.0, 1e9 + 1.0, 1.0),
        Err(InvalidScaled { .. })
    ));
    assert!(matches!(
        try_new_scaled(0.0, 1e13, 1.0),
        Err(InvalidScaled { .. })
    ));
    assert!(matches!(
        try_new_scaled(1e6, 1e6 + 100.0, 1e-4),
        Err(InvalidScaled { .. })
    ));
}

/// A binary vote is 0, 1 or the 0.5 Inconclusive at the RPC too
#[test]
fn binary_votes_strict() {
    use crate::state::Error::InvalidVoteValue;
    let decision = make_binary_decision();
    for v in [0.0, 0.5, 1.0] {
        assert_eq!(decision.validate_and_normalize(v).ok(), Some(v));
    }
    for v in [0.3, 0.99, -0.0001, 1.5] {
        assert!(matches!(
            decision.validate_and_normalize(v),
            Err(InvalidVoteValue { .. })
        ));
    }
}

/// Scaled votes sit on the increment grid or the 0.5 midpoint
#[test]
fn scaled_votes_grid() {
    let scaled = make_scaled_decision(0.0, 5.0, 1.0);
    for v in [0.0, 0.2, 0.5, 1.0] {
        assert!(scaled.validate_normalized(v).is_ok(), "{v}");
    }
    for v in [0.3, 1.2, -0.2] {
        assert!(scaled.validate_normalized(v).is_err(), "{v}");
    }
    let fine = make_scaled_decision(0.0, 1e9, 1.0);
    assert!(fine.validate_normalized(123_456_789.0 / 1e9).is_ok());
    assert!(fine.validate_normalized(123_456_789.5 / 1e9).is_err());
}

/// A categorical vote is an option index up to the Inconclusive one
#[test]
fn categorical_votes_index() {
    let category = Decision {
        decision_type: DecisionType::Category {
            options: vec!["A".into(), "B".into(), "C".into()],
        },
        ..make_binary_decision()
    };
    for v in [0.0, 2.0, 3.0] {
        assert!(category.validate_normalized(v).is_ok(), "{v}");
    }
    for v in [4.0, -1.0, 1.5] {
        assert!(category.validate_normalized(v).is_err(), "{v}");
    }
}

#[test]
fn test_scaled_accepts_aligned() {
    assert!(try_new_scaled(0.0, 10.0, 1.0).is_ok());
    assert!(try_new_scaled(0.0, 10.0, 2.0).is_ok());
    assert!(try_new_scaled(32.0, 100.0, 0.5).is_ok());
    assert!(try_new_scaled(10_000.0, 200_000.0, 100.0).is_ok());
}

#[test]
fn test_validate_step_alignment() {
    use crate::state::Error::InvalidVoteValue;

    let integer_step = make_scaled_decision(0.0, 10.0, 2.0);
    for v in [0.0, 2.0, 4.0, 5.0, 6.0, 8.0, 10.0] {
        assert!(integer_step.validate_and_normalize(v).is_ok(), "{v}");
    }
    for v in [1.0, 3.0, 7.0, 9.0] {
        assert!(matches!(
            integer_step.validate_and_normalize(v),
            Err(InvalidVoteValue { .. })
        ));
    }

    let fractional_step = make_scaled_decision(32.0, 100.0, 0.5);
    for v in [32.0, 32.5, 33.0, 99.5, 100.0] {
        assert!(fractional_step.validate_and_normalize(v).is_ok(), "{v}");
    }
    for v in [32.3, 32.7, 99.9] {
        assert!(matches!(
            fractional_step.validate_and_normalize(v),
            Err(InvalidVoteValue { .. })
        ));
    }

    // Accumulated f64 noise from repeated 0.1 addition still resolves
    // to an aligned step within tolerance.
    let noisy = make_scaled_decision(0.0, 1.0, 0.1);
    let mut v = 0.0;
    for _ in 0..10 {
        v += 0.1;
        assert!(noisy.validate_and_normalize(v).is_ok(), "{v}");
    }
}

/// Grid votes pass however large the minimum is next to the increment
#[test]
fn large_min_step_aligned() {
    let decision = make_scaled_decision(-1_000_000.0, -990_000.0, 0.01);
    for v in [-999_989.3, -999_999.21, -990_000.0, -995_432.17] {
        assert!(decision.validate_and_normalize(v).is_ok(), "{v}");
    }
    assert!(decision.validate_and_normalize(-999_989.305).is_err());
    assert!(try_new_scaled(1_000_000.01, 1_000_100.01, 0.01).is_ok());
}

#[test]
fn test_step_values_roundtrip() {
    let decision = make_scaled_decision(32.0, 100.0, 0.5);
    for v in [32.0, 32.5, 65.0, 99.5, 100.0] {
        let normalized = decision.normalize_value(v);
        let back = decision.denormalize_value(normalized);
        assert!((back - v).abs() < 1e-9, "roundtrip for {v} got {back}");
    }
}

#[test]
fn test_decision_id_standard_roundtrip() {
    let id = DecisionId::new(true, 5, 42).unwrap();
    assert!(id.is_standard());
    assert_eq!(id.period_index(), 5);
    assert_eq!(id.decision_index(), 42);

    let id2 = DecisionId::from_bytes(id.as_bytes()).unwrap();
    assert!(id2.is_standard());
    assert_eq!(id2.period_index(), 5);
    assert_eq!(id2.decision_index(), 42);
}

#[test]
fn test_decision_id_nonstandard_roundtrip() {
    let id = DecisionId::new(false, 10, 1000).unwrap();
    assert!(!id.is_standard());
    assert_eq!(id.period_index(), 10);
    assert_eq!(id.decision_index(), 1000);

    let id2 = DecisionId::from_bytes(id.as_bytes()).unwrap();
    assert!(!id2.is_standard());
    assert_eq!(id2.period_index(), 10);
    assert_eq!(id2.decision_index(), 1000);
}

#[test]
fn test_decision_id_max_period() {
    let id = DecisionId::new(true, 32767, 0).unwrap();
    assert_eq!(id.period_index(), 32767);
    assert!(DecisionId::new(true, 32768, 0).is_err());
}

#[test]
fn test_decision_id_max_index() {
    let id = DecisionId::new(true, 0, 65535).unwrap();
    assert_eq!(id.decision_index(), 65535);
    assert!(DecisionId::new(true, 0, 65536).is_err());
}

#[test]
fn test_decision_id_boundary_values() {
    let id = DecisionId::new(false, 32767, 65535).unwrap();
    assert!(!id.is_standard());
    assert_eq!(id.period_index(), 32767);
    assert_eq!(id.decision_index(), 65535);
}

#[test]
fn test_decision_id_hex_roundtrip() {
    let id = DecisionId::new(true, 3, 256).unwrap();
    let hex = id.to_hex();
    let id2 = DecisionId::from_hex(&hex).unwrap();
    assert_eq!(id.as_bytes(), id2.as_bytes());
    assert!(id2.is_standard());
    assert_eq!(id2.period_index(), 3);
    assert_eq!(id2.decision_index(), 256);
}

#[test]
fn test_decision_id_standard_bit() {
    let std_id = DecisionId::new(true, 1, 0).unwrap();
    let nonstd_id = DecisionId::new(false, 1, 0).unwrap();
    assert_ne!(std_id.as_bytes(), nonstd_id.as_bytes());
    assert!(std_id.is_standard());
    assert!(!nonstd_id.is_standard());
    assert_eq!(std_id.period_index(), nonstd_id.period_index());
    assert_eq!(std_id.decision_index(), nonstd_id.decision_index());
}

#[test]
fn category_accepts_max() {
    let decision = Decision::new(
        [0; 20],
        DecisionType::Category {
            options: vec![String::new(); super::types::MAX_CATEGORY_OPTIONS],
        },
        String::new(),
        String::new(),
        None,
        None,
        vec![],
    )
    .unwrap();
    assert_eq!(
        decision.inconclusive_index(),
        Some(super::types::MAX_CATEGORY_OPTIONS as u16)
    );
}

#[test]
fn category_rejects_excess() {
    let result = Decision::new(
        [0; 20],
        DecisionType::Category {
            options: vec![
                String::new();
                super::types::MAX_CATEGORY_OPTIONS + 1
            ],
        },
        String::new(),
        String::new(),
        None,
        None,
        vec![],
    );
    assert!(matches!(
        result,
        Err(crate::state::Error::InvalidDecisionId { .. })
    ));
}

fn check_claim_rollback(direct: bool) -> anyhow::Result<()> {
    use crate::state::test::fresh_state;

    let (_clean_dir, clean_env, clean_state) =
        fresh_state("claim_rollback_clean")?;
    let (_reorg_dir, reorg_env, reorg_state) =
        fresh_state("claim_rollback_reorg")?;
    let mut clean_txn = clean_env.write_txn()?;
    let mut reorg_txn = reorg_env.write_txn()?;
    let clean = clean_state.decisions();
    let reorg = reorg_state.decisions();
    clean.mint_genesis(&mut clean_txn, 1000, 0, 1000)?;
    reorg.mint_genesis(&mut reorg_txn, 1000, 0, 1000)?;

    let claim_id = DecisionId::new(true, 20, 0)?;
    let decision = make_binary_decision();
    reorg.snapshot_period_pricing(&mut reorg_txn, 1)?;
    reorg.validate_decision_claim(
        &reorg_txn,
        claim_id,
        &decision,
        1000,
        Some(1),
        1000,
    )?;
    reorg.claim_decision(
        &mut reorg_txn,
        claim_id,
        decision.clone(),
        crate::types::Txid([1; 32]),
        Some(1),
    )?;
    reorg.process_block_pricing(&mut reorg_txn, 1, 1000, 1000)?;
    if direct {
        reorg.revert_decision_claim(&mut reorg_txn, claim_id)?;
    }
    reorg.rollback_decision_states_to_height(&mut reorg_txn, 0)?;
    reorg.delete_periods_above(&mut reorg_txn, 20)?;
    reorg.restore_period_pricing_undo(&mut reorg_txn, 1)?;

    clean.process_block_pricing(&mut clean_txn, 1, 1000, 1000)?;
    reorg.process_block_pricing(&mut reorg_txn, 1, 1000, 1000)?;
    let next_claim = DecisionId::new(true, 19, 10)?;
    let clean_accepts = clean
        .validate_decision_claim(
            &clean_txn,
            next_claim,
            &decision,
            1000,
            Some(1),
            1000,
        )
        .is_ok();
    let reorg_accepts = reorg
        .validate_decision_claim(
            &reorg_txn,
            next_claim,
            &decision,
            1000,
            Some(1),
            1000,
        )
        .is_ok();
    assert!(!clean_accepts);
    assert_eq!(clean_accepts, reorg_accepts);
    for period in 1..=20 {
        assert_eq!(
            clean.get_period_pricing(&clean_txn, period)?,
            reorg.get_period_pricing(&reorg_txn, period)?,
            "Period {period}"
        );
    }
    assert_eq!(
        clean.get_highest_minted_period(&clean_txn)?,
        reorg.get_highest_minted_period(&reorg_txn)?
    );
    assert!(reorg.get_decision_entry(&reorg_txn, claim_id)?.is_none());
    Ok(())
}

/// Reverting a claim then rolling back matches a clean state
#[test]
fn claim_revert_matches_clean() -> anyhow::Result<()> {
    check_claim_rollback(true)
}

/// Rolling back without reverting the claim matches a clean state
#[test]
fn rollback_matches_clean() -> anyhow::Result<()> {
    check_claim_rollback(false)
}

fn decision_id_key_bytes(id: &DecisionId) -> Vec<u8> {
    use heed::BytesEncode;
    heed::types::SerdeBincode::<DecisionId>::bytes_encode(id)
        .unwrap()
        .into_owned()
}

/// Decision ids with periods above 127 round-trip through every encoding
#[test]
fn test_high_period_roundtrip() {
    for (is_standard, period, index) in
        [(true, 128, 0), (true, 200, 7), (false, 32767, 65535)]
    {
        let id = DecisionId::new(is_standard, period, index).unwrap();
        assert_eq!(id.is_standard(), is_standard);
        assert_eq!(id.period_index(), period);
        assert_eq!(id.decision_index(), index);

        assert_eq!(DecisionId::from_bytes(id.as_bytes()).unwrap(), id);
        assert_eq!(DecisionId::from_hex(&id.to_hex()).unwrap(), id);

        let bincode_bytes = bincode::serialize(&id).unwrap();
        assert_eq!(bincode_bytes, id.as_bytes());
        assert_eq!(
            bincode::deserialize::<DecisionId>(&bincode_bytes).unwrap(),
            id
        );

        assert_eq!(borsh::to_vec(&id).unwrap(), id.as_bytes());

        let json = serde_json::to_string(&id).unwrap();
        assert_eq!(serde_json::from_str::<DecisionId>(&json).unwrap(), id);

        assert_eq!(decision_id_key_bytes(&id), id.as_bytes());
    }
}

#[test]
fn test_key_order_by_period() {
    for is_standard in [false, true] {
        let ids: Vec<DecisionId> = [(1, 65535), (127, 0), (128, 0), (300, 5)]
            .into_iter()
            .map(|(period, index)| {
                DecisionId::new(is_standard, period, index).unwrap()
            })
            .collect();
        for pair in ids.windows(2) {
            assert!(pair[0] < pair[1]);
            assert!(
                decision_id_key_bytes(&pair[0])
                    < decision_id_key_bytes(&pair[1])
            );
        }
    }
}

/// A decision can be claimed in a period above 127
#[test]
fn test_high_period_claim() {
    use super::{Dbs, DecisionConfig};
    use crate::types::{Hash, Txid};
    use std::num::NonZeroU32;

    let dir = tempfile::tempdir().unwrap();
    let mut options = heed::EnvOpenOptions::new().read_txn_without_tls();
    options.map_size(16 * 1024 * 1024).max_dbs(Dbs::NUM_DBS);
    let env = unsafe { sneed::Env::open(&options, dir.path()) }.unwrap();
    let mut rwtxn = env.write_txn().unwrap();
    let dbs = Dbs::new_with_config(
        &env,
        &mut rwtxn,
        DecisionConfig::Blocks(NonZeroU32::new(1).unwrap()),
    )
    .unwrap();

    let height = 199;
    dbs.mint_genesis(&mut rwtxn, 0, height, 0).unwrap();
    let period = dbs.get_current_period(0, Some(height), 0).unwrap();
    assert_eq!(period, 200);

    let available = dbs
        .get_available_decisions_in_period(&rwtxn, period, 0, Some(height), 0)
        .unwrap();
    let decision_id = available[0];
    assert_eq!(decision_id.period_index(), period);

    dbs.claim_decision(
        &mut rwtxn,
        decision_id,
        make_binary_decision(),
        Txid(Hash::from([3; 32])),
        Some(height),
    )
    .unwrap();

    let entry = dbs
        .get_decision_entry(&rwtxn, decision_id)
        .unwrap()
        .unwrap();
    assert_eq!(entry.decision_id, decision_id);
    assert!(entry.decision.is_some());
    assert_eq!(dbs.claimed_count_in_period(&rwtxn, period).unwrap(), 1);
}

/// Claims are rejected for a period once it is voting
#[test]
fn claims_close_at_voting() {
    use super::{Dbs, DecisionConfig};
    use std::num::NonZeroU32;

    let dir = tempfile::tempdir().unwrap();
    let mut options = heed::EnvOpenOptions::new().read_txn_without_tls();
    options.map_size(16 * 1024 * 1024).max_dbs(Dbs::NUM_DBS);
    let env = unsafe { sneed::Env::open(&options, dir.path()) }.unwrap();
    let mut rwtxn = env.write_txn().unwrap();
    let dbs = Dbs::new_with_config(
        &env,
        &mut rwtxn,
        DecisionConfig::Blocks(NonZeroU32::new(10).unwrap()),
    )
    .unwrap();
    let height = 25;
    dbs.mint_genesis(&mut rwtxn, 0, height, 0).unwrap();
    let current = dbs.get_current_period(0, Some(height), 0).unwrap();
    let validate = |is_standard, period| {
        dbs.validate_decision_claim(
            &rwtxn,
            DecisionId::new(is_standard, period, 0).unwrap(),
            &make_binary_decision(),
            0,
            Some(height),
            0,
        )
    };

    for is_standard in [false, true] {
        assert!(validate(is_standard, current - 1).is_err());
        validate(is_standard, current).unwrap();
    }
}

/// Open-period and resolution indexes track each transition and rollback
#[test]
fn decision_state_machine() {
    use super::{Dbs, DecisionConfig};
    use std::{collections::BTreeMap, num::NonZeroU32};

    let dir = tempfile::tempdir().unwrap();
    let mut options = heed::EnvOpenOptions::new().read_txn_without_tls();
    options.map_size(16 * 1024 * 1024).max_dbs(Dbs::NUM_DBS);
    let env = unsafe { sneed::Env::open(&options, dir.path()) }.unwrap();
    let mut rwtxn = env.write_txn().unwrap();
    let dbs = Dbs::new_with_config(
        &env,
        &mut rwtxn,
        DecisionConfig::Blocks(NonZeroU32::new(10).unwrap()),
    )
    .unwrap();
    dbs.mint_genesis(&mut rwtxn, 0, 0, 0).unwrap();
    let decision_id = DecisionId::new(false, 1, 0).unwrap();
    let voting_period = decision_id.voting_period();
    dbs.claim_decision(
        &mut rwtxn,
        decision_id,
        make_binary_decision(),
        crate::types::Txid([0; 32]),
        Some(1),
    )
    .unwrap();
    assert_eq!(
        dbs.get_claimed_decisions_needing_voting(&rwtxn, voting_period)
            .unwrap(),
        vec![decision_id],
    );
    assert!(dbs.get_open_voting_periods(&rwtxn).unwrap().is_empty());

    dbs.transition_decision_to_voting(&mut rwtxn, decision_id, 10)
        .unwrap();
    dbs.transition_decision_to_revealing(&mut rwtxn, decision_id, 20)
        .unwrap();
    assert_eq!(
        dbs.get_open_voting_periods(&rwtxn).unwrap(),
        BTreeMap::from([(voting_period, true)]),
    );
    assert_eq!(
        dbs.get_revealing_decisions_needing_resolution(&rwtxn, 0, Some(21), 0)
            .unwrap(),
        vec![decision_id],
    );

    dbs.transition_decision_to_resolved(&mut rwtxn, decision_id, 21, 1.0)
        .unwrap();
    assert!(dbs.get_open_voting_periods(&rwtxn).unwrap().is_empty());
    assert!(
        dbs.get_revealing_decisions_needing_resolution(&rwtxn, 0, Some(21), 0)
            .unwrap()
            .is_empty()
    );

    dbs.rollback_decision_states_to_height(&mut rwtxn, 20)
        .unwrap();
    assert_eq!(
        dbs.get_open_voting_periods(&rwtxn).unwrap(),
        BTreeMap::from([(voting_period, true)]),
    );

    dbs.revert_decision_claim(&mut rwtxn, decision_id).unwrap();
    dbs.rollback_decision_states_to_height(&mut rwtxn, 0)
        .unwrap();
    assert!(dbs.get_open_voting_periods(&rwtxn).unwrap().is_empty());
    assert!(
        dbs.get_claimed_decisions_needing_voting(&rwtxn, voting_period)
            .unwrap()
            .is_empty()
    );
}

/// Nonstandard claims past the period cap fail while standard claims still pass
#[test]
fn nonstandard_claim_cap() -> anyhow::Result<()> {
    use crate::math::decisions::NONSTANDARD_SLOTS_PER_PERIOD_MAX;
    use crate::state::test::fresh_state;

    let (_dir, env, state) = fresh_state("nonstandard_claims_cap")?;
    let decisions = state.decisions();
    let mut rwtxn = env.write_txn()?;
    decisions.mint_genesis(&mut rwtxn, 1000, 0, 1000)?;
    let decision = make_binary_decision();
    let cap = NONSTANDARD_SLOTS_PER_PERIOD_MAX as u32;
    for index in 0..cap {
        decisions.claim_decision(
            &mut rwtxn,
            DecisionId::new(false, 2, index)?,
            decision.clone(),
            crate::types::Txid([1; 32]),
            Some(1),
        )?;
    }

    let over_cap = DecisionId::new(false, 2, cap)?;
    assert!(
        decisions
            .validate_decision_claim(
                &rwtxn,
                over_cap,
                &decision,
                1000,
                Some(1),
                1000,
            )
            .is_err()
    );
    assert!(
        decisions
            .claim_decision(
                &mut rwtxn,
                over_cap,
                decision.clone(),
                crate::types::Txid([1; 32]),
                Some(1),
            )
            .is_err()
    );
    decisions.validate_decision_claim(
        &rwtxn,
        DecisionId::new(true, 2, 0)?,
        &decision,
        1000,
        Some(1),
        1000,
    )?;
    Ok(())
}

#[test]
fn option_labels_capped() {
    let label = |len: usize| "x".repeat(len);
    let binary = |option_0: String| {
        Decision::new(
            [0; 20],
            DecisionType::Binary,
            String::new(),
            String::new(),
            Some(option_0),
            None,
            vec![],
        )
    };
    let category = |option: String| {
        Decision::new(
            [0; 20],
            DecisionType::Category {
                options: vec![option, "B".into()],
            },
            String::new(),
            String::new(),
            None,
            None,
            vec![],
        )
    };
    let max = super::types::MAX_OPTION_LABEL_BYTES;

    binary(label(max)).unwrap();
    assert!(binary(label(max + 1)).is_err());
    category(label(max)).unwrap();
    assert!(category(label(max + 1)).is_err());
}

#[test]
fn decisions_keyed_by_id() -> anyhow::Result<()> {
    use crate::state::test::fresh_state;

    let (_dir, env, state) = fresh_state("decisions_by_id")?;
    let decisions = state.decisions();
    let mut rwtxn = env.write_txn()?;
    decisions.mint_genesis(&mut rwtxn, 1000, 0, 1000)?;
    let ids: Vec<DecisionId> = (0..300)
        .map(|index| DecisionId::new(false, 2, index))
        .collect::<Result<_, _>>()?;
    for (index, id) in ids.iter().enumerate() {
        let mut decision = make_binary_decision();
        decision.header = format!("decision {index}");
        decisions.claim_decision(
            &mut rwtxn,
            *id,
            decision,
            crate::types::Txid([1; 32]),
            Some(1),
        )?;
    }

    let found = decisions
        .get_decision_entry(&rwtxn, ids[123])?
        .and_then(|entry| entry.decision)
        .map(|decision| decision.header);
    assert_eq!(found.as_deref(), Some("decision 123"));
    assert_eq!(
        decisions.get_claimed_decisions_in_period(&rwtxn, 2)?.len(),
        300
    );

    decisions.revert_decision_claim(&mut rwtxn, ids[123])?;
    assert!(decisions.get_decision_entry(&rwtxn, ids[123])?.is_none());
    assert_eq!(
        decisions.get_claimed_decisions_in_period(&rwtxn, 2)?.len(),
        299
    );
    assert_eq!(decisions.get_highest_minted_period(&rwtxn)?, Some(20));
    Ok(())
}

/// Inconclusive is the midpoint, or a categorical's extra option
#[test]
fn inconclusive_vote_values() {
    let category = Decision {
        decision_type: DecisionType::Category {
            options: vec!["A".into(), "B".into(), "C".into()],
        },
        ..make_binary_decision()
    };
    assert_eq!(make_binary_decision().inconclusive_vote(), 0.5);
    assert_eq!(make_scaled_decision(0.0, 5.0, 1.0).inconclusive_vote(), 0.5);
    assert_eq!(category.inconclusive_vote(), 3.0);
}

/// Each network has one schedule: a day on signet, quarters elsewhere
#[test]
fn schedule_by_network() {
    use super::types::DecisionConfig;
    use crate::types::Network;

    for network in [Network::Forknet, Network::Mainnet, Network::Regtest] {
        assert_eq!(
            DecisionConfig::for_network(network, None).unwrap(),
            DecisionConfig::Quarters
        );
    }
    let signet = DecisionConfig::for_network(Network::Signet, None).unwrap();
    assert_eq!(signet.length(), 86_400);
    assert_eq!(signet.nominal_blocks(), 144);
    assert_eq!(
        DecisionConfig::for_network(Network::Regtest, Some(10))
            .unwrap()
            .blocks_per_period(),
        Some(10)
    );
}

/// The block schedule is refused off regtest, and with zero blocks
#[test]
fn testing_flag_regtest_only() {
    use super::types::DecisionConfig;
    use crate::types::Network;

    assert!(DecisionConfig::for_network(Network::Signet, Some(10)).is_err());
    assert!(DecisionConfig::for_network(Network::Mainnet, Some(10)).is_err());
    assert!(DecisionConfig::for_network(Network::Forknet, Some(10)).is_err());
    assert!(DecisionConfig::for_network(Network::Regtest, Some(0)).is_err());
}

/// The reveal window is a thirteenth of the period, and never zero
#[test]
fn reveal_window_scales() {
    use super::types::DecisionConfig;
    use crate::types::Network;
    use std::num::NonZeroU32;

    assert_eq!(DecisionConfig::Quarters.reveal_window(), 7 * 24 * 3600);
    assert_eq!(
        DecisionConfig::for_network(Network::Signet, None)
            .unwrap()
            .reveal_window(),
        6_646
    );
    let blocks = |blocks| {
        DecisionConfig::Blocks(NonZeroU32::new(blocks).unwrap()).reveal_window()
    };
    assert_eq!(blocks(10), 1);
    assert_eq!(blocks(144), 11);
}
