//! Fixed encodings of the types that peers send and that the databases
//! hold. A change to one of these bytes makes old datadirs unreadable, or
//! splits the network.

use bitcoin::hashes::Hash as _;

use crate::{
    state::{
        decisions::{DecisionId, DecisionType},
        markets::{DimensionSpec, MarketId},
    },
    types::{
        Address, Block, BlockHash, Body, ClaimDecisionPayload, Coinbase,
        CoinbaseTxid, DecisionClaimEntry, Header, InPoint, M6id, MerkleRoot,
        OutPoint, OutPointKey, Output, OutputContent, ShareDelta, SpentOutput,
        Transaction, TransactionData, Txid,
    },
};

fn outpoints() -> [OutPoint; 7] {
    [
        OutPoint::Regular {
            txid: Txid([1; 32]),
            vout: 2,
        },
        OutPoint::Coinbase {
            txid: CoinbaseTxid([3; 32]),
            vout: 4,
        },
        OutPoint::Deposit(bitcoin::OutPoint {
            txid: bitcoin::Txid::from_byte_array([5; 32]),
            vout: 6,
        }),
        OutPoint::MarketFunds {
            market_id: [7; 6],
            block_height: 8,
            is_fee: true,
        },
        OutPoint::Payout {
            hash: MerkleRoot::from([9; 32]),
            vout: 10,
        },
        OutPoint::UnsuccessfulWithdrawal {
            m6id: M6id(bitcoin::Txid::from_byte_array([11; 32])),
            height: 12,
            vout: 13,
        },
        OutPoint::ListingFees {
            period: 44,
            block_height: 45,
        },
    ]
}

fn withdrawal_address()
-> anyhow::Result<bitcoin::Address<bitcoin::address::NetworkUnchecked>> {
    Ok("bc1qar0srrr7xfkvy5l643lydnw9re59gtzzwf5mdq".parse()?)
}

fn outputs() -> anyhow::Result<[Output; 3]> {
    Ok([
        Output {
            address: Address([11; 20]),
            content: OutputContent::Value(bitcoin::Amount::from_sat(12)),
        },
        Output {
            address: Address([13; 20]),
            content: OutputContent::Withdrawal {
                value: bitcoin::Amount::from_sat(14),
                main_fee: bitcoin::Amount::from_sat(15),
                main_address: withdrawal_address()?,
            },
        },
        Output {
            address: Address([18; 20]),
            content: OutputContent::MarketFunds {
                market_id: [19; 6],
                amount: bitcoin::Amount::from_sat(20),
                is_fee: false,
            },
        },
    ])
}

fn transactions() -> anyhow::Result<[Transaction; 2]> {
    let [regular, coinbase, deposit, market_funds, payout, _, _] = outpoints();
    let trade = Transaction {
        inputs: vec![
            (regular, [44; 32]),
            (coinbase, [45; 32]),
            (deposit, [46; 32]),
        ]
        .into(),
        proof: Default::default(),
        outputs: outputs()?.to_vec().into(),
        data: Some(TransactionData::Trade {
            market_id: MarketId::new([22; 6]),
            deltas: vec![ShareDelta {
                outcome_index: 23,
                shares: -24,
            }],
            trader: Address([25; 20]),
            max_cost: 26,
            tx_pow_nonce: Some(27),
            prev_block_hash: BlockHash([28; 32]),
        }),
    };
    let create_market = Transaction {
        inputs: vec![(market_funds, [47; 32]), (payout, [48; 32])].into(),
        proof: Default::default(),
        outputs: Vec::new().into(),
        data: Some(TransactionData::CreateMarket {
            title: "title".to_owned(),
            description: "description".to_owned(),
            dimension_specs: vec![
                DimensionSpec::Single(DecisionId::new(true, 1, 0)?),
                DimensionSpec::Categorical(DecisionId::new(false, 2, 3)?),
            ],
            new_claims: vec![ClaimDecisionPayload {
                decision_type: DecisionType::Scaled {
                    min: 0.0,
                    max: 100.0,
                    increment: 0.5,
                },
                decisions: vec![DecisionClaimEntry {
                    decision_id_bytes: [0x80, 0x01, 0, 0],
                    header: "header".to_owned(),
                    description: "description".to_owned(),
                    option_0_label: Some("no".to_owned()),
                    option_1_label: None,
                    option_labels: Some(vec!["a".to_owned(), "b".to_owned()]),
                    tags: None,
                }],
            }],
            trading_fee: Some(0.01),
            step_fee_sats: None,
            tx_pow_hash_selector: Some(29),
            tx_pow_ordering: None,
            tx_pow_difficulty: Some(30),
        }),
    };
    Ok([trade, create_market])
}

fn block() -> anyhow::Result<Block> {
    let header = Header {
        merkle_root: MerkleRoot::from([31; 32]),
        prev_side_hash: Some(BlockHash([32; 32])),
        prev_main_hash: bitcoin::BlockHash::from_byte_array([33; 32]),
        roots: Vec::new(),
    };
    let body = Body {
        coinbase: Coinbase {
            memo: vec![16, 17],
            outputs: outputs()?.to_vec().into(),
        },
        transactions: transactions()?.to_vec(),
        authorizations: Vec::new(),
        actor_proofs: vec![None, None],
    };
    Ok(Block { header, body })
}

fn filled_outputs() -> anyhow::Result<[Output; 4]> {
    Ok([
        Output {
            address: Address([35; 20]),
            content: OutputContent::Value(bitcoin::Amount::from_sat(36)),
        },
        Output {
            address: Address([37; 20]),
            content: OutputContent::Withdrawal {
                value: bitcoin::Amount::from_sat(38),
                main_fee: bitcoin::Amount::from_sat(39),
                main_address: withdrawal_address()?,
            },
        },
        Output {
            address: Address([40; 20]),
            content: OutputContent::MarketFunds {
                market_id: [41; 6],
                amount: bitcoin::Amount::from_sat(42),
                is_fee: true,
            },
        },
        Output {
            address: Address([46; 20]),
            content: OutputContent::ListingFees {
                period: 47,
                amount: bitcoin::Amount::from_sat(48),
            },
        },
    ])
}

/// Borsh, bincode and database key encodings of each outpoint, as hex
#[test]
fn outpoint_encodings() -> anyhow::Result<()> {
    const EXPECTED: [&str; 21] = [
        "00010101010101010101010101010101010101010101010101010101010101010102000000",
        "00000000010101010101010101010101010101010101010101010101010101010101010102000000",
        "0001010101010101010101010101010101010101010101010101010101010101010200000000000000",
        "01030303030303030303030303030303030303030303030303030303030303030304000000",
        "01000000030303030303030303030303030303030303030303030303030303030303030304000000",
        "0103030303030303030303030303030303030303030303030303030303030303030400000000000000",
        "02050505050505050505050505050505050505050505050505050505050505050506000000",
        "020000002000000000000000050505050505050505050505050505050505050505050505050505050505050506000000",
        "0205050505050505050505050505050505050505050505050505050505050505050600000000000000",
        "030707070707070800000001",
        "030000000707070707070800000001",
        "0307070707070708000000010000000000000000000000000000000000000000000000000000000000",
        "0409090909090909090909090909090909090909090909090909090909090909090a000000",
        "0400000009090909090909090909090909090909090909090909090909090909090909090a000000",
        "0409090909090909090909090909090909090909090909090909090909090909090a00000000000000",
        "050b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0c0000000d000000",
        "0500000020000000000000000b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0c0000000d000000",
        "050b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0c0000000d000000",
        "062c0000002d000000",
        "060000002c0000002d000000",
        "062c0000002d0000000000000000000000000000000000000000000000000000000000000000000000",
    ];
    let mut encodings = Vec::new();
    for outpoint in outpoints() {
        encodings.push(const_hex::encode(borsh::to_vec(&outpoint)?));
        encodings.push(const_hex::encode(bincode::serialize(&outpoint)?));
        encodings.push(const_hex::encode(OutPointKey::from(&outpoint)));
    }
    assert_eq!(encodings, EXPECTED);
    Ok(())
}

/// Txid, borsh and bincode encodings of each transaction, as hex
#[test]
fn transaction_encodings() -> anyhow::Result<()> {
    const EXPECTED: [&str; 6] = [
        "a2d39f71c35ba3dd706d86cd1a4f03e1eff4464872417ee93454c883e9a4b414",
        "03000000000101010101010101010101010101010101010101010101010101010101010101020000002c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c010303030303030303030303030303030303030303030303030303030303030303040000002d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d020505050505050505050505050505050505050505050505050505050505050505060000002e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e030000000b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b000c000000000000000d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d010e000000000000000f00000000000000160000000014e8df018c7e326cc253faac7e46cdc51e68542c4212121212121212121212121212121212121212120213131313131314000000000000000001021616161616160100000017000000e8ffffffffffffff19191919191919191919191919191919191919191a00000000000000011b000000000000001c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c",
        "0300000000000000000000000101010101010101010101010101010101010101010101010101010101010101020000002c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c010000000303030303030303030303030303030303030303030303030303030303030303040000002d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d0200000020000000000000000505050505050505050505050505050505050505050505050505050505050505060000002e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e0000000000000000000000000000000003000000000000000b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b000000000c000000000000000d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d010000000e000000000000000f000000000000002a0000000000000062633171617230737272723778666b7679356c3634336c79646e77397265353967747a7a7766356d64711212121212121212121212121212121212121212020000001313131313131400000000000000000102000000161616161616010000000000000017000000e8ffffffffffffff19191919191919191919191919191919191919191a00000000000000011b000000000000001c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c",
        "8abd7daeded1501c06d1ada47f461bc88751650605e16026f487244f251c6682",
        "020000000307070707070708000000012f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f0409090909090909090909090909090909090909090909090909090909090909090a0000003030303030303030303030303030303030303030303030303030303030303030000000000101050000007469746c650b0000006465736372697074696f6e0200000000800100000100020003010000000100000000000000000000000000005940000000000000e03f0100000080010000060000006865616465720b0000006465736372697074696f6e01020000006e6f0001020000000100000061010000006200017b14ae47e17a843f00011d00011e",
        "02000000000000000300000007070707070708000000012f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f0400000009090909090909090909090909090909090909090909090909090909090909090a0000003030303030303030303030303030303030303030303030303030303030303030000000000000000000000000000000000000000000000000010100000005000000000000007469746c650b000000000000006465736372697074696f6e02000000000000000000000080010000010000000002000301000000000000000100000000000000000000000000000000005940000000000000e03f01000000000000008001000006000000000000006865616465720b000000000000006465736372697074696f6e0102000000000000006e6f0001020000000000000001000000000000006101000000000000006200017b14ae47e17a843f00011d00011e",
    ];
    let mut encodings = Vec::new();
    for tx in transactions()? {
        encodings.push(tx.txid().to_string());
        encodings.push(const_hex::encode(borsh::to_vec(&tx)?));
        encodings.push(const_hex::encode(bincode::serialize(&tx)?));
    }
    assert_eq!(encodings, EXPECTED);
    Ok(())
}

/// Header hash, header and body encodings, and block bincode and JSON
#[test]
fn block_encodings() -> anyhow::Result<()> {
    const EXPECTED: [&str; 7] = [
        "e895168c8cca415d8673ea629dd1dd855aff9499f8b850f284ad80e2cc5d5323",
        "1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f012020202020202020202020202020202020202020202020202020202020202020212121212121212121212121212121212121212121212121212121212121212100000000",
        "1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f012020202020202020202020202020202020202020202020202020202020202020200000000000000021212121212121212121212121212121212121212121212121212121212121210000000000000000",
        "020000001011030000000b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b000c000000000000000d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d010e000000000000000f00000000000000160000000014e8df018c7e326cc253faac7e46cdc51e68542c421212121212121212121212121212121212121212021313131313131400000000000000000200000003000000000101010101010101010101010101010101010101010101010101010101010101020000002c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c010303030303030303030303030303030303030303030303030303030303030303040000002d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d020505050505050505050505050505050505050505050505050505050505050505060000002e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e030000000b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b000c000000000000000d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d010e000000000000000f00000000000000160000000014e8df018c7e326cc253faac7e46cdc51e68542c4212121212121212121212121212121212121212120213131313131314000000000000000001021616161616160100000017000000e8ffffffffffffff19191919191919191919191919191919191919191a00000000000000011b000000000000001c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c020000000307070707070708000000012f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f0409090909090909090909090909090909090909090909090909090909090909090a0000003030303030303030303030303030303030303030303030303030303030303030000000000101050000007469746c650b0000006465736372697074696f6e0200000000800100000100020003010000000100000000000000000000000000005940000000000000e03f0100000080010000060000006865616465720b0000006465736372697074696f6e01020000006e6f0001020000000100000061010000006200017b14ae47e17a843f00011d00011e00000000020000000000",
        "0200000000000000101103000000000000000b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b000000000c000000000000000d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d010000000e000000000000000f000000000000002a0000000000000062633171617230737272723778666b7679356c3634336c79646e77397265353967747a7a7766356d647112121212121212121212121212121212121212120200000013131313131314000000000000000002000000000000000300000000000000000000000101010101010101010101010101010101010101010101010101010101010101020000002c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c010000000303030303030303030303030303030303030303030303030303030303030303040000002d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d0200000020000000000000000505050505050505050505050505050505050505050505050505050505050505060000002e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e0000000000000000000000000000000003000000000000000b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b000000000c000000000000000d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d010000000e000000000000000f000000000000002a0000000000000062633171617230737272723778666b7679356c3634336c79646e77397265353967747a7a7766356d64711212121212121212121212121212121212121212020000001313131313131400000000000000000102000000161616161616010000000000000017000000e8ffffffffffffff19191919191919191919191919191919191919191a00000000000000011b000000000000001c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c02000000000000000300000007070707070708000000012f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f0400000009090909090909090909090909090909090909090909090909090909090909090a0000003030303030303030303030303030303030303030303030303030303030303030000000000000000000000000000000000000000000000000010100000005000000000000007469746c650b000000000000006465736372697074696f6e02000000000000000000000080010000010000000002000301000000000000000100000000000000000000000000000000005940000000000000e03f01000000000000008001000006000000000000006865616465720b000000000000006465736372697074696f6e0102000000000000006e6f0001020000000000000001000000000000006101000000000000006200017b14ae47e17a843f00011d00011e000000000000000002000000000000000000",
        "1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f0120202020202020202020202020202020202020202020202020202020202020202000000000000000212121212121212121212121212121212121212121212121212121212121212100000000000000000200000000000000101103000000000000000b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b000000000c000000000000000d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d010000000e000000000000000f000000000000002a0000000000000062633171617230737272723778666b7679356c3634336c79646e77397265353967747a7a7766356d647112121212121212121212121212121212121212120200000013131313131314000000000000000002000000000000000300000000000000000000000101010101010101010101010101010101010101010101010101010101010101020000002c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c2c010000000303030303030303030303030303030303030303030303030303030303030303040000002d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d2d0200000020000000000000000505050505050505050505050505050505050505050505050505050505050505060000002e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e0000000000000000000000000000000003000000000000000b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b000000000c000000000000000d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d0d010000000e000000000000000f000000000000002a0000000000000062633171617230737272723778666b7679356c3634336c79646e77397265353967747a7a7766356d64711212121212121212121212121212121212121212020000001313131313131400000000000000000102000000161616161616010000000000000017000000e8ffffffffffffff19191919191919191919191919191919191919191a00000000000000011b000000000000001c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c02000000000000000300000007070707070708000000012f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f2f0400000009090909090909090909090909090909090909090909090909090909090909090a0000003030303030303030303030303030303030303030303030303030303030303030000000000000000000000000000000000000000000000000010100000005000000000000007469746c650b000000000000006465736372697074696f6e02000000000000000000000080010000010000000002000301000000000000000100000000000000000000000000000000005940000000000000e03f01000000000000008001000006000000000000006865616465720b000000000000006465736372697074696f6e0102000000000000006e6f0001020000000000000001000000000000006101000000000000006200017b14ae47e17a843f00011d00011e000000000000000002000000000000000000",
        "{\"header\":{\"merkle_root\":\"1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f1f\",\"prev_side_hash\":\"2020202020202020202020202020202020202020202020202020202020202020\",\"prev_main_hash\":\"2121212121212121212121212121212121212121212121212121212121212121\",\"roots\":[]},\"body\":{\"coinbase\":{\"memo\":[16,17],\"outputs\":[{\"address\":\"9vYsqJf1hQN95XtGNMH98z81tze\",\"content\":{\"Value\":12}},{\"address\":\"BYefz63k1J4tjGQgFgnSSFnCc5r\",\"content\":{\"Withdrawal\":{\"value_sats\":14,\"main_fee_sats\":15,\"main_address\":\"bc1qar0srrr7xfkvy5l643lydnw9re59gtzzwf5mdq\"}}},{\"address\":\"FbuAN3XZn2Kmrbihy2YggRvfNos\",\"content\":{\"MarketFunds\":{\"market_id\":[19,19,19,19,19,19],\"amount\":20,\"is_fee\":false}}}]},\"transactions\":[{\"inputs\":[[{\"Regular\":{\"txid\":\"0101010101010101010101010101010101010101010101010101010101010101\",\"vout\":2}},[44,44,44,44,44,44,44,44,44,44,44,44,44,44,44,44,44,44,44,44,44,44,44,44,44,44,44,44,44,44,44,44]],[{\"Coinbase\":{\"txid\":\"0303030303030303030303030303030303030303030303030303030303030303\",\"vout\":4}},[45,45,45,45,45,45,45,45,45,45,45,45,45,45,45,45,45,45,45,45,45,45,45,45,45,45,45,45,45,45,45,45]],[{\"Deposit\":\"0505050505050505050505050505050505050505050505050505050505050505:6\"},[46,46,46,46,46,46,46,46,46,46,46,46,46,46,46,46,46,46,46,46,46,46,46,46,46,46,46,46,46,46,46,46]]],\"proof\":{\"targets\":[],\"hashes\":[]},\"outputs\":[{\"address\":\"9vYsqJf1hQN95XtGNMH98z81tze\",\"content\":{\"Value\":12}},{\"address\":\"BYefz63k1J4tjGQgFgnSSFnCc5r\",\"content\":{\"Withdrawal\":{\"value_sats\":14,\"main_fee_sats\":15,\"main_address\":\"bc1qar0srrr7xfkvy5l643lydnw9re59gtzzwf5mdq\"}}},{\"address\":\"FbuAN3XZn2Kmrbihy2YggRvfNos\",\"content\":{\"MarketFunds\":{\"market_id\":[19,19,19,19,19,19],\"amount\":20,\"is_fee\":false}}}],\"data\":{\"Trade\":{\"market_id\":[22,22,22,22,22,22],\"deltas\":[{\"outcome_index\":23,\"shares\":-24}],\"trader\":\"MHFStnQ7reHQdfZ9ZhpEDsjJrd6\",\"max_cost\":26,\"tx_pow_nonce\":27,\"prev_block_hash\":\"1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c1c\"}}},{\"inputs\":[[{\"MarketFunds\":{\"market_id\":[7,7,7,7,7,7],\"block_height\":8,\"is_fee\":true}},[47,47,47,47,47,47,47,47,47,47,47,47,47,47,47,47,47,47,47,47,47,47,47,47,47,47,47,47,47,47,47,47]],[{\"Payout\":{\"hash\":\"0909090909090909090909090909090909090909090909090909090909090909\",\"vout\":10}},[48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48,48]]],\"proof\":{\"targets\":[],\"hashes\":[]},\"outputs\":[],\"data\":{\"CreateMarket\":{\"title\":\"title\",\"description\":\"description\",\"dimension_specs\":[{\"Single\":[128,1,0,0]},{\"Categorical\":[0,2,0,3]}],\"new_claims\":[{\"decision_type\":{\"Scaled\":{\"min\":0.0,\"max\":100.0,\"increment\":0.5}},\"decisions\":[{\"decision_id_bytes\":[128,1,0,0],\"header\":\"header\",\"description\":\"description\",\"option_0_label\":\"no\",\"option_1_label\":null,\"option_labels\":[\"a\",\"b\"],\"tags\":null}]}],\"trading_fee\":0.01,\"step_fee_sats\":null,\"tx_pow_hash_selector\":29,\"tx_pow_ordering\":null,\"tx_pow_difficulty\":30}}}],\"authorizations\":[],\"actor_proofs\":[null,null]}}",
    ];
    let block = block()?;
    let encodings = [
        block.header.hash().to_string(),
        const_hex::encode(borsh::to_vec(&block.header)?),
        const_hex::encode(bincode::serialize(&block.header)?),
        const_hex::encode(borsh::to_vec(&block.body)?),
        const_hex::encode(bincode::serialize(&block.body)?),
        const_hex::encode(bincode::serialize(&block)?),
        serde_json::to_string(&block)?,
    ];
    assert_eq!(encodings, EXPECTED);
    Ok(())
}

/// Bincode encoding of each spent output, as the stxo database holds it
#[test]
fn spent_output_encodings() -> anyhow::Result<()> {
    const EXPECTED: [&str; 4] = [
        "23232323232323232323232323232323232323230000000024000000000000000100000020000000000000002b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b",
        "252525252525252525252525252525252525252501000000260000000000000027000000000000002a0000000000000062633171617230737272723778666b7679356c3634336c79646e77397265353967747a7a7766356d64710100000020000000000000002b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b",
        "2828282828282828282828282828282828282828020000002929292929292a00000000000000010100000020000000000000002b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b",
        "2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e2e030000002f00000030000000000000000100000020000000000000002b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b",
    ];
    let mut encodings = Vec::new();
    for output in filled_outputs()? {
        let spent_output = SpentOutput {
            output,
            inpoint: InPoint::Withdrawal {
                m6id: M6id(bitcoin::Txid::from_byte_array([43; 32])),
            },
        };
        encodings.push(const_hex::encode(bincode::serialize(&spent_output)?));
    }
    assert_eq!(encodings, EXPECTED);
    Ok(())
}

fn channel_state(number: u64) -> crate::types::channel::ChannelState {
    use crate::types::channel::{
        ChannelBalance, ChannelId, ChannelState, ChannelStateType,
    };

    ChannelState {
        channel_id: ChannelId([0x51; 20]),
        number,
        r#type: ChannelStateType::Update,
        balances: [
            ChannelBalance {
                sats: 0x52,
                shares: vec![0x53, 0x54],
            },
            ChannelBalance {
                sats: 0x55,
                shares: vec![0x56, 0x57],
            },
        ],
    }
}

/// A state signed by a fixed key with a fixed nonce source
fn signed_channel_state(
    number: u64,
) -> anyhow::Result<Box<crate::types::channel::SignedChannelState>> {
    use rand::SeedableRng as _;

    use crate::types::{
        Authorization,
        authorization::{Dst, SigningKey, sign},
        channel::SignedChannelState,
    };

    let scalar = curve25519_dalek::Scalar::from_bytes_mod_order([0x58; 32]);
    let key = SigningKey::from_scalar(scalar)?;
    let state = channel_state(number);
    let signature = sign(
        rand::rngs::ChaCha20Rng::seed_from_u64(number),
        &key,
        Dst::ChannelState,
        &state.signing_message()?,
    );
    Ok(Box::new(SignedChannelState {
        state,
        authorization: Authorization {
            verifying_key: (&key).into(),
            signature,
        },
    }))
}

/// Borsh encodings of the share-sending and channel transaction data, a
/// market creation with a step fee, and the message a channel state signs
#[test]
fn channel_encodings() -> anyhow::Result<()> {
    use crate::types::channel::ChannelId;

    const EXPECTED: [&str; 6] = [
        "09414141414141420000004300000000000000444444444444444444444444444444444444444445454545454545454545454545454545454545454600000000000000",
        "0a41414141414147474747474747474747474747474747474747474848484848484848484848484848484848484848520000000000000002000000530000000000000054000000000000005500000000000000020000005600000000000000570000000000000049000000",
        "0b51515151515151515151515151515151515151514747474747474747474747474747474747474747015151515151515151515151515151515151515151020000000000000000520000000000000002000000530000000000000054000000000000005500000000000000020000005600000000000000570000000000000060eee75836664d1b6e71d8511609201f9f250889677af9220b7db00238441a3e7c049ee3e540312367256496edd685f842472568d79bc249ab7d022e0631fc0ec0807d6835c933d351d44f63aecb652872acc0a23d77318fa01e9117f8e92f01",
        "0c5151515151515151515151515151515151515151005151515151515151515151515151515151515151030000000000000000520000000000000002000000530000000000000054000000000000005500000000000000020000005600000000000000570000000000000060eee75836664d1b6e71d8511609201f9f250889677af9220b7db00238441a3e281a96478404d682d4fb83ba4f6b40bbde5195a900a89b0ddc5cbb444fa729092c422abe9df2c995f7cfffa2e88c6e2a854c830ca9040cfb6b328d3897cac200",
        "010100000074010000006401000000008009000a0000000000014a00000000000000000000",
        "51515151515151515151515151515151515151510200000000000000005200000000000000020000005300000000000000540000000000000055000000000000000200000056000000000000005700000000000000",
    ];
    let state = channel_state(2);
    let data = [
        TransactionData::SendShares {
            market_id: MarketId::new([0x41; 6]),
            outcome_index: 0x42,
            shares: 0x43,
            sender: Address([0x44; 20]),
            dest: Address([0x45; 20]),
            step_fee_sats: 0x46,
        },
        TransactionData::ChannelOpen {
            market_id: MarketId::new([0x41; 6]),
            parties: [Address([0x47; 20]), Address([0x48; 20])],
            opening: state.balances.clone(),
            window: 0x49,
        },
        TransactionData::ChannelClose {
            channel_id: ChannelId([0x51; 20]),
            closer: Address([0x47; 20]),
            state: Some(signed_channel_state(2)?),
        },
        TransactionData::ChannelPunish {
            channel_id: ChannelId([0x51; 20]),
            first: None,
            second: signed_channel_state(3)?,
        },
        TransactionData::CreateMarket {
            title: "t".to_owned(),
            description: "d".to_owned(),
            dimension_specs: vec![DimensionSpec::Single(DecisionId::new(
                true, 9, 10,
            )?)],
            new_claims: Vec::new(),
            trading_fee: None,
            step_fee_sats: Some(0x4a),
            tx_pow_hash_selector: None,
            tx_pow_ordering: None,
            tx_pow_difficulty: None,
        },
    ];
    let mut encodings: Vec<String> = data
        .iter()
        .map(|data| Ok(const_hex::encode(borsh::to_vec(data)?)))
        .collect::<anyhow::Result<_>>()?;
    encodings.push(const_hex::encode(state.signing_message()?));
    assert_eq!(encodings, EXPECTED);
    Ok(())
}
