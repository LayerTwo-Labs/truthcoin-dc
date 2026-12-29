use crate::{Hash, OutPoint, Transaction, math::trading::TRADE_MINER_FEE_SATS};

pub const MIN_FEERATE_SATS_PER_BYTE: u64 = 1;

/// Serialized size of one authorization: a verifying key and a signature
pub const AUTHORIZATION_SIZE: u64 = 104;

/// Size of a transaction for its fee: the serialized size of its inputs,
/// outputs and data, plus one authorization per input and its actor proof.
/// The utreexo proof is left out, because the node regenerates it as the
/// chain grows.
pub fn tx_size(
    transaction: &Transaction,
    actor_proof: bool,
) -> Result<u64, bincode::Error> {
    let body = bincode::serialized_size(&(
        &transaction.inputs,
        &transaction.outputs,
        &transaction.data,
    ))?;
    let authorizations =
        transaction.inputs.len() as u64 + u64::from(actor_proof);
    Ok(body + authorizations * AUTHORIZATION_SIZE)
}

/// Size that spending the output at `outpoint` adds to a transaction: its
/// input and authorization
pub fn input_size(outpoint: &OutPoint) -> Result<u64, bincode::Error> {
    Ok(bincode::serialized_size(&(outpoint, Hash::default()))?
        + AUTHORIZATION_SIZE)
}

/// Minimum fee of a transaction, at the minimum fee rate
pub fn min_tx_fee(
    transaction: &Transaction,
    actor_proof: bool,
) -> Result<bitcoin::Amount, bincode::Error> {
    Ok(bitcoin::Amount::from_sat(
        tx_size(transaction, actor_proof)? * MIN_FEERATE_SATS_PER_BYTE,
    ))
}

/// Miner fee of a trade or an amplify beta transaction: the flat trade fee,
/// or the minimum fee for its size when that is larger
pub fn trade_miner_fee(
    transaction: &Transaction,
    actor_proof: bool,
) -> Result<bitcoin::Amount, bincode::Error> {
    Ok(min_tx_fee(transaction, actor_proof)?
        .max(bitcoin::Amount::from_sat(TRADE_MINER_FEE_SATS)))
}

#[cfg(test)]
mod tests {
    use crate::{Transaction, math::trading::TRADE_MINER_FEE_SATS};

    /// The fee size counts one authorization per input and the actor
    /// proof, each the size of a real authorization
    #[test]
    fn size_counts_signatures() {
        use crate::{
            OutPoint, Txid,
            authorization::{Authorization, SigningKey, sign_tx},
        };

        let key = SigningKey::new(&mut rand::rng());
        let transaction = Transaction {
            inputs: vec![
                (
                    OutPoint::Regular {
                        txid: Txid([1; 32]),
                        vout: 0,
                    },
                    [0; 32],
                );
                2
            ]
            .into(),
            ..Transaction::default()
        };
        let authorization = Authorization {
            verifying_key: (&key).into(),
            signature: sign_tx(rand::rng(), &key, &transaction).unwrap(),
        };
        assert_eq!(
            bincode::serialized_size(&authorization).unwrap(),
            super::AUTHORIZATION_SIZE
        );
        let bare = bincode::serialized_size(&(
            &transaction.inputs,
            &transaction.outputs,
            &transaction.data,
        ))
        .unwrap();
        assert_eq!(
            super::tx_size(&transaction, false).unwrap(),
            bare + 2 * super::AUTHORIZATION_SIZE
        );
        assert_eq!(
            super::tx_size(&transaction, true).unwrap(),
            bare + 3 * super::AUTHORIZATION_SIZE
        );
    }

    /// A trade pays the flat trade fee, or its minimum fee once larger
    #[test]
    fn trade_fee_by_size() {
        use crate::{
            Address, BlockHash, OutPoint, ShareDelta, TxData, Txid,
            market::MarketId,
        };

        let trade = |inputs: u32| Transaction {
            inputs: (0..inputs)
                .map(|vout| {
                    (
                        OutPoint::Regular {
                            txid: Txid([1; 32]),
                            vout,
                        },
                        [0; 32],
                    )
                })
                .collect::<Vec<_>>()
                .into(),
            data: Some(TxData::Trade {
                market_id: MarketId::new([1; 6]),
                deltas: vec![ShareDelta {
                    outcome_index: 0,
                    shares: 1,
                }],
                trader: Address::ALL_ZEROS,
                max_cost: 1_000,
                tx_pow_nonce: None,
                prev_block_hash: BlockHash::default(),
            }),
            ..Transaction::default()
        };
        assert_eq!(
            super::trade_miner_fee(&trade(1), false).unwrap(),
            bitcoin::Amount::from_sat(TRADE_MINER_FEE_SATS)
        );
        let large = trade(20);
        let min_fee = super::min_tx_fee(&large, false).unwrap();
        assert!(min_fee.to_sat() > TRADE_MINER_FEE_SATS);
        assert_eq!(super::trade_miner_fee(&large, false).unwrap(), min_fee);
    }
}
