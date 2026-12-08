# Share channels, `SendShares` and the step fee

This page is for someone running a node and wallet who wants to move shares without trading
against the market maker. It covers what the three features do, how to use them from the CLI,
and the rules a wallet must keep to so its user cannot lose a channel.

Version 1.0.0 is a chain reset. Blocks from an earlier chain do not decode, and a datadir from
an earlier version is refused with a message to clear it.

## The step fee

Every market has a step fee, in sats, fixed when the market is created. It is paid into the
market's fee pool, the same pool trading fees go to.

- `market-create --step-fee-sats <n>` sets it. Without the flag the market takes the default,
  10 sats. The minimum is 1.
- One `SendShares` pays one step fee.
- A channel that closes at state number n pays n − 1 step fees.

## Sending shares on chain

`market-send-shares` moves shares of one outcome from a wallet address to any other address.

```
truthcoin_dc_app_cli market-send-shares --market-id <id> --outcome-index 0 \
    --shares 400 --sender <address> --dest <address>
```

The sender pays the market's step fee plus the miner fee (`--fee-rate`, sat/byte, default 1).
Shares cannot be sent to a channel's address.

## Channels

A channel lets two parties trade the shares of one market between themselves without putting
each trade on chain. The chain sees it open and close.

- **State.** A numbered split of the channel's sats and shares between the two parties.
  State 1 is the opening. Each change takes the next number.
- **Update.** A signed state its holder may post on chain. Posting starts a waiting period,
  the window, during which the other party may answer.
- **Close.** A signed state its holder may use to close the channel at once.
- **Reserve.** The least each party must keep in every state. It is the largest of 1,000 sats,
  1% of the channel's capacity, and one step fee.
- **Window.** Chosen at opening, between 6 and 4,320 blocks.

### What costs a party the whole channel

The other party takes everything, less the reserve, when a party:

1. signs two different states with the same number;
2. posts a state two or more behind the highest it signed;
3. signs a close numbered below another state it signed.

A post one behind is not punished; the other party may replace it with the newer state.

### Opening

The wallet that pays the sats builds the opening. The channel's id depends on the coin it
spends and on every term of the opening, so a signature made for one opening cannot be used
with another.

```
truthcoin_dc_app_cli channel-open --market-id <id> --party-0 <hub> --party-1 <customer> \
    --opening '[{"sats":0,"shares":[1000,0]},{"sats":15000,"shares":[0,0]}]' --window 144
```

If the other party puts shares in and is in another wallet, the command prints the unsigned
transaction. That wallet signs it, naming the balance it agreed to, and the first wallet sends
it:

```
truthcoin_dc_app_cli channel-sign-actor '<transaction json>' --party <hub> \
    --balance '{"sats":0,"shares":[1000,0]}'
truthcoin_dc_app_cli channel-send-open <channel id> '<authorization json>'
```

`channel-forget <channel id>` drops an opening that was built and never sent.

A wallet keeps a full record of a channel only if it built the opening or signed it. For any
other channel that names one of its addresses, the wallet starts a restored record when it
sees the channel on chain (see "Restoring a wallet" below).

### Trading

A trade is two states: the update that carries it out, and a lock-in that repeats the same
split under the next number. The trade is final for a party once it holds the other side's
signature on the lock-in. It costs two step fees.

```
truthcoin_dc_app_cli channel-propose <channel id> --party <customer> --outcome-index 0 \
    --shares 100 --sats 300 --fee-payer <customer>
```

prints both states, unsigned. The two wallets then exchange signatures, by any means:

1. the proposer runs `channel-sign` on the update and sends the result;
2. the other party runs `channel-store` on it, then `channel-sign` on both states, and sends
   both;
3. the proposer runs `channel-store` on both, `channel-sign` on the lock-in, and sends it;
4. the other party runs `channel-store` on the lock-in.

`channel-sign` refuses anything that could make its signer punishable. `channel-store` prints
whether the state it was given proves the other party guilty.

`channel-list-mine` shows each of the wallet's channels with the highest state both parties
signed, and the height at which a pending post pays out.

### Closing

- **Together, in one transaction.** One party signs a `Close` of the latest state; the other
  runs `channel-close <id> --closer <address> --state '<signed close json>'`.
- **Alone.** A party posts its highest update with `channel-close --state '<signed update>'`
  and waits out the window. Its node then pays the channel out by itself, six blocks after the
  window ends.
- **Accepting the other party's post.** `channel-close <id> --closer <address> --accept` pays
  the channel out at once. The flag is required once the party has signed state 3 or higher.

## What the node does by itself

While the app runs, it watches the channels its wallet has a record of. On each new block it:

- punishes the other party when the wallet holds proof of one of the three faults above;
- replaces the other party's post with a higher state that both parties signed;
- pays out the wallet's own post once it is buried six blocks past its window.

It never accepts the other party's post, and never posts a state the wallet did not sign. It
logs a line when the other party posts and it has no answer, with the height the post pays
out.

`--channel-watch-fee-rate <sat/byte>` sets the fee rate of these transactions (default 1). An
answer cannot be replaced once sent, so set it high enough to be mined within the shortest
window of the wallet's channels.

## Rules to keep

- **The node must run during a window.** Nothing answers a post while the app is stopped.
- **Keep spare confirmed coins.** A close or a punish may only spend confirmed outputs, so the
  wallet needs one confirmed coin for each one it sends in a block. A hub with many channels
  should hold several.
- **Back up channel records.** The seed does not hold them. Run `channel-export` after
  trading and keep the output somewhere safe.
- **A record is kept for 4,320 blocks after its channel leaves the chain,** then deleted.

## Restoring a wallet

The states of a channel are exchanged off chain, so a wallet restored from its seed cannot
rebuild them. When the app runs, the wallet finds every channel on chain that names one of
its addresses and starts a restored record for it. `channel-list-mine` shows these with
`"restored": true`.

With a restored record a party can:

- see the channel and its opening balances;
- keep states the other party signed (`channel-store`), and punish the other party for a
  stale or conflicting post, by itself while the app runs;
- close with a `Close` the other party signed, or accept the other party's post with
  `--accept`;
- pay out a post it made before the restore.

It cannot sign a state or post one of its own. The wallet no longer knows what it signed,
and signing or posting the wrong state is what forfeits a channel.

`channel-export` prints the wallet's records as JSON, and `channel-import <file>` reads them
back on the restored wallet:

```
truthcoin_dc_app_cli channel-export > channels.json
truthcoin_dc_app_cli channel-import channels.json
```

Imported records are also restored records, because the wallet cannot tell whether a backup
is current. What a backup adds is the other party's signed states: with them the wallet can
punish an old post and shows the last balances both sides agreed. An import never replaces
a record that is not restored.

Without a current backup, reaching the latest balance depends on the other party: ask it for
a signed close.

## If the market settles while a channel is open

The channel is paid like any other shareholder, and holds the payout. The parties' share
counts then stand for parts of that payout, split when the channel closes. After settlement
the channel's fee is paid to no one, so closing before the market settles is what gets the fee
to the voters.
