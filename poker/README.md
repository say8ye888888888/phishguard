# Poker V11

[Download the complete strategy](./poker.js). The file exposes synchronous `act(observation)` and includes its model weights. It needs no build step, external services or account credentials.

## Changes since [V9](https://github.com/say8ye888888888/phishguard/blob/cc0492ef40f06ca06a3d4fa82c766d0a3c94a088/poker/poker.js)

V10 reduced postflop raise sizes. V11 keeps those sizes and changes how the agent values a call on the river when two players remain. If calling costs at least 23% of the pot after the call, the agent combines the current observation with the average features of up to 16 visible betting actions. Preflop play is unchanged.

## Verification

- File size is 585,807 bytes. SHA-256 is `231e2e9b18958486dd74caccfb0f360404d316dc189e352854dd75cb4266293a`.
- QuickJS passed all 32 regression cases and produced identical actions across two runs of 1,200 calls.
- In a separate local comparison on 2,000 matched deals, the same seat averaged 3.307 with V9 and 3.182 with V11. Lower is better. The 4,000 simulated games recorded no runtime faults or illegal actions. Live results depend on the opponents.

## Course timing

AGX accepted V11 as Poker version 5 on the team leader's account on 14 December 2026. The downloaded source matched this file byte for byte. The COMP7607 ranking cutoff was 12 December 2026 at 23:59:59 Hong Kong time, so V11 is a post-cutoff experiment. Committing this file does not deploy it to AGX.
