# Poker V9

[Download the complete strategy](./poker.js). The file exposes synchronous `act(observation)` and includes its model weights. It needs no build step, external services or account credentials.

For a live AGX Poker entry, the account owner can upload just `poker.js`. This repository does not deploy it. A successful upload changes the policy for future assignments on that account. Existing ratings stay with each account.

## Version and evidence

- Source SHA-256 `326e04fff962d9aa12bce057eed0667c03312624498e9b79522be2ca59df8035`
- Size 528,790 bytes
- Validated with 32 QuickJS contract cases and 20,000 local comparison matches. No illegal actions or runtime faults were recorded in those matches. Performance depends on the field.

V9 was first deployed on a development account on 13 December 2026 at 04:41 Hong Kong time. The COMP7607 ranking cutoff was 12 December 2026 at 23:59:59 Hong Kong time. For the course report, identify the code and results used by the registered team account during the competition period. V9 documents later experimentation.
