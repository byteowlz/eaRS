# xlatch wire proofs

Source: byteowlz/xlatch, commit `d3494fc17353da63abdd1b16282ec882c2c723bf`,
`crates/xlatch-wire-auth/src/lib.rs`. Upstream declares the MIT licence.

This small source snapshot avoids depending on an unpublished sibling checkout.
Local changes: standalone package manifest and the separate `EARS_ADMIN_V1`
signing domain. No broker, executor, device database or client credentials are
included. Signature verification alone is not authorization: eaRS supplies
one-use enrollment, persistent replay protection, server binding and revocation.
