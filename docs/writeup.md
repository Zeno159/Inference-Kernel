# notes on each step

Numbers go here only after running on real hardware.

- naive: B is read with a stride of n, poor spatial locality
- ikj: inner loop is contiguous. compare with NO_AUTOVEC=ON to separate the cache effect from vectorisation
- blocked: reuse data while it is still in cache
- packed: tiles copied into contiguous buffers, fewer conflict / TLB misses
- simd: register tile + FMA. 6x16 on AVX2, 8x12 on NEON
- gemv: each element of A is used once (0.5 FLOP per byte), so it is limited by memory bandwidth

## limits
- single thread only
- MC/KC/NC are fixed, not tuned yet
- gemm allocates its pack buffers on every call, which hurts small sizes
