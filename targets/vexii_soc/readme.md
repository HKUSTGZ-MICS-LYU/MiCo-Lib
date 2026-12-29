## Vexii MicroSoC Target

https://spinalhdl.github.io/VexiiRiscv-RTD/master/VexiiRiscv/Soc/microsoc.html#compiling-and-running-c-c-with-cmake

### MiCo VPU Q8 scheduling (`OPT=cfu`, not BitNet or legacy assembly)

- `VPU_SCHEDULE=0` keeps the original contiguous MatMul. `1` holds a query
  slice in v0 across keys. `2` also alternates key registers v1 and v2,
  issuing the next load before the preceding dot. Schedule 2 requires at
  least four hardware registers; 0/1 work on two. The ELF exports the
  required count (`__mico_cfu_vregs`), schedule and VLEN. Match hardware
  and software lengths exactly. Use a fresh BUILD for each configuration.
- `MiCo_Q8_MatVecStrided(out,q,keys,rows,dim,stride_bytes)` computes signed
  INT32 dot products, not float scores or codebook projections. This new
  entry always reuses the query, even when ordinary MatMul is unchanged.
  The caller supplies at least `dim` readable bytes per row; no implicit
  out-of-bounds padding. Incomplete vectors and non-64-bit-aligned memory
  use scalar code. A 48-byte row at VLEN=512 alone has no complete vector.
- The CPU publishes the inputs once per call with the MiCoSoc `fence.i`
  sequence; do not drop it. The VPU is a separate TileLink master. Keep
  input buffers resident and immutable until their loads complete. Hand
  written code may issue CONFIG as a drain before recycling a buffer.
  The scheduled Q8 path consumes every loaded byte before returning.
  Other precisions retain their existing packing and alignment requirements.
