# Precision and Kernels

`make_spec` fixes the precision and which implementation each term uses:

```python
spec = rx.make_spec(
    systems,
    dtype="mixed",              # "mixed" (default), "float64" or "float32"
    pair_mode="pallas",         # "dense" (XLA, default), "unique" (XLA) or "pallas" (GPU)
    bonded="pallas",            # "xla" (default) or "pallas" (GPU)
    constraint_kernel="float32",  # None (XLA sweeps, default), "float32" or "float64" (Pallas, GPU)
)
```

The defaults run anywhere, a CPU included. The Pallas kernels need a GPU.

## Precision

| `dtype` | Force terms | Noise | State (x, v, constraints) and energy sums |
|---|---|---|---|
| `float32` | float32 | float32 | float32 |
| `mixed` | float32 | float32 | float64 |
| `float64` | float64 | float64 | float64 |

`"mixed"` matches OpenMM CUDA `Precision=mixed`.

## Kernels

The Pallas kernels compute in float32 and agree with the XLA paths to float32 rounding; on an L40S, Pallas pairs + bonded ran 1.36-1.55x faster per step than dense XLA (8-mer to tetramer batches). The production configuration is `mixed` with all three Pallas kernels.

> `"unique"` gives the same result as `"dense"` but was about 2x slower on an L40S: the gathers cost more than the halved arithmetic saves.

For what each kernel computes and how the implementations differ, see [Design](design.md#kernels). The integrator settings (friction, timestep tiers, constraint sweeps) belong to `make_md` / `make_remd`, see [MD and REMD](simulation.md#timestep-tiers).
