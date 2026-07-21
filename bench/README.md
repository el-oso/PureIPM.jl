# PureIPM.jl benchmarks

## Setup (once per machine)

```bash
julia --project=bench -e 'using Pkg; Pkg.instantiate()'
```

`bench/Project.toml` develops `PureIPM` (`..`) and `HPIPM` (a local, unregistered path dep —
see below) and adds `OSQP`, `BenchmarkTools`, `JSON`, `UnicodePlots` from General. `bench/Manifest.toml`
is gitignored (matches `test/Manifest.toml`), so every machine resolves its own.

**HPIPM needs one extra one-time step**, independent of this repo: its vendored `libhpipm.so`
is not auto-downloaded. In the `HPIPM.jl` checkout this repo `Pkg.develop`s against
(`/home/el_oso/Documents/claude/HPIPM/HPIPM` on this workstation):

```bash
julia /home/el_oso/Documents/claude/HPIPM/setup.jl
```

If that has not been run on a given machine/depot, `bench/run_bench.jl` still runs — the
`import HPIPM` at the top of the script is wrapped in `try`/`catch`, `HPIPM_AVAILABLE` is set
`false`, and `run_vs_hpipm()` records `"hpipm": null` for every row instead of failing. Same
contract for OSQP (normally just works via its registered JLL, but is wrapped identically).

## Running

```bash
julia --project=bench bench/run_bench.jl        # runs run_msweep() then run_vs_hpipm()
julia --project=bench bench/plot.jl              # reads bench/results/*.json, prints terminal plots — NEVER re-runs a benchmark
```

or interactively, to run one piece or override a sweep parameter:

```julia
julia --project=bench
julia> include("bench/run_bench.jl")
julia> run_msweep()                     # the gate: n=800, m in {100,150,200,250,300,400,600}, cond(A)=1e6
julia> run_vs_hpipm()                   # PureIPM vs HPIPM vs OSQP on the same problems
julia> provenance()                     # host/cpu/threads/julia/timestamp, embedded in every JSON record
```

Both write to `bench/results/<name>-<hostname>.json`. Filenames are keyed by hostname, not by
date, so re-running on the same machine **overwrites** that machine's file — this is
deliberate: the committed JSON is always the latest run on that host, and `git log` on the
file is the history if you need it.

`bench/plot.jl` is read-only over `bench/results/*.json`: it never launches Julia's BLAS,
never calls `setup`/`solve!`, and has no benchmarking dependency in its `using` list. If a plot
looks wrong, the JSON is wrong (or stale) — re-run `run_bench.jl`, don't "fix" the plot.

## Why galen is the gate host

The gate number — the one that decides whether a change to the hot path is a regression — is
always measured on **galen** (Zen3, AVX2, DDR4), never on whatever machine happened to be
convenient. Two reasons:

1. **Clock-locked.** galen's CPU clock does not drift under load (verified). neuromancer's
   does — its numbers are useful for smoke-testing that the script runs and the solver
   converges, but are **never gate-authoritative** (see `reference_benchmark_machines`).
2. **A genuine Haswell-class proxy.** galen's Zen3/AVX2/DDR4 combination is the closest
   available stand-in for the customer-representative hardware this solver targets.
   `julia -C haswell` is **not** an acceptable substitute for real Haswell-class hardware: the
   `-C` flag only changes LLVM codegen target (instruction selection), not the L3 cache size,
   memory bandwidth, or clock behavior that actually determine a dense n=800 IPM solve's wall
   time. Codegen-only emulation would silently validate a number that has nothing to do with
   the real target.

**The gate number is the clock-locked median** reported by `run_msweep()` on galen — not a
mean (sensitive to the occasional context-switch outlier) and not a minimum (optimistic; not
what a production caller experiences).

## What's committed here

`bench/results/*-neuromancer.json` in this repo are a **local smoke-test run**, not the gate —
this workstation's clock is unpinned per the note above. They exist so `bench/plot.jl` has
something to read out of the box and so the JSON shape is version-controlled evidence of what
the script actually produces. The gate run is galen's `*-galen.json`, produced by the
controller directly on that host with this same, unmodified script.

## Honest-reporting note

`run_vs_hpipm()` reports `obj_gap` for every solver on every row — the relative gap to the
best (lowest) objective value achieved among the solvers that ran on that problem. A speed
win is not reported without it: read the objective column before the time column. If PureIPM
is faster than HPIPM at some `m` but has a materially larger `obj_gap`, that is not a win.
