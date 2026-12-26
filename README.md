# Spare gates and the reconfiguration of parity circuits

How much extra space does it take to turn `a XOR (b XOR c)` into `(a XOR b) XOR c` if the circuit must be correct after every change? The allowed edits change one input pin or one bit of a two-input gate's truth table. All 16 binary tables are available during a transformation.

**Scope of the revision, 26 December 2026.** The [earlier working paper](https://doi.org/10.5281/zenodo.19144487) used a three-phase account of connectivity. The one-gate connectedness claim and the 220-of-222 exhaustive interpretation do not hold for the full ordered graph. The historical pipeline is [preserved here](https://github.com/crabsatellite/circuit-sat-geometry/tree/64cf459dd7f5e5f27f5f8531d804a3035d98168d). Use the checks below for the revised study.

## What is counted?

Start with a minimum circuit and insert unused gates before its final gate. A path between two such endpoints is free to use the entire budget. Some components of the full graph contain no padded minimum endpoint. The classification concerns only components that do contain one.

For four input bits the numbers of endpoint classes are 576, 120, 40 and 1 at zero, one, two and three spare gates respectively. At two spares the two ordered functions entering the last gate identify the class. Three spares suffice for all padded minimum parity trees, whereas one suffices for ordinary AND trees.

- [Full graph census](src/census.cpp) and [counts](data/census.csv). Exact for the rows listed. It enumerates prefixes and completes all compatible final tables by their four input fibers. The four-input enumeration stops at one spare.
- [Constructive paths](src/paths.py) and [per-edit check results](data/paths.json). This code starts from every ordered minimum tree through four inputs with one standard padding. It checks the gate order and every assignment after each edit. It is not a full census for the larger budgets.
- [Boolean identities, cut argument and auxiliary lemmas](src/ParityChecks.lean).

## Reproduction

On a 64-bit Linux system with Python 3.11 or newer and a C++17 compiler named `g++`, run from the repository root with assertions enabled.

```sh
python3 -B src/verify_revision.py
python3 -B src/verify_revision.py --rebuild
```

The first command checks the reports including an independent formula for padding. The second builds and runs the two programs in temporary storage and compares both complete output files. The largest census row stores millions of correct circuits in memory. No solver, GPU or data download is required.

## Local proof checks

Use Lean 4.30.0-rc2 with [Mathlib at defda893](https://github.com/leanprover-community/mathlib4/tree/defda893c008015592dbbf4e7d7c00a58aa62745). Inside a Lake environment providing that revision, run `lake env lean --trust=0 /absolute/path/to/src/ParityChecks.lean`. The final queries print the axiom dependencies of the named lemmas. These checks cover specific mathematical steps. They do not formalize the whole paper or certify the experimental programs.

## License

The code is available under the [MIT license](LICENSE).
