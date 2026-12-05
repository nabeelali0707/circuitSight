# ADR-0003: ngspice CLI batch mode + pure-Python MNA fallback

**Status:** Accepted

**Context:** PySpice wraps ngspice through a shared library, and environment setup (finding `libngspice` across OSes and Docker) is a known time sink. Our circuits are tiny and only need the DC operating point.

**Decision:**
- Generate a SPICE deck as text, run `ngspice -b` in a subprocess with a timeout, and parse the printed output.
- Implement a small NumPy MNA solver (with piecewise-linear diodes) as a fallback and a cross-check.

**Consequences:**
- (+) Simple, debuggable (the deck and log are stored per submission), easy in Docker (`apt-get install ngspice`).
- (+) The MNA cross-check gives property tests for free.
- (−) Output parsing is brittle across ngspice versions. Pin the version in Docker and cover the parser with golden logs.
- (−) Process spawn overhead is small and acceptable for our budgets; measure it.
