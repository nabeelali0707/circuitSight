# 06 — Simulation and Constraint Checks

This layer is the **source of truth**. It is pure Python plus ngspice, fully deterministic, and has the highest test coverage in the repo.

## 1. Netlist → SPICE deck (`sim/spice.py`)
```
* circuitsight submission {sid}  checks={checks_hash}
V1 N1 N0 DC 9
R1 N1 N2 1000
D1 N2 N3 LED_RED
R2 N3 N0 470
S1 ...                         ; switches: closed → R=1m, open → omitted (or R=1G)
C1 N4 N0 1u                    ; DC: open circuit (kept for completeness)
.model LED_RED D(IS=1e-19 N=2 RS=5)    ; calibrate: ≈2.0 V forward drop at ~10 mA
.model DGEN D(IS=1e-14 N=1)            ; generic silicon diode ≈0.6–0.7 V
.op
.control
op
print all
print @r1[i] @r2[i] @d1[id]
.endc
.end
```
- Lamps are modelled as resistors with a nominal value from `config/components.yaml` (default value plus a "nominal" flag that is shown to the student).
- Missing values get **no default** for numeric checks. If a value is missing, the numeric checks that depend on it are skipped. For topology-only reasoning (does current flow at all?), unit placeholder values are acceptable *only* for sign and existence questions. Mark these clearly.
- Run: `ngspice -b deck.cir -o out.log` via `subprocess.run(timeout=5)`, then parse `print` output with regex into `node_v` and `branch_i`. **Use the CLI, not PySpice** ([ADR-0003](adr/0003-ngspice-cli-over-pyspice.md)).
- Current sign convention: positive means current flows from terminal `a`→`b` (or anode→cathode). Document this in the UI legend.

## 2. MNA fallback (`sim/mna.py`)
- Linear DC modified nodal analysis with NumPy for R, V and I sources (about 80 lines).
- Diodes/LEDs: piecewise-linear model (off: open; on: `Vf` + `Rs`) solved by iterating over on/off states until consistent (≤ 2^k states for k diodes; fine for k ≤ 4).
- Used when ngspice is unavailable or fails. Its results are flagged `engine="mna"`.
- Property test: on random linear resistor networks, MNA and ngspice agree within 1e-6 relative.

## 3. Check catalogue (`config/checks.yaml` + `sim/checks/*.py`)
Each check is a pure function `(netlist, components, sim) -> list[Violation]` with a stable ID, a skill key, and a message template (the fallback when the LLM verbalizer fails).

| ID | Name | Type | Logic | Severity | Skill key |
|---|---|---|---|---|---|
| C01 | Floating node | structural | A net with only 1 terminal attached (not ground) | warning | `circuit_continuity` |
| C02 | No ground reference | structural | No ground symbol (teaching note) | info | `grounding` |
| C03 | Source short-circuited | structural + sim | A source's + and − on the same net, OR ngspice source current > `short_i` (e.g. 1 A for a battery circuit) | error | `short_circuit` |
| C04 | LED/diode reversed | sim | The diode is in a path where flipping it would make it conduct, but as drawn I_D ≈ 0 and V_AK < 0 | error | `diode_polarity` |
| C05 | No current-limiting resistor | sim | I(LED) > `led_imax` (default 30 mA) | error | `current_limiting` |
| C06 | Open circuit / no current path | sim | The source current is ≈ 0 and the circuit contains loads that the student implies are on (or every branch is open) | error | `circuit_continuity` |
| C07 | Component shorted out | structural | Both terminals of a load on the same net (bypassed) | warning | `short_circuit` |
| C08 | Battery polarity mismatch with sources in series | structural | Two sources in series opposing each other (series-aiding check) | warning | `source_polarity` |
| C09 | Dangling terminal confirmed | structural | A terminal is unattached **and** human confirmation said "intentional" or "not a perception miss" | warning | `circuit_continuity` |
| C10 | Polarized capacitor reversed | structural + sim | V(+) < V(−) across a polarized cap | warning | `component_polarity` |
| C11 | Power rating exceeded (optional) | sim | P = I²R > the stated rating, only if a rating is written | warning | `power` |
| K01 | Claim mismatch: voltage | claim | \|claimed − simulated\| > max(5%, 0.1 V) | error | from target (e.g. `voltage_divider`) |
| K02 | Claim mismatch: current | claim | \|claimed − simulated\| > max(5%, 1 mA) | error | `ohms_law` |
| K03 | Claim mismatch: state | claim | Claimed "LED on" but I_D < `led_ion` (1 mA), or vice versa | error | `diode_polarity` / `circuit_continuity` |

**C04 detail (the reversed-diode check that the research says models miss):**
1. Simulate as drawn → get `I_D` and `V_AK`.
2. Simulate with *this* diode flipped (a counterfactual) → `I_D'`.
3. Flag C04 if `I_D < led_ion` **and** `I_D' ≥ led_ion` (flipping it would make it work).

This counterfactual simulation is the key evidence: "If D1 pointed the other way, 14.9 mA would flow." It is computed, not guessed. Store both numbers in `evidence`.

**Root-cause suppression:** if C03 (short) fires, suppress downstream C05/C06 that are consequences of it. This rule is declared in `checks.yaml` as `suppresses: [...]`, to avoid five messages for one mistake.

## 4. Evidence payload (what the verbalizer is allowed to say)
```json
{
  "id": "V-002", "check_id": "C04_LED_REVERSED", "severity": "error",
  "skill": "diode_polarity", "components": ["D1"], "nets": ["N2","N3"],
  "source": "simulation",
  "evidence": {
    "I_D_as_drawn_mA": 0.0, "V_AK_as_drawn_V": -6.1,
    "I_D_if_flipped_mA": 14.9, "led_ion_mA": 1.0,
    "anode_net": "N3", "cathode_net": "N2"
  }
}
```

## 5. Claim parsing (`sim/claims.py`)
- **Grammar first:** a regex/PEG for patterns like `V(R2)=4V`, `voltage across R2 is 4 V`, `I = 20mA`, `LED is on`, `current through R1 = 0.02 A`, `Vout = 3`.
- **Target resolution:** map "R2", "LED", "Vout" (= the node labelled "out" on the sketch, or ask the student) to component or net IDs.
- **LLM fallback:** only if the grammar fails, with a strict schema `{target, quantity, value, unit}`. The result is shown back to the student for confirmation in the UI ("You said: voltage across R2 = 4 V ✔").

## 6. Configuration (`config/thresholds.yaml` excerpt)
```yaml
led_ion_mA: 1.0
led_imax_mA: 30
short_current_A: 1.0
claim_rel_tol: 0.05
claim_abs_tol_V: 0.1
claim_abs_tol_mA: 1.0
spice_timeout_s: 5
```

## 7. Tests (`tests/sim/`)
- **Golden decks:** about 30 canonical circuits (voltage divider, LED + resistor, reversed LED, shorted battery, parallel lamps, series opposing batteries, open switch) with expected violations.
- **Property tests (hypothesis):** random resistor networks, MNA ≡ ngspice; flipping a diode twice is the identity; scaling all R by k scales currents by 1/k.
- **Check isolation tests:** each check has positive and negative examples, and no check fires on the "known-good" golden set.

## 8. Adding a new check
Use the `/add-check` slash command. It scaffolds the YAML entry, the Python function, positive/negative tests, the template message, and a skill mapping. A check is not "done" until its false-positive rate on the dev split is reported.
