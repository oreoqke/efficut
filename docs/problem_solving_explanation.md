# How Efficut Solves the Cutting Problem

Efficut solves a one-dimensional roll-cutting optimization problem. The user provides:

- Required cut widths and required mass for each width.
- Available source rolls with width, mass per roll, and optional quantity.
- Solver options such as objective type, order adherence, wiggle-room, and edge trimming.

The solver returns a cutting plan: which source rolls to use, how many strips of each demand width to cut from each roll, how much demand is produced, and how much waste remains.

## Core Assumption

Each source roll is treated as having uniform mass across its width.

For a source roll with:

- Width `W`
- Mass `M`
- Cut width `w`

the mass produced by one cut is:

```text
M * w / W
```

Example: cutting a `24`-wide strip from a `60`-wide, `10`-ton roll produces:

```text
10 * 24 / 60 = 4 tons
```

This proportional-mass assumption is used everywhere in the optimization.

## Edge Trim

If edge trimming is enabled, the user enters the trim width per side.

Because trimming happens on both sides, usable roll width is:

```text
usable_width = source_width - 2 * edge_trim_width_per_side
```

The solver only allows cuts to fit inside `usable_width`.

The trimmed edges still count as waste because the full source roll mass is consumed when the roll is used.

Example:

```text
source_width = 100
edge_trim_width_per_side = 10
usable_width = 100 - 2 * 10 = 80
```

Two `45`-wide cuts cannot fit, because `45 + 45 = 90`, which is greater than the usable width of `80`.

## Decision Variables

The optimization chooses:

- Which source roll slots are used.
- How many cuts of each required width are placed on each used roll.
- How much demand remains unmet if no fully satisfying plan exists.

For each candidate roll slot, the solver creates integer variables like:

```text
cuts_for_roll_slot_and_demand_width
```

These variables represent how many strips of a given demand width are cut from that source roll.

## Width Constraint

For every used source roll, the sum of cut widths must fit inside the usable width:

```text
sum(cut_width * cut_count) <= usable_width
```

If the roll is not used, no cuts can be placed on it.

This is the main physical cutting constraint.

## Mass Constraint

For each demanded width, the solver calculates total produced mass:

```text
sum(mass_per_cut * cut_count)
```

By default, produced mass must be at least the required mass:

```text
produced_mass >= required_mass
```

When wiggle-room is enabled, the hard lower bound can be reduced:

```text
produced_mass >= required_mass * (1 - lower_percent / 100)
```

## Order Adherence

When `Adhere to order` is enabled, the solver limits overproduction for each width.

The idea is practical: because cuts are indivisible, the solver may need one final cut that slightly exceeds the required mass. That final-cut overage is allowed, but avoidable large overproduction is restricted.

Conceptually:

```text
produced_mass <= free_upper_mass + largest_selected_cut_mass - small_epsilon
```

Without this, the solver might overproduce one width heavily if doing so reduces geometric waste.

## Wiggle-Room

Wiggle-room lets each demand width define:

- A lower percentage: how much underproduction is allowed.
- An upper percentage: how much overproduction is free before it counts as waste.

The lower bound is hard:

```text
minimum_mass = required_mass * (1 - lower_percent / 100)
```

The upper bound defines free overproduction:

```text
free_upper_mass = required_mass * (1 + upper_percent / 100)
```

Mass produced above `free_upper_mass` is counted as waste in the wiggle-room objective.

## Waste Definitions

The app supports multiple waste objectives.

### Unused-Width Waste

This is the default objective.

For each used roll:

```text
unused_width = source_width - sum(cut_widths)
unused_width_waste_mass = source_mass * unused_width / source_width
```

This includes edge trim because trim reduces the width available for cuts but the full roll is consumed.

### Mass Over Required

This objective counts source mass used beyond required demand mass:

```text
source_mass_used - required_mass
```

In implementation, this is represented through unused-width waste plus overproduction above the allowed demand threshold.

### Wiggle-Room Loss

When wiggle-room is enabled, the solver uses wiggle-room loss:

```text
unused_width_waste + mass_above_free_upper_bounds
```

This rewards plans that stay within the allowed overproduction band.

## Fallback for Impossible Orders

If no plan can satisfy all required demand, Efficut automatically solves a closest-possible version.

In that fallback model, unmet demand variables are allowed:

```text
produced_mass + unmet_mass >= required_mass
```

The solver prioritizes minimizing unmet demand before minimizing the selected waste objective.

This produces a useful partial plan instead of failing with no output.

## Solver Backends

The same mathematical problem can be solved by different backends:

- `CP-SAT`: Google OR-Tools CP-SAT.
- `MILP CPU`: OR-Tools linear solver using SCIP or CBC.
- `MILP GPU`: NVIDIA cuOpt through an exported MILP model.

The backends use the same inputs and constraints. CP-SAT also supports intermediate feasible solution reporting during long runs.

## CP-SAT Setup Using a Real-Order Scenario

This section describes how the CP-SAT model is built for a concrete saved-job case like:

```text
saved_jobs/3f91ab7f93674d0ebd9c633ae0296db6.json
```

That job contains:

- `16` demand rows.
- `44` available coil rows.
- Each coil has quantity `1`.
- Solver backend `cp_sat`.
- Objective `unused_width`.
- Wiggle-room enabled.
- Edge trim width per side `5`.
- Proven optimal search enabled.

The total required demand mass is `236.225` tons. The total available source mass is `442.91` tons.

### Step 1: Parse Inputs

The app passes rows like this into `compute_plan`:

```python
demand_rows = [
    {"width": 117.0, "mass_tons": 16.36},
    {"width": 176.0, "mass_tons": 6.44},
    {"width": 226.0, "mass_tons": 23.9},
    ...
]

available_rows = [
    {"width": 1250.0, "mass_tons": 6.95, "quantity": 1},
    {"width": 1250.0, "mass_tons": 8.18, "quantity": 1},
    {"width": 1250.0, "mass_tons": 9.72, "quantity": 1},
    ...
]
```

`planner.py` converts these dictionaries into typed objects:

```text
DemandItem(width, mass_tons)
AvailableRoll(width, mass_tons, quantity)
```

Demand rows with the same width are merged. Available rolls with the same width, mass, and quantity behavior are also merged where possible.

### Step 2: Compute Usable Width

The job uses edge trim `5` per side.

For a `1250`-wide coil:

```text
usable_width = 1250 - 2 * 5 = 1240
```

The full roll is still consumed, but CP-SAT may only place cuts inside `1240` width.

For the available coil widths in this job:

```text
1250 -> 1240 usable
1375 -> 1365 usable
1430 -> 1420 usable
1450 -> 1440 usable
1470 -> 1460 usable
1500 -> 1490 usable
```

### Step 3: Scale Numbers to Integers

CP-SAT works best with integer coefficients. The model scales decimals into integers:

```text
width_scale = 1000
mass_scale = 1000
density_scale = 1,000,000
```

Examples:

```text
117 width      -> 117000
16.36 tons    -> 16360
1240 usable width -> 1240000
```

This avoids floating-point precision issues inside the solver.

### Step 4: Compute Mass Per Cut

For every compatible coil and demand width, the model computes how much mass one cut produces.

Example: first coil is `1250` wide and `6.95` tons.

For demand width `117`:

```text
mass_per_cut = 6.95 * 117 / 1250 = 0.65052 tons
```

For demand width `176`:

```text
mass_per_cut = 6.95 * 176 / 1250 = 0.97856 tons
```

For demand width `226`:

```text
mass_per_cut = 6.95 * 226 / 1250 = 1.25656 tons
```

These values are scaled by `1000` before being passed to CP-SAT:

```text
0.65052 tons -> about 651 scaled mass units
0.97856 tons -> about 979 scaled mass units
1.25656 tons -> about 1257 scaled mass units
```

### Step 5: Create Roll Slots

Because each coil has quantity `1`, each available coil becomes one possible roll slot.

With `44` coil rows and quantity `1`, CP-SAT gets `44` roll slots.

For each roll slot, the model creates:

```text
used_r{roll_index}_s{slot_index}
```

This is a Boolean variable:

```text
0 = do not use this coil
1 = use this coil
```

For this case, a quantity-1 coil has one slot, so the first coil has:

```text
used_r0_s0
```

### Step 6: Create Cut Count Variables

For each compatible roll slot and demand width, CP-SAT gets an integer variable:

```text
cuts_r{roll_index}_s{slot_index}_d{demand_index}
```

This variable means:

```text
how many cuts of demand width d are placed on this roll slot
```

Example for the first `1250`-wide, `6.95`-ton coil with `5` trim per side:

```text
usable_width = 1240
```

Maximum cuts for some demand widths:

```text
117 width: floor(1240 / 117) = 10
176 width: floor(1240 / 176) = 7
226 width: floor(1240 / 226) = 5
276 width: floor(1240 / 276) = 4
283 width: floor(1240 / 283) = 4
```

So CP-SAT creates bounded integer variables like:

```text
cuts_r0_s0_d0 in [0, 10]
cuts_r0_s0_d1 in [0, 7]
cuts_r0_s0_d2 in [0, 5]
```

The upper bound is physical: more cuts would not fit.

### Step 7: Add Width-Fit Constraints

For each roll slot, CP-SAT adds:

```text
sum(cut_width * cut_count) <= usable_roll_width * used
```

For the first coil, conceptually:

```text
117 * cuts_r0_s0_d0
+ 176 * cuts_r0_s0_d1
+ 226 * cuts_r0_s0_d2
+ ...
<= 1240 * used_r0_s0
```

If `used_r0_s0 = 0`, the right side is `0`, so all cut counts must be `0`.

If `used_r0_s0 = 1`, cuts may use up to `1240` width.

This is how CP-SAT receives the cutting-layout rule.

### Step 8: Add Demand-Mass Constraints

For each demand width, CP-SAT sums production from all roll slots.

For demand width `117`, the produced mass is:

```text
sum(mass_per_117_cut_on_roll_i * cuts_on_roll_i_for_117)
```

The job has wiggle-room enabled. That means each demand width has a hard lower bound. With default lower wiggle-room `0%`, the lower bound is the full required mass:

```text
produced_117_mass >= 16.36 tons
```

In scaled CP-SAT units:

```text
produced_117_mass >= 16360
```

The same is done for each of the 16 demand widths.

### Step 9: Add Wiggle-Room Upper Logic

With wiggle-room enabled, the model also knows the free upper mass for each demand width.

Using the default upper wiggle-room of `20%`, demand width `117` has:

```text
free_upper_mass = 16.36 * 1.20 = 19.632 tons
```

Mass above `19.632` tons is not free. It becomes part of the objective loss.

This does not mean CP-SAT is forbidden from producing more. It means producing more becomes expensive in the objective.

### Step 10: Build the Objective

The selected objective in the job is `unused_width`, but wiggle-room is enabled. In that case the effective solver objective becomes:

```text
wiggle_room_loss = unused_width_waste + mass_above_free_upper_bounds
```

For every used roll slot, unused-width waste is:

```text
source_mass * unused_width / source_width
```

The source width is the full roll width, not the trimmed usable width.

For the first coil:

```text
source_width = 1250
source_mass = 6.95
usable_width = 1240
```

If CP-SAT places cuts totaling `1200` width, unused width is:

```text
1250 - 1200 = 50
```

The waste mass is:

```text
6.95 * 50 / 1250 = 0.278 tons
```

That `50` includes the two trimmed edges plus any remaining internal unused width.

### Step 11: Solve

The model is passed to OR-Tools CP-SAT:

```python
solver = cp_model.CpSolver()
status = solver.Solve(model, solution_callback)
```

If proven optimal search is enabled, no time limit is applied. Otherwise, the configured feasible time limit is passed to CP-SAT.

The app also sets CP-SAT search workers:

```text
num_search_workers = 32
```

For long CP-SAT runs, the app can publish intermediate feasible solutions through a callback. Each intermediate solution is converted into a normal cutting plan and saved into history.

### Step 12: Decode the CP-SAT Result

After solving, the app reads each variable value:

```text
used_r0_s0 = 1
cuts_r0_s0_d0 = 2
cuts_r0_s0_d1 = 0
cuts_r0_s0_d2 = 3
...
```

It converts those raw values into roll patterns:

```text
source roll: 1250 width / 6.95 tons
cuts:
  2 cuts of width 117
  3 cuts of width 226
waste:
  source_width - used_cut_width
```

Identical patterns are grouped, then the app calculates:

- Total source mass used.
- Total demand produced.
- Unmet demand, if any.
- Unused-width waste.
- Mass above wiggle-room upper bounds.
- Objective value and solver bound.
- Improvement trajectory across intermediate solutions.

## Intermediate Results

During CP-SAT runs, the solver can publish feasible intermediate plans.

The app records those versions into plan history. Each version includes:

- Solver status.
- Objective value.
- Waste metrics.
- Production summary.
- Roll patterns.
- Elapsed solve time.

The improvement graph plots objective waste over elapsed time, showing how the solver improves the plan as search continues.

## Saved Jobs

When a run starts, the app writes a saved-job JSON file under:

```text
saved_jobs/
```

The file stores:

- Input rows.
- Solver options.
- Edge trim value.
- Intermediate solver versions.
- Final result or error.

The app exposes a link like:

```text
?job=<job_id>
```

Opening that link reloads the saved inputs and re-renders the saved solver history, final plan, and improvement graph.

Saved job links work on the same server where the corresponding JSON file exists.

## Result Construction

After solving, Efficut converts raw solver variables into human-readable roll patterns.

For each used source roll, it records:

- Source roll width.
- Source roll mass.
- Number of source rolls using the same pattern.
- Cut widths and cut masses.
- Waste width.
- Waste mass.
- Waste percentage.

Identical roll patterns are grouped together to make the plan easier to read.

## Summary

At a high level, Efficut does this:

1. Parse demand and available-roll inputs.
2. Convert widths and masses into scaled integer values for solver stability.
3. Generate possible roll slots and cut-count variables.
4. Constrain cuts to fit inside usable roll width after two-sided edge trim.
5. Constrain produced mass to satisfy demand or wiggle-room bounds.
6. Minimize the selected waste objective.
7. Fall back to a closest-possible plan if full demand cannot be met.
8. Convert solver output into roll patterns, metrics, downloads, history, and saved-job links.
