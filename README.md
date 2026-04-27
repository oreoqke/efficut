# Efficut Prototype

Streamlit prototype for collecting cutting requirements by mass and available roll inventory.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

`planner.py` parses and validates input rows, then uses Google OR-Tools CP-SAT to choose source rolls and slit patterns that minimize source-roll mass used while satisfying demanded mass.

The model treats each source roll as having uniform mass across its width. For example, cutting a 24-wide strip from a 60-wide, 10-ton roll produces `10 * 24 / 60 = 4` tons of that strip.

The primary objective is to minimize unused-width waste.

The CP-SAT solver is configured to use 32 search workers.

While the solver is running, the app shows elapsed solve time and an interrupt button.
When OR-Tools finds feasible incumbents during a longer run, the latest intermediate plan is refreshed at most every 10 seconds.
When "Find proven optimal solution" is checked, the solver runs without a time limit until it proves optimality or is interrupted.
When it is unchecked, the app returns the best feasible plan found within the selected feasible search time limit.
Results include OR-Tools' best objective bound, the current objective gap, and a lower bound for unused-width waste to show how much the plan might still improve.
If no demand-satisfying plan exists, the app automatically solves a closest-possible plan that minimizes unmet demand first, then unused-width waste. Closest-possible plans are marked with unmet demand in the result metrics.
The "Adhere to order" checkbox is checked by default. When enabled, meeting demand remains the priority, while excess for each cut width is limited to the overage from the final cut needed to meet that demand.

By default, reported waste is unused-width waste only. Extra mass produced for a demanded width is not counted as waste in this view.

The app also has a checkbox to report total waste as all mass over required demand:

```text
source mass used - required demand mass
```

Pattern waste always uses the unused-width definition.

`OPTIMAL` means OR-Tools proved the best solution within the configured search. `FEASIBLE` means it found a valid plan but did not prove optimality before the selected feasible search time limit.

## Upload Format

The app accepts `.csv` and `.xlsx` uploads.

Uploaded files load automatically when selected.

For CSV, use one combined table:

```csv
type,width,mass_tons,quantity
demand,24,8.5,
demand,18,5,
roll,60,10,2
roll,48,8,
```

`type=demand` rows use `width` and `mass_tons`. `type=roll` rows use `width`, `mass_tons`, and optional `quantity`; blank quantity means unlimited rolls of that width and mass, and `quantity=0` means that roll is unavailable.

For Excel workbooks, either use the combined format in one sheet or create two sheets:

- `demand`: columns `width`, `mass_tons`
- `available_rolls`: columns `width`, `mass_tons`, `quantity`

## Examples

Example CSV files are in `examples/`:

- `basic_case.csv`: small sanity-check input.
- `intermediate_complexity_case.csv`: mid-sized case with several compatible roll widths and constrained inventory.
- `interesting_case.csv`: mixed constrained and unlimited rolls with widths that create several packing tradeoffs.
- `large_complicated_scenario.csv`: larger stress scenario for future optimizer testing.
- `very_large_complicated_case.csv`: very large stress case with many narrow demands, mixed roll widths, and constrained inventory.
