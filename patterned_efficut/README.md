# Efficut Prototype

Streamlit prototype for collecting cutting requirements by mass and available roll inventory.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

`planner.py` parses and validates input rows, then uses the selected optimization backend to choose source rolls and slit patterns while satisfying demanded mass.

## Stock Database Lookup

The app can fetch available metal stock from the ERP stock endpoint and load it into the `Available rolls` table. Configure credentials with environment variables before starting Streamlit:

```bash
export STOCK_DB_USER="..."
export STOCK_DB_PASSWORD="..."
streamlit run app.py
```

Alternatively, add Streamlit secrets in `.streamlit/secrets.toml`:

```toml
[stock_db]
username = "..."
password = "..."
```

Use the `Stock database` expander to select `Лента` or `Рулон`, `хк` or `оц`, and a thickness such as `1.50`. By default, each returned stock series is loaded as one available roll with `quantity = 1`. The `Stock preprocessing` option can instead round mass to `0.05 t` or `0.10 t` and merge rows with the same width plus rounded mass. Rounded modes can solve faster, but they slightly change the stock mass used by the planner.

The model treats each source roll as having uniform mass across its width. For example, cutting a 24-wide strip from a 60-wide, 10-ton roll produces `10 * 24 / 60 = 4` tons of that strip.

The default objective is to minimize unused-width waste. If "Count all mass over required demand as total waste" is checked, the objective switches to minimizing:

```text
source mass used - required demand mass
```

## Solver Backends

The app supports four solver backends:

- `CP-SAT (original)`: Google OR-Tools CP-SAT, configured to use 32 search workers.
- `Pattern CP-SAT`: pre-generates legal count-based cutting patterns for each roll type, then chooses pattern quantities with CP-SAT. Pattern generation uses cut-count vectors, so permutations of the same cuts are stored once. By default, all legal non-empty patterns are kept.
- `MILP CPU (SCIP/CBC)`: OR-Tools linear solver using SCIP when available, otherwise CBC.
- `MILP GPU (NVIDIA cuOpt)`: optional GPU-accelerated MILP path using NVIDIA cuOpt.

The GPU backend requires a supported NVIDIA GPU, CUDA/NVIDIA driver stack, and the `cuopt` Python package. NVIDIA's current cuOpt docs list Python support for LP/QP/MILP and show pip packages such as `cuopt-cu12` or `cuopt-cu13` via NVIDIA's package index. Install the matching package for your CUDA version before selecting the GPU backend.

While the solver is running, the app shows elapsed solve time and an interrupt button.
When CP-SAT finds feasible incumbents during a longer run, the latest intermediate plan is refreshed at most every 10 seconds.
When "Find proven optimal solution" is checked, the selected solver runs without a time limit until it proves optimality or is interrupted.
When it is unchecked, the app returns the best feasible plan found within the selected feasible search time limit.
Results include the solver's best objective bound when available, the current objective gap, and a lower bound for the active waste objective to show how much the plan might still improve.
If no demand-satisfying plan exists, the app automatically solves a closest-possible plan that minimizes unmet demand first, then the active waste objective. Closest-possible plans are marked with unmet demand in the result metrics.
The "Adhere to order" checkbox is checked by default. When enabled, meeting demand remains the priority, while excess for each cut width is limited to the overage from the final cut needed to meet that demand.

The "Use wiggle-room" checkbox lets each demand width define separate tolerance percentages. The lower percentage is a hard minimum production bound, so closest-possible fallback is not allowed to go below it. The upper percentage defines the free overproduction threshold; any produced mass above that threshold is counted as waste in the mass-over-required objective. Defaults are 0% under and 20% over.

Pattern waste always uses the unused-width definition.

`OPTIMAL` means the selected solver proved the best solution within the configured search. `FEASIBLE` means it found a valid plan but did not prove optimality before the selected feasible search time limit.

## Upload Format

The app accepts `.csv` and `.xlsx` uploads.

Uploaded files load automatically when selected.

Each input describes two groups of rows:

- Demand rows: cut widths that must be produced, with required mass in tons.
- Roll rows: source roll widths and mass per roll, with optional inventory quantity.

All widths use the same width unit. All masses are tons. The solver assumes each source roll has uniform mass across its width, so a cut receives mass proportional to its width.

For CSV, use one combined table with these columns:

- `type`: use `demand` for required cuts and `roll` for available source rolls.
- `width`: cut width for demand rows, source roll width for roll rows.
- `mass_tons`: required mass for demand rows, mass per roll for roll rows.
- `quantity`: only used for roll rows. Leave blank or write `unlimited` for unlimited rolls, use `0` for unavailable rolls, or enter a positive whole number for limited inventory.

```csv
type,width,mass_tons,quantity
demand,24,8.5,
demand,18,5,
demand,12,6.25,
roll,60,10,2
roll,48,8,
```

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
