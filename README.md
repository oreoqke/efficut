# Efficut Prototype

Streamlit prototype for collecting cutting requirements and available roll widths.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

The optimization step is intentionally stubbed. `planner.py` parses and validates input rows, then returns a fixed example plan so the UI can visualize output.

## Upload Format

The app accepts `.csv` and `.xlsx` uploads.

For CSV, use one combined table:

```csv
type,width,roll_lengths,quantity
demand,24,3,
demand,18,2,
roll,60,,2
roll,48,,
```

`type=demand` rows use `width` and `roll_lengths`. `type=roll` rows use `width` and optional `quantity`; blank quantity means unlimited.

For Excel workbooks, either use the combined format in one sheet or create two sheets:

- `demand`: columns `width`, `roll_lengths`
- `available_rolls`: columns `width`, `quantity`

## Examples

Example CSV files are in `examples/`:

- `basic_case.csv`: small sanity-check input.
- `interesting_case.csv`: mixed constrained and unlimited rolls with widths that create several packing tradeoffs.
- `large_complicated_scenario.csv`: larger stress scenario for future optimizer testing.
