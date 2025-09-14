# figureone

A small helper for building publication-style flowcharts from a pandas DataFrame.

This package exposes a `FigureOne` class that computes inclusion/exclusion step counts and renders a flowchart using Graphviz.

## Features

- Build stepwise inclusion/exclusion flowcharts from boolean columns or custom predicate functions.
- Group related steps into named side-boxes.
- Optionally split final survivors by a `final_col` to create outcome boxes.
- Render to common formats supported by Graphviz (PNG, SVG, PDF, ...).

## Installation

This project depends on Python (pandas) and Graphviz. Install the Python dependencies via your usual environment manager (pip, poetry, conda, etc.). Example using pip:

```bash
pip install pandas graphviz
```

You must also have the system Graphviz binaries installed so the `graphviz` Python package can render graphs. On macOS you can use Homebrew:

```bash
brew install graphviz
```

## Quick example

```python
import pandas as pd
from figureone import FigureOne

df = pd.DataFrame({
    "inc_age": [True, True, False, True],
    "inc_admit": [True, False, True, True],
    "exc_missing": [False, True, False, False],
    "final": ["alive", "died", "alive", "alive"],
})

f = FigureOne(
    df,
    inclusion=["inc_age", "inc_admit"],
    exclusion=["exc_missing"],
    group_ids=[0, 0, 1],  # group the first two inclusion steps together
    group_names={0: "Initial filters", 1: "Post-filter exclusions"},
    final_col="final",
    outname="out/flowchart",
    outformat="png",
)

f.generate()
# produces out/flowchart.png (ensure the out/ directory exists)
```

You can also call the convenience function `figureone(...)` which is equivalent to
instantiating `FigureOne`.

## Constructor parameters (summary)

- `data` (pandas.DataFrame): input table (rows = observations).
- `columns` (list[str], optional): subset of columns to use from `data`.
- `inclusion` (list[str], optional): column names used as inclusion steps.
- `exclusion` (list[str], optional): column names used as exclusion steps.
- `inclusion_criteria` / `exclusion_criteria` (list[callable], optional): functions taking a pandas Series and returning a boolean Series; aligns one-to-one with the corresponding `inclusion`/`exclusion` lists and is evaluated on the column before counting.
- `group_ids` (list[int], optional): an int per step (inclusion+exclusion) to group steps.
- `group_names` (dict, optional): map group_id -> display name used in side-boxes.
- `group_cumulative` (list[bool], optional): whether groups are shown cumulatively (True) or per-step (False).
- `final_col` (str, optional): column used to split final survivors into labeled boxes.
- `final_labels` (dict, optional): mapping of final_col values -> label strings.
- `include_all_true` (bool): if False, steps that do not remove anyone (all True for inclusion or all False for exclusion) are omitted from the chart.
- `ignore_nulls` (bool): if False (default) raise on NA values in retained step columns.
- `title` / `subtitle` (str): chart header text.
- `outname` (str): output path (without extension) passed to graphviz.render().
- `outname_col` (str, optional): when provided, separate charts are rendered for each unique value in this column and written to `f"{outname}_{value}"`.
- `outformat` (str): Graphviz output format (default: `png`).
- `verbose` (bool): show informative errors when inputs are problematic.

## Notes & troubleshooting

- NA values in step columns: by default the class raises a ValueError if any NA values are present in columns that are kept for the chart. Set `ignore_nulls=True` to treat NA as False.
- Missing columns: a clear ValueError is raised if any requested step column is not in the provided DataFrame.
- Graphviz rendering errors: if rendering fails, confirm that the `dot` binary is on your PATH (install Graphviz via Homebrew, apt, choco, etc.) and that the `graphviz` Python package is installed in the same environment.
- Out directory: `FigureOne` does not create parent directories for `outname`; ensure the destination folder exists before calling `generate()`.

## Development notes

- The implementation accepts either boolean columns or custom predicate functions in the `{'inclusion','exclusion'}_criteria` lists to allow flexible step definitions.

## License & author

MIT License, (c) 2025 Finn Fassbender
