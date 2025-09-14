"""Top-level package for figureone."""

__author__ = """Finn Fassbender"""
__email__ = "finn.fassbender@charite.de"
__version__ = "0.1.0"

from typing import Any, Dict, List, Optional

import pandas as pd
from graphviz import Digraph


class FigureOne:
    """
    Create an instance of the figureone flowchart.

    Parameters
    ----------
    data : pandas DataFrame
        The dataset to be used. Rows are observations, columns are variables.
    columns : list, optional
        List of columns in the dataset to be included. Setting the argument to
        None will include all columns by default.
    inclusion : list, optional
        List of inclusion criteria to be applied to the dataset. Each entry
        should correspond to a column name in the dataset. Setting the argument
        to None will include all rows by default.
        If inclusion_criteria is None, this expects boolean columns in the
        dataset indicating whether each row meets the inclusion criterion, being
        included if True.
    exclusion : list, optional
        List of exclusion criteria to be applied to the dataset. Each entry
        should correspond to a column name in the dataset. Setting the argument
        to None will include all rows by default.
        If exclusion_criteria is None, this expects boolean columns in the
        dataset indicating whether each row meets the exclusion criterion, being
        excluded if True (included if False).
    inclusion_criteria : list of functions, optional
        List of functions that define the inclusion criteria. Each function
        should take a pandas Series (a column of the dataset) as input and
        return a boolean Series indicating whether each row meets the criterion.
        The length of this list should match the length of the `inclusion` list.
    exclusion_criteria : list of functions, optional
        List of functions that define the exclusion criteria. Each function
        should take a pandas Series (a column of the dataset) as input and
        return a boolean Series indicating whether each row meets the criterion.
        The length of this list should match the length of the `exclusion` list.
    group_ids : list, optional
        List of group IDs for grouping inclusion/exclusion criteria. Entries
        with the same group ID will be grouped together in the flowchart.
        Group IDs must be integers starting from 0. The length of this list
        should match the length of `inclusion` + `exclusion`. Setting the
        argument to None will treat each criterion independently.
    group_names : dict, optional
        A dict mapping group_id -> human-readable name. Keys should include
        all group ids that appear (or will appear after filtering). If None,
        default names will be assigned (e.g., "Step 1", "Step 2", etc.).
    group_cumulative : list, optional
        List of booleans indicating whether the inclusion/exclusion critera in
        each group is cumulative. If True, the criterion is applied to the
        dataset after all previous criteria have been applied. If False, the
        criterion is applied to the dataset at this step. The length of this
        list should match the length of `group_ids`. If None, all criteria are
        treated as cumulative by default.
        This argument is only relevant if `group_ids` is provided and the
        respective group contains more than one criterion.
    final_col : str, optional
        Column name in the dataset representing a final differentiation (e.g.,
        outcome). If None, no final differentiation is applied.
    final_labels : dict, optional
        A dict mapping each unique value in `final_col` to a human-readable
        label. All values present in the data's `final_col` must be present as
        keys in this dict. If None, labels will default to the string form of
        each unique value.
    include_all_true : bool, optional
        If False, columns with all True values in inclusion and and all False
        values in exclusion will be ignored (not shown in the flowchart).
        Default is True (include all specified criteria).
    ignore_nulls : bool, optional
        If True, ignore NA values in inclusion/exclusion columns after applying
        include_all_true filtering (i.e., do not raise; NA are treated as False).
        If False, raise a ValueError when NA are present in any retained step
        column. Default is False.
    title : str, optional
        Title of the flowchart. Default is "Flowchart".
    subtitle : str, optional
        Subtitle of the flowchart. Default is "" (no subtitle).
    outname : str, optional
        Output filename (path without extension) passed to graphviz.render().
        Default is "figureone".
    outname_col : str, optional
        Column name in the dataset to be used for naming the output file(s).
        If specifed, separate flowcharts will be generated for each unique
        value in this column, appending the value to the outname. If None, a
        single flowchart will be generated. Default is None.
        outformat : str, optional
        Output format accepted by graphviz (e.g., 'svg', 'png'). Default is 'png'.
    verbose : bool, optional
        If True (default) raise informative ValueErrors for problematic
        inputs such as NA values in inclusion/exclusion columns. Set to
        False to silence these errors and treat NA as False.

    Examples
    --------
    >>> import pandas as pd
    >>> from figureone import FigureOne

    >>> df = pd.DataFrame({
    ...     "inc1": [True, False, True],
    ...     "exc1": [False, True, False],
    ...     "final": ["A", "B", "A"],
    ... })

    >>> figure1 = FigureOne(df, inclusion=["inc1"], exclusion=["exc1"], final_col="final", outname="out/flowchart")
    >>> figure1.generate()
    """

    def __init__(
        self,
        data: pd.DataFrame,
        columns: Optional[list[str]] = None,
        inclusion: Optional[list[str]] = None,
        exclusion: Optional[list[str]] = None,
        inclusion_criteria: Optional[list] = None,
        exclusion_criteria: Optional[list] = None,
        group_ids: Optional[list[int]] = None,
        group_names: Optional[dict] = None,
        group_cumulative: Optional[list[bool]] = None,
        final_col: Optional[str] = None,
        final_labels: Optional[dict] = None,
        include_all_true: bool = True,
        ignore_nulls: bool = False,
        title: str = "Flowchart",
        subtitle: str = "",
        outname: str = "figureone",
        outname_col: Optional[str] = None,
        outformat: str = "png",
        verbose: bool = True,
    ) -> None:
        # ------------------------------------------------------------------
        # Store base data and options
        # ------------------------------------------------------------------
        self.data = data if columns is None else data[columns].copy()
        self.title = title
        self.subtitle = subtitle
        self.outname = outname
        self.outname_col = outname_col
        self.outformat = outformat
        self.include_all_true = bool(include_all_true)
        self.ignore_nulls = bool(ignore_nulls)
        self.verbose = bool(verbose)
        self.final_col = final_col
        self.final_labels = final_labels

        # Original step definitions for runtime preparation
        self.inclusion = inclusion or []
        self.exclusion = exclusion or []
        self.inclusion_criteria = inclusion_criteria
        self.exclusion_criteria = exclusion_criteria

        # ------------------------------------------------------------------
        # Validate and store original group ids aligned to steps
        # ------------------------------------------------------------------
        steps = len(self.inclusion) + len(self.exclusion)
        if group_ids is not None and len(group_ids) != steps:
            raise ValueError("group_ids must have one entry per step (len(inclusion)+len(exclusion))") # fmt: skip
        self.group_ids = group_ids or list(range(steps))

        # Validate group-related inputs and store
        if group_names is not None:
            if not isinstance(group_names, dict):
                raise ValueError("group_names must be a dict mapping group_id -> name") # fmt: skip
            missing = [g for g in set(group_ids) if g not in group_names]
            if missing:
                raise ValueError(f"group_names dict missing entries for group ids: {missing}") # fmt: skip
        if group_cumulative is not None:
            if len(group_cumulative) != len(set(group_ids)):
                raise ValueError("group_cumulative length must equal number of unique group ids (first-seen order)") # fmt: skip
        self.group_names = group_names
        self.group_cumulative = group_cumulative

        # final_labels must be a dict when provided
        if self.final_labels is not None:
            if not isinstance(self.final_labels, dict):
                raise ValueError("final_labels must be a dict mapping value->label") # fmt: skip

        # Basic column existence check on base data
        missing = [
            c
            for c in (self.inclusion + self.exclusion)
            if c not in self.data.columns
        ]
        if missing:
            raise ValueError(f"Columns not found in data: {missing}")

    def _prepare_runtime_config(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Compute step filtering + grouping for a specific dataframe subset.

        Note: This function does not mutate instance state; it returns a
        configuration dict aligned to the filtered steps for this df.
        """

        # Helper to coerce to boolean while treating NA as False
        def _bool(col: str) -> pd.Series:
            return df[col].fillna(False).astype(bool)

        # ------------------------------------------------------------------
        # Decide which steps to keep (per original index) without mutating self
        # ------------------------------------------------------------------
        if not self.include_all_true:
            keep_incl = [not _bool(col).all() for col in self.inclusion]
            keep_excl = [_bool(col).any() for col in self.exclusion]
        else:
            keep_incl = [True] * len(self.inclusion)
            keep_excl = [True] * len(self.exclusion)

        # Build filtered step lists and aligned criteria
        incl = [c for i, c in enumerate(self.inclusion) if keep_incl[i]]
        excl = [c for j, c in enumerate(self.exclusion) if keep_excl[j]]
        if self.inclusion_criteria is not None:
            incl_crit_used = [
                fn
                for i, fn in enumerate(self.inclusion_criteria)
                if keep_incl[i]
            ]
        else:
            incl_crit_used = None
        if self.exclusion_criteria is not None:
            excl_crit_used = [
                fn
                for j, fn in enumerate(self.exclusion_criteria)
                if keep_excl[j]
            ]
        else:
            excl_crit_used = None

        step_labels = incl + excl
        step_types = ["inclusion"] * len(incl) + (["exclusion"] * len(excl))

        # Verify columns exist for this df
        missing = [c for c in step_labels if c not in df.columns]
        if missing:
            raise ValueError(f"Columns not found in data: {missing}")

        # NA checks if not ignored
        if not self.ignore_nulls:
            na_cols = [c for c in step_labels if df[c].isna().any()]
            if na_cols:
                counts = {c: int(df[c].isna().sum()) for c in na_cols}
                raise ValueError(
                    f"NA values detected in step columns {na_cols} with counts {counts}. "
                    "Set ignore_nulls=True to proceed (NA treated as False)."
                )

        if len(step_labels) == 0:
            return {
                "step_labels": [],
                "step_types": [],
                "n_inclusion": 0,
                "inclusion_criteria": None,
                "exclusion_criteria": None,
                "group_order": [],
                "gid_to_indices": {},
                "gid_to_name": {},
                "gid_to_cumu": {},
            }

        # ------------------------------------------------------------------
        # Trim group ids to kept steps
        # ------------------------------------------------------------------
        kept_incl_idxs = [
            idx for idx in range(len(self.inclusion)) if keep_incl[idx]
        ]
        kept_excl_idxs = [
            len(self.inclusion) + idx
            for idx in range(len(self.exclusion))
            if keep_excl[idx]
        ]
        kept_indices = kept_incl_idxs + kept_excl_idxs
        base_gids = self.group_ids or list(
            range(len(self.inclusion + self.exclusion))
        )
        trimmed_gids = [base_gids[i] for i in kept_indices]

        group_order: List[int] = []
        gid_to_indices: Dict[int, List[int]] = {}
        for i, gid in enumerate(trimmed_gids):
            if gid not in group_order:
                group_order.append(gid)
            gid_to_indices.setdefault(gid, []).append(i)

        # Group display names
        if self.group_names is None:
            ordered_names = [f"Step {i+1}" for i in range(len(group_order))]
            gid_to_name = {
                gid: nm for gid, nm in zip(group_order, ordered_names)
            }
        else:
            gid_to_name = {
                gid: str(self.group_names[gid]) for gid in group_order
            }

        # Cumulative flags (whether side boxes show cumulative or per-step)
        if self.group_cumulative is None:
            cumulative = [True] * len(group_order)
        else:
            cumulative = list(self.group_cumulative)[: len(group_order)]
        gid_to_cumu = {
            gid: is_cumu for gid, is_cumu in zip(group_order, cumulative)
        }

        return {
            "step_labels": step_labels,
            "step_types": step_types,
            "n_inclusion": len(incl),
            "inclusion_criteria": incl_crit_used,
            "exclusion_criteria": excl_crit_used,
            "group_order": group_order,
            "gid_to_indices": gid_to_indices,
            "gid_to_name": gid_to_name,
            "gid_to_cumu": gid_to_cumu,
        }

    def _create_inclusion_exclusion_dict(
        self, data: Optional[pd.DataFrame] = None
    ) -> Dict[str, Any]:
        """
        Create the core computed structures for building the flowchart from self.data.

        Returns a dict with keys:
        - start_count: int, count before any steps
        - removed_per_step: list[int], removal counts per step
        - survivors_mask: pd.Series[bool], mask of rows surviving all steps
        - group_order: list[int], unique group ids in first-seen order
        - group_counts_after: list[int], counts after each group's last step (same order)
        - gid_to_indices: dict[int, list[int]] mapping group id to its step indices
        - step_labels: list[str], labels per step in order
        """
        df = self.data if data is None else data
        cfg = self._prepare_runtime_config(df)
        n = len(df)
        start_count = int(n)

        # --------------------------------------------------------------
        # Precompute per-step condition series once
        # --------------------------------------------------------------
        total_steps = len(cfg["step_labels"])
        n_incl = cfg["n_inclusion"]
        conds: List[pd.Series] = []
        for i in range(total_steps):
            s = df[cfg["step_labels"][i]]
            if i < n_incl:
                c = (
                    cfg["inclusion_criteria"][i](s)
                    if cfg["inclusion_criteria"] is not None
                    else s
                )
            else:
                ex_idx = i - n_incl
                c = (
                    cfg["exclusion_criteria"][ex_idx](s)
                    if cfg["exclusion_criteria"] is not None
                    else s
                )
            conds.append(c.fillna(False).astype(bool))

        # --------------------------------------------------------------
        # Single pass to compute removed counts and survivors after each step
        # --------------------------------------------------------------
        removed_per_step: List[int] = []
        survivors_after_step: List[int] = []
        keep_mask = pd.Series([True] * n, index=df.index)
        for i in range(total_steps):
            before = int(keep_mask.sum())
            if cfg["step_types"][i] == "inclusion":
                keep_mask = keep_mask & conds[i]
            else:
                keep_mask = keep_mask & (~conds[i])
            after = int(keep_mask.sum())
            removed_per_step.append(before - after)
            survivors_after_step.append(after)

        # Count after each group's last step by indexing survivors_after_step
        group_counts_after: List[int] = []
        for gid in cfg["group_order"]:
            last_idx = max(cfg["gid_to_indices"][gid])
            group_counts_after.append(survivors_after_step[last_idx])

        return {
            "start_count": start_count,
            "removed_per_step": removed_per_step,
            "survivors_mask": keep_mask,
            "group_order": cfg["group_order"],
            "group_counts_after": group_counts_after,
            "gid_to_indices": cfg["gid_to_indices"],
            "gid_to_name": cfg["gid_to_name"],
            "gid_to_cumu": cfg["gid_to_cumu"],
            "step_labels": cfg["step_labels"],
        }

    def _create_dot(self, data: Optional[pd.DataFrame] = None) -> Digraph:
        """Create a graphviz Digraph object representing the flowchart."""
        comp = self._create_inclusion_exclusion_dict(data=data)
        df_current = self.data if data is None else data

        # Build a Graphviz Digraph at high DPI for crisp output
        dot = Digraph(format=self.outformat)
        dot.attr(rankdir="TB", fontsize="10")
        dot.attr(dpi="300")

        # Title + subtitle at top
        graph_label = (
            self.title
            if self.subtitle == ""
            else f"{self.title}\n{self.subtitle}"
        )
        dot.attr(label=graph_label, labelloc="t", labeljust="c")

        # Vertical boxes (counts only): start + after each group
        incl_counts = [comp["start_count"]] + list(comp["group_counts_after"])
        incl_names: List[str] = []
        for i, cnt in enumerate(incl_counts):
            name = f"I{i}"
            dot.node(name, f"{cnt} patients", shape="box")
            incl_names.append(name)

        # Create split points (one per group transition)
        split_names = [f"S{i}" for i in range(len(incl_counts) - 1)]
        for s in split_names:
            dot.node(s, label="", shape="point", width="0.01", style="invis")

        # Chain I -> S -> next I
        for i in range(len(incl_names) - 1):
            s = split_names[i]
            dot.edge(incl_names[i], s, arrowhead="none")
            dot.edge(s, incl_names[i + 1])

        # Side boxes: per group
        removed = comp["removed_per_step"]
        step_labels = comp["step_labels"]
        for i, gid in enumerate(comp["group_order"]):
            s = split_names[i] if i < len(split_names) else split_names[-1]
            indices = comp["gid_to_indices"][gid]
            group_name = comp.get("gid_to_name", {}).get(gid, f"Step {i+1}")
            is_cumu = comp.get("gid_to_cumu", {}).get(gid, True)

            if is_cumu:
                total_removed = sum(removed[idx] for idx in indices)
                bullets = "\\l• ".join(step_labels[idx] for idx in indices)
                bullets = ("• " + bullets + "\\l") if bullets else ""
                label = f"{group_name}\\l{bullets}(n={total_removed})\\r"
            else:
                bullets = ""
                for idx in indices:
                    bullets += f"• {step_labels[idx]}\\l(n={removed[idx]})\\r"
                label = f"{group_name}\\l{bullets}"

            x_name = f"X_{i}"
            dot.node(x_name, label, shape="box")
            with dot.subgraph() as r:
                r.attr(rank="same")
                r.node(s)
                r.node(x_name)
            dot.edge(s, x_name, arrowhead="none")

        if self.final_col is not None and self.final_col in df_current.columns:
            # Optionally render final branching boxes (e.g., outcome levels)
            survivors = df_current[comp["survivors_mask"]]
            if self.ignore_nulls:
                values = pd.unique(survivors[self.final_col].dropna())
            else:
                values = pd.unique(survivors[self.final_col])
            if self.final_labels is not None:
                if not isinstance(self.final_labels, dict):
                    raise ValueError("final_labels must be a dict mapping value->label") # fmt: skip
                missing = [v for v in values if v not in self.final_labels]
                if missing:
                    raise ValueError(f"final_labels missing entries for final values: {missing}") # fmt: skip
                label_map = {val: str(self.final_labels[val]) for val in values}
            else:
                label_map = {val: str(val) for val in values}

            last_i = incl_names[-1]

            # Create an invisible split node below the last vertical box, and put all final boxes
            # on the same rank as that split node so they appear below last_i.
            split_node = "F_SPLIT"
            dot.node(
                split_node,
                label="",
                shape="point",
                width="0.01",
                style="invis",
            )
            dot.edge(last_i, split_node, arrowhead="none")

            with dot.subgraph() as r:
                r.node(split_node)
                for j, val in enumerate(values):
                    cnt = int((survivors[self.final_col] == val).sum())
                    node = f"F{j}"
                    dot.node(
                        node,
                        f"{self.final_col} = {label_map[val]}\\n{cnt} patients",
                        shape="box",
                    )
                    r.node(node)
                    dot.edge(split_node, node)

        return dot

    def render(self, dot: Digraph, outname: str) -> str:
        """Render the given Digraph to the specified path (without extension)."""
        return dot.render(outname)

    def generate(self) -> None:
        """
        Build and render the flowchart(s).

        - If outname_col is None: build from full data and render to self.outname.
          Returns the output path string.
        - If outname_col is set: for each unique value v in that column, build using
          the subset where col == v and render to f"{self.outname}_{v}".
        """
        dot = self._create_dot()
        self.render(dot, self.outname)

        if self.outname_col is None:
            return
        if self.outname_col not in self.data.columns:
            raise ValueError(
                f"outname_col '{self.outname_col}' not found in data columns"
            )

        values = pd.unique(self.data[self.outname_col].dropna())
        for v in values:
            sub_df = self.data[self.data[self.outname_col] == v]
            dot = self._create_dot(data=sub_df)
            self.render(dot, f"{self.outname}_{v}")
        return


def docstring(obj):
    """Decorator: copy obj.__doc__ onto the decorated function."""

    def decorator(fn):
        fn.__doc__ = getattr(obj, "__doc__", None)
        return fn

    return decorator


# Allow FigureOne to be called as a function.
@docstring(FigureOne)
def figureone(*args, **kwargs):
    return FigureOne(*args, **kwargs)
