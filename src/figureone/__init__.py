"""Top-level package for figureone."""

__author__ = """Finn Fassbender"""
__email__ = "finn.fassbender@charite.de"
__version__ = "0.1.0"

from typing import Any, Dict, List, Optional, Union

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
        Setting the argument to None will treat each criterion independently.
    group_names : list, optional
        List of human-readable names for each group ID. The length of this list
        should match the number of unique group IDs. If None, default names
        will be assigned (e.g., "Step 1", "Step 2", etc.).
    group_cumulative : list, optional
        List of booleans indicating whether the inclusion/exclusion critera in
        each group is cumulative. If True, the criterion is applied to the
        dataset after all previous criteria have been applied. If False, the
        criterion is applied to the dataset at this step. The length of this
        list should match the length of `group_ids`. If None, all criteria are
        treated as cumulative by default.
        This argument is only relevant if `group_ids` is provided and the
        respective group contains more than one criterion.
    final : str, optional
        Column name in the dataset representing a final differentiation (e.g.,
        outcome). If None, no final differentiation is applied.
    final_labels : list, optional
        List of human-readable labels for each unique value in the `final`
        column. The length of this list should match the number of unique values
        in the `final` column. If None, default labels will be assigned based on
        the unique values.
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
        value in this column. If None, a single flowchart will be generated.
        Default is None.
    fmt : str, optional
        Output format accepted by graphviz (e.g., 'svg', 'png'). Default is 'png'.
        
    Examples
    --------
    >>> import pandas as pd
    >>> from figureone import FigureOne

    >>> df = pd.DataFrame({
    ...     "inc1": [True, False, True],
    ...     "exc1": [False, True, False],
    ...     "final": ["A", "B", "A"],
    ... })

    >>> figure1 = FigureOne(df, inclusion=["inc1"], exclusion=["exc1"], final="final", outname="out/flowchart")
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
        group_names: Optional[list[str]] = None,
        group_cumulative: Optional[list[bool]] = None,
        final: Optional[str] = None,
        final_labels: Optional[list[str]] = None,
        title="Flowchart",
        subtitle="",
        outname="figureone",
        outname_col: Optional[str] = None,
        fmt="png",
    ):
        # Store basic inputs
        self.data = data if columns is None else data[columns].copy()
        self.inclusion = inclusion or []
        self.exclusion = exclusion or []
        self.inclusion_criteria = inclusion_criteria
        self.exclusion_criteria = exclusion_criteria
        self.final = final
        self.final_labels = final_labels
        self.title = title
        self.subtitle = subtitle
        self.outname = outname
        self.outname_col = outname_col
        self.fmt = fmt

        # Build ordered step list: inclusion steps first, then exclusion steps
        self._step_labels = list(self.inclusion) + list(self.exclusion)
        self._step_types = ["inclusion"] * len(self.inclusion) + (
            ["exclusion"] * len(self.exclusion)
        )

        # Validate criteria callables if provided
        if self.inclusion_criteria is not None and len(
            self.inclusion_criteria
        ) != len(self.inclusion):
            raise ValueError("inclusion_criteria length must match length of inclusion list") # fmt: skip
        if self.exclusion_criteria is not None and len(
            self.exclusion_criteria
        ) != len(self.exclusion):
            raise ValueError("exclusion_criteria length must match length of exclusion list") # fmt: skip

        # Validate columns exist
        missing_cols = [
            c for c in self._step_labels if c not in self.data.columns
        ]
        if missing_cols:
            raise ValueError(f"Columns not found in data: {missing_cols}")

        # Prepare grouping defaults
        n_steps = len(self._step_labels)
        if n_steps == 0:
            # No steps: still allow showing just the initial count and optional final branching
            self._group_ids: List[int] = []
            self._group_order: List[int] = []
            self._gid_to_indices: Dict[int, List[int]] = {}
            self._gid_to_name: Dict[int, str] = {}
            self._gid_to_cum: Dict[int, bool] = {}
            return

        if group_ids is None:
            group_ids = list(range(n_steps))  # one group per step by default
        if len(group_ids) != n_steps:
            raise ValueError("group_ids must have one entry per step (len(inclusion)+len(exclusion))") # fmt: skip
        self._group_ids = list(group_ids)

        # Determine first-seen order of group ids and indices per id
        group_order: List[int] = []
        gid_to_indices: Dict[int, List[int]] = {}
        for i, gid in enumerate(self._group_ids):
            if gid not in group_order:
                group_order.append(gid)
            gid_to_indices.setdefault(gid, []).append(i)
        self._group_order = group_order
        self._gid_to_indices = gid_to_indices

        # Map group names by first-seen order
        if group_names is None:
            ordered_names = [f"Step {i+1}" for i in range(len(group_order))]
        else:
            if len(group_names) != len(group_order):
                raise ValueError("group_names length must equal number of unique group ids (first-seen order)") # fmt: skip
            ordered_names = list(group_names)
        self._gid_to_name = {
            gid: nm for gid, nm in zip(group_order, ordered_names)
        }

        # Map cumulative flag per unique group id
        if group_cumulative is None:
            ordered_cum = [True] * len(group_order)
        else:
            if len(group_cumulative) != len(group_order):
                raise ValueError("group_cumulative length must equal number of unique group ids (first-seen order)") # fmt: skip
            ordered_cum = list(group_cumulative)
        self._gid_to_cum = {
            gid: is_cum for gid, is_cum in zip(group_order, ordered_cum)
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
        n = len(df)
        start_count = int(n)

        removed_per_step: List[int] = []
        keep_mask = pd.Series([True] * n, index=df.index)

        # Helper to get boolean condition series for a step
        def _get_condition(idx: int) -> pd.Series:
            col = self._step_labels[idx]
            series = df[col]
            if self._step_types[idx] == "inclusion":
                if self.inclusion_criteria is not None:
                    cond = self.inclusion_criteria[idx](series)
                else:
                    cond = series
                cond = cond.fillna(False).astype(bool)
            else:  # exclusion step
                ex_idx = idx - len(self.inclusion)
                if self.exclusion_criteria is not None:
                    cond = self.exclusion_criteria[ex_idx](series)
                else:
                    cond = series
                cond = cond.fillna(False).astype(bool)
            return cond

        # Run steps sequentially, track removals
        for i in range(len(self._step_labels)):
            before = int(keep_mask.sum())
            cond = _get_condition(i)
            if self._step_types[i] == "inclusion":
                keep_mask = keep_mask & cond
            else:
                keep_mask = keep_mask & (~cond)
            after = int(keep_mask.sum())
            removed_per_step.append(before - after)

        # Count after each group's last step
        group_counts_after: List[int] = []
        tmp_mask = pd.Series([True] * n, index=df.index)
        step_iter = 0
        for gid in self._group_order:
            # apply all steps up to and including the last index of this group
            last_idx = max(self._gid_to_indices.get(gid, [step_iter]))
            while step_iter <= last_idx and step_iter < len(self._step_labels):
                cond = _get_condition(step_iter)
                if self._step_types[step_iter] == "inclusion":
                    tmp_mask = tmp_mask & cond
                else:
                    tmp_mask = tmp_mask & (~cond)
                step_iter += 1
            group_counts_after.append(int(tmp_mask.sum()))

        return {
            "start_count": start_count,
            "removed_per_step": removed_per_step,
            "survivors_mask": keep_mask,
            "group_order": self._group_order,
            "group_counts_after": group_counts_after,
            "gid_to_indices": self._gid_to_indices,
            "step_labels": self._step_labels,
        }

    def _create_dot(self, data: Optional[pd.DataFrame] = None) -> Digraph:
        """Create a graphviz Digraph object representing the flowchart for self.data."""
        comp = self._create_inclusion_exclusion_dict(data=data)
        df_current = self.data if data is None else data

        # Build graph
        dot = Digraph(format=self.fmt)
        dot.attr(rankdir="TB", fontsize="10")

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
            group_name = self._gid_to_name.get(gid, f"Step {i+1}")
            is_cum = self._gid_to_cum.get(gid, True)

            if is_cum:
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
            survivors = df_current[comp["survivors_mask"]]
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
                split_node, label="", shape="point", width="0.01", style="invis"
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
