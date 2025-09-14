from typing import Optional, Any, Dict, List

import pandas as pd
from graphviz import Digraph


class CONSORT:
    """Generate a CONSORT-style flowchart from a pandas DataFrame.

    The class expects boolean (or truthy) columns for the various steps. If a
    particular column is not present, the class will try reasonable fallbacks
    (for example: total assessed defaults to len(df); excluded total will be
    computed from excluded components when possible). The user can supply
    custom column names via the constructor arguments.

    Parameters
    ----------
    data: pandas.DataFrame
        Trial dataset.
    subgroup_column: str, optional
        Column used to split the post-randomisation 'Allocated to intervention'
        boxes. For each unique value in this column a separate allocation box
        will be rendered. If None (default) a single allocation box is shown.
    outname: str, optional
        Output filename (without extension). Default 'consort'.
    outformat: str, optional
        Graphviz output format. Default 'png'.
    title: str, optional
        Chart title.
    verbose: bool, optional
        If True, raise on missing critical inputs; otherwise attempt to proceed.

    Column name parameters (all optional):
      - excluded_col, excluded_not_meet_col, excluded_declined_col, excluded_other_col
      - randomised_col
      - received_col, did_not_receive_col, discontinued_col, lost_col
      - analysed_col, excluded_analysis_col

    Assumptions: boolean-like columns (True/False or 1/0) are used to count
    membership. When a column is missing the count is treated as 0 unless a
    reasonable derivation is possible (see code).
    """

    def __init__(
        self,
        data: pd.DataFrame,
        subgroup_column: Optional[str] = None,
        outname: str = "consort",
        outformat: str = "png",
        title: str = "CONSORT flowchart",
        verbose: bool = True,
        # column name hooks
        excluded_col: Optional[str] = None,
        excluded_not_meet_col: Optional[str] = None,
        excluded_declined_col: Optional[str] = None,
        excluded_other_col: Optional[str] = None,
        randomised_col: Optional[str] = "randomised",
        received_col: Optional[str] = "received",
        did_not_receive_col: Optional[str] = "did_not_receive",
        discontinued_col: Optional[str] = "discontinued",
        lost_col: Optional[str] = "lost_to_follow_up",
        analysed_col: Optional[str] = "analysed",
        excluded_analysis_col: Optional[str] = "excluded_from_analysis",
    ) -> None:
        self.data = data
        self.subgroup_column = subgroup_column
        self.outname = outname
        self.outformat = outformat
        self.title = title
        self.verbose = bool(verbose)

        # column names
        self.excluded_col = excluded_col
        self.excluded_not_meet_col = excluded_not_meet_col
        self.excluded_declined_col = excluded_declined_col
        self.excluded_other_col = excluded_other_col
        self.randomised_col = randomised_col
        self.received_col = received_col
        self.did_not_receive_col = did_not_receive_col
        self.discontinued_col = discontinued_col
        self.lost_col = lost_col
        self.analysed_col = analysed_col
        self.excluded_analysis_col = excluded_analysis_col

    # ---------- Utilities
    def _col_count(self, df: pd.DataFrame, col: Optional[str]) -> int:
        """Return integer count for truthy values in col; 0 if col missing or None."""
        if col is None:
            return 0
        if col not in df.columns:
            return 0
        ser = df[col]
        # treat truthy and numeric
        try:
            return int(ser.fillna(False).astype(bool).sum())
        except Exception:
            # fallback: count non-null
            return int(ser.notna().sum())

    def _maybe_sum(self, df: pd.DataFrame, cols: List[Optional[str]]) -> int:
        """Sum counts for a list of optional columns (treating missing as zero)."""
        return sum(self._col_count(df, c) for c in cols if c is not None)

    # ---------- Counting logic
    def _build_counts(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Return dict of counts used to render the chart for dataframe df."""
        counts: Dict[str, Any] = {}

        counts["assessed"] = len(df)

        # Excluded: prefer explicit excluded_col, else sum of parts
        excl_total = 0
        if self.excluded_col and self.excluded_col in df.columns:
            excl_total = self._col_count(df, self.excluded_col)
        else:
            # sum components if present
            excl_total = self._maybe_sum(
                df,
                [
                    self.excluded_not_meet_col,
                    self.excluded_declined_col,
                    self.excluded_other_col,
                ],
            )

        counts["excluded_total"] = int(excl_total)
        counts["excluded_not_meet"] = self._col_count(df, self.excluded_not_meet_col)
        counts["excluded_declined"] = self._col_count(df, self.excluded_declined_col)
        counts["excluded_other"] = self._col_count(df, self.excluded_other_col)

        # Randomised: prefer explicit randomised_col; else derive as assessed - excluded
        if self.randomised_col and self.randomised_col in df.columns:
            rand_count = self._col_count(df, self.randomised_col)
        else:
            rand_count = max(0, counts["assessed"] - counts["excluded_total"])
        counts["randomised"] = int(rand_count)

        # If subgrouping, compute per-group counts; else compute overall allocated counts
        if self.subgroup_column is not None and self.subgroup_column in df.columns:
            groups = pd.unique(df[self.subgroup_column].dropna())
            groups = list(groups)
            grp_info: Dict[Any, Dict[str, int]] = {}
            for g in groups:
                sub = df[df[self.subgroup_column] == g]
                # allocated are those randomised and belonging to group if randomised_col exists,
                # otherwise membership in sub is used and we try to infer via randomised count proportionally
                if self.randomised_col and self.randomised_col in df.columns:
                    allocated = self._col_count(sub, self.randomised_col)
                else:
                    # best-effort: allocated = size of sub
                    allocated = len(sub)
                received = self._col_count(sub, self.received_col)
                did_not_receive = self._col_count(sub, self.did_not_receive_col)
                discontinued = self._col_count(sub, self.discontinued_col)
                lost = self._col_count(sub, self.lost_col)
                analysed = self._col_count(sub, self.analysed_col)
                excluded_analysis = self._col_count(sub, self.excluded_analysis_col)
                grp_info[g] = {
                    "allocated": int(allocated),
                    "received": int(received),
                    "did_not_receive": int(did_not_receive),
                    "discontinued": int(discontinued),
                    "lost": int(lost),
                    "analysed": int(analysed),
                    "excluded_analysis": int(excluded_analysis),
                }
            counts["groups"] = grp_info
        else:
            # single allocation
            # allocated count: if randomised_col exists, use it; else assume randomised_count
            counts["allocated"] = int(counts["randomised"])
            counts["received"] = self._col_count(df, self.received_col)
            counts["did_not_receive"] = self._col_count(df, self.did_not_receive_col)
            counts["discontinued"] = self._col_count(df, self.discontinued_col)
            counts["lost"] = self._col_count(df, self.lost_col)
            counts["analysed"] = self._col_count(df, self.analysed_col)
            counts["excluded_analysis"] = self._col_count(df, self.excluded_analysis_col)

        return counts

    # ---------- Graph construction
    def _create_dot(self, df: pd.DataFrame) -> Digraph:
        comp = self._build_counts(df)

        dot = Digraph(format=self.outformat)
        dot.attr(rankdir="TB", fontsize="10")
        dot.attr(dpi="300")
        dot.attr(label=self.title, labelloc="t", labeljust="c")

        # Top vertical chain: Assessed -> Excluded -> Randomised
        dot.node("A", f"Assessed for eligibility\n(n={comp['assessed']})", shape="box")

        # Excluded box with bullet sublines
        excl_label = f"Excluded\n(n={comp['excluded_total']})\\l"
        # add subcomponents if present
        parts = []
        if comp.get("excluded_not_meet", 0):
            parts.append(f"Not meeting inclusion criteria (n={comp['excluded_not_meet']})")
        if comp.get("excluded_declined", 0):
            parts.append(f"Declined to participate (n={comp['excluded_declined']})")
        if comp.get("excluded_other", 0):
            parts.append(f"Other reasons (n={comp['excluded_other']})")
        if parts:
            # use \\l newline to left-justify inside Graphviz box
            excl_label = f"Excluded (n={comp['excluded_total']})\\l"
            for p in parts:
                excl_label += f"• {p}\\l"

        dot.node("E", excl_label, shape="box")

        dot.node("R", f"Randomised\n(n={comp['randomised']})", shape="box")

        # Connect chain
        dot.edge("A", "E")
        dot.edge("E", "R")

        # After randomisation: allocations
        if "groups" in comp:
            groups = list(comp["groups"].items())
            # create an invisible split node that fans out to each allocation box
            split = "S_ALLOC"
            dot.node(split, label="", shape="point", width="0.01", style="invis")
            dot.edge("R", split, arrowhead="none")

            for i, (g, info) in enumerate(groups):
                # Grouped allocation node: contains allocated + received / not received as bullets
                node = f"ALLOC_{i}"
                alloc_label = (
                    f"Allocated to intervention = {g}\\l(n={info['allocated']})\\l"
                    f"• Received allocated intervention (n={info['received']})\\l"
                    f"• Did not receive allocated intervention (give reasons) (n={info['did_not_receive']})\\l"
                )
                dot.node(node, alloc_label, shape="box")
                dot.edge(split, node)

                # Invisible vertical connector below the allocation box. We'll align Discontinued to this connector
                v_conn = f"V_{i}"
                dot.node(v_conn, label="", shape="point", width="0.01", style="invis")
                dot.edge(node, v_conn, arrowhead="none")

                # Discontinued node placed to the right; include Lost as a bullet under Discontinued
                disc = f"DISC_{i}"
                disc_label = (
                    f"Discontinued intervention (give reasons)\\l(n={info['discontinued']})\\l"
                    f"• Lost to follow-up for primary outcome (give reasons) (n={info['lost']})\\l"
                )
                dot.node(disc, disc_label, shape="box")

                # Analysed node continues vertically below the connector; include excluded-from-analysis as bullet
                ana = f"ANA_{i}"
                ana_label = (
                    f"Analysed for primary outcome\\l(n={info['analysed']})\\l"
                    f"• Excluded from analysis (give reasons) (n={info['excluded_analysis']})\\l"
                )
                dot.node(ana, ana_label, shape="box")

                # Align the invisible connector and discontinued node on the same rank so DISC sits to the right
                with dot.subgraph() as r:
                    r.attr(rank="same")
                    r.node(v_conn)
                    r.node(disc)

                # Horizontal chain from connector to discontinued
                dot.edge(v_conn, disc, arrowhead="none")
                # Vertical chain from connector down to analysed
                dot.edge(v_conn, ana, arrowhead="none")

        else:
            # single allocation: group Received/Did not receive inside the allocation box
            node = "ALLOC"
            alloc_label = (
                f"Allocated to intervention\\l(n={comp.get('allocated', 0)})\\l"
                f"• Received allocated intervention (n={comp.get('received', 0)})\\l"
                f"• Did not receive allocated intervention (give reasons) (n={comp.get('did_not_receive', 0)})\\l"
            )
            dot.node(node, alloc_label, shape="box")
            dot.edge("R", node)

            # invisible vertical connector and discontinued to the right
            v_conn = "V"
            dot.node(v_conn, label="", shape="point", width="0.01", style="invis")
            dot.edge(node, v_conn, arrowhead="none")

            disc_label = (
                f"Discontinued intervention (give reasons)\\l(n={comp.get('discontinued', 0)})\\l"
                f"• Lost to follow-up for primary outcome (give reasons) (n={comp.get('lost', 0)})\\l"
            )
            dot.node("DISC", disc_label, shape="box")

            ana_label = (
                f"Analysed for primary outcome\\l(n={comp.get('analysed', 0)})\\l"
                f"• Excluded from analysis (give reasons) (n={comp.get('excluded_analysis', 0)})\\l"
            )
            dot.node("ANA", ana_label, shape="box")

            with dot.subgraph() as r:
                r.attr(rank="same")
                r.node(v_conn)
                r.node("DISC")
                
            dot.edge(v_conn, "DISC", arrowhead="none")
            dot.edge(v_conn, "ANA", arrowhead="none")

        return dot

    def render(self, dot: Digraph, outname: str) -> str:
        return dot.render(outname)

    def generate(self) -> None:
        """Create and render the CONSORT flowchart(s).

        If `subgroup_column` is set and present in the data, a single chart is
        generated that contains one allocated box per subgroup. The method
        renders to `self.outname` (Graphviz handles the file extension).
        """
        dot = self._create_dot(self.data)
        self.render(dot, self.outname)

