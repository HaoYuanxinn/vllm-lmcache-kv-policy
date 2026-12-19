"""Describe where reads and good completions changed in paired public replays.

Classify by the *reference* first decision, never by treatment success.
The opportunity mass is an accounting identity on C's realized state. It is
neither a forecast nor a bound when the policy changes future cache states.
"""

from collections import Counter

from profiling.dynamics import opportunity


def allocation(request, rules):
    """Count each prefetch job's completed loads once, despite possible replanning."""
    jobs = request["jobs"]
    decisions = [(j, opportunity(j)) for j in jobs]
    values = dict(
        complete_loads=sum(j["loaded_objects"] or 0 for j in jobs),
        offers=sum(x is not None for j, x in decisions),
        short=sum(x is not None and x.extra <= 4 for j, x in decisions),
        with_tail=sum(x is not None and x.searched > x.full for j, x in decisions),
        declined=sum(x is not None and j["plans"][0]["action"] == "memory" for j, x in decisions),
    )
    for name, policy in rules.items():
        votes = [j for j, x in decisions if x is not None and policy.choose(x)[0] == "memory"]
        values[name + "_jobs"] = len(votes)
        values[name + "_cells"] = sum(j["loaded_objects"] or 0 for j in votes)
    return values


def transitions(rows, arm):
    """Keep observed changes on other requests visible as well as direct opportunities."""
    if arm == "C":
        raise ValueError("No treatment")
    by_id = {}
    for r in rows:
        if r["arm"] not in ("C", arm):
            continue
        key = r["trace"], r["window"], r["id"]
        pair = by_id.setdefault(key, {})
        if r["arm"] in pair:
            raise ValueError("Duplicate public replay identity")
        pair[r["arm"]] = r
    if not by_id:
        raise ValueError("Missing paired public answers")
    for pair in by_id.values():
        if set(pair) != {"C", arm}:
            raise ValueError("Unpaired public answers")
        c, t = pair["C"], pair[arm]
        if (
            any(c[k] != t[k] for k in ("key", "line", "input_tokens", "output_tokens"))
            or c["declined"]
            or t["declined"] != t[arm + "_jobs"]
        ):
            raise ValueError("Different request or incorrect effective decision")
        yield (c, t)


def group(arm, pairs):
    data = Counter()
    zeros = (
        "n",
        "ref_offers",
        "ref_cells",
        "ref_eligible_jobs",
        "ref_eligible_cells",
        "ref_eligible_requests",
        "treatment_declines",
        "treatment_declined_requests",
        "declined_on_eligible",
        "declined_elsewhere",
        "treatment_cells",
        "ref_good",
        "treatment_good",
        "gained",
        "lost",
        "planned_gained",
        "planned_lost",
        "sse_gained",
        "sse_lost",
        "sse_missing_pairs",
    )
    for c, t in pairs:
        cells = c["complete_loads"]
        selected = c[arm + "_cells"]
        if not 0 <= selected <= cells or not 0 <= c[arm + "_jobs"] <= c["offers"]:
            raise ValueError("Bad accounting for eligible reference jobs")
        data.update(
            n=1,
            ref_offers=c["offers"],
            ref_cells=cells,
            ref_eligible_jobs=c[arm + "_jobs"],
            ref_eligible_cells=selected,
            ref_eligible_requests=int(c[arm + "_jobs"] > 0),
            treatment_declines=t["declined"],
            treatment_declined_requests=int(t["declined"] > 0),
            declined_on_eligible=int(t["declined"] > 0 and c[arm + "_jobs"] > 0),
            declined_elsewhere=int(t["declined"] > 0 and c[arm + "_jobs"] == 0),
            treatment_cells=t["complete_loads"],
            ref_good=int(c["good"]),
            treatment_good=int(t["good"]),
            gained=int(t["good"] and not c["good"]),
            lost=int(c["good"] and not t["good"]),
            planned_gained=int(t["planned_good"] and not c["planned_good"]),
            planned_lost=int(c["planned_good"] and not t["planned_good"]),
        )
        if c["sse_ms"] is None or t["sse_ms"] is None:
            data["sse_missing_pairs"] += 1
        else:
            old = c["good"] and c["sse_ms"] <= 100
            new = t["good"] and t["sse_ms"] <= 100
            data["sse_gained"] += new and not old
            data["sse_lost"] += old and not new
    return dict(
        **{k: data[k] for k in zeros},
        net_good=data["gained"] - data["lost"],
        fewer_cells=data["ref_cells"] - data["treatment_cells"],
        eligible_share=data["ref_eligible_cells"] / data["ref_cells"]
        if data["ref_cells"]
        else None,
    )


def paired_changes(rows):
    treatments = sorted({r["arm"] for r in rows} - {"C"})
    if not treatments or len({r["trace"] for r in rows}) != 1:
        raise ValueError("Expected treatments on a single trace")
    for arm in treatments:
        pairs = list(transitions(rows, arm))
        for window in [*sorted({c["window"] for c, t in pairs}), "all"]:
            w = [(c, t) for c, t in pairs if window == "all" or c["window"] == window]
            for kind in ("all", "eligible", "other"):
                selected = [
                    (c, t)
                    for c, t in w
                    if kind == "all" or (c[arm + "_jobs"] > 0) == (kind == "eligible")
                ]
                yield dict(
                    trace=rows[0]["trace"],
                    window=window,
                    arm=arm,
                    reference_scope=kind,
                    **group(arm, selected),
                )
