"""Show raw and normalized local semantic assertions for a CPT or CUI."""

import argparse
from collections import defaultdict
from pathlib import Path

try:
    from ml_util.umls.graph_umls import UMLSCache
except ImportError:  # The standalone semantic index readers do not need ml_util.
    UMLSCache = object

from UMLS.semantic_inventory import (
    CANONICAL_CPT_PT_ANCHOR_FILE,
    INITIAL_SABS,
    PRESENTATION_RELATIONS,
    RawAssertion,
    build_direct_assertion_store,
    build_canonical_cpt_pt_anchors,
    build_directed_taxonomy_index,
    build_raw_relation_audit_store,
    default_mrconso_path,
    derive_assertions,
    iter_direct_assertions,
    load_canonical_cpt_pt_anchors,
    load_taxonomy_index,
    open_direct_assertion_store,
    open_raw_relation_audit_store,
    save_taxonomy_index,
)


def describe(cache: UMLSCache, cui: str) -> str:
    source_identifier = getattr(cache, "source_identifier_for_cui", None)
    source = (
        source_identifier(cui)
        if source_identifier
        else getattr(cache, "sab_for_cui", {}).get(cui, "UNKNOWN")
    )
    return (
        f"{cui} [{source}] '{cache.cui_to_preferred_term.get(cui, 'NO DESCRIPTION')}'"
    )


def describe_compact(cache: UMLSCache, cui: str) -> str:
    source_identifier = getattr(cache, "source_identifier_for_cui", None)
    source = (
        source_identifier(cui)
        if source_identifier
        else getattr(cache, "sab_for_cui", {}).get(cui, "UNKNOWN")
    )
    term = cache.cui_to_preferred_term.get(cui, "NO DESCRIPTION")
    if "retired" in term.lower():
        term = next(
            (
                candidate
                for candidate in getattr(cache, "cui_to_terms", {}).get(cui, ())
                if "retired" not in candidate.lower()
            ),
            term,
        )
    return f"{cui} [{source}] '{term}'"


def show_taxonomy(
    cache: UMLSCache,
    taxonomy_index,
    anchor_cuis: list[str],
    *,
    ancestors: bool,
    siblings: bool,
    max_depth: int,
    max_paths: int,
    max_siblings: int,
    source_consistent_chains: bool = False,
) -> None:
    if ancestors:
        print("\nDIRECT PARENTS (normalized child --is_a--> parent)")
        for anchor in anchor_cuis:
            links = taxonomy_index.parents(anchor)
            if not links:
                print(f"  No indexed direct is_a parents for {describe(cache, anchor)}")
                continue
            for link in links:
                print(
                    f"  {describe(cache, anchor)} --is_a--> "
                    f"{describe(cache, link.parent)} "
                    f"[{link.source}; {link.confidence}; raw "
                    f"{link.relation}:{link.relation_attribute}]"
                )

        title = (
            "SOURCE-CONSISTENT ANCESTOR CHAINS (strict)"
            if source_consistent_chains
            else "COLLAPSED CROSS-VOCABULARY ANCESTOR CHAINS"
        )
        print(f"\n{title}")
        for anchor in anchor_cuis:
            paths = taxonomy_index.ancestor_paths(
                anchor,
                max_depth=max_depth,
                max_paths=max_paths,
                source_consistent_chains=source_consistent_chains,
            )
            if not paths:
                print(f"  No indexed ancestor chain for {describe(cache, anchor)}")
                continue
            for chain_number, path in enumerate(paths, start=1):
                print(f"  Chain {chain_number}: {describe(cache, anchor)}")
                previous_source = None
                for link in path:
                    if previous_source is not None and link.source != previous_source:
                        print(f"    CUI bridge: {previous_source} -> {link.source}")
                    print(
                        f"    --is_a--> {describe(cache, link.parent)} "
                        f"[{link.source}; {link.confidence}; raw "
                        f"{link.relation}:{link.relation_attribute}]"
                    )
                    previous_source = link.source

    if siblings:
        print("\nSIBLING CONTRAST CANDIDATES")
        for anchor in anchor_cuis:
            for link in taxonomy_index.parents(anchor):
                sibling_cuis = [
                    sibling
                    for sibling in taxonomy_index.children(link.parent)
                    if sibling != anchor
                ]
                print(
                    f"  Parent: {describe(cache, link.parent)} "
                    f"[{link.source}; {link.confidence}]"
                )
                for sibling in sibling_cuis[:max_siblings]:
                    print(f"    contrast_candidate: {describe(cache, sibling)}")
                remaining = len(sibling_cuis) - max_siblings
                if remaining > 0:
                    print(f"    ... {remaining} additional contrast candidates")


def cpt_cuis(cache: UMLSCache, code: str) -> list[str]:
    canonical = getattr(cache, "canonical_cpt_pt_anchors", {})
    if canonical.get(code):
        return list(canonical[code])
    return sorted(cache.code_to_cui.get(code, ()))


def cpt_anchor_source(cache: UMLSCache, code: str) -> str:
    if getattr(cache, "canonical_cpt_pt_anchors", {}).get(code):
        return "canonical SAB=CPT, TTY=PT"
    return "legacy cache.code_to_cui fallback"


def _shortest_first_hops(
    taxonomy_index,
    cuis: list[str],
    ancestor: str,
    distance: int,
    max_depth: int,
) -> set[str]:
    """Return first-hop parents on any shortest path from the closest anchors."""
    first_hops = set()
    for cui in cuis:
        path = taxonomy_index.shortest_ancestor_path(cui, ancestor, max_depth)
        if path is None or len(path) != distance:
            continue
        for link in taxonomy_index.parents(cui):
            remainder = taxonomy_index.shortest_ancestor_path(
                link.parent, ancestor, max_depth - 1
            )
            if remainder is not None and len(remainder) + 1 == distance:
                first_hops.add(link.parent)
    return first_hops


def _best_common_ancestor(
    taxonomy_index,
    first_cuis: list[str],
    second_cuis: list[str],
    first_distances: dict[str, int],
    second_distances: dict[str, int],
    max_depth: int,
):
    """Prefer the nearest common ancestor whose shortest paths diverge first."""
    common = sorted(
        set(first_distances) & set(second_distances),
        key=lambda ancestor: (
            max(first_distances[ancestor], second_distances[ancestor]),
            first_distances[ancestor] + second_distances[ancestor],
            ancestor,
        ),
    )
    candidates = []
    for ancestor in common:
        first_hops = _shortest_first_hops(
            taxonomy_index,
            first_cuis,
            ancestor,
            first_distances[ancestor],
            max_depth,
        )
        second_hops = _shortest_first_hops(
            taxonomy_index,
            second_cuis,
            ancestor,
            second_distances[ancestor],
            max_depth,
        )
        candidates.append((ancestor, first_hops, second_hops))
        if any(
            first_hop != second_hop
            for first_hop in first_hops
            for second_hop in second_hops
        ):
            return ancestor, first_hops, second_hops, True
    if candidates:
        ancestor, first_hops, second_hops = candidates[0]
        return ancestor, first_hops, second_hops, False
    return None


def show_direct_assertions(
    cache: UMLSCache, assertion_store, anchor_cuis: list[str]
) -> None:
    assertions = {
        (
            assertion.family,
            assertion.predicate,
            assertion.subject,
            assertion.object,
            assertion.source,
            assertion.confidence,
        ): assertion
        for cui in anchor_cuis
        for assertion in assertion_store.assertions_for_cui(cui)
    }
    print("\nDIRECT SEMANTIC ASSERTIONS")
    if not assertions:
        print("  No normalized direct assertions.")
        return
    for family in sorted({assertion.family for assertion in assertions.values()}):
        print(f"\n{family.upper()}")
        for assertion in sorted(
            (value for value in assertions.values() if value.family == family),
            key=lambda value: (
                value.predicate,
                value.subject,
                value.object,
                value.source,
                value.confidence,
            ),
        ):
            print(
                f"  [{assertion.confidence}; {assertion.source}] "
                f"{assertion.predicate}: {describe(cache, assertion.subject)} -> "
                f"{describe(cache, assertion.object)}"
            )


def _raw_relation_fields(row) -> tuple[str, ...]:
    """Return the nine selected MRREL fields for either tuple or record APIs."""
    if isinstance(row, tuple):
        return row
    return (
        row.cui1,
        row.rel,
        row.cui2,
        row.rela,
        row.sab,
        row.rui,
        row.srui,
        row.sl,
        row.suppress,
    )


def _format_raw_relation(cache: UMLSCache, fields: tuple[str, ...]) -> str:
    (
        subject,
        relation,
        object_cui,
        rela,
        source,
        rui,
        srui,
        relation_source,
        suppress,
    ) = fields
    return (
        f"{describe(cache, subject)} --{relation}/{rela or '(blank)'}--> "
        f"{describe(cache, object_cui)} "
        f"[SAB={source}; RUI={rui or '—'}; SRUI={srui or '—'}; "
        f"SL={relation_source or '—'}; SUPPRESS={suppress or '—'}]"
    )


def _direct_policy_evidence(
    assertion_store, audit_store, cuis: list[str], family: str
) -> dict[tuple[str, str, str, str], set[tuple[str, ...]]]:
    """Return direct normalized assertions and every available raw provenance row."""
    evidence = defaultdict(set)
    if audit_store is not None:
        for cui in cuis:
            for row in audit_store.relations_for_cui(cui):
                fields = _raw_relation_fields(row)
                subject, relation, object_cui, rela, source, *_metadata = fields
                raw = RawAssertion(subject, relation, object_cui, rela, source)
                for assertion in derive_assertions(raw):
                    if assertion.family == family and assertion.subject == cui:
                        if assertion.comparison_role and assertion.modality:
                            evidence[
                                (
                                    assertion.comparison_role,
                                    assertion.modality,
                                    assertion.predicate,
                                    assertion.object,
                                )
                            ].add(fields)
    elif assertion_store is not None:
        for cui in cuis:
            for assertion in assertion_store.assertions_for_cui(cui):
                if (
                    assertion.family == family
                    and assertion.subject == cui
                    and assertion.comparison_role
                    and assertion.modality
                ):
                    evidence[
                        (
                            assertion.comparison_role,
                            assertion.modality,
                            assertion.predicate,
                            assertion.object,
                        )
                    ].add(
                        (
                            assertion.raw.subject,
                            assertion.raw.relation,
                            assertion.raw.object,
                            assertion.raw.relation_attribute,
                            assertion.source,
                            "",
                            "",
                            "",
                            "",
                        )
                    )
    return evidence


def _compact_provenance(rows: set[tuple[str, ...]]) -> str:
    provenance = []
    for fields in sorted(rows):
        _subject, relation, _object, rela, source, rui, *_metadata = fields
        identifier = f" {rui}" if rui else ""
        provenance.append(f"{source}{identifier} {relation}/{rela or '(blank)'}")
    return "; ".join(provenance)


def show_raw_relation_audit(
    cache: UMLSCache,
    audit_store,
    first_code: str,
    second_code: str,
) -> None:
    """Show every indexed raw relationship touching either CPT's CUIs."""
    first_cuis = cpt_cuis(cache, first_code)
    second_cuis = cpt_cuis(cache, second_code)
    missing = [
        code
        for code, cuis in ((first_code, first_cuis), (second_code, second_cuis))
        if not cuis
    ]
    print(f"\nRAW RELATION AUDIT: {first_code} vs {second_code}")
    if missing:
        print(f"  No cache CUI for CPT {', '.join(missing)}.")
        return

    rows = {
        _raw_relation_fields(row)
        for cui in sorted(set(first_cuis) | set(second_cuis))
        for row in audit_store.relations_for_cui(cui)
    }
    primary_title = (
        "PRIMARY POLICY-NORMALIZED RELATIONSHIPS (non-MTH; derive_assertions policy)"
    )
    primary_assertions = {}
    groups = {
        "MTH RB/RN — SECONDARY BROADER/NARROWER RAW EVIDENCE "
        "(not primary; not normalized)": [],
        "MTH RO WITH BLANK RELA — UNTYPED RELATEDNESS, RAW-ONLY "
        "(not primary; not normalized)": [],
        "OTHER RAW / UNINTERPRETED RELATIONSHIPS": [],
    }
    for fields in sorted(rows):
        subject, relation, object_cui, rela, source, *_metadata = fields
        raw = RawAssertion(subject, relation, object_cui, rela, source)
        if source.upper() == "MTH" and relation.upper() in {"RB", "RN"}:
            groups[
                "MTH RB/RN — SECONDARY BROADER/NARROWER RAW EVIDENCE "
                "(not primary; not normalized)"
            ].append((fields, ()))
        elif source.upper() == "MTH" and relation.upper() == "RO" and not rela.strip():
            groups[
                "MTH RO WITH BLANK RELA — UNTYPED RELATEDNESS, RAW-ONLY "
                "(not primary; not normalized)"
            ].append((fields, ()))
        elif source.upper() != "MTH" and (normalized := derive_assertions(raw)):
            for assertion in normalized:
                key = (
                    assertion.family,
                    assertion.predicate,
                    assertion.subject,
                    assertion.object,
                    assertion.source,
                    assertion.confidence,
                )
                if key not in primary_assertions:
                    primary_assertions[key] = (assertion, set())
                primary_assertions[key][1].add(fields)
        else:
            groups["OTHER RAW / UNINTERPRETED RELATIONSHIPS"].append((fields, ()))

    print(f"\n{primary_title}")
    if not primary_assertions:
        print("  None.")
    for key in sorted(primary_assertions):
        assertion, provenance_rows = primary_assertions[key]
        print(
            f"  normalized {assertion.family}/{assertion.predicate}: "
            f"{describe(cache, assertion.subject)} -> "
            f"{describe(cache, assertion.object)} "
            f"[{assertion.source}; {assertion.confidence}]"
        )
        for fields in sorted(provenance_rows):
            print(f"    {_format_raw_relation(cache, fields)}")

    for title, entries in groups.items():
        print(f"\n{title}")
        if not entries:
            print("  None.")
            continue
        for fields, normalized in entries:
            print(f"  {_format_raw_relation(cache, fields)}")
            for assertion in normalized:
                print(
                    f"    normalized {assertion.family}/{assertion.predicate}: "
                    f"{describe(cache, assertion.subject)} -> "
                    f"{describe(cache, assertion.object)} "
                    f"[{assertion.confidence}]"
                )


def show_relation_inventory(audit_store) -> None:
    print("\nRAW MRREL RELATION INVENTORY (REL / RELA / SAB)")
    inventory = audit_store.relation_inventory()
    if not inventory:
        print("  No indexed raw relationships.")
        return
    for entry in inventory:
        if isinstance(entry, tuple):
            relation, relation_attribute, source, count = entry
        else:
            relation = entry.rel
            relation_attribute = entry.rela
            source = entry.sab
            count = entry.count
        print(f"  {relation} / {relation_attribute or '(blank)'} / {source}: {count:,}")


def show_taxonomy_comparison(
    cache: UMLSCache,
    taxonomy_index,
    first_code: str,
    second_code: str,
    *,
    max_depth: int,
    source_consistent_chains: bool = False,
    compact: bool = False,
) -> None:
    first_cuis = cpt_cuis(cache, first_code)
    second_cuis = cpt_cuis(cache, second_code)
    if not first_cuis or not second_cuis:
        missing = [
            code
            for code, cuis in ((first_code, first_cuis), (second_code, second_cuis))
            if not cuis
        ]
        if compact:
            print(
                f"\nCOLLAPSED CROSS-VOCABULARY NEAREST COMMON ANCESTORS "
                f"(max depth {max_depth}; up to 5)\n"
                f"  No cache CUI for CPT {', '.join(missing)}."
            )
        else:
            print(f"No cache CUI for CPT {', '.join(missing)}.")
        return

    roots = set(first_cuis) | set(second_cuis)
    if compact:
        print(
            f"\nCPT anchor source: {first_code}={cpt_anchor_source(cache, first_code)}; "
            f"{second_code}={cpt_anchor_source(cache, second_code)}"
        )
    first_parent_sources = defaultdict(set)
    second_parent_sources = defaultdict(set)
    for cuis, parent_sources in (
        (first_cuis, first_parent_sources),
        (second_cuis, second_parent_sources),
    ):
        for cui in cuis:
            for link in taxonomy_index.parents(cui):
                parent_sources[link.parent].add(link.source)

    first_parents_by_source = defaultdict(set)
    second_parents_by_source = defaultdict(set)
    for parent, parent_sources in first_parent_sources.items():
        for source in parent_sources:
            first_parents_by_source[source].add(parent)
    for parent, parent_sources in second_parent_sources.items():
        for source in parent_sources:
            second_parents_by_source[source].add(parent)

    sources = sorted(set(first_parents_by_source) | set(second_parents_by_source))
    if not compact:
        print(f"\nTAXONOMY COMPARISON: {first_code} vs {second_code}")
    if not sources and not compact:
        print("  No indexed direct taxonomy parents for either CPT code.")
        return

    if not compact and not source_consistent_chains:
        print("\nCOLLAPSED CROSS-VOCABULARY DIRECT PARENT COMPARISON")
        for title, parents in (
            (
                "SHARED DIRECT PARENTS (matched by parent CUI, regardless of source)",
                set(first_parent_sources) & set(second_parent_sources),
            ),
            (
                f"ONLY-FIRST ({first_code})",
                set(first_parent_sources) - set(second_parent_sources),
            ),
            (
                f"ONLY-SECOND ({second_code})",
                set(second_parent_sources) - set(first_parent_sources),
            ),
        ):
            print(f"  {title}")
            if not parents:
                print("    None.")
                continue
            if title.startswith("ONLY-"):
                print(
                    "    Distinct direct parents are "
                    "first_hop_contrast_candidate only; this does not imply "
                    "mutual exclusivity."
                )
            for parent in sorted(parents):
                first_provenance = ", ".join(sorted(first_parent_sources[parent]))
                second_provenance = ", ".join(sorted(second_parent_sources[parent]))
                print(
                    f"    {describe(cache, parent)} "
                    f"[{first_code} sources={first_provenance or '—'}; "
                    f"{second_code} sources={second_provenance or '—'}]"
                )

    def distances_for(cuis, *, source=None):
        distances = {}
        provenance = defaultdict(set)
        for cui in cuis:
            if source is None:
                found = taxonomy_index.ancestor_distance_provenance(cui, max_depth)
                entries = (
                    (ancestor, distance, edge_sources)
                    for ancestor, (distance, edge_sources) in found.items()
                )
            else:
                found = taxonomy_index.ancestor_distances(cui, source, max_depth)
                entries = (
                    (ancestor, distance, {source})
                    for ancestor, distance in found.items()
                )
            for ancestor, distance, edge_sources in entries:
                if ancestor in roots:
                    continue
                previous = distances.get(ancestor)
                if previous is None or distance < previous:
                    distances[ancestor] = distance
                    provenance[ancestor] = set(edge_sources)
                elif distance == previous:
                    provenance[ancestor].update(edge_sources)
        return distances, provenance

    if source_consistent_chains:
        print("\nSOURCE-CONSISTENT NEAREST COMMON ANCESTORS (strict)")
        for source in sources:
            first_distances, _ = distances_for(first_cuis, source=source)
            second_distances, _ = distances_for(second_cuis, source=source)
            common = set(first_distances) & set(second_distances)
            nearest = sorted(
                common,
                key=lambda ancestor: (
                    max(first_distances[ancestor], second_distances[ancestor]),
                    first_distances[ancestor] + second_distances[ancestor],
                    ancestor,
                ),
            )[:5]
            print(f"  SOURCE: {source}")
            if not nearest:
                print("    None.")
            for ancestor in nearest:
                print(
                    f"    {describe(cache, ancestor)} "
                    f"[{first_code} distance={first_distances[ancestor]}, "
                    f"{second_code} distance={second_distances[ancestor]}]"
                )
    else:
        first_distances, first_provenance = distances_for(first_cuis)
        second_distances, second_provenance = distances_for(second_cuis)
        nearest = sorted(
            set(first_distances) & set(second_distances),
            key=lambda ancestor: (
                max(first_distances[ancestor], second_distances[ancestor]),
                first_distances[ancestor] + second_distances[ancestor],
                ancestor,
            ),
        )[:5]
        if compact:
            print(
                f"\nCOLLAPSED CROSS-VOCABULARY NEAREST COMMON ANCESTORS "
                f"(max depth {max_depth}; up to 5)"
            )
            if not nearest:
                print("  None.")
            for ancestor in nearest:
                print(
                    f"  {describe_compact(cache, ancestor)} "
                    f"[{first_code} distance={first_distances[ancestor]}, "
                    f"{second_code} distance={second_distances[ancestor]}]"
                )
        else:
            print(
                f"\nCOLLAPSED CROSS-VOCABULARY NEAREST COMMON ANCESTORS "
                f"(max depth {max_depth}; up to 5)"
            )
            if not nearest:
                print("  None.")
            for ancestor in nearest:
                first_sources = ", ".join(sorted(first_provenance[ancestor]))
                second_sources = ", ".join(sorted(second_provenance[ancestor]))
                print(
                    f"  {describe(cache, ancestor)} "
                    f"[{first_code} distance={first_distances[ancestor]}, "
                    f"sources={first_sources}; {second_code} "
                    f"distance={second_distances[ancestor]}, "
                    f"sources={second_sources}]"
                )

    if not compact:
        print("\nSOURCE-SPECIFIC TAXONOMY COMPARISON AUDIT")
        for source in sources:
            first = first_parents_by_source[source]
            second = second_parents_by_source[source]
            print(f"\nSOURCE: {source}")
            for title, parents in (
                ("SHARED DIRECT PARENTS", first & second),
                (f"ONLY-FIRST ({first_code})", first - second),
                (f"ONLY-SECOND ({second_code})", second - first),
            ):
                print(f"  {title}")
                if not parents:
                    print("    None.")
                    continue
                if title.startswith("ONLY-"):
                    print(
                        "    Distinct direct parents are "
                        "first_hop_contrast_candidate only; this does not imply "
                        "mutual exclusivity."
                    )
                    for parent in sorted(parents):
                        print(
                            f"    first_hop_contrast_candidate: {describe(cache, parent)}"
                        )
                else:
                    for parent in sorted(parents):
                        print(f"    {describe(cache, parent)}")

            first_distances, _ = distances_for(first_cuis, source=source)
            second_distances, _ = distances_for(second_cuis, source=source)
            nearest = sorted(
                set(first_distances) & set(second_distances),
                key=lambda ancestor: (
                    max(first_distances[ancestor], second_distances[ancestor]),
                    first_distances[ancestor] + second_distances[ancestor],
                    ancestor,
                ),
            )[:5]
            print(f"  NEAREST COMMON ANCESTORS (max depth {max_depth}; up to 5)")
            if not nearest:
                print("    None.")
            for ancestor in nearest:
                print(
                    f"    {describe(cache, ancestor)} "
                    f"[{first_code} distance={first_distances[ancestor]}, "
                    f"{second_code} distance={second_distances[ancestor]}]"
                )


def show_contrast_evidence(
    cache: UMLSCache,
    taxonomy_index,
    assertion_store,
    audit_store,
    first_code: str,
    second_code: str,
    *,
    max_depth: int,
    compact: bool = False,
) -> None:
    """Show separated taxonomy, raw, billing, and lexical contrast evidence."""
    first_cuis = cpt_cuis(cache, first_code)
    second_cuis = cpt_cuis(cache, second_code)
    print(f"\nCONTRAST EVIDENCE: {first_code} vs {second_code}")

    # This summary re-presents collapsed taxonomy evidence without repeating
    # full paths or interpreting what the separate branches mean.
    print("\nTAXONOMY BRANCH CONTRAST")
    print(
        "  Collapsed normalized is_a first-hop evidence only; "
        "not evidence of exclusivity."
    )
    if not first_cuis or not second_cuis:
        missing = [
            code
            for code, cuis in ((first_code, first_cuis), (second_code, second_cuis))
            if not cuis
        ]
        print(f"  No cache CUI for CPT {', '.join(missing)}.")
    else:
        roots = set(first_cuis) | set(second_cuis)

        def distances(cuis_group):
            found = {}
            for cui in cuis_group:
                for ancestor, (
                    distance,
                    _sources,
                ) in taxonomy_index.ancestor_distance_provenance(
                    cui, max_depth
                ).items():
                    if ancestor in roots:
                        continue
                    if ancestor not in found or distance < found[ancestor]:
                        found[ancestor] = distance
            return found

        first_distances = distances(first_cuis)
        second_distances = distances(second_cuis)
        best = _best_common_ancestor(
            taxonomy_index,
            first_cuis,
            second_cuis,
            first_distances,
            second_distances,
            max_depth,
        )
        if best is None:
            print("  No collapsed common ancestor found within the depth limit.")
        else:
            ancestor, first_hops, second_hops, divergent = best
            print(
                f"  Common ancestor: {describe_compact(cache, ancestor)} "
                f"[{first_code} distance={first_distances[ancestor]}; "
                f"{second_code} distance={second_distances[ancestor]}]"
            )
            for code, hops in ((first_code, first_hops), (second_code, second_hops)):
                ordered_hops = sorted(hops)
                shown_hops = ordered_hops[: 1 if compact else 8]
                parents = (
                    ", ".join(describe_compact(cache, hop) for hop in shown_hops)
                    or "none found"
                )
                suffix = (
                    f"; {len(ordered_hops) - len(shown_hops)} additional"
                    if len(ordered_hops) > len(shown_hops)
                    else ""
                )
                label = (
                    "shortest-path first parent"
                    if compact
                    else "shortest-path first parent(s)"
                )
                print(f"    {code} {label}: {parents}{suffix}")
            if not divergent and len(first_hops | second_hops) == 1:
                print(
                    "  shared immediate parent; no first-hop taxonomy branch contrast"
                )
            elif not divergent:
                print("  No differing first-hop taxonomy branch contrast found.")

    print("\nSECONDARY HIERARCHY CONTRAST")
    if not compact:
        print("  Secondary/raw MTH RB/RN rows; not normalized or primary taxonomy.")
    if audit_store is None:
        print("  Audit sidecar unavailable.")
    elif not first_cuis or not second_cuis:
        print("  Cannot compare rows because a CPT code has no cache CUI.")
    else:

        def raw_rows(cuis):
            return {
                _raw_relation_fields(row)
                for cui in cuis
                for row in audit_store.relations_for_cui(cui)
                if _raw_relation_fields(row)[4].upper() == "MTH"
                and _raw_relation_fields(row)[1].upper() in {"RB", "RN"}
            }

        first_rows, second_rows = raw_rows(first_cuis), raw_rows(second_cuis)
        retired_omitted = defaultdict(int)

        def has_non_retired_term(cui):
            terms = [
                getattr(cache, "cui_to_preferred_term", {}).get(cui, ""),
                *getattr(cache, "cui_to_terms", {}).get(cui, ()),
            ]
            return any(term and "retired" not in term.lower() for term in terms)

        row_groups = [
            (first_code, first_rows - second_rows),
            (second_code, second_rows - first_rows),
        ]
        if compact:
            visible_groups = []
            for code, rows in row_groups:
                visible_rows = []
                for fields in sorted(rows):
                    subject, _relation, object_cui, *_metadata = fields
                    if not has_non_retired_term(subject) or not has_non_retired_term(
                        object_cui
                    ):
                        retired_omitted[code] += 1
                    else:
                        visible_rows.append(fields)
                visible_groups.append((code, visible_rows))
            if not any(rows for _code, rows in visible_groups):
                print("  None.")
            else:
                for code, rows in visible_groups:
                    if not rows:
                        continue
                    subject, relation, object_cui, rela, source, *_metadata = rows[0]
                    print(
                        f"  {code}: {describe_compact(cache, subject)} "
                        f"--{relation}/{rela or '(blank)'}--> "
                        f"{describe_compact(cache, object_cui)} [SAB={source}]"
                    )
                    extra = len(rows) - 1
                    if extra:
                        print(f"    ... {extra} additional visible row(s)")
                if any(retired_omitted.values()):
                    print(
                        "  Retired-only rows omitted: "
                        + ", ".join(
                            f"{code}={count}"
                            for code, count in sorted(retired_omitted.items())
                            if count
                        )
                    )
        else:
            for code, rows in row_groups:
                print(f"  {code} differing direct rows:")
                ordered_rows = sorted(rows)
                if not ordered_rows:
                    print("    None found.")
                else:
                    row_limit = 20
                    for fields in ordered_rows[:row_limit]:
                        print(f"    {_format_raw_relation(cache, fields)}")
                    if len(ordered_rows) > row_limit:
                        print(
                            f"    ... {len(ordered_rows) - row_limit} additional rows"
                        )
            print("  No mutual-exclusion or absence claim is made.")

    print("\nBILLING-CONSTRAINT CONTRAST")
    if not compact:
        print(
            "  Operational coding evidence from normalized cannot_bill_with assertions; "
            "not semantic incompatibility."
        )
    if assertion_store is None:
        print("  Normalized assertion store unavailable.")
    elif not first_cuis or not second_cuis:
        print("  Cannot compare assertions because a CPT code has no cache CUI.")
    else:

        def billing_targets(cuis):
            targets = defaultdict(set)
            for cui in cuis:
                for assertion in assertion_store.assertions_for_cui(cui):
                    if (
                        assertion.family != "billing_constraint"
                        or assertion.predicate != "cannot_bill_with"
                    ):
                        continue
                    target = (
                        assertion.object
                        if assertion.subject == cui
                        else assertion.subject
                    )
                    targets[target].add(assertion.source)
            return targets

        first_targets = billing_targets(first_cuis)
        second_targets = billing_targets(second_cuis)
        if compact and not first_targets and not second_targets:
            print("  None.")
        else:
            shared = set(first_targets) & set(second_targets)
            if shared:
                print("  Shared targets:")
                target_limit = 2 if compact else len(shared)
                for target in sorted(shared)[:target_limit]:
                    sources = ", ".join(
                        sorted(first_targets[target] | second_targets[target])
                    )
                    print(f"    {describe_compact(cache, target)} [sources={sources}]")
                if len(shared) > target_limit:
                    print(
                        f"    ... {len(shared) - target_limit} additional shared targets"
                    )
            for code, targets in (
                (first_code, set(first_targets) - set(second_targets)),
                (second_code, set(second_targets) - set(first_targets)),
            ):
                if compact and not targets:
                    continue
                print(f"  {code}-specific targets:")
                if not targets:
                    print("    None found.")
                target_limit = 2 if compact else len(targets)
                for target in sorted(targets)[:target_limit]:
                    target_map = first_targets if code == first_code else second_targets
                    print(
                        f"    {describe_compact(cache, target)} "
                        f"[sources={', '.join(sorted(target_map[target]))}]"
                    )
                if len(targets) > target_limit:
                    print(f"    ... {len(targets) - target_limit} additional targets")
            if not compact:
                if not first_targets and not second_targets:
                    print("  No normalized cannot_bill_with assertions found.")
                print(
                    "  Missing assertions are not evidence that billing is permitted."
                )

    compact_presentation_empty = False
    if compact and first_cuis and second_cuis and assertion_store is not None:
        has_terms = any(
            "retired" not in term.lower()
            for cui in (*first_cuis, *second_cuis)
            for term in getattr(cache, "cui_to_terms", {}).get(cui, ())
        )
        has_assertions = any(
            assertion.family == "presentation"
            for cui in (*first_cuis, *second_cuis)
            for assertion in assertion_store.assertions_for_cui(cui)
        )
        compact_presentation_empty = not has_terms and not has_assertions

    print("\nPRESENTATION/DESCRIPTOR CONTRAST")
    if compact_presentation_empty:
        print("  None.")
    elif not compact:
        print("  Lexical/presentation evidence only; not a semantic distinction.")
    if not first_cuis or not second_cuis:
        print("  Cannot compare descriptors because a CPT code has no cache CUI.")
    elif not compact_presentation_empty:
        for code, cuis in (
            ()
            if compact_presentation_empty
            else ((first_code, first_cuis), (second_code, second_cuis))
        ):
            terms = sorted(
                {
                    (cui, term)
                    for cui in cuis
                    for term in getattr(cache, "cui_to_terms", {}).get(cui, ())
                    if "retired" not in term.lower()
                }
            )
            if compact and not terms:
                continue
            print(f"  {code} non-retired source term variants:")
            if not terms:
                print("    None indexed.")
            if compact:
                preferred = {
                    (cui, getattr(cache, "cui_to_preferred_term", {}).get(cui))
                    for cui in cuis
                }
                best_term = min(
                    terms,
                    key=lambda item: (
                        item not in preferred,
                        item[0],
                        item[1].casefold(),
                        item[1],
                    ),
                    default=None,
                )
                if best_term is not None:
                    cui, term = best_term
                    print(f"    {describe_compact(cache, cui)} — {term}")
                if len(terms) > 1:
                    print(f"    ... {len(terms) - 1} additional term variants")
                continue
            term_limit = 8
            for cui, term in terms[:term_limit]:
                print(f"    {describe_compact(cache, cui)} — {term}")
            if len(terms) > term_limit:
                print(f"    ... {len(terms) - term_limit} additional term variants")

        if assertion_store is None:
            print(
                "  Presentation assertions unavailable (normalized assertion store unavailable)."
            )
        else:

            def presentation_targets(cuis):
                targets = defaultdict(set)
                for cui in cuis:
                    for assertion in assertion_store.assertions_for_cui(cui):
                        if assertion.family != "presentation":
                            continue
                        target = (
                            assertion.object
                            if assertion.subject == cui
                            else assertion.subject
                        )
                        targets[target].add(assertion.source)
                return targets

            first_variants = presentation_targets(first_cuis)
            second_variants = presentation_targets(second_cuis)
            for code, variants in (
                (first_code, first_variants),
                (second_code, second_variants),
            ):
                print(f"  {code} normalized presentation assertions:")
                displayed_variants = sorted(variants)
                if compact:
                    displayed_variants = [
                        target
                        for target in displayed_variants
                        if "retired" not in describe_compact(cache, target).lower()
                    ]
                if compact and not displayed_variants:
                    continue
                if not displayed_variants:
                    print("    None found.")
                variant_limit = 1 if compact else 8
                for target in displayed_variants[:variant_limit]:
                    print(
                        f"    {describe_compact(cache, target)} "
                        f"[sources={', '.join(sorted(variants[target]))}]"
                    )
                if compact:
                    additional = len(variants) - min(
                        len(displayed_variants), variant_limit
                    )
                    if additional:
                        retired_note = (
                            ", including retired descriptions"
                            if len(displayed_variants) < len(variants)
                            else ""
                        )
                        print(
                            f"    ... {additional} additional variant(s){retired_note}"
                        )
                elif len(displayed_variants) > variant_limit:
                    print(
                        f"    ... {len(displayed_variants) - variant_limit} "
                        "additional variants"
                    )

    print("\nDIRECT ROLE MODALITY CONTRAST")
    first_roles = _direct_policy_evidence(
        assertion_store, audit_store, first_cuis, "procedure_role"
    )
    second_roles = _direct_policy_evidence(
        assertion_store, audit_store, second_cuis, "procedure_role"
    )
    if assertion_store is None and audit_store is None:
        print("  Direct assertion evidence unavailable.")
    elif not first_cuis or not second_cuis:
        print("  Cannot compare direct assertions because a CPT code has no cache CUI.")
    else:

        def modalities_by_role(evidence):
            found = defaultdict(lambda: defaultdict(set))
            for (role, modality, _predicate, filler), rows in evidence.items():
                found[(role, filler)][modality].update(rows)
            return found

        first_by_role = modalities_by_role(first_roles)
        second_by_role = modalities_by_role(second_roles)

        # Keep different direct fillers visible separately from modality
        # contrasts.  An unmatched filler is evidence only for the code that
        # asserts it; it must never be rendered as an absence or exclusion on
        # the other code.
        def render_direct_role_contrast():
            roles = sorted(
                {role for role, _filler in first_by_role}
                | {role for role, _filler in second_by_role},
                key=lambda role: (
                    {
                        "procedure_site": 0,
                        "procedure_device": 1,
                        "method": 2,
                        "substance": 3,
                    }.get(role, 99),
                    role,
                ),
            )
            contrasts = []
            for role in roles:
                first_fillers = {
                    filler
                    for candidate_role, filler in first_by_role
                    if candidate_role == role
                }
                second_fillers = {
                    filler
                    for candidate_role, filler in second_by_role
                    if candidate_role == role
                }
                if first_fillers - second_fillers or second_fillers - first_fillers:
                    contrasts.append(
                        (
                            role,
                            first_fillers - second_fillers,
                            second_fillers - first_fillers,
                        )
                    )

            print("\nDIRECT ROLE CONTRAST")
            if not contrasts:
                print("  None.")
                return
            print(
                "  Distinct explicit source assertions only. An unshown "
                "counterpart is unknown, not negative or exclusive."
            )
            for role, first_fillers, second_fillers in contrasts:
                # Site assertions can include broad context plus a specific
                # anatomy. Retain enough compact rows that a specific site
                # is not hidden by broad context; no anatomy is inferred.
                filler_limit = (
                    5 if compact and role == "procedure_site" else (3 if compact else 8)
                )
                print(f"  {role.replace('_', ' ').capitalize()}")
                for code, fillers, role_map in (
                    (first_code, first_fillers, first_by_role),
                    (second_code, second_fillers, second_by_role),
                ):
                    if not fillers:
                        continue
                    print(f"    {code}:")
                    for filler in sorted(fillers)[:filler_limit]:
                        modalities = role_map[(role, filler)]
                        provenance = "; ".join(
                            f"{modality}: {_compact_provenance(rows)}"
                            for modality, rows in sorted(modalities.items())
                        )
                        print(f"      {describe_compact(cache, filler)} [{provenance}]")
                    if len(fillers) > filler_limit:
                        print(
                            f"      ... {len(fillers) - filler_limit} additional "
                            "distinct assertion(s)"
                        )

        render_direct_role_contrast()

        modality_contrasts = []
        for role_filler in sorted(set(first_by_role) & set(second_by_role)):
            role, filler = role_filler
            for first_modality in sorted(first_by_role[role_filler]):
                for second_modality in sorted(second_by_role[role_filler]):
                    if first_modality != second_modality:
                        modality_contrasts.append(
                            (
                                role,
                                filler,
                                first_modality,
                                first_by_role[role_filler][first_modality],
                                second_modality,
                                second_by_role[role_filler][second_modality],
                            )
                        )

        def positive_substances(evidence):
            found = defaultdict(set)
            for (role, modality, predicate, filler), rows in evidence.items():
                if (
                    role == "substance"
                    and modality == "required"
                    and predicate == "uses_substance"
                ):
                    found[filler].update(rows)
            return found

        first_substances = positive_substances(first_roles)
        second_substances = positive_substances(second_roles)
        has_evidence = bool(modality_contrasts or first_substances or second_substances)
        if compact and not has_evidence:
            print("  None.")
        else:
            if modality_contrasts:
                print(
                    "  Explicit source assertions only; not inferred from absence "
                    "or exclusivity."
                )
                for (
                    role,
                    filler,
                    first_modality,
                    first_rows,
                    second_modality,
                    second_rows,
                ) in modality_contrasts:
                    print(
                        f"  {first_code} explicit {role} assertion for "
                        f"{describe_compact(cache, filler)} "
                        f"[modality={first_modality}; "
                        f"{_compact_provenance(first_rows)}]"
                    )
                    print(
                        f"  {second_code} explicit {role} assertion for "
                        f"{describe_compact(cache, filler)} "
                        f"[modality={second_modality}; "
                        f"{_compact_provenance(second_rows)}]"
                    )
            for code, substances, other_code in (
                (first_code, first_substances, second_code),
                (second_code, second_substances, first_code),
            ):
                if not substances:
                    continue
                for filler, rows in sorted(substances.items()):
                    print(
                        f"  {code} positive uses_substance: "
                        f"{describe_compact(cache, filler)} "
                        f"[{_compact_provenance(rows)}]"
                    )
                    if filler not in (
                        second_substances if code == first_code else first_substances
                    ):
                        print(
                            f"    {other_code}: no shown direct counterpart "
                            "(unknown, not negative)."
                        )
            if not compact and not has_evidence:
                print("  None.")

    print("\nOTHER RAW-RELATION CONTRAST")
    if not compact:
        print(
            "  Unclassified raw MRREL kinds (SAB/REL/RELA); uninterpreted, not normalized."
        )
    if audit_store is None:
        print("  Audit sidecar unavailable.")
    elif not first_cuis or not second_cuis:
        print("  Cannot compare raw kinds because a CPT code has no cache CUI.")
    else:

        def unclassified_kinds(cuis):
            counts = defaultdict(int)
            for cui in cuis:
                for row in audit_store.relations_for_cui(cui):
                    fields = _raw_relation_fields(row)
                    subject, relation, object_cui, rela, source, *_metadata = fields
                    raw = RawAssertion(subject, relation, object_cui, rela, source)
                    # These classes have their own dashboard sections. Any
                    # normalized relationship is classified evidence, not an
                    # "other unclassified" raw kind.
                    if source.upper() == "MTH" and relation.upper() in {"RB", "RN"}:
                        continue
                    if derive_assertions(raw):
                        continue
                    if rela in PRESENTATION_RELATIONS:
                        continue
                    counts[(source, relation, rela)] += 1
            return counts

        first_kinds = unclassified_kinds(first_cuis)
        second_kinds = unclassified_kinds(second_cuis)
        differing = set(first_kinds) ^ set(second_kinds)
        if not differing and compact:
            print("  None.")
        elif not differing:
            print("  No differing unclassified raw kinds found.")
        for code, counts in (
            ()
            if compact and not differing
            else (
                (first_code, first_kinds),
                (second_code, second_kinds),
            )
        ):
            code_kinds = sorted(
                (kind for kind in differing if kind in counts),
                key=lambda kind: (-counts[kind], kind),
            )
            if compact and not code_kinds:
                continue
            print(f"  {code} differing kinds:")
            if not code_kinds:
                print("    None found.")
            kind_limit = 2 if compact else 8
            for source, relation, rela in code_kinds[:kind_limit]:
                print(
                    f"    {source} / {relation} / {rela or '(blank)'} "
                    f"[{counts[(source, relation, rela)]} row(s)]"
                )
            if len(code_kinds) > kind_limit:
                if compact:
                    remaining_rows = sum(
                        counts[kind] for kind in code_kinds[kind_limit:]
                    )
                    print(
                        f"    ... {len(code_kinds) - kind_limit} additional kinds "
                        f"({remaining_rows} row(s))"
                    )
                else:
                    print(f"    ... {len(code_kinds) - kind_limit} additional kinds")


def show_branch_associated_role_contrast_hypotheses(
    cache: UMLSCache,
    assertion_store,
    taxonomy_index,
    first_code: str,
    second_code: str,
    *,
    max_depth: int,
    source_consistent_chains: bool = False,
    compact: bool = False,
) -> None:
    """Suggest structural role contrasts without interpreting them as criteria."""
    first_cuis = cpt_cuis(cache, first_code)
    second_cuis = cpt_cuis(cache, second_code)
    print(
        f"\nBRANCH-ASSOCIATED ROLE CONTRAST HYPOTHESES: {first_code} vs {second_code}"
    )
    if not compact:
        print(
            "  Ranked/capped hypothesis view: has_procedure_site, then "
            "has_procedure_device, then has_method, then other predicates; "
            "at most 3 per predicate and 8 total. Full raw evidence remains "
            "in the PROCEDURE_ROLE COMPARISON below."
        )
    if not first_cuis or not second_cuis:
        missing = [
            code
            for code, cuis in ((first_code, first_cuis), (second_code, second_cuis))
            if not cuis
        ]
        print(f"  No cache CUI for CPT {', '.join(missing)}.")
        return
    if assertion_store is None:
        print("  Direct assertion sidecar unavailable.")
        return

    def roles(cuis: list[str]) -> dict[tuple[str, str, str], list]:
        found = defaultdict(list)
        for cui in cuis:
            for assertion in assertion_store.assertions_for_cui(cui):
                if (
                    assertion.family == "procedure_role"
                    and assertion.subject == cui
                    and assertion.modality != "excluded"
                    and assertion.comparison_role != "substance"
                ):
                    found[_role_assertion_identity(assertion)].append(assertion)
        return found

    first = roles(first_cuis)
    second = roles(second_cuis)
    exact_keys = {(predicate, filler) for predicate, _, filler in first} & {
        (predicate, filler) for predicate, _, filler in second
    }
    unmatched_first = [
        identity
        for identity in sorted(first)
        if (identity[0], identity[2]) not in exact_keys
    ]
    unmatched_second = [
        identity
        for identity in sorted(second)
        if (identity[0], identity[2]) not in exact_keys
    ]

    # Keep references aligned with the U### identifiers in the adjacent role
    # comparison, which is generated in first-code then second-code order.
    assertion_ids = {}
    next_id = 1
    for side, identities in (
        ("first", unmatched_first),
        ("second", unmatched_second),
    ):
        for identity in identities:
            assertion_ids[(side, identity)] = f"U{next_id:03d}"
            next_id += 1

    def common_procedure_ancestors(first_cui: str, second_cui: str) -> list[tuple]:
        excluded_roots = set(first_cuis) | set(second_cuis)
        candidates = []
        if source_consistent_chains:
            sources = {
                link.source
                for cui in (first_cui, second_cui)
                for link in taxonomy_index.parents(cui)
            }
            for source in sources:
                first_distances = taxonomy_index.ancestor_distances(
                    first_cui, source, max_depth
                )
                second_distances = taxonomy_index.ancestor_distances(
                    second_cui, source, max_depth
                )
                for ancestor in set(first_distances) & set(second_distances):
                    if ancestor not in excluded_roots:
                        candidates.append(
                            (
                                ancestor,
                                first_distances[ancestor],
                                second_distances[ancestor],
                                source,
                                frozenset({source}),
                                frozenset({source}),
                            )
                        )
        else:
            first_found = taxonomy_index.ancestor_distance_provenance(
                first_cui, max_depth
            )
            second_found = taxonomy_index.ancestor_distance_provenance(
                second_cui, max_depth
            )
            candidates = [
                (
                    ancestor,
                    first_found[ancestor][0],
                    second_found[ancestor][0],
                    None,
                    frozenset(first_found[ancestor][1]),
                    frozenset(second_found[ancestor][1]),
                )
                for ancestor in set(first_found) & set(second_found)
                if ancestor not in excluded_roots
            ]
        candidates.sort(
            key=lambda item: (
                max(item[1], item[2]),
                item[1] + item[2],
                item[0],
                item[3] or "",
            )
        )
        return candidates[:3]

    hypotheses = defaultdict(lambda: defaultdict(set))
    skipped_by_ancestry = 0
    for first_identity in unmatched_first:
        predicate, _, first_filler = first_identity
        for second_identity in unmatched_second:
            second_predicate, _, second_filler = second_identity
            if predicate != second_predicate or first_filler == second_filler:
                continue
            if (
                _role_filler_ancestry(
                    taxonomy_index,
                    first_filler,
                    second_filler,
                    max_depth=max_depth,
                    source_consistent_chains=source_consistent_chains,
                )
                is not None
                or _role_filler_ancestry(
                    taxonomy_index,
                    second_filler,
                    first_filler,
                    max_depth=max_depth,
                    source_consistent_chains=source_consistent_chains,
                )
                is not None
            ):
                skipped_by_ancestry += 1
                continue

            for first_cui in first_cuis:
                if first_identity[1] != first_cui:
                    continue
                for second_cui in second_cuis:
                    if second_identity[1] != second_cui:
                        continue
                    ancestors = common_procedure_ancestors(first_cui, second_cui)
                    if not ancestors:
                        continue
                    hypothesis_key = (predicate, first_filler, second_filler)
                    references = hypotheses[hypothesis_key]
                    # Sets collapse reciprocal/equivalent raw rows and repeated
                    # normalized evidence while retaining each direct reference.
                    references["assertions"].update(
                        (
                            assertion_ids[("first", first_identity)],
                            assertion_ids[("second", second_identity)],
                        )
                    )
                    references["procedure_evidence"].update(
                        (first_cui, second_cui, *ancestor) for ancestor in ancestors
                    )

    mode = "source-consistent" if source_consistent_chains else "collapsed"
    if compact:
        if not hypotheses:
            print("  None.")
            return
        print("  Ranked role hypotheses only; max 3 per predicate, 8 total.")
    if not compact:
        print(
            f"  Candidate pairs require distinct, non-ancestor fillers and a common "
            f"procedure ancestor ({mode}; max depth {max_depth})."
        )
    if not hypotheses and not compact:
        print("  None.")
        if skipped_by_ancestry and not compact:
            print(
                f"  Suppressed {skipped_by_ancestry} pair(s) because the fillers "
                "are equal by ancestry under the active taxonomy traversal."
            )
    predicate_rank = {
        "has_procedure_site": 0,
        "has_procedure_device": 1,
        "has_method": 2,
    }
    ranked_hypotheses = sorted(
        hypotheses.items(),
        key=lambda item: (
            predicate_rank.get(item[0][0], 3),
            item[0][0],
            item[0][1],
            item[0][2],
        ),
    )
    displayed_hypotheses = []
    displayed_by_predicate = defaultdict(int)
    for key, evidence in ranked_hypotheses:
        predicate = key[0]
        if displayed_by_predicate[predicate] >= 3:
            continue
        if len(displayed_hypotheses) >= 8:
            break
        displayed_hypotheses.append((key, evidence))
        displayed_by_predicate[predicate] += 1

    for number, (key, evidence) in enumerate(displayed_hypotheses, start=1):
        predicate, first_filler, second_filler = key
        if compact:
            best_ancestor = min(
                evidence["procedure_evidence"],
                key=lambda item: (
                    max(item[3], item[4]),
                    item[3] + item[4],
                    item[2],
                    item[0],
                    item[1],
                ),
            )
            (
                _first_cui,
                _second_cui,
                ancestor,
                first_distance,
                second_distance,
                _source,
                _first_sources,
                _second_sources,
            ) = best_ancestor
            print(
                f"  H{number:03d} — {predicate}: {first_code} "
                f"{describe_compact(cache, first_filler)}; {second_code} "
                f"{describe_compact(cache, second_filler)}; shared ancestor "
                f"{describe_compact(cache, ancestor)} "
                f"[{first_code} distance={first_distance}, "
                f"{second_code} distance={second_distance}]; raw assertion IDs "
                f"{', '.join(sorted(evidence['assertions']))}"
            )
            continue
        print(
            f"  H{number:03d} — {predicate}: {first_code} filler "
            f"{describe(cache, first_filler)}; {second_code} filler "
            f"{describe(cache, second_filler)}"
        )
        print(
            f"    Structural role evidence: direct procedure-role assertions "
            f"have the same normalized predicate but different fillers; fillers "
            f"are not equal and neither is an indexed is_a ancestor of the other."
        )
        print(
            f"    Direct assertion references: "
            f"{', '.join(sorted(evidence['assertions']))}"
        )
        for side_name, side_code, rows, side_identities, filler in (
            ("first", first_code, first, unmatched_first, first_filler),
            ("second", second_code, second, unmatched_second, second_filler),
        ):
            print(f"    {side_code} raw assertion(s):")
            for identity in side_identities:
                if identity[0] != predicate or identity[2] != filler:
                    continue
                reference = assertion_ids[(side_name, identity)]
                if reference not in evidence["assertions"]:
                    continue
                for assertion in rows[identity]:
                    print(
                        f"      {reference}: "
                        f"{_format_raw_role_assertion(cache, assertion)}"
                    )
        for (
            first_cui,
            second_cui,
            ancestor,
            first_distance,
            second_distance,
            source,
            first_sources,
            second_sources,
        ) in sorted(
            evidence["procedure_evidence"],
            key=lambda item: (
                item[0],
                item[1],
                item[2],
                item[3],
                item[4],
                item[5] or "",
                tuple(sorted(item[6])),
                tuple(sorted(item[7])),
            ),
        ):
            provenance = (
                f"; source={source}"
                if source is not None
                else f"; {first_code} sources={', '.join(sorted(first_sources))}; "
                f"{second_code} sources={', '.join(sorted(second_sources))}"
            )
            print(
                f"    Common procedure ancestor for {describe(cache, first_cui)} / "
                f"{describe(cache, second_cui)}: {describe(cache, ancestor)} "
                f"[{first_code} distance={first_distance}; "
                f"{second_code} distance={second_distance}{provenance}]"
            )
    if compact:
        print(
            "  Disclaimer: hypotheses only; not CPT criteria, absence, exclusivity, or billing rules."
        )
    else:
        print(
            "  Disclaimer: these are plausible explanations for taxonomy separation "
            "only—not a formal CPT criterion, an absence claim, mutual-exclusivity "
            "claim, or billing rule. No anatomy partonomy or exclusivity is inferred."
        )


def show_role_comparison(
    cache: UMLSCache,
    assertion_store,
    taxonomy_index,
    first_code: str,
    second_code: str,
    *,
    max_depth: int,
    source_consistent_chains: bool = False,
) -> None:
    first_cuis = cpt_cuis(cache, first_code)
    second_cuis = cpt_cuis(cache, second_code)
    if not first_cuis or not second_cuis:
        missing = [
            code
            for code, cuis in ((first_code, first_cuis), (second_code, second_cuis))
            if not cuis
        ]
        print(f"No cache CUI for CPT {', '.join(missing)}.")
        return

    def roles(cuis: list[str]) -> dict[tuple[str, str, str], list]:
        assertions = defaultdict(list)
        for cui in cuis:
            for assertion in assertion_store.assertions_for_cui(cui):
                if assertion.family == "procedure_role" and assertion.subject == cui:
                    assertions[_role_assertion_identity(assertion)].append(assertion)
        return {
            identity: sorted(
                rows,
                key=lambda item: (
                    item.source,
                    item.confidence,
                    item.raw.relation,
                    item.raw.relation_attribute,
                    item.raw.subject,
                    item.raw.object,
                ),
            )
            for identity, rows in sorted(assertions.items())
        }

    first = roles(first_cuis)
    second = roles(second_cuis)
    keys_first = {(predicate, object_cui) for predicate, _, object_cui in first}
    keys_second = {(predicate, object_cui) for predicate, _, object_cui in second}
    exact_keys = keys_first & keys_second
    unmatched_first = [
        identity for identity in first if (identity[0], identity[2]) not in exact_keys
    ]
    unmatched_second = [
        identity for identity in second if (identity[0], identity[2]) not in exact_keys
    ]

    print(f"\nPROCEDURE_ROLE COMPARISON: {first_code} vs {second_code}")
    print(
        "\nRAW EXACT DIRECT MATCHES "
        "(same normalized predicate and filler CUI; all indexed raw rows shown)"
    )
    if not exact_keys:
        print("  None.")
    for match_number, (predicate, object_cui) in enumerate(sorted(exact_keys), start=1):
        match_id = f"E{match_number:03d}"
        print(f"  {match_id} — {predicate}: {describe(cache, object_cui)}")
        for code, assertions in ((first_code, first), (second_code, second)):
            for identity, rows in assertions.items():
                if (identity[0], identity[2]) != (
                    predicate,
                    object_cui,
                ):
                    continue
                for assertion in rows:
                    print(f"    {code}: {_format_raw_role_assertion(cache, assertion)}")

    unmatched_ids = {}
    unmatched_rows = []
    for side, code, assertions in (
        ("first", first_code, unmatched_first),
        ("second", second_code, unmatched_second),
    ):
        for identity in assertions:
            assertion_id = f"U{len(unmatched_rows) + 1:03d}"
            unmatched_ids[(side, identity)] = assertion_id
            unmatched_rows.append(
                (
                    assertion_id,
                    side,
                    code,
                    identity,
                    (first if side == "first" else second)[identity],
                )
            )

    supported_findings = []
    derived_pairs = defaultdict(list)
    finding_ids_by_assertion = defaultdict(set)
    for first_identity in unmatched_first:
        first_predicate, _, first_object = first_identity
        for second_identity in unmatched_second:
            second_predicate, _, second_object = second_identity
            if first_predicate != second_predicate or first_object == second_object:
                continue
            relationship = _role_filler_ancestry(
                taxonomy_index,
                first_object,
                second_object,
                max_depth=max_depth,
                source_consistent_chains=source_consistent_chains,
            )
            if relationship is None:
                relationship = _role_filler_ancestry(
                    taxonomy_index,
                    second_object,
                    first_object,
                    max_depth=max_depth,
                    source_consistent_chains=source_consistent_chains,
                )
                if relationship is not None:
                    relationship["descendant"] = second_object
                    relationship["ancestor"] = first_object
            else:
                relationship["descendant"] = first_object
                relationship["ancestor"] = second_object
            if relationship is None:
                continue
            first_id = unmatched_ids[("first", first_identity)]
            second_id = unmatched_ids[("second", second_identity)]
            finding_key = (
                first_predicate,
                first_object,
                second_object,
                relationship["descendant"],
                relationship["ancestor"],
                relationship["distance"],
                relationship["sources"],
            )
            derived_pairs[finding_key].extend((first_id, second_id))
    for number, (finding_key, references) in enumerate(
        sorted(derived_pairs.items()), start=1
    ):
        (
            predicate,
            first_filler,
            second_filler,
            descendant,
            ancestor,
            distance,
            sources,
        ) = finding_key
        supported_findings.append(
            (
                f"D{number:03d}",
                predicate,
                first_filler,
                second_filler,
                descendant,
                ancestor,
                distance,
                sources,
                sorted(set(references)),
            )
        )

    for finding in supported_findings:
        finding_id, *_rest, references = finding
        for reference in references:
            finding_ids_by_assertion[reference].add(finding_id)

    mode = "strict, source-consistent" if source_consistent_chains else "collapsed"
    print(
        "\nRAW UNMATCHED DIRECT ASSERTIONS (not evidence of absence or incompatibility)"
    )
    if not unmatched_rows:
        print("  None.")
    for assertion_id, _side, code, identity, assertions in unmatched_rows:
        derived_ids = sorted(finding_ids_by_assertion.get(assertion_id, ()))
        cross_reference = (
            f"derived finding(s): {', '.join(derived_ids)}"
            if derived_ids
            else "no supported derived counterpart currently found"
        )
        predicate, subject, object_cui = identity
        print(
            f"  {assertion_id} ({code}; normalized {predicate}: "
            f"{describe(cache, subject)} -> {describe(cache, object_cui)}; "
            f"{cross_reference})"
        )
        for assertion in assertions:
            print(f"    {_format_raw_role_assertion(cache, assertion)}")

    print(
        "\nDERIVED ROLE RELATIONSHIPS "
        f"(same predicate; indexed is_a ancestry only; {mode}; max depth {max_depth})"
    )
    if not supported_findings:
        print("  None supported by the directed taxonomy index.")
    for (
        finding_id,
        predicate,
        first_filler,
        second_filler,
        descendant,
        ancestor,
        distance,
        sources,
        references,
    ) in supported_findings:
        print(
            f"  {finding_id} — {predicate}: {first_code} filler "
            f"{describe(cache, first_filler)}; {second_code} filler "
            f"{describe(cache, second_filler)}"
        )
        print(
            f"    Indexed is_a ancestry: {describe(cache, descendant)} is "
            f"{distance} hop(s) below {describe(cache, ancestor)} "
            f"[taxonomy source provenance: {', '.join(sources)}]"
        )
        print(f"    Direct assertion references: {', '.join(references)}")

    unresolved = [
        (assertion_id, code, identity, assertions)
        for assertion_id, _side, code, identity, assertions in unmatched_rows
        if not finding_ids_by_assertion.get(assertion_id)
    ]
    print(
        "\nUNRESOLVED DIRECT ASSERTIONS "
        "(no exact or supported derived counterpart is currently found; this may "
        "reflect either a true semantic difference or incomplete UMLS coverage)"
    )
    if not unresolved:
        print("  None.")
    for assertion_id, code, identity, assertions in unresolved:
        predicate, subject, object_cui = identity
        print(
            f"  {assertion_id} ({code}; {predicate}: "
            f"{describe(cache, subject)} -> {describe(cache, object_cui)})"
        )
        for assertion in assertions:
            print(f"    {_format_raw_role_assertion(cache, assertion)}")


def _role_assertion_identity(assertion) -> tuple:
    return (
        assertion.predicate,
        assertion.subject,
        assertion.object,
    )


def _format_raw_role_assertion(cache: UMLSCache, assertion) -> str:
    raw = assertion.raw
    raw_subject, raw_object = raw.subject, raw.object
    if raw.relation_attribute in {
        "has_method",
        "has_excluded_method",
        "uses_substance",
        "has_procedure_site",
        "has_procedure_device",
        "has_possibly_included_method",
    }:
        # The assertion sidecar stores normalized endpoints; restore MRREL's
        # original direction for inverse role encodings.
        raw_subject, raw_object = raw_object, raw_subject
    return (
        f"[{assertion.source}; {assertion.confidence}] "
        f"normalized {assertion.predicate}: "
        f"{describe(cache, assertion.subject)} -> {describe(cache, assertion.object)}; "
        f"raw MRREL {describe(cache, raw_subject)} "
        f"--{raw.relation}/{raw.relation_attribute}--> "
        f"{describe(cache, raw_object)} [{raw.source}]"
    )


def _role_filler_ancestry(
    taxonomy_index,
    descendant: str,
    possible_ancestor: str,
    *,
    max_depth: int,
    source_consistent_chains: bool,
) -> dict | None:
    """Return indexed is_a distance/provenance if one filler is an ancestor."""
    if source_consistent_chains:
        found = {}
        for link in taxonomy_index.parents(descendant):
            if link.source not in found:
                found[link.source] = taxonomy_index.ancestor_distances(
                    descendant, link.source, max_depth
                )
        candidates = [
            (distances[possible_ancestor], source)
            for source, distances in found.items()
            if possible_ancestor in distances
        ]
        if not candidates:
            return None
        distance = min(item[0] for item in candidates)
        return {
            "distance": distance,
            "sources": tuple(
                sorted(source for hops, source in candidates if hops == distance)
            ),
        }

    ancestry = taxonomy_index.ancestor_distance_provenance(descendant, max_depth)
    match = ancestry.get(possible_ancestor)
    if match is None:
        return None
    distance, sources = match
    return {"distance": distance, "sources": tuple(sorted(sources))}


def interactive_loop(
    cache: UMLSCache,
    taxonomy_index,
    assertion_store,
    *,
    audit_store=None,
    max_depth: int,
    max_paths: int,
    max_siblings: int,
    source_consistent_chains: bool = False,
) -> None:
    """Query the already-loaded indexes without rescanning MRREL."""
    print(
        "Interactive semantic explorer. Enter a CPT code, or use "
        "'compare CPT_A CPT_B' [compact], 'compare-compact CPT_A CPT_B', "
        "'depth N', 'paths N', 'siblings N', "
        "'audit CPT_A CPT_B', 'inventory', "
        f"'strict on|off', 'help', or 'quit'. Source-consistent chains "
        f"are {'on' if source_consistent_chains else 'off'} (collapsed by default)."
    )
    while True:
        try:
            command = input(
                f"cpt [depth={max_depth}, paths={max_paths}, "
                f"siblings={max_siblings}, strict="
                f"{'on' if source_consistent_chains else 'off'}]> "
            ).strip()
        except EOFError:
            print()
            return
        if not command:
            continue
        if command.lower() in {"quit", "exit", "q"}:
            return
        if command.lower() == "help":
            print(
                "Enter a CPT code. Commands: compare CPT_A CPT_B "
                "[compact] (or compare CPT_A CPT_B compact / "
                "compare-compact CPT_A CPT_B), depth N, "
                f"paths N, siblings N, strict on|off (currently "
                f"{'on' if source_consistent_chains else 'off'}), "
                "cui C1234567, audit CPT_A CPT_B, inventory, quit. "
                "Chains are collapsed across vocabularies by default."
            )
            continue

        parts = command.split()
        if len(parts) == 1 and parts[0].lower() == "inventory":
            if audit_store is None:
                print("Raw relation audit sidecar is unavailable.")
            else:
                show_relation_inventory(audit_store)
            continue
        if len(parts) == 3 and parts[0].lower() == "audit":
            if audit_store is None:
                print(
                    "Raw relation audit sidecar is unavailable; build it with "
                    "--build-raw-relation-audit-index."
                )
            else:
                show_raw_relation_audit(cache, audit_store, parts[1], parts[2])
            continue
        if len(parts) == 2 and parts[0].lower() in {"strict", "mixed"}:
            setting = parts[1].lower()
            if setting not in {"on", "off"}:
                print(f"Expected '{parts[0].lower()} on' or '{parts[0].lower()} off'.")
                continue
            source_consistent_chains = (
                setting == "on" if parts[0].lower() == "strict" else setting == "off"
            )
            print(
                "Source-consistent ancestor chains "
                + ("enabled." if source_consistent_chains else "disabled.")
            )
            continue
        compact_compare = (
            len(parts) == 4
            and parts[0].lower() == "compare"
            and parts[3].lower() == "compact"
        ) or (len(parts) == 3 and parts[0].lower() == "compare-compact")
        if compact_compare:
            first_code, second_code = parts[1], parts[2]
            show_taxonomy_comparison(
                cache,
                taxonomy_index,
                first_code,
                second_code,
                max_depth=max_depth,
                compact=True,
            )
            show_contrast_evidence(
                cache,
                taxonomy_index,
                assertion_store,
                audit_store,
                first_code,
                second_code,
                max_depth=max_depth,
                compact=True,
            )
            show_branch_associated_role_contrast_hypotheses(
                cache,
                assertion_store,
                taxonomy_index,
                first_code,
                second_code,
                max_depth=max_depth,
                compact=True,
            )
            continue
        if len(parts) == 3 and parts[0].lower() == "compare":
            show_taxonomy_comparison(
                cache,
                taxonomy_index,
                parts[1],
                parts[2],
                max_depth=max_depth,
                source_consistent_chains=source_consistent_chains,
            )
            show_contrast_evidence(
                cache,
                taxonomy_index,
                assertion_store,
                audit_store,
                parts[1],
                parts[2],
                max_depth=max_depth,
            )
            show_branch_associated_role_contrast_hypotheses(
                cache,
                assertion_store,
                taxonomy_index,
                parts[1],
                parts[2],
                max_depth=max_depth,
                source_consistent_chains=source_consistent_chains,
            )
            show_role_comparison(
                cache,
                assertion_store,
                taxonomy_index,
                parts[1],
                parts[2],
                max_depth=max_depth,
                source_consistent_chains=source_consistent_chains,
            )
            continue
        if len(parts) == 2 and parts[0].lower() in {"depth", "paths", "siblings"}:
            try:
                value = int(parts[1])
            except ValueError:
                print("Expected a positive integer.")
                continue
            if value < 1:
                print("Expected a positive integer.")
                continue
            if parts[0].lower() == "depth":
                max_depth = value
            elif parts[0].lower() == "paths":
                max_paths = value
            else:
                max_siblings = value
            continue

        if len(parts) == 2 and parts[0].lower() == "cui":
            anchor_cuis = [parts[1]]
            anchor_source = None
        else:
            anchor_cuis = cpt_cuis(cache, command)
            anchor_source = cpt_anchor_source(cache, command)
        if not anchor_cuis:
            print(f"No cache CUI for '{command}'.")
            continue

        print("ANCHORS")
        for cui in anchor_cuis:
            source_note = f" [{anchor_source}]" if anchor_source else ""
            print(f"  {describe(cache, cui)}{source_note}")
        show_direct_assertions(cache, assertion_store, anchor_cuis)
        show_taxonomy(
            cache,
            taxonomy_index,
            anchor_cuis,
            ancestors=True,
            siblings=True,
            max_depth=max_depth,
            max_paths=max_paths,
            max_siblings=max_siblings,
            source_consistent_chains=source_consistent_chains,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument("--cpt")
    source_group.add_argument("--cui")
    parser.add_argument(
        "--umls_cache_dir",
        default="/Users/stevenfincke/PycharmProjects/CPT_CodeModel/"
        "UMLS/cache_2026AA_kit_adamic_morePrune_undirected",
    )
    parser.add_argument(
        "--mrrel_path",
        "--mrrel-path",
        default="/Users/stevenfincke/PycharmProjects/CPT_CodeModel/"
        "UMLS/2026AA/META/MRREL.RRF",
    )
    parser.add_argument(
        "--mrconso-path",
        "--mrconso_path",
        help="Path to MRCONSO.RRF (defaults to the MRREL sibling).",
    )
    parser.add_argument(
        "--sources",
        default=",".join(sorted(INITIAL_SABS)),
        help="Comma-separated MRREL SABs to include.",
    )
    parser.add_argument(
        "--build_taxonomy_index",
        "--build-taxonomy-index",
        action="store_true",
        help="Build the directed taxonomy sidecar before exploring.",
    )
    parser.add_argument(
        "--build_assertion_index",
        "--build-assertion-index",
        action="store_true",
        help="Build the normalized direct assertion sidecar before exploring.",
    )
    parser.add_argument(
        "--build-raw-relation-audit-index",
        "--build_raw_relation_audit_index",
        action="store_true",
        help="Build the unfiltered raw MRREL audit sidecar before exploring.",
    )
    parser.add_argument(
        "--build-canonical-cpt-anchor-index",
        "--build_canonical_cpt_anchor_index",
        action="store_true",
        help="Build the canonical SAB=CPT, TTY=PT CPT anchor sidecar.",
    )
    parser.add_argument("--ancestors", action="store_true")
    parser.add_argument("--siblings", action="store_true")
    parser.add_argument("--max_depth", "--max-depth", type=int, default=6)
    parser.add_argument("--max_paths", "--max-paths", type=int, default=50)
    parser.add_argument("--max_siblings", "--max-siblings", type=int, default=25)
    parser.add_argument(
        "--source-consistent-chains",
        "--source_consistent_chains",
        action="store_true",
        help="Require every ancestor chain to use one source (default: collapsed across sources).",
    )
    parser.add_argument(
        "--allow-mixed-source-chains",
        "--allow_mixed_source_chains",
        action="store_true",
        help="Compatibility option; mixed-source collapsed chains are already the default.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Keep the cache and semantic indexes loaded for repeated CPT queries.",
    )
    args = parser.parse_args()

    cache = UMLSCache.load(args.umls_cache_dir)
    sources = frozenset(args.sources.split(","))
    mrconso_path = args.mrconso_path or default_mrconso_path(args.mrrel_path)
    canonical_anchor_path = Path(args.umls_cache_dir) / CANONICAL_CPT_PT_ANCHOR_FILE
    if args.build_canonical_cpt_anchor_index:
        canonical_cpt_anchors, index_path = build_canonical_cpt_pt_anchors(
            mrconso_path, args.umls_cache_dir
        )
        print(
            f"Built canonical CPT PT anchor index: {len(canonical_cpt_anchors):,} "
            f"codes at {index_path}"
        )
    elif canonical_anchor_path.exists():
        canonical_cpt_anchors = load_canonical_cpt_pt_anchors(args.umls_cache_dir)
    else:
        canonical_cpt_anchors = {}
    # Assertion and raw-audit builds include canonical CPT CUIs even when those
    # CUIs are absent from the retrieval graph/cache anchor set.
    if (
        args.build_assertion_index or args.build_raw_relation_audit_index
    ) and not canonical_cpt_anchors:
        canonical_cpt_anchors, index_path = build_canonical_cpt_pt_anchors(
            mrconso_path, args.umls_cache_dir
        )
        print(
            f"Built canonical CPT PT anchor index: {len(canonical_cpt_anchors):,} "
            f"codes at {index_path}"
        )
    cache.canonical_cpt_pt_anchors = canonical_cpt_anchors
    taxonomy_index = None
    if args.build_taxonomy_index:
        taxonomy_index = build_directed_taxonomy_index(
            args.mrrel_path,
            cache.cui_to_preferred_term.keys(),
            sources,
        )
        index_path = save_taxonomy_index(taxonomy_index, args.umls_cache_dir)
        print(
            f"Built directed taxonomy index: {len(taxonomy_index.parents_by_child):,} "
            f"children at {index_path}"
        )
    elif args.ancestors or args.siblings or args.interactive:
        taxonomy_index = load_taxonomy_index(args.umls_cache_dir)

    assertion_store = None
    if args.build_assertion_index:
        assertion_store, assertion_count = build_direct_assertion_store(
            args.mrrel_path,
            cache.graph_holder._node_names.member_list,
            args.umls_cache_dir,
            sources,
            (cui for cuis in canonical_cpt_anchors.values() for cui in cuis),
        )
        print(
            f"Built direct assertion index: {assertion_count:,} assertions "
            f"at {assertion_store.path}"
        )
    elif args.interactive:
        try:
            assertion_store = open_direct_assertion_store(args.umls_cache_dir)
        except FileNotFoundError as error:
            parser.error(str(error))

    audit_store = None
    if args.build_raw_relation_audit_index:
        audit_store, audit_count = build_raw_relation_audit_store(
            args.mrrel_path,
            (cui for cuis in cache.code_to_cui.values() for cui in cuis),
            args.umls_cache_dir,
            (cui for cuis in canonical_cpt_anchors.values() for cui in cuis),
        )
        print(
            f"Built raw relation audit index: {audit_count:,} rows "
            f"at {audit_store.path}"
        )
    elif args.interactive:
        try:
            audit_store = open_raw_relation_audit_store(args.umls_cache_dir)
        except FileNotFoundError as error:
            print(f"Raw relation audit unavailable: {error}")

    if args.interactive:
        try:
            interactive_loop(
                cache,
                taxonomy_index,
                assertion_store,
                audit_store=audit_store,
                max_depth=args.max_depth,
                max_paths=args.max_paths,
                max_siblings=args.max_siblings,
                source_consistent_chains=args.source_consistent_chains,
            )
        finally:
            if audit_store is not None:
                audit_store.close()
            if assertion_store is not None:
                assertion_store.close()
        return
    if not args.cpt and not args.cui:
        parser.error("one of --cpt or --cui is required unless --interactive is used")
    if assertion_store is not None:
        assertion_store.close()
    if audit_store is not None:
        audit_store.close()
    anchor_cuis = cpt_cuis(cache, args.cpt) if args.cpt else [args.cui]
    if not anchor_cuis:
        raise ValueError(f"No cache CUI for CPT {args.cpt}.")

    raw_assertions = sorted(
        set(iter_direct_assertions(args.mrrel_path, anchor_cuis, sources)),
        key=lambda value: (
            value.source,
            value.relation,
            value.relation_attribute,
            value.subject,
            value.object,
        ),
    )
    derived = {}
    for raw_assertion in raw_assertions:
        for assertion in derive_assertions(raw_assertion):
            key = (
                assertion.family,
                assertion.predicate,
                assertion.subject,
                assertion.object,
                assertion.source,
                assertion.confidence,
            )
            derived.setdefault(key, assertion)

    print("ANCHORS")
    for cui in anchor_cuis:
        label = f" [{cpt_anchor_source(cache, args.cpt)}]" if args.cpt else ""
        print(f"  {describe(cache, cui)}{label}")

    by_family = defaultdict(list)
    for assertion in derived.values():
        by_family[assertion.family].append(assertion)
    print("\nDERIVED ASSERTIONS")
    for family in sorted(by_family):
        print(f"\n{family.upper()}")
        for assertion in sorted(
            by_family[family],
            key=lambda value: (value.predicate, value.subject, value.object),
        ):
            print(
                f"  [{assertion.confidence}] {assertion.predicate}: "
                f"{describe(cache, assertion.subject)} -> "
                f"{describe(cache, assertion.object)} "
                f"({assertion.source} {assertion.raw.relation}:{assertion.raw.relation_attribute})"
            )

    deferred_presentation = [
        raw_assertion
        for raw_assertion in raw_assertions
        if raw_assertion.relation_attribute in PRESENTATION_RELATIONS
        and raw_assertion.subject == raw_assertion.object
    ]
    if deferred_presentation:
        print("\nDEFERRED ATOM-LEVEL PRESENTATION ASSERTIONS")
        for assertion in deferred_presentation:
            print(
                f"  {describe(cache, assertion.subject)} -- "
                f"{assertion.relation}:{assertion.relation_attribute}:{assertion.source} -> itself"
            )

    unclassified = [
        raw_assertion
        for raw_assertion in raw_assertions
        if not derive_assertions(raw_assertion)
        and raw_assertion not in deferred_presentation
    ]
    if unclassified:
        print("\nUNCLASSIFIED RAW ASSERTIONS")
        for assertion in unclassified:
            print(
                f"  {describe(cache, assertion.subject)} -- "
                f"{assertion.relation}:{assertion.relation_attribute}:{assertion.source} -> "
                f"{describe(cache, assertion.object)}"
            )

    if args.ancestors or args.siblings:
        show_taxonomy(
            cache,
            taxonomy_index,
            anchor_cuis,
            ancestors=args.ancestors,
            siblings=args.siblings,
            max_depth=args.max_depth,
            max_paths=args.max_paths,
            max_siblings=args.max_siblings,
            source_consistent_chains=args.source_consistent_chains,
        )


if __name__ == "__main__":
    main()
