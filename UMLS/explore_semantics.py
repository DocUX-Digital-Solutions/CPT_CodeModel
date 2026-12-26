"""Show raw and normalized local semantic assertions for a CPT or CUI."""

import argparse
from collections import defaultdict
from pathlib import Path

from ml_util.umls.graph_umls import UMLSCache

from UMLS.semantic_inventory import (
    INITIAL_SABS,
    PRESENTATION_RELATIONS,
    build_directed_taxonomy_index,
    derive_assertions,
    iter_direct_assertions,
    load_taxonomy_index,
    save_taxonomy_index,
)


def describe(cache: UMLSCache, cui: str) -> str:
    return (
        f"{cui} [{cache.source_identifier_for_cui(cui)}] "
        f"'{cache.cui_to_preferred_term.get(cui, 'NO DESCRIPTION')}'"
    )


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
) -> None:
    if ancestors:
        print("\nANCESTOR PATHS")
        for anchor in anchor_cuis:
            paths = taxonomy_index.ancestor_paths(
                anchor,
                max_depth=max_depth,
                max_paths=max_paths,
            )
            if not paths:
                print(f"  No indexed ancestor path for {describe(cache, anchor)}")
                continue
            for path_number, path in enumerate(paths, start=1):
                print(f"  Path {path_number}: {describe(cache, anchor)}")
                for link in path:
                    print(
                        f"    --is_a [{link.source}; {link.confidence}; "
                        f"{link.relation}:{link.relation_attribute}]--> "
                        f"{describe(cache, link.parent)}"
                    )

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


def interactive_loop(
    cache: UMLSCache,
    taxonomy_index,
    *,
    max_depth: int,
    max_paths: int,
    max_siblings: int,
) -> None:
    """Query the already-loaded taxonomy index without rescanning MRREL."""
    print(
        "Interactive taxonomy explorer. Enter a CPT code, or use "
        "'depth N', 'paths N', 'siblings N', 'help', or 'quit'."
    )
    while True:
        try:
            command = input(
                f"cpt [depth={max_depth}, paths={max_paths}, siblings={max_siblings}]> "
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
                "Enter a CPT code. Commands: depth N, paths N, siblings N, "
                "cui C1234567, quit."
            )
            continue

        parts = command.split()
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
        else:
            anchor_cuis = sorted(cache.code_to_cui.get(command, ()))
        if not anchor_cuis:
            print(f"No cache CUI for '{command}'.")
            continue

        print("ANCHORS")
        for cui in anchor_cuis:
            print(f"  {describe(cache, cui)}")
        show_taxonomy(
            cache,
            taxonomy_index,
            anchor_cuis,
            ancestors=True,
            siblings=True,
            max_depth=max_depth,
            max_paths=max_paths,
            max_siblings=max_siblings,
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
        default="/Users/stevenfincke/PycharmProjects/CPT_CodeModel/"
        "UMLS/2026AA/META/MRREL.RRF",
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
    parser.add_argument("--ancestors", action="store_true")
    parser.add_argument("--siblings", action="store_true")
    parser.add_argument("--max_depth", "--max-depth", type=int, default=6)
    parser.add_argument("--max_paths", "--max-paths", type=int, default=50)
    parser.add_argument("--max_siblings", "--max-siblings", type=int, default=25)
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Keep the cache and taxonomy index loaded for repeated CPT queries.",
    )
    args = parser.parse_args()

    cache = UMLSCache.load(args.umls_cache_dir)
    sources = frozenset(args.sources.split(","))
    taxonomy_index = None
    if args.build_taxonomy_index:
        taxonomy_index = build_directed_taxonomy_index(
            args.mrrel_path,
            cache.graph_holder._node_names.member_list,
            sources,
        )
        index_path = save_taxonomy_index(taxonomy_index, args.umls_cache_dir)
        print(
            f"Built directed taxonomy index: {len(taxonomy_index.parents_by_child):,} "
            f"children at {index_path}"
        )
    elif args.ancestors or args.siblings or args.interactive:
        taxonomy_index = load_taxonomy_index(args.umls_cache_dir)

    if args.interactive:
        interactive_loop(
            cache,
            taxonomy_index,
            max_depth=args.max_depth,
            max_paths=args.max_paths,
            max_siblings=args.max_siblings,
        )
        return
    if not args.cpt and not args.cui:
        parser.error("one of --cpt or --cui is required unless --interactive is used")
    anchor_cuis = (
        sorted(cache.code_to_cui.get(args.cpt, ())) if args.cpt else [args.cui]
    )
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
        print(f"  {describe(cache, cui)}")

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
        )


if __name__ == "__main__":
    main()
