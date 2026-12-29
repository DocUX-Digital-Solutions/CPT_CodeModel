"""Directed, source-qualified semantic assertions mined from MRREL."""

import csv
import pickle
import sqlite3
import sys
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


INITIAL_SABS = frozenset({"CPT", "MEDCIN", "SNOMEDCT_US"})
TAXONOMY_INDEX_FILE = "directed_taxonomy_v1.pkl"
CANONICAL_CPT_PT_ANCHOR_FILE = "canonical_cpt_pt_anchors_v1.pkl"
DIRECT_ASSERTION_DB_FILE = "direct_assertions_v5.sqlite"
RAW_RELATION_AUDIT_DB_FILE = "raw_mrrel_audit_v2.sqlite"
PRESENTATION_RELATIONS = frozenset(
    {
        "clinician_form_of",
        "consumer_friendly_form_of",
        "has_clinician_form",
        "has_consumer_friendly_form",
        "expanded_form_of",
        "has_expanded_form",
    }
)


def default_mrconso_path(mrrel_path: str | Path) -> Path:
    """Derive MRCONSO.RRF from an MRREL.RRF sibling META directory."""
    mrrel_path = Path(mrrel_path)
    return mrrel_path.with_name("MRCONSO.RRF")


def build_canonical_cpt_pt_anchors(
    mrconso_path: str | Path,
    cache_dir: str | Path,
) -> tuple[dict[str, tuple[str, ...]], Path]:
    """Build CPT-code anchors from canonical SAB=CPT, TTY=PT MRCONSO atoms."""
    anchors: dict[str, set[str]] = defaultdict(set)
    previous_field_limit = csv.field_size_limit()
    csv.field_size_limit(sys.maxsize)
    try:
        with open(mrconso_path, encoding="utf-8") as handle:
            for row in csv.reader(handle, delimiter="|"):
                if len(row) < 14 or row[11] != "CPT" or row[12] != "PT":
                    continue
                code, cui = row[13], row[0]
                if code and cui:
                    anchors[code].add(cui)
    finally:
        csv.field_size_limit(previous_field_limit)

    canonical_anchors = {
        code: tuple(sorted(cuis)) for code, cuis in sorted(anchors.items())
    }
    path = Path(cache_dir) / CANONICAL_CPT_PT_ANCHOR_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as output:
        pickle.dump(canonical_anchors, output, protocol=pickle.HIGHEST_PROTOCOL)
    return canonical_anchors, path


def load_canonical_cpt_pt_anchors(cache_dir: str | Path) -> dict[str, tuple[str, ...]]:
    """Load the separate canonical CPT anchor index."""
    path = Path(cache_dir) / CANONICAL_CPT_PT_ANCHOR_FILE
    with open(path, "rb") as handle:
        anchors = pickle.load(handle)
    return {code: tuple(cuis) for code, cuis in anchors.items()}


def _canonical_cpt_anchor_cuis(cache_dir: str | Path) -> tuple[str, ...]:
    path = Path(cache_dir) / CANONICAL_CPT_PT_ANCHOR_FILE
    if not path.exists():
        return ()
    return tuple(
        cui
        for cuis in load_canonical_cpt_pt_anchors(cache_dir).values()
        for cui in cuis
    )


@dataclass(frozen=True)
class RawAssertion:
    subject: str
    relation: str
    object: str
    relation_attribute: str
    source: str


@dataclass(frozen=True)
class SemanticAssertion:
    family: str
    predicate: str
    subject: str
    object: str
    source: str
    confidence: str
    raw: RawAssertion
    comparison_role: str | None = None
    modality: str | None = None


def _base_comparison_role(predicate: str) -> str:
    """Map normalized role predicates to the role shared across modalities."""
    return {
        "has_procedure_site": "procedure_site",
        "possibly_has_procedure_site": "procedure_site",
        "has_procedure_device": "procedure_device",
        "has_method": "method",
        "possibly_has_method": "method",
        "has_excluded_method": "method",
        "uses_substance": "substance",
    }.get(predicate, predicate)


@dataclass(frozen=True)
class RelationPolicy:
    """A reviewed normalization policy for one source relationship encoding."""

    relation: str
    relation_attribute: str
    predicate: str
    reverse: bool
    modality: str
    evidence_tier: str = "primary"
    sources: frozenset[str] = INITIAL_SABS
    comparison_role: str = ""

    def __post_init__(self):
        if not self.comparison_role:
            object.__setattr__(
                self, "comparison_role", _base_comparison_role(self.predicate)
            )


PROCEDURE_ROLE_POLICIES = (
    RelationPolicy("RO", "procedure_site_of", "has_procedure_site", False, "required"),
    RelationPolicy("RO", "has_procedure_site", "has_procedure_site", True, "required"),
    RelationPolicy("RO", "method_of", "has_method", False, "required"),
    RelationPolicy("RO", "has_method", "has_method", True, "required"),
    RelationPolicy(
        "RO", "procedure_device_of", "has_procedure_device", False, "required"
    ),
    RelationPolicy(
        "RO", "has_procedure_device", "has_procedure_device", True, "required"
    ),
    RelationPolicy(
        "RO",
        "method_of_possibly_included",
        "possibly_has_method",
        False,
        "possible",
    ),
    RelationPolicy(
        "RO",
        "has_possibly_included_method",
        "possibly_has_method",
        True,
        "possible",
    ),
    RelationPolicy(
        "RO",
        "procedure_site_of_possibly_included",
        "possibly_has_procedure_site",
        False,
        "possible",
    ),
    RelationPolicy(
        "RO",
        "has_possibly_included_procedure_site",
        "possibly_has_procedure_site",
        True,
        "possible",
    ),
    *(
        policy
        for source in ("CPT", "SNOMEDCT_US", "MEDCIN")
        for policy in (
            RelationPolicy(
                "RO",
                "method_of_excluded",
                "has_excluded_method",
                False,
                "excluded",
                sources=frozenset({source}),
            ),
            RelationPolicy(
                "RO",
                "has_excluded_method",
                "has_excluded_method",
                True,
                "excluded",
                sources=frozenset({source}),
            ),
            RelationPolicy(
                "RO",
                "substance_used_by",
                "uses_substance",
                False,
                "required",
                sources=frozenset({source}),
            ),
            RelationPolicy(
                "RO",
                "uses_substance",
                "uses_substance",
                True,
                "required",
                sources=frozenset({source}),
            ),
        )
    ),
)


@dataclass(frozen=True)
class TaxonomyLink:
    """One normalized child --is_a--> parent assertion."""

    parent: str
    source: str
    confidence: str
    relation: str
    relation_attribute: str


@dataclass(frozen=True)
class DirectedTaxonomyIndex:
    """Persistent directed hierarchy, indexed in both directions."""

    parents_by_child: dict[str, tuple[TaxonomyLink, ...]]
    children_by_parent: dict[str, tuple[str, ...]]

    def parents(self, cui: str) -> tuple[TaxonomyLink, ...]:
        return self.parents_by_child.get(cui, ())

    def children(self, cui: str) -> tuple[str, ...]:
        return self.children_by_parent.get(cui, ())

    def ancestor_distances(
        self,
        cui: str,
        source: str,
        max_depth: int,
    ) -> dict[str, int]:
        """Return minimum ancestor hop distances through one source only."""
        distances = {}
        frontier = deque([(cui, 0)])
        visited = {cui}
        while frontier:
            current, depth = frontier.popleft()
            if depth >= max_depth:
                continue
            for link in self.parents(current):
                if link.source != source or link.parent in visited:
                    continue
                visited.add(link.parent)
                ancestor_depth = depth + 1
                distances[link.parent] = ancestor_depth
                frontier.append((link.parent, ancestor_depth))
        return distances

    def ancestor_distance_provenance(
        self,
        cui: str,
        max_depth: int,
    ) -> dict[str, tuple[int, frozenset[str]]]:
        """Return minimum ancestor distances across sources and their provenance.

        Traversal is breadth-first, so each CUI is expanded at its minimum
        distance. Equal-length paths union their edge sources, while the
        visited-distance map prevents taxonomy cycles from being followed
        indefinitely.
        """
        distances = {cui: 0}
        sources_by_ancestor: dict[str, set[str]] = {cui: set()}
        frontier = deque([cui])
        while frontier:
            current = frontier.popleft()
            depth = distances[current]
            if depth >= max_depth:
                continue
            ancestor_depth = depth + 1
            for link in self.parents(current):
                previous_depth = distances.get(link.parent)
                if previous_depth is None or ancestor_depth < previous_depth:
                    distances[link.parent] = ancestor_depth
                    sources_by_ancestor[link.parent] = sources_by_ancestor[current] | {
                        link.source
                    }
                    frontier.append(link.parent)
                elif ancestor_depth == previous_depth:
                    sources_by_ancestor[link.parent].update(
                        sources_by_ancestor[current] | {link.source}
                    )

        return {
            ancestor: (distance, frozenset(sources_by_ancestor[ancestor]))
            for ancestor, distance in distances.items()
            if ancestor != cui
        }

    def ancestor_distances_across_sources(
        self,
        cui: str,
        max_depth: int,
    ) -> dict[str, int]:
        """Return minimum ancestor hop distances using links from any source."""
        return {
            ancestor: distance
            for ancestor, (distance, _) in self.ancestor_distance_provenance(
                cui, max_depth
            ).items()
        }

    def shortest_ancestor_path(
        self,
        cui: str,
        ancestor: str,
        max_depth: int,
        source_consistent_chains: bool = False,
    ) -> tuple[TaxonomyLink, ...] | None:
        """Return one minimum-hop path from ``cui`` to ``ancestor``.

        Sources may change between links by default. When
        ``source_consistent_chains`` is true, every link in the path must come
        from the same source. Breadth-first traversal makes the returned path
        minimum length, and visited states keep cycles from being followed
        indefinitely. ``None`` means no path was found within ``max_depth``;
        the path from a CUI to itself is the empty tuple.
        """
        if cui == ancestor:
            return ()

        frontier = deque([(cui, (), None)])
        visited = {(cui, None)} if source_consistent_chains else {cui}
        while frontier:
            current, path, chain_source = frontier.popleft()
            if len(path) >= max_depth:
                continue
            for link in self.parents(current):
                if (
                    source_consistent_chains
                    and chain_source is not None
                    and link.source != chain_source
                ):
                    continue
                next_path = path + (link,)
                if link.parent == ancestor:
                    return next_path

                next_source = chain_source or link.source
                state = (
                    (link.parent, next_source)
                    if source_consistent_chains
                    else link.parent
                )
                if state in visited:
                    continue
                visited.add(state)
                frontier.append((link.parent, next_path, next_source))

        return None

    def ancestor_paths(
        self,
        cui: str,
        max_depth: int,
        max_paths: int = 50,
        source_consistent_chains: bool = False,
        allow_mixed_source_chains: bool | None = None,
    ) -> tuple[tuple[TaxonomyLink, ...], ...]:
        """Return cycle-safe paths, collapsing sources by default.

        ``allow_mixed_source_chains`` is retained for callers of the earlier
        API; when provided, it takes precedence over
        ``source_consistent_chains``.
        """
        if allow_mixed_source_chains is not None:
            source_consistent_chains = not allow_mixed_source_chains

        completed = []
        frontier = [(cui, (), frozenset({cui}), None)]
        while frontier and len(completed) < max_paths:
            current, path, seen, chain_source = frontier.pop(0)
            parents = self.parents(current)
            if not parents or len(path) >= max_depth:
                if path:
                    completed.append(path)
                continue
            continuations = []
            for link in parents:
                if link.parent in seen:
                    continue
                if (
                    source_consistent_chains
                    and chain_source is not None
                    and link.source != chain_source
                ):
                    continue
                continuations.append(link)
            if not continuations:
                if path:
                    completed.append(path)
                continue
            for link in continuations:
                frontier.append(
                    (
                        link.parent,
                        path + (link,),
                        seen | {link.parent},
                        chain_source or link.source,
                    )
                )
        return tuple(completed)


def iter_direct_assertions(
    mrrel_path: str | Path,
    anchor_cuis: Iterable[str],
    sources: Iterable[str] = INITIAL_SABS,
) -> Iterable[RawAssertion]:
    """Yield source-filtered MRREL assertions touching an anchor CUI."""
    anchor_cuis = frozenset(anchor_cuis)
    sources = frozenset(sources)
    with open(mrrel_path, encoding="utf-8") as handle:
        for row in csv.reader(handle, delimiter="|"):
            subject, relation, object, relation_attribute, source = (
                row[0],
                row[3],
                row[4],
                row[7],
                row[10],
            )
            if source in sources and (subject in anchor_cuis or object in anchor_cuis):
                yield RawAssertion(
                    subject=subject,
                    relation=relation,
                    object=object,
                    relation_attribute=relation_attribute,
                    source=source,
                )


def _source_confidence(source: str) -> str:
    if source in {"CPT", "SNOMEDCT_US"}:
        return "high"
    if source == "MEDCIN":
        return "provisional"
    return "unreviewed"


def derive_assertions(raw: RawAssertion) -> tuple[SemanticAssertion, ...]:
    """Normalize only relationships whose direction and interpretation are explicit.

    Unrecognized assertions stay available in the raw inventory; they are not
    silently treated as semantic evidence.
    """
    confidence = _source_confidence(raw.source)

    def derived(
        family: str,
        predicate: str,
        subject: str,
        object: str,
        *,
        comparison_role: str | None = None,
        modality: str | None = None,
    ):
        return SemanticAssertion(
            family=family,
            predicate=predicate,
            subject=subject,
            object=object,
            source=raw.source,
            confidence=confidence,
            raw=raw,
            comparison_role=comparison_role,
            modality=modality,
        )

    # CHD:isa and PAR:inverse_isa are reciprocal encodings. Both normalize to
    # child --is_a--> parent, but their subject/object orientation differs.
    if raw.relation == "CHD" and raw.relation_attribute == "isa":
        return (derived("taxonomy", "is_a", raw.object, raw.subject),)
    if raw.relation == "PAR" and raw.relation_attribute == "inverse_isa":
        return (derived("taxonomy", "is_a", raw.subject, raw.object),)

    for policy in PROCEDURE_ROLE_POLICIES:
        if (
            raw.source in policy.sources
            and raw.relation == policy.relation
            and raw.relation_attribute == policy.relation_attribute
        ):
            subject, object = (
                (raw.object, raw.subject)
                if policy.reverse
                else (raw.subject, raw.object)
            )
            return (
                derived(
                    "procedure_role",
                    policy.predicate,
                    subject,
                    object,
                    comparison_role=policy.comparison_role,
                    modality=policy.modality,
                ),
            )

    if raw.relation == "RO" and raw.relation_attribute == "do_not_code_with":
        subject, object = sorted((raw.subject, raw.object))
        return (derived("billing_constraint", "cannot_bill_with", subject, object),)

    if raw.relation_attribute in PRESENTATION_RELATIONS:
        subject, object = sorted((raw.subject, raw.object))
        if subject == object:
            # CUI-level self-links cannot distinguish presentation variants.
            # Atom-level text handling can recover those variants later.
            return ()
        return (derived("presentation", "presentation_variant", subject, object),)

    return ()


def build_directed_taxonomy_index(
    mrrel_path: str | Path,
    valid_cuis: Iterable[str],
    sources: Iterable[str] = INITIAL_SABS,
) -> DirectedTaxonomyIndex:
    """Build a normalized hierarchy from directional MRREL assertions."""
    valid_cuis = frozenset(valid_cuis)
    parent_links = defaultdict(dict)

    for raw in iter_direct_assertions(mrrel_path, valid_cuis, sources):
        for assertion in derive_assertions(raw):
            if (
                assertion.family != "taxonomy"
                or assertion.subject not in valid_cuis
                or assertion.object not in valid_cuis
            ):
                continue
            link = TaxonomyLink(
                parent=assertion.object,
                source=assertion.source,
                confidence=assertion.confidence,
                relation=raw.relation,
                relation_attribute=raw.relation_attribute,
            )
            parent_links[assertion.subject][(link.parent, link.source)] = link

    parents_by_child = {
        child: tuple(
            sorted(
                links.values(),
                key=lambda link: (link.parent, link.source, link.relation),
            )
        )
        for child, links in parent_links.items()
    }
    children_by_parent = defaultdict(set)
    for child, links in parents_by_child.items():
        for link in links:
            children_by_parent[link.parent].add(child)
    return DirectedTaxonomyIndex(
        parents_by_child=parents_by_child,
        children_by_parent={
            parent: tuple(sorted(children))
            for parent, children in children_by_parent.items()
        },
    )


def save_taxonomy_index(
    index: DirectedTaxonomyIndex,
    cache_dir: str | Path,
) -> Path:
    path = Path(cache_dir) / TAXONOMY_INDEX_FILE
    with open(path, "wb") as handle:
        pickle.dump(index, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_taxonomy_index(cache_dir: str | Path) -> DirectedTaxonomyIndex:
    path = Path(cache_dir) / TAXONOMY_INDEX_FILE
    with open(path, "rb") as handle:
        return pickle.load(handle)


class DirectAssertionStore:
    """SQLite-backed normalized direct assertions for fast local inspection."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.connection = sqlite3.connect(self.path)

    def close(self) -> None:
        self.connection.close()

    def assertions_for_cui(self, cui: str) -> tuple[SemanticAssertion, ...]:
        rows = self.connection.execute(
            """
            SELECT family, predicate, comparison_role, modality, subject, object,
                   source, confidence, relation, relation_attribute
            FROM assertion
            WHERE subject = ? OR object = ?
            ORDER BY family, predicate, subject, object, source
            """,
            (cui, cui),
        )
        return tuple(
            SemanticAssertion(
                family=family,
                predicate=predicate,
                subject=subject,
                object=object,
                source=source,
                confidence=confidence,
                raw=RawAssertion(
                    subject=subject,
                    relation=relation,
                    object=object,
                    relation_attribute=relation_attribute,
                    source=source,
                ),
                comparison_role=comparison_role or None,
                modality=modality or None,
            )
            for (
                family,
                predicate,
                comparison_role,
                modality,
                subject,
                object,
                source,
                confidence,
                relation,
                relation_attribute,
            ) in rows
        )


@dataclass(frozen=True)
class RawRelationRecord:
    """Selected, unnormalized fields from one MRREL row."""

    cui1: str
    rel: str
    cui2: str
    rela: str
    sab: str
    rui: str
    srui: str
    sl: str
    suppress: str


@dataclass(frozen=True)
class RelationInventoryEntry:
    """Count of a raw REL/RELA/SAB combination in an audit sidecar."""

    rel: str
    rela: str
    sab: str
    count: int


class RawRelationAuditStore:
    """SQLite-backed, unfiltered MRREL rows touching the supplied anchors."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.connection = sqlite3.connect(self.path)

    def close(self) -> None:
        self.connection.close()

    def relations_for_cui(self, cui: str) -> tuple[RawRelationRecord, ...]:
        rows = self.connection.execute(
            """
            SELECT cui1, rel, cui2, rela, sab, rui, srui, sl, suppress
            FROM raw_relation
            WHERE cui1 = ? OR cui2 = ?
            ORDER BY rowid
            """,
            (cui, cui),
        )
        return tuple(
            RawRelationRecord(
                cui1=cui1,
                rel=relation,
                cui2=cui2,
                rela=relation_attribute,
                sab=source,
                rui=rui,
                srui=srui,
                sl=source_of_relationship,
                suppress=suppress,
            )
            for (
                cui1,
                relation,
                cui2,
                relation_attribute,
                source,
                rui,
                srui,
                source_of_relationship,
                suppress,
            ) in rows
        )

    def relation_inventory(self) -> tuple[RelationInventoryEntry, ...]:
        rows = self.connection.execute(
            """
            SELECT rel, rela, sab, COUNT(*)
            FROM raw_relation
            GROUP BY rel, rela, sab
            ORDER BY rel, rela, sab
            """
        )
        return tuple(
            RelationInventoryEntry(
                rel=relation,
                rela=relation_attribute,
                sab=source,
                count=count,
            )
            for relation, relation_attribute, source, count in rows
        )


def build_raw_relation_audit_store(
    mrrel_path: str | Path,
    anchor_cuis: Iterable[str],
    cache_dir: str | Path,
    canonical_cpt_anchor_cuis: Iterable[str] | None = None,
) -> tuple[RawRelationAuditStore, int]:
    """Build an audit sidecar from every MRREL row touching an anchor CUI."""
    if canonical_cpt_anchor_cuis is None:
        canonical_cpt_anchor_cuis = _canonical_cpt_anchor_cuis(cache_dir)
    anchor_cuis = frozenset(anchor_cuis) | frozenset(canonical_cpt_anchor_cuis)
    path = Path(cache_dir) / RAW_RELATION_AUDIT_DB_FILE
    if path.exists():
        path.unlink()
    store = RawRelationAuditStore(path)
    connection = store.connection
    connection.executescript(
        """
        CREATE TABLE raw_relation (
            cui1 TEXT NOT NULL,
            rel TEXT NOT NULL,
            cui2 TEXT NOT NULL,
            rela TEXT NOT NULL,
            sab TEXT NOT NULL,
            rui TEXT NOT NULL,
            srui TEXT NOT NULL,
            sl TEXT NOT NULL,
            suppress TEXT NOT NULL
        );
        CREATE INDEX raw_relation_cui1_idx ON raw_relation(cui1);
        CREATE INDEX raw_relation_cui2_idx ON raw_relation(cui2);
        """
    )

    count = 0
    with open(mrrel_path, encoding="utf-8") as handle:
        for row in csv.reader(handle, delimiter="|"):
            cui1, relation, cui2 = row[0], row[3], row[4]
            if cui1 not in anchor_cuis and cui2 not in anchor_cuis:
                continue
            connection.execute(
                """
                INSERT INTO raw_relation (
                    cui1, rel, cui2, rela, sab, rui, srui, sl, suppress
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cui1,
                    relation,
                    cui2,
                    row[7],
                    row[10],
                    row[8],
                    row[9],
                    row[11],
                    row[14],
                ),
            )
            count += 1
    connection.commit()
    return store, count


def open_raw_relation_audit_store(cache_dir: str | Path) -> RawRelationAuditStore:
    path = Path(cache_dir) / RAW_RELATION_AUDIT_DB_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"Missing raw relation audit sidecar: {path}. "
            "Run with --build-raw-relation-audit first."
        )
    return RawRelationAuditStore(path)


def build_direct_assertion_store(
    mrrel_path: str | Path,
    valid_cuis: Iterable[str],
    cache_dir: str | Path,
    sources: Iterable[str] = INITIAL_SABS,
    canonical_cpt_anchor_cuis: Iterable[str] | None = None,
) -> tuple[DirectAssertionStore, int]:
    """Build a queryable sidecar for normalized non-taxonomic assertions."""
    if canonical_cpt_anchor_cuis is None:
        canonical_cpt_anchor_cuis = _canonical_cpt_anchor_cuis(cache_dir)
    # These remain the retrieval graph anchors plus canonical CPT anchors only;
    # do not expand this store to all UMLS CUIs.
    valid_cuis = frozenset(valid_cuis) | frozenset(canonical_cpt_anchor_cuis)
    path = Path(cache_dir) / DIRECT_ASSERTION_DB_FILE
    if path.exists():
        path.unlink()
    store = DirectAssertionStore(path)
    connection = store.connection
    connection.executescript(
        """
        CREATE TABLE assertion (
            family TEXT NOT NULL,
            predicate TEXT NOT NULL,
            comparison_role TEXT NOT NULL,
            modality TEXT NOT NULL,
            subject TEXT NOT NULL,
            object TEXT NOT NULL,
            source TEXT NOT NULL,
            confidence TEXT NOT NULL,
            relation TEXT NOT NULL,
            relation_attribute TEXT NOT NULL,
            UNIQUE (
                family, predicate, comparison_role, modality,
                subject, object, source, confidence
            )
        );
        CREATE INDEX assertion_subject_idx ON assertion(subject);
        CREATE INDEX assertion_object_idx ON assertion(object);
        """
    )

    count = 0
    for raw in iter_direct_assertions(mrrel_path, valid_cuis, sources):
        for assertion in derive_assertions(raw):
            if assertion.family == "taxonomy" or (
                assertion.subject not in valid_cuis
                and assertion.object not in valid_cuis
            ):
                continue
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO assertion (
                    family, predicate, comparison_role, modality, subject, object,
                    source, confidence, relation, relation_attribute
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    assertion.family,
                    assertion.predicate,
                    assertion.comparison_role or "",
                    assertion.modality or "",
                    assertion.subject,
                    assertion.object,
                    assertion.source,
                    assertion.confidence,
                    raw.relation,
                    raw.relation_attribute,
                ),
            )
            count += cursor.rowcount
    connection.commit()
    return store, count


def open_direct_assertion_store(cache_dir: str | Path) -> DirectAssertionStore:
    path = Path(cache_dir) / DIRECT_ASSERTION_DB_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"Missing direct assertion sidecar: {path}. "
            "Run with --build-assertion-index first."
        )
    return DirectAssertionStore(path)
