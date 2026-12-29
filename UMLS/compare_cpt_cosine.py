"""Sample semantically compact CPT comparisons from a SentenceEncoder cossim matrix.

The cosine artifact is traversed through NumPy's read-only memmap. Per-code-pair
maxima are held in a temporary disk-backed triangular array, not a dense matrix
or an in-memory list of every passing candidate.
"""

import argparse
from contextlib import redirect_stdout
import io
import json
import math
import pickle
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from UMLS import explore_semantics
from UMLS.semantic_inventory import (
    CANONICAL_CPT_PT_ANCHOR_FILE,
    TAXONOMY_INDEX_FILE,
    load_canonical_cpt_pt_anchors,
    load_taxonomy_index,
    open_direct_assertion_store,
    open_raw_relation_audit_store,
)


DEFAULT_EMBEDDING_DIR = (
    _REPO_ROOT / "scripts/UMLS_cpt_MS-MARCO_all_2/"
    "SVD_l2False_centered_0.99_0.99_0.98_reduce_False"
)
DEFAULT_UMLS_CACHE_DIR = (
    _REPO_ROOT / "UMLS/cache_2026AA_kit_adamic_morePrune_undirected"
)
DEFAULT_CPT_REGEX = r"(?:\d{5}|\d{4}[A-Z])"
CALIBRATION_QUANTILES = (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)


class _CacheView:
    """The read-only subset of UMLSCache used by compact semantic comparisons."""

    def __init__(self, cache_dir: Path):
        for attribute, filename in (
            ("code_to_cui", "code_to_cui.pkl"),
            ("cui_to_preferred_term", "cui_to_preferred_term.pkl"),
            ("cui_to_terms", "cui_to_terms.pkl"),
            ("sab_for_cui", "sab_for_cui.pkl"),
        ):
            with (cache_dir / filename).open("rb") as handle:
                setattr(self, attribute, pickle.load(handle))
        self.sab_for_cui = {
            cui: ", ".join(value) if not isinstance(value, str) else value
            for cui, value in self.sab_for_cui.items()
        }


def _load_cache_view(cache_dir: Path):
    # UMLSCache's persisted code_to_cui mapping is the source of truth. Read only
    # fields the actual compact explorer functions need; do not load its graph.
    return _CacheView(cache_dir)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Sample distinct CPT code pairs by maximum description-row cosine, "
            "then print each pair's compact UMLS semantic comparison. With no "
            "similarity threshold or quantile, report calibration quantiles only."
        )
    )
    parser.add_argument("--embedding-dir", type=Path, default=DEFAULT_EMBEDDING_DIR)
    parser.add_argument("--umls-cache-dir", type=Path, default=DEFAULT_UMLS_CACHE_DIR)
    parser.add_argument(
        "--output-file",
        default="-",
        help="Output path; '-' (the default) writes to stdout.",
    )
    parser.add_argument(
        "--cpt-code-regex",
        default=DEFAULT_CPT_REGEX,
        help=(
            "Regular expression full-matched against both pair codes "
            f"(default: {DEFAULT_CPT_REGEX!r})."
        ),
    )
    threshold_group = parser.add_mutually_exclusive_group()
    threshold_group.add_argument("--min-similarity", type=float)
    threshold_group.add_argument("--similarity-quantile", type=float)
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--sampling-strategy",
        choices=("random", "score-stratified"),
        default="random",
        help=(
            "Candidate selection method. 'random' preserves the existing "
            "uniform threshold-passing sample; 'score-stratified' balances "
            "the sample across threshold-conditioned cosine quartiles."
        ),
    )
    parser.add_argument(
        "--review-jsonl-file",
        type=Path,
        help=(
            "Optional JSONL review corpus. The normal text output is unchanged; "
            "each record retains pair metadata, canonical anchors, descriptions, "
            "and the compact raw-provenance-backed evidence text."
        ),
    )
    parser.add_argument("--max-ancestor-scan-hops", type=int, default=6)
    parser.add_argument("--source-consistent-chains", action="store_true")
    parser.add_argument(
        "--flag-distant-nca-hops",
        type=int,
        help="Flag DISTANT_NCA when NCA_MAX_HOPS exceeds this value.",
    )
    parser.add_argument(
        "--flag-hub-child-degree",
        type=int,
        help="Flag HUB_NCA when NCA_CHILD_DEGREE exceeds this value.",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=32,
        help="Number of source description rows read per matrix block (default: 32).",
    )
    args = parser.parse_args(argv)
    try:
        args.code_regex = re.compile(args.cpt_code_regex)
    except re.error as error:
        parser.error(f"invalid --cpt-code-regex: {error}")
    if args.sample_size < 0:
        parser.error("--sample-size must be non-negative")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.max_ancestor_scan_hops < 0:
        parser.error("--max-ancestor-scan-hops must be non-negative")
    if args.block_size < 1:
        parser.error("--block-size must be positive")
    if args.similarity_quantile is not None and not (
        0.0 <= args.similarity_quantile <= 1.0
    ):
        parser.error("--similarity-quantile must be between 0 and 1")
    if args.min_similarity is not None and not math.isfinite(args.min_similarity):
        parser.error("--min-similarity must be finite")
    if args.flag_distant_nca_hops is not None and args.flag_distant_nca_hops < 0:
        parser.error("--flag-distant-nca-hops must be non-negative")
    if args.flag_hub_child_degree is not None and args.flag_hub_child_degree < 0:
        parser.error("--flag-hub-child-degree must be non-negative")
    return args


def _load_artifact(embedding_dir: Path):
    matrix_path = embedding_dir / "cossim_matrix.npy"
    texts_path = embedding_dir / "embedding_texts.json"
    if not matrix_path.is_file():
        raise FileNotFoundError(f"cosine matrix not found: {matrix_path}")
    if not texts_path.is_file():
        raise FileNotFoundError(f"embedding texts not found: {texts_path}")

    # SentenceEncoder writes JSONL: a labels array followed by a descriptions array.
    with texts_path.open(encoding="utf-8") as handle:
        try:
            labels = json.loads(next(handle))
            descriptions = json.loads(next(handle))
        except (StopIteration, json.JSONDecodeError) as error:
            raise ValueError(
                f"{texts_path} must contain labels and descriptions JSON arrays "
                "on its first two lines"
            ) from error
    if not isinstance(labels, list) or not isinstance(descriptions, list):
        raise ValueError("embedding_texts.json lines must each contain a JSON array")
    if len(labels) != len(descriptions):
        raise ValueError(
            f"labels/descriptions length mismatch: {len(labels)} vs {len(descriptions)}"
        )

    matrix = np.load(matrix_path, mmap_mode="r")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"cosine matrix must be square, got {matrix.shape}")
    if matrix.shape[0] != len(labels):
        raise ValueError(
            f"matrix/text row mismatch: {matrix.shape[0]} vs {len(labels)}"
        )

    metadata = {}
    for metadata_path in (
        matrix_path.with_suffix(matrix_path.suffix + ".meta.json"),
        embedding_dir / "cossim_matrix.meta.json",
    ):
        if metadata_path.is_file():
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                break
            except (OSError, json.JSONDecodeError):
                metadata = {"metadata_read_error": str(metadata_path)}
    return matrix, labels, descriptions, matrix_path, metadata


def _eligible_code_rows(labels, regex, cache):
    rows_by_code = {}
    for row_index, raw_code in enumerate(labels):
        code = str(raw_code)
        if regex.fullmatch(code) is None or not explore_semantics.cpt_cuis(cache, code):
            continue
        rows_by_code.setdefault(code, []).append(row_index)
    # Preserve historic cache dictionary order for existing codes, then append
    # canonical-anchor-only codes deterministically.
    codes = [
        str(code)
        for code, cuis in cache.code_to_cui.items()
        if cuis and str(code) in rows_by_code and regex.fullmatch(str(code))
    ]
    codes.extend(sorted(set(rows_by_code) - set(codes)))
    return codes, [np.asarray(rows_by_code[code], dtype=np.int64) for code in codes]


def _pair_index(first: int, second: int, code_count: int) -> int:
    """Index an unordered pair in row-major upper-triangle order."""
    if first > second:
        first, second = second, first
    return first * code_count - first * (first + 1) // 2 + second - first - 1


def _aggregate_pair_scores(matrix, rows_by_code, score_table, block_size):
    """Fill triangular per-code maxima while reading only block-sized slices."""
    code_count = len(rows_by_code)
    all_code_ids = np.repeat(
        np.arange(code_count, dtype=np.int32),
        [len(rows) for rows in rows_by_code],
    )
    all_rows = np.concatenate(rows_by_code) if rows_by_code else np.empty(0, dtype=int)

    # all_rows is in code insertion order, not necessarily matrix row order. Each
    # source-code group is compared only with later code groups; cossim is symmetric.
    for first_code in range(code_count - 1):
        source_rows = rows_by_code[first_code]
        target_code_ids = all_code_ids[all_code_ids > first_code]
        target_rows = all_rows[all_code_ids > first_code]
        if target_rows.size == 0:
            continue
        per_code_max = np.full(code_count - first_code - 1, -np.inf, dtype=np.float32)
        target_offsets = target_code_ids.astype(np.int64) - first_code - 1
        for source_start in range(0, len(source_rows), block_size):
            source_block = source_rows[source_start : source_start + block_size]
            block_values = np.asarray(
                matrix[np.ix_(source_block, target_rows)], dtype=np.float32
            )
            # Collapse all source descriptions first, then target descriptions by code.
            max_by_target_row = np.max(block_values, axis=0)
            finite = np.isfinite(max_by_target_row)
            if np.any(finite):
                np.maximum.at(
                    per_code_max,
                    target_offsets[finite],
                    max_by_target_row[finite],
                )
        target_ids = np.arange(first_code + 1, code_count, dtype=np.int64)
        indices = (
            first_code * code_count
            - first_code * (first_code + 1) // 2
            + target_ids
            - first_code
            - 1
        )
        score_table[indices] = per_code_max.astype(np.float16)
        if first_code % 250 == 0 and first_code:
            print(
                f"# progress|codes_processed={first_code}|eligible_codes={code_count}",
                file=sys.stderr,
            )


def _ordered_float16_bits(values):
    """Map float16 bit patterns to unsigned integers ordered by numeric value."""
    bits = np.asarray(values, dtype=np.float16).view(np.uint16)
    return np.where(bits & 0x8000, np.bitwise_not(bits), bits ^ 0x8000).astype(
        np.uint16, copy=False
    )


def _float16_from_ordered_bits(ordered):
    ordered = np.asarray(ordered, dtype=np.uint16)
    bits = np.where(
        ordered & 0x8000,
        ordered ^ 0x8000,
        np.bitwise_not(ordered),
    ).astype(np.uint16, copy=False)
    return bits.view(np.float16)


def _histogram_quantile(histogram, count, quantile):
    position = quantile * (count - 1)
    lower_rank = math.floor(position)
    upper_rank = math.ceil(position)
    cumulative = np.cumsum(histogram, dtype=np.int64)
    lower_bin = int(np.searchsorted(cumulative, lower_rank + 1))
    upper_bin = int(np.searchsorted(cumulative, upper_rank + 1))
    lower = float(_float16_from_ordered_bits(lower_bin))
    upper = float(_float16_from_ordered_bits(upper_bin))
    return lower + (upper - lower) * (position - lower_rank)


def _score_histogram(score_table, chunk_size=1_000_000):
    histogram = np.zeros(1 << 16, dtype=np.int64)
    finite_count = 0
    for start in range(0, score_table.size, chunk_size):
        scores = np.asarray(score_table[start : start + chunk_size])
        scores = scores[np.isfinite(scores)]
        if scores.size:
            histogram += np.bincount(_ordered_float16_bits(scores), minlength=1 << 16)
            finite_count += scores.size
    return histogram, finite_count


def _count_candidates(score_table, threshold, chunk_size=1_000_000):
    total = 0
    for start in range(0, score_table.size, chunk_size):
        chunk = np.asarray(score_table[start : start + chunk_size])
        total += int(np.count_nonzero(np.isfinite(chunk) & (chunk >= threshold)))
    return total


def _stratified_sample_candidate_indices(
    score_table, threshold, sample_size, rng, chunk_size=1_000_000
):
    """Sample threshold-passing pairs evenly across their score quartiles."""
    candidate_histogram = np.zeros(1 << 16, dtype=np.int64)
    candidate_count = 0
    for start in range(0, score_table.size, chunk_size):
        chunk = np.asarray(score_table[start : start + chunk_size])
        passing = chunk[np.isfinite(chunk) & (chunk >= threshold)]
        if passing.size:
            candidate_histogram += np.bincount(
                _ordered_float16_bits(passing), minlength=1 << 16
            )
            candidate_count += int(passing.size)

    if candidate_count == 0:
        return [], {
            "boundaries": [],
            "candidate_counts": [0, 0, 0, 0],
            "requested_quotas": [0, 0, 0, 0],
            "emitted_quotas": [0, 0, 0, 0],
        }

    boundaries = [
        _histogram_quantile(candidate_histogram, candidate_count, quantile)
        for quantile in (0.25, 0.5, 0.75)
    ]
    stratum_counts = [0, 0, 0, 0]
    for start in range(0, score_table.size, chunk_size):
        chunk = np.asarray(score_table[start : start + chunk_size])
        passing = chunk[np.isfinite(chunk) & (chunk >= threshold)]
        if passing.size:
            bins = np.searchsorted(boundaries, passing, side="left")
            stratum_counts = (
                np.asarray(stratum_counts, dtype=np.int64)
                + np.bincount(bins, minlength=4)
            ).tolist()

    target_size = min(sample_size, candidate_count)
    base, extra = divmod(target_size, 4)
    requested_quotas = [base + (index < extra) for index in range(4)]
    emitted_quotas = [
        min(requested_quotas[index], stratum_counts[index]) for index in range(4)
    ]
    remaining = target_size - sum(emitted_quotas)
    # Empty/tied quantile bins can leave capacity unused. Redistribute to the
    # currently least-served nonempty strata, respecting their available counts.
    while remaining:
        available = [
            index for index in range(4) if emitted_quotas[index] < stratum_counts[index]
        ]
        if not available:
            break
        index = min(available, key=lambda item: (emitted_quotas[item], item))
        emitted_quotas[index] += 1
        remaining -= 1

    reservoirs = [[] for _ in range(4)]
    seen = [0, 0, 0, 0]
    for start in range(0, score_table.size, chunk_size):
        chunk = np.asarray(score_table[start : start + chunk_size])
        local_indices = np.flatnonzero(np.isfinite(chunk) & (chunk >= threshold))
        if not local_indices.size:
            continue
        bins = np.searchsorted(boundaries, chunk[local_indices], side="left")
        for local_index, band in zip(local_indices, bins):
            band = int(band)
            quota = emitted_quotas[band]
            if not quota:
                continue
            seen[band] += 1
            if len(reservoirs[band]) < quota:
                reservoirs[band].append(start + int(local_index))
            else:
                replacement = int(rng.integers(0, seen[band]))
                if replacement < quota:
                    reservoirs[band][replacement] = start + int(local_index)

    return [index for reservoir in reservoirs for index in reservoir], {
        "boundaries": boundaries,
        "candidate_counts": [int(value) for value in stratum_counts],
        "requested_quotas": [int(value) for value in requested_quotas],
        "emitted_quotas": [int(value) for value in emitted_quotas],
    }


def _sample_candidate_indices(
    score_table, threshold, sample_size, candidate_count, rng, chunk_size=1_000_000
):
    sample_count = min(sample_size, candidate_count)
    if not sample_count:
        return []
    selected_ranks = np.sort(
        rng.choice(candidate_count, size=sample_count, replace=False)
    )
    selected = []
    candidate_rank = 0
    for start in range(0, score_table.size, chunk_size):
        chunk = np.asarray(score_table[start : start + chunk_size])
        local_indices = np.flatnonzero(np.isfinite(chunk) & (chunk >= threshold))
        if local_indices.size == 0:
            continue
        ranks = np.arange(candidate_rank, candidate_rank + local_indices.size)
        selected_positions = np.searchsorted(selected_ranks, ranks)
        keep = selected_positions < sample_count
        keep &= (
            selected_ranks[np.minimum(selected_positions, sample_count - 1)] == ranks
        )
        selected.extend((start + local_indices[keep]).tolist())
        candidate_rank += local_indices.size
        if candidate_rank >= selected_ranks[-1] + 1:
            break
    return selected


def _load_canonical_anchors(cache, cache_dir):
    """Attach canonical anchors when available, retaining legacy fallback."""
    path = cache_dir / CANONICAL_CPT_PT_ANCHOR_FILE
    try:
        loader = getattr(explore_semantics, "load_canonical_cpt_anchor_index", None)
        anchors = (
            loader(cache_dir)
            if loader is not None
            else load_canonical_cpt_pt_anchors(cache_dir)
        )
        cache.canonical_cpt_pt_anchors = anchors
        return {
            "available": True,
            "status": "loaded",
            "path": str(path.resolve()),
            "code_count": len(anchors),
        }
    except FileNotFoundError:
        cache.canonical_cpt_pt_anchors = {}
        return {
            "available": False,
            "status": "missing",
            "path": str(path.resolve()),
            "code_count": 0,
        }
    except Exception as error:
        cache.canonical_cpt_pt_anchors = {}
        return {
            "available": False,
            "status": f"error: {type(error).__name__}: {error}",
            "path": str(path.resolve()),
            "code_count": 0,
        }


def _code_artifact_descriptions(rows, descriptions):
    """Deduplicate artifact descriptions without normalizing their text."""
    found = []
    seen = set()
    for row in rows:
        value = descriptions[int(row)]
        marker = json.dumps(value, ensure_ascii=False, sort_keys=True)
        if marker not in seen:
            seen.add(marker)
            found.append(value)
    return found


def _first_hop_parent_evidence(taxonomy_index, cache, cuis):
    evidence = []
    for cui in cuis:
        for link in taxonomy_index.parents(cui):
            evidence.append(
                {
                    "anchor_cui": cui,
                    "parent_cui": link.parent,
                    "parent_description": explore_semantics.describe_compact(
                        cache, link.parent
                    ),
                    "source": link.source,
                    "confidence": link.confidence,
                    "relation": link.relation,
                    "relation_attribute": link.relation_attribute,
                }
            )
    evidence.sort(
        key=lambda item: (
            item["anchor_cui"],
            item["parent_cui"],
            item["source"],
            item["relation"],
            item["relation_attribute"],
        )
    )
    return evidence


def _direct_role_records(assertion_store, audit_store, cache, cuis):
    evidence = explore_semantics._direct_policy_evidence(
        assertion_store, audit_store, cuis, "procedure_role"
    )
    records = []
    for (role, modality, predicate, filler), raw_rows in sorted(evidence.items()):
        provenance = []
        for fields in sorted(raw_rows):
            provenance.append(
                {
                    "source": fields[4],
                    "relation": fields[1],
                    "relation_attribute": fields[3],
                    "RUI": fields[5],
                    "raw_fields": list(fields),
                }
            )
        records.append(
            {
                "role": role,
                "modality": modality,
                "predicate": predicate,
                "filler_cui": filler,
                "filler_description": explore_semantics.describe_compact(cache, filler),
                "provenance": provenance,
            }
        )
    return records


def _selection_tags(
    nca_result, first_parents, second_parents, first_roles, second_roles, band
):
    tags = [f"score_band:{band}"]
    if nca_result is not None:
        tags.append("has_common_nca")
    first_parent_ids = {item["parent_cui"] for item in first_parents}
    second_parent_ids = {item["parent_cui"] for item in second_parents}
    if any(left != right for left in first_parent_ids for right in second_parent_ids):
        tags.append("different_first_hop_parent")

    first_fillers = {}
    second_fillers = {}
    first_modalities = {}
    second_modalities = {}
    for records, fillers, modalities in (
        (first_roles, first_fillers, first_modalities),
        (second_roles, second_fillers, second_modalities),
    ):
        for item in records:
            role, filler = item["role"], item["filler_cui"]
            fillers.setdefault(role, set()).add(filler)
            modalities.setdefault((role, filler), set()).add(item["modality"])
    for role in sorted(set(first_fillers) | set(second_fillers)):
        if first_fillers.get(role, set()) != second_fillers.get(role, set()):
            tags.append(f"distinct_direct_role:{role}")
    for role, filler in sorted(set(first_modalities) & set(second_modalities)):
        if first_modalities[(role, filler)] != second_modalities[(role, filler)]:
            tags.append(f"modality_contrast:{role}")
    return tags


def _decode_pair_index(index, code_count):
    low, high = 0, code_count - 1
    while low + 1 < high:
        middle = (low + high) // 2
        start = middle * code_count - middle * (middle + 1) // 2
        if start <= index:
            low = middle
        else:
            high = middle
    first = low
    start = first * code_count - first * (first + 1) // 2
    second = first + 1 + index - start
    return first, second


def _shared_prefix_length(first, second):
    length = 0
    for left, right in zip(first, second):
        if left != right:
            break
        length += 1
    return length


def _nearest_pair_ancestor(
    taxonomy_index,
    first_cuis,
    second_cuis,
    max_hops,
    source_consistent,
):
    roots = set(first_cuis) | set(second_cuis)

    def distances(cuis, source=None):
        found = {}
        for cui in cuis:
            if source is None:
                ancestors = taxonomy_index.ancestor_distance_provenance(cui, max_hops)
                entries = ((ancestor, item[0]) for ancestor, item in ancestors.items())
            else:
                ancestors = taxonomy_index.ancestor_distances(cui, source, max_hops)
                entries = ancestors.items()
            for ancestor, distance in entries:
                if ancestor in roots:
                    continue
                if ancestor not in found or distance < found[ancestor]:
                    found[ancestor] = distance
        return found

    if source_consistent:
        first_sources = {
            link.source for cui in first_cuis for link in taxonomy_index.parents(cui)
        }
        second_sources = {
            link.source for cui in second_cuis for link in taxonomy_index.parents(cui)
        }
        first_found = {}
        second_found = {}
        for source in sorted(first_sources & second_sources):
            first_for_source = distances(first_cuis, source)
            second_for_source = distances(second_cuis, source)
            for destination, source_found in (
                (first_found, first_for_source),
                (second_found, second_for_source),
            ):
                for ancestor, hops in source_found.items():
                    destination[ancestor] = min(destination.get(ancestor, hops), hops)
    else:
        first_found = distances(first_cuis)
        second_found = distances(second_cuis)

    common = set(first_found) & set(second_found)
    if not common:
        return None
    ancestor = min(
        common,
        key=lambda cui: (
            max(first_found[cui], second_found[cui]),
            first_found[cui] + second_found[cui],
            cui,
        ),
    )
    first_hops, second_hops = first_found[ancestor], second_found[ancestor]
    return ancestor, first_hops, second_hops


def _compact_pair_output(
    cache,
    taxonomy_index,
    assertion_store,
    audit_store,
    first_code,
    second_code,
    max_hops,
    source_consistent,
):
    output = io.StringIO()
    with redirect_stdout(output):
        explore_semantics.show_taxonomy_comparison(
            cache,
            taxonomy_index,
            first_code,
            second_code,
            max_depth=max_hops,
            source_consistent_chains=source_consistent,
            compact=True,
        )
        explore_semantics.show_contrast_evidence(
            cache,
            taxonomy_index,
            assertion_store,
            audit_store,
            first_code,
            second_code,
            max_depth=max_hops,
            compact=True,
        )
        explore_semantics.show_branch_associated_role_contrast_hypotheses(
            cache,
            assertion_store,
            taxonomy_index,
            first_code,
            second_code,
            max_depth=max_hops,
            source_consistent_chains=source_consistent,
            compact=True,
        )
    return output.getvalue()


def _main():
    args = _parse_args()
    matrix, labels, descriptions, matrix_path, matrix_metadata = _load_artifact(
        args.embedding_dir
    )
    cache = _load_cache_view(args.umls_cache_dir)
    anchor_status = _load_canonical_anchors(cache, args.umls_cache_dir)
    cache_cpt_codes = {
        str(code)
        for code, cuis in cache.code_to_cui.items()
        if cuis and re.fullmatch(DEFAULT_CPT_REGEX, str(code))
    }
    codes, rows_by_code = _eligible_code_rows(labels, args.code_regex, cache)
    code_count = len(codes)
    possible_pairs = code_count * (code_count - 1) // 2
    if possible_pairs == 0:
        raise ValueError(
            "fewer than two eligible CPT codes have cache CUIs; cannot compare pairs"
        )

    quantile_mode = args.similarity_quantile is not None
    calibration_only = args.min_similarity is None and args.similarity_quantile is None
    chosen_threshold = args.min_similarity
    seed_generator = np.random.default_rng(args.seed)
    output_path = args.output_file
    output_handle = (
        sys.stdout
        if output_path == "-"
        else Path(output_path).open("w", encoding="utf-8")
    )
    review_handle = (
        args.review_jsonl_file.open("w", encoding="utf-8")
        if args.review_jsonl_file is not None
        else None
    )
    taxonomy_index = assertion_store = audit_store = None
    try:
        with tempfile.TemporaryDirectory(prefix="cpt-cosine-") as scratch_dir:
            score_path = Path(scratch_dir) / "pair_maxima.float16"
            score_table = np.memmap(
                score_path, dtype=np.float16, mode="w+", shape=(possible_pairs,)
            )
            score_table[:] = -np.inf
            _aggregate_pair_scores(matrix, rows_by_code, score_table, args.block_size)
            score_table.flush()

            histogram, finite_count = _score_histogram(score_table)
            if finite_count != possible_pairs:
                raise ValueError(
                    f"only {finite_count} of {possible_pairs} eligible code pairs "
                    "had a finite cosine maximum"
                )
            quantile_values = {
                quantile: _histogram_quantile(histogram, finite_count, quantile)
                for quantile in CALIBRATION_QUANTILES
            }
            if quantile_mode:
                chosen_threshold = _histogram_quantile(
                    histogram, finite_count, args.similarity_quantile
                )

            candidate_count = (
                0
                if calibration_only
                else _count_candidates(score_table, chosen_threshold)
            )
            score_strata = None
            if calibration_only:
                sample_indices = []
            elif args.sampling_strategy == "score-stratified":
                sample_indices, score_strata = _stratified_sample_candidate_indices(
                    score_table,
                    chosen_threshold,
                    args.sample_size,
                    seed_generator,
                )
            else:
                # The default selection path intentionally remains the original
                # seeded candidate-rank sampling implementation.
                sample_indices = _sample_candidate_indices(
                    score_table,
                    chosen_threshold,
                    args.sample_size,
                    candidate_count,
                    seed_generator,
                )
                _, score_strata = _stratified_sample_candidate_indices(
                    score_table,
                    chosen_threshold,
                    0,
                    np.random.default_rng(args.seed),
                )
                random_band_counts = [0, 0, 0, 0]
                for pair_id in sample_indices:
                    band = int(
                        np.searchsorted(
                            score_strata["boundaries"],
                            float(score_table[pair_id]),
                            side="left",
                        )
                    )
                    random_band_counts[band] += 1
                score_strata["requested_quotas"] = None
                score_strata["emitted_quotas"] = random_band_counts

            if not calibration_only:
                taxonomy_path = args.umls_cache_dir / TAXONOMY_INDEX_FILE
                try:
                    taxonomy_index = load_taxonomy_index(args.umls_cache_dir)
                except FileNotFoundError as error:
                    raise FileNotFoundError(
                        f"normalized taxonomy index not found: {taxonomy_path}"
                    ) from error
                try:
                    assertion_store = open_direct_assertion_store(args.umls_cache_dir)
                except FileNotFoundError:
                    assertion_store = None
                try:
                    audit_store = open_raw_relation_audit_store(args.umls_cache_dir)
                except FileNotFoundError:
                    audit_store = None
            else:
                taxonomy_index = assertion_store = audit_store = None

            def emit_header():
                header = {
                    "artifact_dir": str(args.embedding_dir.resolve()),
                    "matrix": str(matrix_path.resolve()),
                    "matrix_shape": list(matrix.shape),
                    "matrix_dtype": str(matrix.dtype),
                    "matrix_metadata": matrix_metadata,
                    "cosine_metadata_note": (
                        "Artifact metadata says min_max_norm=true; similarities "
                        "may be min-max normalized, not raw cosine."
                    ),
                    "embedding_texts": str(
                        (args.embedding_dir / "embedding_texts.json").resolve()
                    ),
                    "cpt_code_regex": args.cpt_code_regex,
                    "threshold": chosen_threshold,
                    "similarity_quantile": args.similarity_quantile,
                    "calibration_only": calibration_only,
                    "eligible_code_count": code_count,
                    "eligible_candidate_pair_count": possible_pairs,
                    "threshold_candidate_pair_count": candidate_count,
                    "sampling_strategy": args.sampling_strategy,
                    "score_strata": (
                        {
                            "boundaries_q25_q50_q75": score_strata["boundaries"],
                            "candidate_counts": score_strata["candidate_counts"],
                            "requested_quotas": score_strata["requested_quotas"],
                            "emitted_quotas": score_strata["emitted_quotas"],
                            "strata": [
                                {
                                    "score_band": (
                                        f"Q{index * 25}-Q{(index + 1) * 25}"
                                    ),
                                    "candidate_count": score_strata["candidate_counts"][
                                        index
                                    ],
                                    "requested_quota": (
                                        score_strata["requested_quotas"][index]
                                        if score_strata["requested_quotas"] is not None
                                        else None
                                    ),
                                    "emitted_quota": score_strata["emitted_quotas"][
                                        index
                                    ],
                                }
                                for index in range(4)
                            ],
                        }
                        if score_strata is not None
                        else None
                    ),
                    "canonical_anchor_sidecar": anchor_status,
                    "sample_size_requested": args.sample_size,
                    "sample_size_emitted": len(sample_indices),
                    "seed": args.seed,
                    "ordering_key": [
                        "cosine_desc",
                        "shared_initial_code_prefix_desc",
                        "code_a_then_code_b_lexicographic",
                    ],
                    "max_ancestor_scan_hops": args.max_ancestor_scan_hops,
                    "source_consistent_chains": args.source_consistent_chains,
                    "ic_population": (
                        "all distinct cached CPT-format codes with at least one "
                        "cached CUI, independent of --cpt-code-regex"
                    ),
                    "ic_population_code_count": len(cache_cpt_codes),
                    "calibration_quantiles": {
                        str(q): value for q, value in quantile_values.items()
                    },
                }
                print(
                    "# CPT_SIM_BATCH|" + json.dumps(header, sort_keys=True),
                    file=output_handle,
                )
                if review_handle is not None:
                    review_handle.write(
                        json.dumps(
                            {"record_type": "batch", **header},
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                        + "\n"
                    )
                if calibration_only:
                    print(
                        "# calibration-only: provide --min-similarity or "
                        "--similarity-quantile to emit sampled comparisons",
                        file=output_handle,
                    )

            emit_header()
            if calibration_only:
                return 0

            cache_cui_to_cpt_codes = {}
            for raw_code, cuis in cache.code_to_cui.items():
                code = str(raw_code)
                if code not in cache_cpt_codes:
                    continue
                for cui in cuis:
                    cache_cui_to_cpt_codes.setdefault(cui, set()).add(code)
            ic_population = len(cache_cpt_codes)
            rows_for_code = dict(zip(codes, rows_by_code))
            descendant_count_cache = {}

            def descendant_cpt_count(ancestor):
                if ancestor not in descendant_count_cache:
                    seen = {ancestor}
                    frontier = list(taxonomy_index.children(ancestor))
                    while frontier:
                        current = frontier.pop()
                        if current in seen:
                            continue
                        seen.add(current)
                        frontier.extend(taxonomy_index.children(current))
                    descendant_count_cache[ancestor] = len(
                        {
                            code
                            for cui in seen
                            for code in cache_cui_to_cpt_codes.get(cui, ())
                        }
                    )
                return descendant_count_cache[ancestor]

            decoded_pairs = []
            stratum_boundaries = (
                score_strata["boundaries"] if score_strata is not None else []
            )
            for pair_id in sample_indices:
                first_id, second_id = _decode_pair_index(pair_id, code_count)
                first_code, second_code = sorted((codes[first_id], codes[second_id]))
                cosine = float(score_table[pair_id])
                prefix_length = _shared_prefix_length(first_code, second_code)
                decoded_pairs.append(
                    (
                        -cosine,
                        -prefix_length,
                        first_code,
                        second_code,
                        pair_id,
                        cosine,
                        prefix_length,
                        int(np.searchsorted(stratum_boundaries, cosine, side="left"))
                        if stratum_boundaries
                        else None,
                    )
                )
            decoded_pairs.sort()

            for (
                _,
                _,
                first_code,
                second_code,
                _pair_id_value,
                cosine,
                prefix_length,
                score_band_index,
            ) in decoded_pairs:
                first_cuis = explore_semantics.cpt_cuis(cache, first_code)
                second_cuis = explore_semantics.cpt_cuis(cache, second_code)
                nca_result = _nearest_pair_ancestor(
                    taxonomy_index,
                    first_cuis,
                    second_cuis,
                    args.max_ancestor_scan_hops,
                    args.source_consistent_chains,
                )
                flags = []
                if nca_result is None:
                    nca, max_hops, total_hops = "NA", "NA", "NA"
                    child_degree, descendants, ic = "NA", "NA", "NA"
                    flags.append("NO_NCA_WITHIN_SCAN_LIMIT")
                else:
                    nca, first_hops, second_hops = nca_result
                    max_hops = max(first_hops, second_hops)
                    total_hops = first_hops + second_hops
                    child_degree = len(taxonomy_index.children(nca))
                    descendants = descendant_cpt_count(nca)
                    ic = (
                        max(0.0, -math.log(descendants / ic_population))
                        if descendants and ic_population
                        else "NA"
                    )
                    if (
                        args.flag_distant_nca_hops is not None
                        and max_hops > args.flag_distant_nca_hops
                    ):
                        flags.append("DISTANT_NCA")
                    if (
                        args.flag_hub_child_degree is not None
                        and child_degree > args.flag_hub_child_degree
                    ):
                        flags.append("HUB_NCA")

                print(
                    "CPT_SIM_COMPARE"
                    f"|PAIR={first_code},{second_code}"
                    f"|COS={cosine:.6f}"
                    f"|CODE_PREFIX={prefix_length}"
                    f"|ANCESTOR_SCAN_HOPS={args.max_ancestor_scan_hops}"
                    f"|NCA={nca}"
                    f"|NCA_MAX_HOPS={max_hops}"
                    f"|NCA_TOTAL_HOPS={total_hops}"
                    f"|NCA_CHILD_DEGREE={child_degree}"
                    f"|NCA_CPT_DESCENDANTS={descendants}"
                    f"|NCA_IC={ic if isinstance(ic, str) else f'{ic:.6f}'}"
                    f"|FLAGS={','.join(flags) if flags else 'NONE'}",
                    file=output_handle,
                )
                if nca_result is not None:
                    print(
                        f"# NCA_DESCRIPTION={explore_semantics.describe_compact(cache, nca)}",
                        file=output_handle,
                    )
                compact_text = _compact_pair_output(
                    cache,
                    taxonomy_index,
                    assertion_store,
                    audit_store,
                    first_code,
                    second_code,
                    args.max_ancestor_scan_hops,
                    args.source_consistent_chains,
                )
                print(compact_text, end="", file=output_handle)
                if review_handle is not None:
                    first_parents = _first_hop_parent_evidence(
                        taxonomy_index, cache, first_cuis
                    )
                    second_parents = _first_hop_parent_evidence(
                        taxonomy_index, cache, second_cuis
                    )
                    first_roles = _direct_role_records(
                        assertion_store, audit_store, cache, first_cuis
                    )
                    second_roles = _direct_role_records(
                        assertion_store, audit_store, cache, second_cuis
                    )
                    band_name = (
                        f"Q{score_band_index * 25}-Q{(score_band_index + 1) * 25}"
                        if score_band_index is not None
                        else "unavailable"
                    )
                    pair_record = {
                        "record_type": "pair",
                        "pair": [first_code, second_code],
                        "code_a": first_code,
                        "code_b": second_code,
                        "cosine": cosine,
                        "code_prefix": prefix_length,
                        "score_stratum": band_name,
                        "score_band": band_name,
                        "selection_tags": _selection_tags(
                            nca_result,
                            first_parents,
                            second_parents,
                            first_roles,
                            second_roles,
                            band_name,
                        ),
                        "descriptions": {
                            first_code: _code_artifact_descriptions(
                                rows_for_code[first_code], descriptions
                            ),
                            second_code: _code_artifact_descriptions(
                                rows_for_code[second_code], descriptions
                            ),
                        },
                        "anchors": {
                            first_code: {
                                "source": explore_semantics.cpt_anchor_source(
                                    cache, first_code
                                ),
                                "cuis": list(first_cuis),
                            },
                            second_code: {
                                "source": explore_semantics.cpt_anchor_source(
                                    cache, second_code
                                ),
                                "cuis": list(second_cuis),
                            },
                        },
                        "nca": {
                            "cui": nca if nca_result is not None else None,
                            "description": (
                                explore_semantics.describe_compact(cache, nca)
                                if nca_result is not None
                                else None
                            ),
                            "max_hops": max_hops if nca_result is not None else None,
                            "total_hops": total_hops
                            if nca_result is not None
                            else None,
                            "hops_by_code": (
                                {
                                    first_code: first_hops,
                                    second_code: second_hops,
                                }
                                if nca_result is not None
                                else None
                            ),
                            "child_degree": (
                                child_degree if nca_result is not None else None
                            ),
                            "cpt_descendants": (
                                descendants if nca_result is not None else None
                            ),
                            "ic": ic if isinstance(ic, float) else None,
                            "flags": flags,
                        },
                        "first_hop_parents": {
                            first_code: first_parents,
                            second_code: second_parents,
                        },
                        "direct_procedure_roles": {
                            first_code: first_roles,
                            second_code: second_roles,
                        },
                        "compact_comparison_evidence": compact_text,
                    }
                    review_handle.write(
                        json.dumps(pair_record, ensure_ascii=False, sort_keys=True)
                        + "\n"
                    )
    finally:
        if assertion_store is not None:
            assertion_store.close()
        if audit_store is not None:
            audit_store.close()
        if review_handle is not None:
            review_handle.close()
        if output_handle is not sys.stdout:
            output_handle.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
