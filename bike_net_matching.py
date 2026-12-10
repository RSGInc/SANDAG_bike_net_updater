"""Geometry matching and functional-class decisions in California VI US survey feet."""

from dataclasses import dataclass
from itertools import groupby

import numpy as np
import pandas as pd
import shapely as shp
from shapely import STRtree

# SANDAG design memo appendices A and B. AT class -1 has no source crosswalk.
TARGET_CLASSES = frozenset({-1, 0, 1, 2, 3, 4, 5, 6, 7})
TNED_TO_AT = {1: 1, 2: 3, 3: 4, 4: 5, 5: 6, 6: 6, 7: 7, 8: 2, 9: 2}
HPMS_TO_AT = {code: code for code in range(1, 8)}
TNED_ROADS = frozenset(TNED_TO_AT)
TNED_RAMPS_FREEWAYS = frozenset({1, 8, 9})


@dataclass
class Candidate:
    road: int
    mask: np.ndarray
    distance: float
    alignment: float
    score: float


class RoadIndex:
    """Explode disconnected line parts for projection, retaining source row positions."""

    def __init__(self, frame):
        self.frame = frame.reset_index(drop=True)
        geometries = shp.line_merge(shp.force_2d(self.frame.geometry.to_numpy()))
        parts, parents = shp.get_parts(geometries, return_index=True)
        valid = (
            (shp.get_type_id(parts) == 1)
            & (shp.length(parts) > 0)
            & shp.is_valid(parts)
        )

        self.parts = parts[valid]
        self.parents = parents[valid]
        self.tree = STRtree(self.parts)
        self.keys = self.frame["source_id"].to_numpy()
        self.codes = self.frame["source_class"].to_numpy()

        # Compute and store endpoints for each part
        endpoints = np.column_stack(
            (shp.get_point(self.parts, 0), shp.get_point(self.parts, -1))
        )
        self.endpoints = {}
        for parent, indices in groupby(
            range(len(self.parents)), key=self.parents.__getitem__
        ):
            self.endpoints[parent] = endpoints[list(indices)].ravel()

        self.nodes = self.frame[["from_node", "to_node"]].to_numpy()
        self.routes = self.frame["route_id"].to_numpy()
        self.mileposts = self.frame[["begin_poin", "end_point"]].to_numpy(dtype=float)
        self.is_ramp = self.frame["is_ramp"].to_numpy()
        self.minmodes = self.frame["minmode"].to_numpy()
        self.source = self.frame["source"].iloc[0] if len(self.frame) else ""

    def connected(self, left, right, tolerance):
        if self.source == "tned":
            shared = set(self.nodes[left]) & set(self.nodes[right])
            if not any(pd.notna(node) and node > 0 for node in shared):
                return False
        else:
            if not self.routes[left] or self.routes[left] != self.routes[right]:
                return False
            if not np.any(
                np.abs(self.mileposts[left, :, None] - self.mileposts[right])
                <= tolerance / 5280
            ):
                return False
        return bool(
            np.any(
                shp.dwithin(
                    self.endpoints[left][:, None], self.endpoints[right], tolerance
                )
            )
        )


def sample_link(line, spacing):
    """Sample a projected 2D AT link at the midpoints of short intervals.

    Merge connected line parts where possible, then split each part of
    positive, finite length into equal intervals no longer than ``spacing``.
    Supply a positive ``spacing`` in the line's coordinate units, which are US
    survey feet in this workflow. Sampling each part separately keeps gaps
    out of the measured coverage of a multipart link.

    Return three arrays with one entry per interval.

    - ``points`` contains Shapely midpoints for measuring distance to candidate roads.
    - ``vectors`` contains the endpoint displacements ``(dx, dy)`` for comparing
      local alignment with those roads.
    - ``widths`` contains distances measured along the link. Their sum over
      intervals that pass the match checks estimates the covered length.

    Measuring proximity and alignment along the link helps distinguish a road
    that follows it for a sustained distance from one that briefly crosses it.
    """
    parts = shp.get_parts(shp.line_merge(line))
    lengths = shp.length(parts)
    valid = np.isfinite(lengths) & (lengths > 0)
    lengths, parts = lengths[valid], parts[valid]
    counts = np.maximum(1, np.ceil(lengths / spacing).astype(int))
    widths = np.repeat(lengths / counts, counts)
    lines = np.repeat(parts, counts)
    positions = widths * (
        np.arange(len(widths)) - np.repeat(counts.cumsum() - counts, counts) + 0.5
    )
    points = shp.line_interpolate_point(lines, positions)
    before = shp.line_interpolate_point(lines, positions - widths / 2)
    after = shp.line_interpolate_point(lines, positions + widths / 2)
    return points, shp.get_coordinates(after) - shp.get_coordinates(before), widths


def measure_candidates(index, part_ids, points, vectors, settings):
    """Measure how closely nearby source roads follow an AT link.

    ``part_ids`` selects nearby line parts from ``index.parts``. The midpoint
    ``points`` and local direction ``vectors`` come from ``sample_link``. Project
    each midpoint onto each eligible road part, then compare the local
    directions to screen out crossings and weakly aligned roads.

    Return a dictionary keyed by the source road's row position. Each value
    contains offset and alignment arrays in sample order. The offset is the
    straight-line distance from the midpoint to its projection, in US survey
    feet. Alignment is the absolute cosine of the angle between the directions.
    For multipart roads, keep the closest passing part for each sample. An
    infinite offset marks a sample that failed the geometry checks on all parts.
    """
    # Parts inherit the eligibility of their parent road. Remove freeway and
    # ramp records before comparing geometry.
    parents = index.parents[part_ids]
    eligible = ~index.is_ramp[parents]
    part_ids, parents = part_ids[eligible], parents[eligible]
    if not len(part_ids):
        return {}

    # Broadcast one row per road part against one column per AT midpoint.
    # Locate each nearest point by its distance along the road part.
    parts = index.parts[part_ids, None]
    measures = shp.line_locate_point(parts, points)
    feet = shp.length(parts)
    projection = shp.line_interpolate_point(parts, measures)

    # Estimate the local road direction with points up to six feet on either
    # side of the projection, clamped to the endpoints of the part.
    start = shp.line_interpolate_point(parts, np.maximum(0, measures - 6))
    end = shp.line_interpolate_point(parts, np.minimum(feet, measures + 6))

    # get_coordinates flattens the point grid into XY rows. Restore the road
    # part and AT sample axes so each tangent aligns with its sample vector.
    shape = measures.shape + (2,)
    tangent = (shp.get_coordinates(end) - shp.get_coordinates(start)).reshape(shape)
    tangent_length = np.linalg.norm(tangent, axis=-1)
    direction = np.divide(
        tangent,
        tangent_length[..., None],
        out=np.zeros_like(tangent),
        where=tangent_length[..., None] > 0,
    )
    vector_length = np.linalg.norm(vectors, axis=-1)
    unit = np.divide(
        vectors,
        vector_length[:, None],
        out=np.zeros_like(vectors),
        where=vector_length[:, None] > 0,
    )

    # The absolute dot product of unit vectors treats opposite digitization
    # directions equally. A value of 1 is parallel and 0 is perpendicular.
    alignment = np.abs(np.sum(direction * unit, axis=-1))
    displacement = shp.get_coordinates(points) - shp.get_coordinates(
        projection
    ).reshape(shape)
    offsets = np.linalg.norm(displacement, axis=-1)

    # A sample past the end of a road can project onto its endpoint. Limit the
    # along-road component to six feet to limit coverage beyond the endpoint.
    along = np.abs(np.sum(displacement * direction, axis=-1))
    passes = (alignment >= np.cos(np.deg2rad(settings["max_angle_degrees"]))) & (
        along <= 6
    )
    # Infinite offsets fail every later radius check, so the same measurements
    # can be reused as the search radius widens.
    offsets[~passes] = np.inf

    # Select the minimum offset across a road's parts for each sample and keep
    # the alignment from that same part.
    measures = {}
    columns = np.arange(len(points))

    for parent in np.unique(parents):
        choices = np.flatnonzero(parents == parent)
        rows = choices[offsets[choices].argmin(axis=0)]
        measures[parent] = offsets[rows, columns], alignment[rows, columns]

    return measures


def candidates_at_radius(measures, index, radius, widths, settings, allowed):
    """Screen and rank source roads for one search radius.

    ``measures`` provides each road's offset and alignment arrays from
    ``measure_candidates``. An AT interval contributes its length from
    ``widths`` when its offset is within ``radius`` and its ``allowed`` flag is
    true. For example, HPMS fallback uses intervals left uncovered by TNED.

    Roads with sufficient covered length become ``Candidate`` records. Each
    record retains the supported interval mask for chain selection. Sort by
    descending score, using the source road key to break ties.
    """
    candidates = []

    for road, (offsets, alignment) in measures.items():

        mask = (offsets <= radius) & allowed
        covered = widths[mask].sum()

        # Cap the coverage requirement at 60% of the full AT link length so
        # a short link can qualify even when it is shorter than the fixed minimum.
        if covered < min(settings["min_candidate_ft"], widths.sum() * 0.6):
            continue

        # Longer supported intervals contribute proportionally more to the average.
        distance = np.average(offsets[mask], weights=widths[mask])
        parallel = np.average(alignment[mask], weights=widths[mask])

        # Weight full-link coverage at 60%, proximity relative to the radius at
        # 30%, and alignment at 10%.
        score = (
            0.6 * covered / widths.sum()
            + 0.30 * (1 - distance / radius)
            + 0.10 * parallel
        )
        candidates.append(
            Candidate(road, mask, float(distance), float(parallel), float(score))
        )

    return sorted(
        candidates, key=lambda candidate: (-candidate.score, index.keys[candidate.road])
    )


def select_chain(candidates, index, widths, settings):
    """Select the best single road or connected group for an AT link.

    One AT link can span several source-road records. Compare every individual
    candidate and greedily grow chains from the highest-ranked candidates.
    ``max_chain_links`` caps both the number of starting candidates and the
    number of roads in each chain. The interval lengths in ``widths`` measure
    how much new coverage each road contributes.

    Return the selected candidates in growth order, their combined coverage
    mask, their score, and the best competing score. A competitor must include
    at least one road outside the selected group. Its score is ``None`` when no
    such option exists. An empty candidate list yields an empty chain, an
    all-false mask, and two ``None`` scores.
    """
    hypotheses = {}

    # Standalone roads compete with the chains built below.
    for seed in candidates:
        hypotheses[(seed.road,)] = (seed.score, [seed], seed.mask)

    for seed in candidates[: settings["max_chain_links"]]:
        chain = [seed]
        used = seed.mask.copy()
        score = seed.score

        for _ in range(settings["max_chain_links"] - 1):
            options = []

            for candidate in candidates:
                # Require new coverage of at least 2% of the whole AT link and
                # at least half of this candidate's coverage, plus a connection.
                added = widths[candidate.mask & ~used].sum() / widths.sum()
                share = widths[candidate.mask].sum() / widths.sum()
                if (
                    added >= 0.02
                    and added >= 0.5 * share
                    and any(
                        index.connected(
                            member.road, candidate.road, settings["chain_endpoint_ft"]
                        )
                        for member in chain
                    )
                ):
                    # Credit only the fraction of the candidate's score earned by new coverage.
                    options.append((added * candidate.score / share, candidate))

            if not options:
                break

            gain, candidate = max(options, key=lambda option: option[0])
            chain.append(candidate)
            used |= candidate.mask
            score += gain
            # Different growth orders for the same road set share one hypothesis.
            key = tuple(sorted(c.road for c in chain))

            if key not in hypotheses or score > hypotheses[key][0]:
                hypotheses[key] = (score, list(chain), used.copy())

    # Use the source keys to break equal scores deterministically.
    ranked = sorted(
        hypotheses.values(),
        key=lambda match: (-match[0], tuple(index.keys[c.road] for c in match[1])),
    )

    if not ranked:
        return [], np.zeros(len(widths), dtype=bool), None, None

    score, chain, used = ranked[0]

    # The ambiguity check compares options that introduce a different road.
    selected = {c.road for c in chain}
    competing = next(
        (s for s, c, _ in ranked[1:] if any(m.road not in selected for m in c)), None
    )
    return chain, used, score, competing


def match_source(index, part_ids, points, vectors, widths, settings, allowed):
    """Match an AT link's sampled intervals against one source road network.

    ``part_ids`` identifies nearby road parts in the source index. The
    ``allowed`` mask identifies intervals available to this source. For example,
    HPMS fallback searches the intervals left uncovered by TNED.

    Try the configured roadway search radii from smallest to largest.
    Stop at the first radius where the selected chain covers at least
    ``high_match_share`` of the allowed interval length. Use the largest
    radius's result if every stage falls short.

    Return the source road row for each interval (``-1`` if unassigned), the
    candidates at the final radius, the selected and competing chain scores,
    and the radius used.
    """
    radii = settings["traveled_search_ft"]

    # Reuse the same distance and alignment measurements at each search radius.
    measures = measure_candidates(index, part_ids, points, vectors, settings)

    for radius in radii:
        candidates = candidates_at_radius(
            measures, index, radius, widths, settings, allowed
        )
        chain, mask, score, competing = select_chain(
            candidates, index, widths, settings
        )
        if widths[mask].sum() >= settings["high_match_share"] * widths[allowed].sum():
            break

    selected = np.full(len(widths), -1, dtype=int)

    # Give each interval to the first chain member that covers it so overlapping
    # segments contribute only one source road per interval.
    for candidate in chain:
        selected[candidate.mask & (selected < 0)] = candidate.road

    return selected, candidates, score, competing, radius


def classify(source, road):
    """Apply the SANDAG appendix crosswalk to the selected roadway."""
    code = road.source_class
    if pd.isna(code):
        return None, "unmapped_source_class"

    if source == "tned":
        if code == 12:
            if pd.notna(road.minmode) and road.minmode == 2:
                return 0, "tned_walk_link"
            return None, "tned_fc12_requires_minmode_2"
        if code in TNED_TO_AT:
            return TNED_TO_AT[code], "tned_crosswalk"

    elif source == "hpms" and code in HPMS_TO_AT:
        return HPMS_TO_AT[code], "hpms_crosswalk"

    return None, "unmapped_source_class"


def exposure_class(widths, tned, hpms, tned_index, hpms_index, settings):
    """Select exposure using disjoint intervals and retain the strict-maximum category."""
    lengths = {}
    contributors = {}

    for source, selections, index in (
        ("tned", tned, tned_index),
        ("hpms", hpms, hpms_index),
    ):
        for position in np.unique(selections[selections >= 0]):
            road = index.frame.iloc[position]
            mask = selections == position
            target, rule = classify(source, road)
            category = (source, int(road.source_class), target, rule)
            lengths[category] = lengths.get(category, 0.0) + float(widths[mask].sum())
            contributors.setdefault(category, []).append(road.source_id)

    if not lengths:
        return None, None, [], [], []

    total = widths.sum()

    def exposure_rank(category):
        return settings[f"{category[0]}_exposure_rank"][str(category[1])]

    ranked = sorted(
        lengths,
        key=lambda c: (-exposure_rank(c), -lengths[c], c[0] != "tned", c[1], c[3]),
    )
    highest = ranked[0]
    supported = [
        c
        for c in ranked
        if lengths[c] >= settings["min_exposure_ft"]
        and lengths[c] / total >= settings["min_exposure_share"]
    ]
    selected = supported[0] if supported else max(ranked, key=lengths.get)

    flags = []

    if not supported:
        flags.append("limited_exposure_support")

    if len({(exposure_rank(c), c[2]) for c in lengths}) > 1:
        flags.append("mixed_class")

    if exposure_rank(highest) > exposure_rank(selected):
        flags.append("short_high_exposure")

    coverage = [
        {
            "source": c[0],
            "source_class": c[1],
            "target_class": c[2],
            "rule": c[3],
            "length_ft": round(lengths[c], 3),
            "share": round(lengths[c] / total, 6),
            "source_ids": sorted(contributors[c]),
        }
        for c in ranked
    ]

    return selected, highest, flags, coverage, sorted(contributors[selected])
