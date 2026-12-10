"""Load the network inputs, propose AT classes, and assemble the GIS review tables."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
import pyogrio
import shapely as shp
import yaml

from bike_net_matching import (
    HPMS_TO_AT,
    RoadIndex,
    TARGET_CLASSES,
    TNED_RAMPS_FREEWAYS,
    TNED_ROADS,
    exposure_class,
    match_source,
    sample_link,
)

WORK_CRS = CRS.from_epsg(2230)
AT_FIELDS = [
    "ROADSEGID",
    "RD20FULL",
    "ABBikeClas",
    "BABikeClas",
    "Func_Class",
    "A",
    "B",
]
TNED_FIELDS = ["HWYCOV0_ID", "NM", "FC", "MINMODE", "AN", "BN"]
HPMS_FIELDS = [
    "route_id",
    "route_name",
    "f_system",
    "facility_t",
    "is_restric",
    "data_year",
    "begin_poin",
    "end_point",
]
CANDIDATE_COLUMNS = [
    "at_id",
    "source",
    "source_id",
    "source_class",
    "tned_minmode",
    "coverage_share",
    "distance_ft",
    "alignment",
    "score",
    "radius_ft",
    "selected_length_ft",
    "role",
]


@dataclass
class Inputs:
    at: gpd.GeoDataFrame
    tned: RoadIndex
    hpms: RoadIndex
    profile: pd.Series
    signature: str


@dataclass
class Run:
    audit: pd.DataFrame
    candidates: pd.DataFrame
    summary: pd.DataFrame
    transitions: pd.DataFrame
    differences: pd.DataFrame
    complete: bool


def load_config(path):
    """Load and validate the YAML configuration relative to its own location."""
    path = Path(path).resolve()

    try:
        settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Could not parse YAML in {path}.\n{exc}") from exc

    if not isinstance(settings, dict):
        raise ValueError(f"{path} must contain a YAML mapping of settings.")

    for key in ("at", "tned", "hpms"):
        settings[key]["path"] = str((path.parent / settings[key]["path"]).resolve())

    for key in ("output_root", "overrides_csv", "previous_audit_csv"):
        if settings[key] is not None:
            settings[key] = str((path.parent / settings[key]).resolve())

    for key in (
        "min_match_share",
        "high_match_share",
        "min_exposure_share",
        "min_score_margin",
    ):
        if not 0 < settings[key] <= 1:
            raise ValueError(f"{key} must lie in (0, 1].")

    if settings["high_match_share"] < settings["min_match_share"]:
        raise ValueError("high_match_share must be at least min_match_share.")

    for key in (
        "sample_spacing_ft",
        "min_candidate_ft",
        "min_exposure_ft",
        "chain_endpoint_ft",
        "max_chain_links",
    ):
        if settings[key] <= 0:
            raise ValueError(f"{key} must be positive.")

    if (
        type(settings["max_chain_links"]) is not int
        or not 0 < settings["max_angle_degrees"] < 90
    ):
        raise ValueError(
            "Use an integer chain limit and a maximum angle between 0 and 90 degrees."
        )

    radii = settings["traveled_search_ft"]
    if not radii or radii != sorted(set(radii)) or radii[0] <= 0:
        raise ValueError("traveled_search_ft must contain increasing positive radii.")

    for source, codes in (("tned", TNED_ROADS | {12}), ("hpms", HPMS_TO_AT)):
        key = f"{source}_exposure_rank"
        ranks = settings.get(key)
        if not isinstance(ranks, dict):
            raise ValueError(
                f"{key} must map functional class codes to exposure ranks."
            )

        # YAML accepts unquoted numeric codes. Keep the internal keys consistent.
        settings[key] = {str(code): rank for code, rank in ranks.items()}
        if not {str(code) for code in codes} <= settings[key].keys():
            raise ValueError(f"Missing {source.upper()} exposure ranks.")

    return settings


def read_network(spec, fields, *, bbox=None):
    path, layer = spec["path"], spec.get("layer")

    with warnings.catch_warnings():
        # pyogrio drops measures on import. This frame is only used for 2D matching.
        warnings.filterwarnings(
            "ignore", message=r"Measured \(M\) geometry types are not supported.*"
        )

        info = pyogrio.read_info(path, layer=layer)
        names = set(info["fields"])
        absent = set(fields) - names

        if absent or info["crs"] is None:
            raise ValueError(
                f"{path} / {layer or info['layer_name']} needs fields {sorted(absent)} and a declared CRS."
            )

        if "Line" not in str(info["geometry_type"]) and "Curve" not in str(
            info["geometry_type"]
        ):
            raise ValueError(
                f"Expected a line layer in {path}. Found {info['geometry_type']}."
            )

        return pyogrio.read_dataframe(
            path,
            layer=layer,
            columns=fields,
            bbox=bbox,
            fid_as_index=True,
            force_2d=True,
        )


def check_key(values, label):
    normalized = values.astype("string").str.strip().str.casefold()

    if (
        normalized.isna().any()
        or normalized.eq("").any()
        or normalized.duplicated().any()
    ):
        raise ValueError(f"{label} must be populated and unique.")


def integer_keys(values, label):
    """Validate and normalize network keys read from a layer or CSV."""
    try:
        keys = values.astype("Int64")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must contain integer identifiers.") from exc
    check_key(keys, label)
    return keys


def check_integer_codes(values, label):
    numeric = pd.to_numeric(values.dropna(), errors="coerce")

    if not np.isfinite(numeric).all() or not numeric.mod(1).eq(0).all():
        raise ValueError(f"{label} must contain integer codes or nulls.")


def snapshot_signature(settings):
    """Fingerprint configured snapshots by filenames, sizes and modification times."""
    paths = set()

    for source in ("at", "tned", "hpms"):
        path = Path(settings[source]["path"])
        files = path.iterdir() if path.is_dir() else path.parent.glob(f"{path.stem}.*")
        paths.update(f for f in files if f.is_file() and f.suffix.lower() != ".lock")

    fingerprints = [
        (str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(paths)
    ]

    return sha256(json.dumps(fingerprints).encode()).hexdigest()


def load_inputs(settings):
    """Read TNED and spatially subset statewide HPMS to the buffered AT extent."""
    # Load and validate the AT network layer.
    at = read_network(settings["at"], AT_FIELDS)
    at["ROADSEGID"] = integer_keys(at.ROADSEGID, "AT ROADSEGID")
    check_integer_codes(at.Func_Class, "AT Func_Class")
    if at.empty:
        raise ValueError("The AT layer contains no links.")
    at = at.to_crs(WORK_CRS)

    bounds = at.total_bounds
    if not np.isfinite(bounds).all():
        raise ValueError("AT layer has no finite working extent.")

    # Load and validate the TNED network layer.
    tned = read_network(settings["tned"], TNED_FIELDS)
    check_integer_codes(tned.FC, "TNED FC")
    check_integer_codes(tned.MINMODE, "TNED MINMODE")
    tned = tned.to_crs(WORK_CRS)

    pad = max(settings["traveled_search_ft"])

    # Determine the buffered extent for HPMS subsetting.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=r"Measured \(M\) geometry types are not supported.*"
        )
        hpms_crs = pyogrio.read_info(
            settings["hpms"]["path"], layer=settings["hpms"].get("layer")
        )["crs"]

    if hpms_crs is None:
        raise ValueError("HPMS needs a declared CRS.")

    # Transform the buffered AT extent to the HPMS CRS for subsetting.
    transform = Transformer.from_crs(WORK_CRS, hpms_crs, always_xy=True)
    bbox = transform.transform_bounds(
        *(bounds + [-pad, -pad, pad, pad]), densify_pts=21
    )
    hpms = read_network(settings["hpms"], HPMS_FIELDS, bbox=bbox).to_crs(WORK_CRS)
    check_integer_codes(hpms.f_system, "HPMS f_system")

    # Identify AT connectors and mark them for exclusion.
    connector = at.Func_Class.eq(10) | at.ABBikeClas.eq(10) | at.BABikeClas.eq(10)
    at["exclusion"] = np.where(connector, "excluded_connector", "")

    # Transfer links can lack a key. Validate keys only on eligible roads.
    # Retain FC 12 geometry so non-walk links keep their unresolved coverage.
    tned_eligible = tned.FC.isin(TNED_ROADS | {12})
    tned_keys = integer_keys(
        tned.loc[tned_eligible, "HWYCOV0_ID"], "Eligible TNED HWYCOV0_ID"
    )
    eligible_tned = (
        tned.loc[tned_eligible]
        .rename(
            columns={
                "HWYCOV0_ID": "source_id",
                "NM": "name",
                "FC": "source_class",
                "MINMODE": "minmode",
                "AN": "from_node",
                "BN": "to_node",
            }
        )
        .assign(
            # Candidate tables share a text key column with HPMS route keys.
            source_id=tned_keys.astype("string"),
            source="tned",
            route_id="",
            begin_poin=np.nan,
            end_point=np.nan,
            is_ramp=tned.FC.isin(TNED_RAMPS_FREEWAYS),
        )
    )

    # Identify HPMS features eligible for matching based on facility type, restrictions, and functional class.
    hpms_eligible = hpms.facility_t.lt(
        7
    ) & hpms.f_system.isin(  # exclude planned/unbuilt facilities
        HPMS_TO_AT
    )
    eligible_hpms = (
        hpms.loc[hpms_eligible]
        .rename(columns={"route_name": "name", "f_system": "source_class"})
        .assign(
            source="hpms",
            minmode=np.nan,
            from_node=None,
            to_node=None,
            is_ramp=hpms.facility_t.eq(4) | hpms.f_system.isin([1, 2]),
        )
    )

    eligible_hpms["route_id"] = eligible_hpms.route_id.fillna("")
    eligible_hpms["source_id"] = (
        eligible_hpms.route_id.fillna("").astype(str)
        + "|"
        + (
            eligible_hpms.begin_poin.astype(str)
            + "|"
            + eligible_hpms.end_point.astype(str)
            + "|fid="
            + eligible_hpms.index.astype(str)
        )
    )

    profile = pd.Series(
        {
            "AT links": len(at),
            "AT connectors": int(connector.sum()),
            "AT existing classes outside the target domain": int(
                (~at.Func_Class.isin(TARGET_CLASSES)).sum()
            ),
            "TNED road features": len(tned),
            "TNED eligible roadway or walk features": len(eligible_tned),
            "HPMS features intersecting AT extent": len(hpms),
            "HPMS eligible features": len(eligible_hpms),
        },
        name="links",
    )

    return Inputs(
        at,
        RoadIndex(eligible_tned),
        RoadIndex(eligible_hpms),
        profile,
        snapshot_signature(settings),
    )


def nearby_parts(index, geometries, max_radius):
    """Find the road parts available for matching each AT link.

    Query the source spatial index once at the maximum search radius, in US
    survey feet, so narrower search stages can reuse the same candidates.
    Return a mapping from positions in ``geometries`` to sorted positions in
    ``index.parts``. The mapping contains only links with nearby parts.
    """
    pair = index.tree.query(geometries, predicate="dwithin", distance=max_radius)
    # The index returns two rows. Transpose them to iterate over AT/road pairs.
    nearby = {}
    for link, part in pair.T:
        nearby.setdefault(link, []).append(part)
    return {
        link: np.asarray(sorted(parts), dtype=int) for link, parts in nearby.items()
    }


def candidate_rows(at_id, index, match, selected, widths):
    """Yield review-table rows for one AT link and one road source.

    Use the candidates and radius from the final search stage in ``match``.
    Each row follows ``CANDIDATE_COLUMNS``. Its coverage share is the length
    that the candidate could support divided by the full AT link length.
    The selected length counts the intervals actually assigned to that
    road in ``selected``. Roads with assigned length get the ``selected``
    role, and the other candidates get the ``alternative`` role.
    """
    _, candidates, _, _, radius = match
    for candidate in candidates:
        pos = candidate.road
        chosen = float(widths[selected == pos].sum())
        yield (
            at_id,
            index.source,
            index.keys[pos],
            int(index.codes[pos]),
            index.minmodes[pos],
            float(widths[candidate.mask].sum() / widths.sum()),
            candidate.distance,
            candidate.alignment,
            candidate.score,
            radius,
            chosen,
            "selected" if chosen else "alternative",
        )


def propose_link(line, tned, hpms, parts_tned, parts_hpms, settings, audit, candidates):
    """Match one AT link and record the evidence for its class proposal.

    Use the nearby part positions in ``parts_tned`` and ``parts_hpms`` to
    match sampled intervals against TNED first. When fallback is enabled,
    HPMS can fill intervals without a TNED match. If TNED matches part of
    the link, HPMS candidates must also reach that TNED corridor.

    Update ``audit`` in place with coverage, match confidence, and class
    evidence. Propose a class when the match covers enough of the link
    and the selected exposure category maps to a target class. An
    unresolved link retains its original class. Append the candidate
    rows from each source searched to ``candidates``.
    """
    at_id = audit["at_id"]
    points, vectors, widths = sample_link(line, settings["sample_spacing_ft"])
    all_intervals = np.ones(len(widths), dtype=bool)
    primary = match_source(
        tned, parts_tned, points, vectors, widths, settings, all_intervals
    )
    tn = primary[0]
    supplemental = np.full(len(widths), -1, dtype=int)
    secondary = None
    tned_positions = np.unique(tn[tn >= 0])

    if settings["hpms_fallback"] and np.any(tn < 0):
        available = tn < 0
        hp_parts = parts_hpms
        if len(tned_positions):
            source_geoms = tned.frame.geometry.iloc[tned_positions].to_numpy()
            # Fill gaps only where an HPMS road reaches the selected TNED corridor.
            reaches = shp.dwithin(
                hpms.parts[hp_parts, None], source_geoms, settings["chain_endpoint_ft"]
            ).any(axis=1)
            hp_parts = hp_parts[reaches]
        secondary = match_source(
            hpms, hp_parts, points, vectors, widths, settings, available
        )
        supplemental = secondary[0]

    # Combine the two sources' interval assignments to measure total coverage.
    matched = (tn >= 0) | (supplemental >= 0)
    covered = float(widths[matched].sum())
    share = covered / widths.sum()
    audit.update(
        coverage_share=share,
        tned_ft=float(widths[tn >= 0].sum()),
        hpms_ft=float(widths[supplemental >= 0].sum()),
        uncovered_ft=float(widths[~matched].sum()),
    )

    # Report TNED's match scores when it covers any interval. Use the HPMS
    # scores when HPMS supplies the only match.
    match = primary if np.any(tn >= 0) else secondary
    score, runner_up = match[2:4] if match is not None else (None, None)
    audit.update(match_score=score, competing_score=runner_up)

    flags = []
    if len(tned_positions) and np.any(supplemental >= 0):
        flags.append("mixed_source")
    elif np.any(supplemental >= 0):
        flags.append("tned_unmatched")

    if len(tned_positions) > 1 or len(np.unique(supplemental[supplemental >= 0])) > 1:
        flags.append("connected_chain")

    # A mixed-source match can have competing roads in either network.
    for result in (primary, secondary):
        if result is None:
            continue
        best, alternative = result[2:4]
        if (
            best is not None
            and alternative is not None
            and best - alternative <= settings["min_score_margin"]
        ):
            flags.append("ambiguous_match")
            break

    if 0 < share < settings["high_match_share"]:
        flags.append("partial_coverage")

    audit["match_status"] = (
        "matched"
        if share >= settings["min_match_share"]
        else ("insufficient_coverage" if covered else "no_candidate")
    )

    if audit["match_status"] == "matched":
        audit["match_confidence"] = (
            "review"
            if {"ambiguous_match", "partial_coverage"} & set(flags)
            else "geometry_supported"
        )

    chosen, highest, exposure_flags, coverage, sources = exposure_class(
        widths, tn, supplemental, tned, hpms, settings
    )

    if chosen is not None:
        source, code, target, rule = chosen
        authority = "hpms_fallback" if source == "hpms" else "tned"
        audit.update(
            class_authority=authority,
            source_class=code,
            class_rule=rule,
            class_source_ids=json.dumps(sources),
            class_coverage=json.dumps(coverage),
            highest_exposure=f"{highest[0]}:{highest[1]}",
            strict_max_target=highest[2],
        )

        if target is not None and audit["match_status"] == "matched":
            if target not in TARGET_CLASSES:
                raise ValueError(f"Crosswalk produced unsupported target {target}.")

            flags.extend(exposure_flags)
            if source == "hpms":
                flags.append("hpms_fallback")

            # Retain fallback provenance on both routine and review assignments.
            review_flags = set(flags) - {"mixed_source", "tned_unmatched", "hpms_fallback"}

            audit.update(
                proposed_class=target,
                final_class=target,
                class_confidence="review" if exposure_flags else "mapped",
                assignment_status="assigned_low_confidence" if review_flags else "assigned",
            )

        elif target is None and audit["match_status"] == "matched":
            audit["assignment_status"] = "unmapped_source_class"
            audit["class_confidence"] = "unmapped"

    audit["flags"] = "|".join(flags)
    candidates.extend(candidate_rows(at_id, tned, primary, tn, widths))

    if secondary is not None:
        candidates.extend(candidate_rows(at_id, hpms, secondary, supplemental, widths))


def apply_overrides(audit, path):
    overrides = pd.read_csv(path, dtype="string", keep_default_na=False)
    required = {"at_id", "target_class", "reviewer", "reason", "review_token"}

    if not required.issubset(overrides):
        raise ValueError(f"Override CSV requires {sorted(required)}.")

    overrides["at_id"] = integer_keys(overrides.at_id, "Override at_id (ROADSEGID)")
    audit = audit.set_index("at_id", drop=False)

    for row in overrides.itertuples(index=False):
        if row.at_id not in audit.index:
            raise ValueError(f"Unknown override AT link {row.at_id}.")

        current = audit.loc[row.at_id]
        if current.assignment_status == "excluded_connector":
            raise ValueError(f"Override targets a connector {row.at_id}.")

        if (
            row.target_class not in {str(code) for code in TARGET_CLASSES}
            or not row.reviewer.strip()
            or not row.reason.strip()
            or row.review_token != current.review_token
        ):
            raise ValueError(f"Invalid or stale override for {row.at_id}.")

        audit.loc[
            row.at_id,
            [
                "final_class",
                "assignment_status",
                "override_reviewer",
                "override_reason",
            ],
        ] = (int(row.target_class), "reviewed_override", row.reviewer, row.reason)

    return audit.reset_index(drop=True)


def run_updater(inputs, settings, *, limit=None, progress=None):
    """Produce one auditable decision per link. A sampled run is for inspection only."""
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("limit must be a positive integer or None.")

    at = (
        inputs.at
        if limit is None
        else inputs.at.sample(
            n=min(limit, len(inputs.at)), random_state=12
        ).sort_index()
    )
    work = shp.force_2d(at.geometry.to_numpy())
    valid = shp.is_valid(work) & np.isfinite(shp.length(work)) & (shp.length(work) > 0)
    active = valid & at.exclusion.eq("").to_numpy()

    lengths = shp.length(work)
    eligible = np.where(active, work, None)
    max_radius = max(settings["traveled_search_ft"])
    near_tned = nearby_parts(inputs.tned, eligible, max_radius)
    near_hpms = nearby_parts(inputs.hpms, eligible, max_radius)

    decisions, candidates = [], []
    empty = np.array([], dtype=int)
    matching_settings = {
        k: v
        for k, v in settings.items()
        if k not in {"overrides_csv", "previous_audit_csv", "output_root"}
    }

    signature = inputs.signature + json.dumps(matching_settings, sort_keys=True)

    for i, link in enumerate(at.itertuples()):
        length = float(lengths[i]) if valid[i] else 0.0
        old = int(link.Func_Class) if pd.notna(link.Func_Class) else None
        at_id = int(link.ROADSEGID)

        if link.exclusion:
            match_status = link.exclusion
        elif not valid[i]:
            match_status = "invalid_geometry"
        else:
            match_status = "no_candidate"

        audit = dict(
            at_id=at_id,
            object_id=int(link.Index),
            roadsegid=at_id,
            street=link.RD20FULL,
            original_class=old,
            proposed_class=None,
            final_class=old,
            match_status=match_status,
            assignment_status=link.exclusion or "unresolved",
            match_confidence="",
            class_confidence="",
            length_ft=length,
            coverage_share=0.0,
            tned_ft=0.0,
            hpms_ft=0.0,
            uncovered_ft=length,
            match_score=None,
            competing_score=None,
            class_authority="",
            source_class=None,
            class_rule="",
            class_source_ids="[]",
            detail_source_ids="[]",
            class_coverage="[]",
            highest_exposure="",
            strict_max_target=None,
            flags="",
            override_reviewer="",
            override_reason="",
        )

        if active[i] and (i in near_tned or i in near_hpms):
            propose_link(
                work[i],
                inputs.tned,
                inputs.hpms,
                near_tned.get(i, empty),
                near_hpms.get(i, empty),
                settings,
                audit,
                candidates,
            )

        review_evidence = json.dumps(audit, sort_keys=True, default=str).encode()
        audit["review_token"] = sha256(
            signature.encode() + review_evidence + (shp.to_wkb(work[i]) or b"")
        ).hexdigest()
        decisions.append(audit)

        if progress is not None and ((i + 1) % 10000 == 0 or i + 1 == len(at)):
            progress(i + 1, len(at))

    audit = pd.DataFrame(decisions)
    for field in (
        "original_class",
        "proposed_class",
        "final_class",
        "source_class",
        "strict_max_target",
    ):
        audit[field] = audit[field].astype("Int64")

    if settings["overrides_csv"] is not None:
        if limit is not None:
            raise ValueError("Run the full network when applying an override table.")
        audit = apply_overrides(audit, settings["overrides_csv"])

    audit["preserved_domain_exception"] = ~audit.final_class.isin(TARGET_CLASSES)
    audit["changed"] = audit.original_class.ne(audit.final_class).fillna(
        False
    ) | audit.original_class.isna().ne(audit.final_class.isna())
    audit["review_required"] = audit.assignment_status.isin(
        ["unresolved", "assigned_low_confidence", "unmapped_source_class"]
    )

    summary = (
        audit.groupby(["assignment_status", "class_authority"], dropna=False)
        .agg(
            links=("at_id", "size"),
            length_ft=("length_ft", "sum"),
            tned_ft=("tned_ft", "sum"),
            hpms_ft=("hpms_ft", "sum"),
            uncovered_ft=("uncovered_ft", "sum"),
            changes=("changed", "sum"),
        )
        .reset_index()
    )
    summary["coverage_share"] = (
        summary.tned_ft + summary.hpms_ft
    ) / summary.length_ft.replace(0, np.nan)

    transitions = pd.crosstab(
        audit.original_class.astype("string").fillna("Missing"),
        audit.final_class.astype("string").fillna("Missing"),
        margins=True,
        margins_name="Total",
    )

    differences = pd.DataFrame()
    if settings["previous_audit_csv"] is not None and limit is None:
        key_fields = {"at_id", "roadsegid"}
        decision_fields = {"final_class", "assignment_status"}
        fields = key_fields | decision_fields
        previous = pd.read_csv(
            settings["previous_audit_csv"],
            usecols=lambda field: field in fields,
            dtype={"at_id": "string", "roadsegid": "string"},
        )
        if not decision_fields.issubset(previous) or not key_fields.intersection(previous):
            raise ValueError(
                "Previous audit CSV requires final_class, assignment_status, "
                "and a ROADSEGID column named at_id or roadsegid."
            )
        # Earlier audit CSVs recorded GlobalID as at_id and ROADSEGID separately.
        previous["at_id"] = integer_keys(
            previous.pop("roadsegid") if "roadsegid" in previous else previous.at_id,
            "Previous audit ROADSEGID",
        )
        differences = previous.merge(
            audit[["at_id", "final_class", "assignment_status"]],
            on="at_id",
            how="outer",
            suffixes=("_prior", ""),
            indicator=True,
            validate="one_to_one",
        )

        differences = differences[
            differences["_merge"].ne("both")
            | differences.final_class_prior.fillna(-999).ne(
                differences.final_class.fillna(-999)
            )
            | differences.assignment_status_prior.ne(differences.assignment_status)
        ]

    return Run(
        audit,
        pd.DataFrame(candidates, columns=CANDIDATE_COLUMNS),
        summary,
        transitions,
        differences,
        limit is None,
    )
