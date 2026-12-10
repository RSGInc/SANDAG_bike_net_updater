"""Package review results and apply class decisions to a verified geodatabase copy."""

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely

try:
    from osgeo import gdal, ogr
except ImportError as exc:
    raise ImportError(
        "File geodatabase export requires working GDAL Python bindings. "
        "See the notebook setup for the export dependency group and native GDAL installation."
    ) from exc

from bike_net_matching import TARGET_CLASSES
from bike_net_updater import WORK_CRS, snapshot_signature

FILE_GDB = "OpenFileGDB"


def network_feature_class(path, layer_name, *, update=False):
    flags = gdal.OF_VECTOR | (gdal.OF_UPDATE if update else gdal.OF_READONLY)
    dataset = gdal.OpenEx(str(path), flags, allowed_drivers=[FILE_GDB])
    if dataset is None:
        raise RuntimeError(
            f"OpenFileGDB could not {'update' if update else 'read'} {path}."
        )
    layer = dataset.GetLayerByName(layer_name)
    if layer is None:
        dataset.Close()
        raise ValueError(f"{path} does not contain {layer_name}.")
    return dataset, layer


def update_copy(path, layer_name, audit):
    """Edit the integer class field through OGR without rebuilding the feature class."""
    dataset, layer = network_feature_class(path, layer_name, update=True)
    try:
        change = audit.loc[
            audit.changed, ["object_id", "at_id", "final_class", "assignment_status"]
        ]
        if (
            not change.final_class.isin(TARGET_CLASSES).all()
            or change.assignment_status.eq("excluded_connector").any()
        ):
            raise ValueError(
                "Export includes an invalid class or an edit to a connector."
            )
        for link in change.itertuples(index=False):
            feature = layer.GetFeature(link.object_id)
            if feature is None or feature["ROADSEGID"] != link.at_id:
                raise ValueError(f"Source key changed for {link.at_id}.")
            feature.SetField("Func_Class", int(link.final_class))
            if layer.SetFeature(feature) != ogr.OGRERR_NONE:
                raise RuntimeError(f"Could not update {link.at_id}.")
    finally:
        layer = None
        dataset.Close()


def verify_network(source, output, layer_name, audit):
    """Check every link, all field values, and native geometry including Z/M."""
    original, old_layer = network_feature_class(source, layer_name)
    try:
        updated, new_layer = network_feature_class(output, layer_name)
        try:
            count = len(audit)
            if (
                old_layer.GetFeatureCount() != count
                or new_layer.GetFeatureCount() != count
            ):
                raise ValueError("Source, output and audit link counts disagree.")
            if not old_layer.GetSpatialRef().IsSame(new_layer.GetSpatialRef()):
                raise ValueError("Output spatial reference differs from the source.")
            final = audit.set_index("at_id", verify_integrity=True)[
                ["original_class", "final_class"]
            ]
            decisions = dict(
                zip(final.index, final.itertuples(index=False, name=None), strict=True)
            )
            for old, new in zip(old_layer, new_layer, strict=True):
                at_id = old["ROADSEGID"]
                before, after = decisions[at_id]
                old_fields = old.items()
                if old_fields["Func_Class"] != (
                    None if pd.isna(before) else int(before)
                ):
                    raise ValueError(
                        f"Audit original class differs from source for {at_id}."
                    )
                old_fields["Func_Class"] = None if pd.isna(after) else int(after)
                old_geom, new_geom = old.GetGeometryRef(), new.GetGeometryRef()
                same_geom = (old_geom is None and new_geom is None) or (
                    old_geom is not None
                    and new_geom is not None
                    and old_geom.ExportToIsoWkb() == new_geom.ExportToIsoWkb()
                )
                new_fields = new.items()
                if (
                    old.GetFID() != new.GetFID()
                    or not same_geom
                    or old_fields.keys() != new_fields.keys()
                    or any(
                        a != b and not (pd.isna(a) and pd.isna(b))
                        for a, b in zip(
                            old_fields.values(), new_fields.values(), strict=True
                        )
                    )
                ):
                    raise ValueError(
                        f"Output changed geometry, IDs, or unrelated attributes for {at_id}."
                    )
        finally:
            new_layer = None
            updated.Close()
    finally:
        old_layer = None
        original.Close()


def write_review_layers(target, inputs, run):
    # Use 32-bit codes for portable file geodatabase tables. Render the snapshot
    # ObjectID as text so a 64-bit identifier can be retained exactly.
    audit = run.audit.astype(
        {
            "at_id": "Int32",
            "original_class": "Int32",
            "proposed_class": "Int32",
            "final_class": "Int32",
            "source_class": "Int32",
            "strict_max_target": "Int32",
            "roadsegid": "Int32",
            "object_id": "string",
        }
    )
    review = audit.loc[
        audit.review_required,
        [
            "at_id",
            "assignment_status",
            "match_status",
            "match_confidence",
            "class_confidence",
            "original_class",
            "final_class",
            "coverage_share",
            "flags",
        ],
    ]
    geometry = inputs.at.set_index("ROADSEGID").geometry.reindex(review.at_id).to_numpy()
    if len(review):
        pyogrio.write_dataframe(
            gpd.GeoDataFrame(review, geometry=geometry, crs=WORK_CRS),
            target,
            layer="AT_Review",
            driver=FILE_GDB,
            geometry_type="MultiLineString",
            promote_to_multi=True,
        )
    if len(run.candidates):
        roads = pd.concat([inputs.tned.frame, inputs.hpms.frame], ignore_index=True)
        fields = ["source", "source_id", "source_class", "name", "geometry"]
        for role, layer_name in (
            ("selected", "Selected_Roads"),
            ("alternative", "Candidate_Roads"),
        ):
            subset = run.candidates[run.candidates.role.eq(role)]
            if not len(subset):
                continue
            counts = (
                subset.groupby(["source", "source_id"])
                .size()
                .rename("at_link_count")
                .reset_index()
            )
            mapped = roads[fields].merge(
                counts, on=["source", "source_id"], validate="one_to_one"
            )
            mapped = mapped.astype({"source_class": "Int32", "at_link_count": "Int32"})
            pyogrio.write_dataframe(
                mapped,
                target,
                layer=layer_name,
                driver=FILE_GDB,
                geometry_type="MultiLineString",
                promote_to_multi=True,
            )
    pyogrio.write_dataframe(audit, target, layer="AT_Class_Audit", driver=FILE_GDB)
    if len(run.candidates):
        candidates = run.candidates.astype(
            {
                "at_id": "Int32",
                "source_class": "Int32",
                "tned_minmode": "Int32",
                "radius_ft": "float64",
            }
        )
        pyogrio.write_dataframe(
            candidates, target, layer="Match_Candidates", driver=FILE_GDB
        )
    exceptions = audit.loc[
        audit.preserved_domain_exception,
        ["at_id", "original_class", "final_class", "assignment_status", "match_status"],
    ]
    if len(exceptions):
        pyogrio.write_dataframe(
            exceptions, target, layer="Preserved_Class_Exceptions", driver=FILE_GDB
        )


def export_run(inputs, settings, run):
    """Publish a new run directory only after the copied network passes fidelity checks."""
    if not run.complete or len(run.audit) != len(inputs.at):
        raise ValueError("Export requires a full-network run.")
    if inputs.signature != snapshot_signature(settings):
        raise ValueError(
            "An input snapshot changed after loading. Rerun before export."
        )
    gdal.UseExceptions()
    driver = gdal.GetDriverByName(FILE_GDB)
    if driver is None or driver.GetMetadataItem("DCAP_UPDATE") != "YES":
        raise RuntimeError(
            "File geodatabase export requires GDAL with OpenFileGDB update support."
        )
    source = Path(settings["at"]["path"])
    if source.suffix.lower() != ".gdb" or not source.is_dir():
        raise ValueError("Updated-network export requires a file geodatabase AT input.")
    root = Path(settings["output_root"])
    if root.is_relative_to(source):
        raise ValueError("Choose an output directory outside the input geodatabase.")
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    destination = root / f"{stamp}_{uuid4().hex[:8]}"
    layer = settings["at"]["layer"]
    with TemporaryDirectory(prefix="bike_update_", dir=root) as staging:
        staged = Path(staging) / "run"
        staged.mkdir()
        target = staged / "AT_Updated.gdb"
        shutil.copytree(source, target, ignore=shutil.ignore_patterns("*.lock"))
        update_copy(target, layer, run.audit)
        write_review_layers(target, inputs, run)
        verify_network(source, target, layer, run.audit)
        if inputs.signature != snapshot_signature(settings):
            raise ValueError("An input snapshot changed while exporting.")
        run.audit.to_csv(staged / "audit.csv", index=False)
        run.summary.to_csv(staged / "summary.csv", index=False)
        run.transitions.to_csv(staged / "class_transitions.csv")
        if settings["previous_audit_csv"] is not None:
            run.differences.to_csv(staged / "previous_run_differences.csv", index=False)
        manifest = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "matching_crs": WORK_CRS.to_string(),
            "matching_units": "US survey feet",
            "target_classes": sorted(TARGET_CLASSES),
            "network_layer": layer,
            "review_gdb": target.name,
            "links": len(run.audit),
            "changed_links": int(run.audit.changed.sum()),
            "input_snapshot_signature": inputs.signature,
            "settings": settings,
            "input_profile": {key: int(value) for key, value in inputs.profile.items()},
            "versions": {
                "gdal": gdal.VersionInfo("RELEASE_NAME"),
                "pyogrio": pyogrio.__version__,
                "geopandas": gpd.__version__,
                "shapely": shapely.__version__,
                "pandas": pd.__version__,
                "numpy": np.__version__,
            },
        }
        (staged / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        staged.rename(destination)
    return destination
