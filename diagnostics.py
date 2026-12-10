"""Per-patch remesh diagnostics schema and scoring (M0).

HARD CONSTRAINT: this module must import only the Python standard library.
It is imported from three places that cannot tolerate Blender types here:

  * ``properties.py`` (patch-row enum vocabularies) -- imported at addon
    registration, before any operator runs;
  * ``remesher.py`` (diag construction, scoring);
  * the test suite from a *bare* CPython subprocess that has no ``bpy``.

Do not add ``import bpy``/``bmesh`` or any ``from . import ...`` addon module
here, directly or through a helper.  If a future diagnostic needs a Blender
object, pass the derived scalar in -- do not import the object's module.
"""

import json


# The twelve keys of the M0 per-patch diagnostic.  Every diag has exactly
# these keys: no optional keys, no extra keys.  The factory enforces this.
SCHEMA_KEYS_V1 = (
    "patch_id",
    "patch_type",
    "status",
    "strategy",
    "reason",
    "faces_created",
    "ngons",
    "max_dev_mm",
    "avg_dev_mm",
    "dev_score",
    "topology_score",
    "score",
)

# Persisted on `CADOrigamiPatchItem.resolve_status` / `resolve_strategy`.
RESOLVE_STATUSES = ('OK', 'FALLBACK', 'REJECTED', 'FAILED')
RESOLVE_STRATEGIES = ('PLANAR', 'COONS', 'NURBS_UV', 'NONE')

# Values every key can carry before the patch is generated.  `patch_id` and
# `patch_type` have no meaningful default and must be supplied by the caller.
_DEFAULTS = {
    "patch_id": 0,
    "patch_type": "",
    "status": "FAILED",
    "strategy": "NONE",
    "reason": "",
    "faces_created": 0,
    "ngons": 0,
    "max_dev_mm": 0.0,
    "avg_dev_mm": 0.0,
    "dev_score": 0.0,
    "topology_score": 0.0,
    "score": 0.0,
}

_REQUIRED = ("patch_id", "patch_type")

_VALID_STATUS = frozenset(RESOLVE_STATUSES)
_VALID_STRATEGY = frozenset(RESOLVE_STRATEGIES)


def make_diag(**overrides):
    """Returns a fully populated twelve-key diagnostic dict.

    ``patch_id`` and ``patch_type`` are required.  Unknown keys are rejected
    rather than silently stored, so a typo in a caller fails at construction
    instead of surfacing as a missing/extra key in the test.
    """
    missing = [k for k in _REQUIRED if k not in overrides]
    if missing:
        raise TypeError(f"make_diag missing required keys: {missing}")
    unknown = set(overrides) - set(SCHEMA_KEYS_V1)
    if unknown:
        raise KeyError(f"make_diag unknown keys: {sorted(unknown)}")

    diag = dict(_DEFAULTS)
    diag.update(overrides)

    if set(diag) != set(SCHEMA_KEYS_V1):
        raise AssertionError("diag schema drift: keys do not match SCHEMA_KEYS_V1")
    if diag["status"] not in _VALID_STATUS:
        raise ValueError(f"invalid diag status: {diag['status']!r}")
    if diag["strategy"] not in _VALID_STRATEGY:
        raise ValueError(f"invalid diag strategy: {diag['strategy']!r}")
    return diag


def apply_score(diag, tolerance_mm):
    """Fills dev_score/topology_score/score from the diag's own geometry.

    Quality is a *patch-local* property: deviation of the patch's own faces
    from its CAD surface, plus the fraction of its faces that are not N-gons.
    It deliberately does not read `validate_retopo_mesh`'s global report -- M0
    writes these fields per patch, and the global report is produced by a
    separate pass after remeshing.
    """
    if diag["status"] in ("FAILED", "REJECTED"):
        diag["dev_score"] = 0.0
        diag["topology_score"] = 0.0
        diag["score"] = 0.0
        return diag

    tol = max(1e-6, float(tolerance_mm))
    dev = max(float(diag["max_dev_mm"]), float(diag["avg_dev_mm"]))
    diag["dev_score"] = round(max(0.0, min(1.0, 1.0 - dev / tol)), 6)

    faces = max(0, int(diag["faces_created"]))
    if faces == 0:
        diag["topology_score"] = 0.0
    else:
        bad = max(0, min(faces, int(diag["ngons"])))
        diag["topology_score"] = round(1.0 - bad / faces, 6)

    diag["score"] = round(
        0.7 * float(diag["dev_score"]) + 0.3 * float(diag["topology_score"]), 6
    )
    return diag


def quality_json(diag):
    """Serializes the score breakdown stored in `resolve_quality`."""
    return json.dumps(
        {
            "dev_mm": round(
                max(float(diag["max_dev_mm"]), float(diag["avg_dev_mm"])), 4
            ),
            "dev_score": diag["dev_score"],
            "topology_score": diag["topology_score"],
            "faces_created": int(diag["faces_created"]),
            "ngons": int(diag["ngons"]),
            "score": diag["score"],
        },
        sort_keys=True,
    )
