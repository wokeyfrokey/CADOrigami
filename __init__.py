"""
CADOrigami — STEP-to-NURBS hard-surface manual retopology extension for Blender 5.3.
License: GPL-3.0-or-later
"""

from . import (
    properties,
    overlay,
    gizmos,
    operators,
    ui,
)

# Registration order: Model -> Viewport Overlays & Gizmos -> Controllers -> View
_modules = (
    properties,
    overlay,
    gizmos,
    operators,
    ui,
)


def register():
    for mod in _modules:
        mod.register()


def unregister():
    for mod in reversed(_modules):
        mod.unregister()
