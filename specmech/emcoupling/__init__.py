"""Layer 3 — electromechanical coupling on stacked blocks.

Structural displacement field (arm placement errors) -> electromagnetic
performance (phased-array gain loss, pointing shift) -> online
compensation (re-grasp the worst element). Miniaturizes the Duan-school
coupling thesis at classroom scale; see `array_factor` for the physics
and `compensation` for the closed loop.

Deliberately docstring-only (house style, cf. specmech.core): the
submodule `array_factor` and its headline function share a name, so
re-exporting the function here would shadow the submodule for
``from specmech.emcoupling import array_factor`` users. Import from the
submodules directly.
"""
