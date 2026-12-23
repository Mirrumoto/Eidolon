"""Headless Blender backend for the Phase 4 head/body graft.

Invoked by ``pipeline_installer.runtime.merge_head_body`` as::

    blender --background --factory-startup --python merge_head_body_blender.py -- \
        --body BODY.glb --head HEAD.glb --output OUT.glb [--body-cut-height F] [--head-cut-height F] \
        [--blend-radius F] [--head-scale-multiplier F]

It follows exactly the geometry contract documented in ``merge_head_body.py`` (the shared helpers
are imported from there, so both backends detect, cut and align identically): reduce each mesh to
its largest connected component (stray marching-cubes fragments would survive the cuts as sliver
shells), detect the up axis from the body mesh, plan each mesh's own mid-neck cut plane
(auto-detected neck pinch or an explicit fraction), funnel the body's neck vertices onto the head ring
(``taper_body_neck``) so the necks meet without a ledge, then slice the body below its plane and the head
above its own -- discarding the bust's shoulders/chest -- with an exact ``bmesh`` plane bisect and a
triangle-filled cap (a box-cutter boolean misclassified inside/outside on Hunyuan3D's non-manifold shells and
left holes). Scale the head by the ratio of the two
head-region heights (narrower-axis skull widths as the fallback, optionally multiplied by
``--head-scale-multiplier``) so it fills exactly the slot it replaces, seat its cut ring on the
body's with only a small watertight-union embed, union with an exact boolean, then smooth a
vertex-group-weighted band around the seam only (a single Smooth modifier; its weights fade linearly
to zero well below the chin/jaw) -- facial detail far from the cut plane is preserved. Finally the
merged mesh is marked smooth-shaded and exported as GLB (with any leftover cutter/temporary object
removed first) and a one-line ``EIDOLON_MERGE_REPORT {json}`` summary is printed for the dispatcher
to parse.

Runs inside Blender's own Python; only ``bpy``, ``bmesh``, ``mathutils`` and numpy (bundled with
Blender) are used here.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Share the alignment math with the pure-Python backend so both place/cut identically.
_SRC = Path(__file__).resolve().parents[3]  # .../src
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from pipeline_installer.runtime.merge_head_body import (  # noqa: E402
    DEFAULT_BLEND_RADIUS_FRACTION,
    REPORT_MARKER,
    SMOOTH_MAX_DISPLACEMENT,
    SMOOTHING_ITERATIONS,
    largest_component_face_mask,
    plan_merge,
    taper_body_neck,
    up_axis,
)


def _parse_args() -> argparse.Namespace:
    """Read our options from everything Blender's command line placed after ``--``."""
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Blender head/body merge backend (invoked headless).")
    ap.add_argument("--body", type=Path, required=True)
    ap.add_argument("--head", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--body-cut-height", type=float, default=None,
                    help="explicit body neck cut plane (fraction of body height); default auto-detect")
    ap.add_argument("--head-cut-height", type=float, default=None,
                    help="explicit head mid-neck cut plane (fraction of head height); default auto-detect")
    ap.add_argument("--blend-radius", type=float, default=DEFAULT_BLEND_RADIUS_FRACTION)
    ap.add_argument("--head-scale-multiplier", type=float, default=1.0,
                    help="multiply the auto-computed head scale factor to dial proportions "
                         "(default 1.0); the auto-alignment math is unchanged")
    return ap.parse_args(argv)


def _world_vertices(obj):
    """World-space (N, 3) float64 vertex coordinates of an object's mesh data."""
    import numpy as np

    matrix = np.array(obj.matrix_world)
    count = len(obj.data.vertices)
    coords = np.empty(count * 3, dtype=np.float32)  # foreach_get requires the attribute's own dtype
    obj.data.vertices.foreach_get("co", coords)
    return coords.reshape(-1, 3).astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3]


def _world_bounds(obj) -> tuple[list[float], list[float]]:
    """Axis-aligned world-space bounds of an object's mesh data."""
    world = _world_vertices(obj)
    return world.min(axis=0).tolist(), world.max(axis=0).tolist()


def _import_glb(bpy, filepath: Path, name: str):
    """Import one GLB and join everything it contains into a single object with applied transforms."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(filepath))
    new_objects = [obj for obj in bpy.data.objects if obj not in before and obj.type == "MESH"]
    if not new_objects:
        raise RuntimeError(f"{filepath} imported no mesh objects.")
    for obj in bpy.data.objects:
        obj.select_set(False)
    active = new_objects[0]
    active.select_set(True)
    bpy.context.view_layer.objects.active = active
    if len(new_objects) > 1:
        bpy.ops.object.join()
    joined = bpy.context.view_layer.objects.active
    joined.name = name
    joined.data.name = name
    with bpy.context.temp_override(object=joined, active_object=joined, selected_objects=[joined],
                                   selected_editable_objects=[joined]):
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return joined


def _apply_transforms(bpy, obj) -> None:
    with bpy.context.temp_override(object=obj, active_object=obj, selected_objects=[obj],
                                   selected_editable_objects=[obj]):
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)


def _keep_largest_component(bpy, obj, label: str) -> None:
    """Reduce an imported object to its largest connected component in place.

    Hunyuan3D GLB outputs carry stray marching-cubes fragments (thousands of tiny disconnected
    shells); they survive the neck cuts as sliver shells and pollute the exact boolean union, so
    both backends filter them out before planning. Uses the same shared vertex-connectivity mask as
    the pure-Python backend; UV/material layers survive because only the dead faces (and the
    vertices they leave loose) are deleted from the bmesh.
    """
    import bmesh
    import numpy as np

    polygon_count = len(obj.data.polygons)
    if len(obj.data.loops) == polygon_count * 3:
        try:  # GLB imports are triangulated, so a flat (3P,) read is exact
            flat = np.empty(polygon_count * 3, dtype=np.int64)
            obj.data.polygons.foreach_get("vertices", flat)
            faces = flat.reshape(polygon_count, 3)
        except (TypeError, ValueError):
            faces = np.array([polygon.vertices for polygon in obj.data.polygons], dtype=np.int64)
    else:  # non-triangular polygons: read them one by one
        faces = np.array([polygon.vertices for polygon in obj.data.polygons], dtype=np.int64)

    mask = largest_component_face_mask(faces)
    kept_faces = int(mask.sum())
    if kept_faces == polygon_count:
        print(f"{label} mesh: single connected component ({kept_faces} faces).")
        return
    dead_indices = np.nonzero(~mask)[0]
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.faces.ensure_lookup_table()
        dead = [bm.faces[int(index)] for index in dead_indices]
        bmesh.ops.delete(bm, geom=dead, context="FACES")
        loose_verts = [vertex for vertex in bm.verts if not vertex.link_faces]
        if loose_verts:
            bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")
        loose_edges = [edge for edge in bm.edges if not edge.link_faces]
        if loose_edges:  # wire edges left behind by the deleted fragments must not reach the export
            bmesh.ops.delete(bm, geom=loose_edges, context="EDGES")
        bm.to_mesh(obj.data)
    finally:
        bm.free()
    obj.data.update()
    print(f"{label} mesh: kept the largest connected component ({kept_faces} of {polygon_count} "
          f"faces); dropped {polygon_count - kept_faces} stray fragment faces.")


def _set_local_vertices(obj, coords) -> None:
    """Write (N, 3) coordinates back to an object whose transforms are already applied."""
    import numpy as np

    obj.data.vertices.foreach_set("co", np.ascontiguousarray(coords, dtype=np.float32).ravel())
    obj.data.update()


def _bisect_cut(obj, up: int, plane: float, keep_side: str, label: str) -> None:
    """Cut ``obj`` exactly at the plane and cap the opening with a triangle fill.

    ``keep_side`` is ``"below"`` or ``"above"``. A topological bisect (unlike a cutter-box boolean)
    never misclassifies inside/outside on the non-manifold shells Hunyuan3D produces.
    """
    import bmesh

    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        normal = [0.0, 0.0, 0.0]
        normal[up] = 1.0
        origin = [0.0, 0.0, 0.0]
        origin[up] = plane
        result = bmesh.ops.bisect_plane(
            bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces), dist=1e-7,
            plane_co=origin, plane_no=normal,
            clear_outer=(keep_side == "below"), clear_inner=(keep_side == "above"),
        )
        rim = [e for e in result["geom_cut"] if isinstance(e, bmesh.types.BMEdge) and e.is_valid and e.is_boundary]
        if not rim:
            raise RuntimeError(f"Cutting the {label} at its neck plane left no cut rim; check the cut height.")
        bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=False, edges=rim)
        stray = [v for v in bm.verts if not v.link_faces]
        if stray:
            bmesh.ops.delete(bm, geom=stray, context="VERTS")
        bm.to_mesh(obj.data)
    finally:
        bm.free()
    obj.data.update()
    if not len(obj.data.polygons):
        raise RuntimeError(f"Cutting the {label} at its neck plane removed everything; check the cut height.")


def _clean_shell(obj, label: str) -> None:
    """Weld, drop degenerate faces and orient normals so the exact boolean sees consistent shells."""
    import bmesh

    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        before = len(bm.verts)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
        bmesh.ops.dissolve_degenerate(bm, dist=1e-9, edges=bm.edges)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        nonmanifold = sum(1 for e in bm.edges if len(e.link_faces) > 2)
        bm.to_mesh(obj.data)
        print(f"{label} shell: welded {before - len(bm.verts)} vertices; {nonmanifold} non-manifold edges remain.")
    finally:
        bm.free()
    obj.data.update()


def _boolean(bpy, target, operand, operation: str) -> None:
    """Apply an exact boolean modifier (target <- operation with operand), then delete the operand."""
    modifier = target.modifiers.new(name="EidolonMerge", type="BOOLEAN")
    modifier.operation = operation
    modifier.object = operand
    modifier.solver = "EXACT"
    if hasattr(modifier, "use_hole_tolerant"):
        # Hunyuan3D meshes are not watertight (marching-cubes seams leave boundary edges), and at
        # certain cut heights the plain EXACT solver misclassifies inside/outside on them and leaves
        # parts of the cutter box inside the result -- the "inverted funnel" explosion. The
        # hole-tolerant exact mode classifies open shells correctly; on already-clean cuts it only
        # seals tiny gaps (a handful of vertices), never changing the geometry's bounds.
        modifier.use_hole_tolerant = True
    with bpy.context.temp_override(object=target, active_object=target, selected_objects=[target],
                                   selected_editable_objects=[target]):
        bpy.ops.object.modifier_apply(modifier=modifier.name)
    mesh_data = operand.data
    bpy.data.objects.remove(operand, do_unlink=True)
    if mesh_data.users == 0:
        bpy.data.meshes.remove(mesh_data)


def _smooth_seam_band(bpy, obj, up: int, cut_z: float, blend_radius: float) -> int:
    """Weight a vertex group around the seam and smooth only that band (a single Smooth pass).

    Weights are clamped to [0.0, 1.0] and fade linearly to zero at +/- ``blend_radius`` from the cut
    plane -- the band sits on the neck cylinder, so the falloff reaches zero well below the
    chin/jaw and the facial detail above it is never touched. Only the standard Smooth modifier is
    used: the weighted Corrective Smooth pass that once accompanied it is gone (it compounded the
    seam damage on exact-boolean sliver triangles). The "inverted funnel" explosion itself was
    traced to cutter-box geometry leaking through a degenerate exact boolean at the body cut --
    fixed in ``_boolean`` via hole-tolerant mode -- not to the smoothing.
    """
    import numpy as np

    count = len(obj.data.vertices)
    coords = np.empty(count * 3, dtype=np.float32)  # foreach_get requires the attribute's own dtype
    obj.data.vertices.foreach_get("co", coords)
    distance = np.abs(coords.reshape(-1, 3).astype(np.float64)[:, up] - cut_z)
    weight = np.clip(1.0 - distance / blend_radius, 0.0, 1.0)  # strictly within [0.0, 1.0]
    indices = np.nonzero(weight > 0.0)[0]

    group = obj.vertex_groups.new(name="seam_band")
    for index, value in zip(indices.tolist(), weight[indices].tolist()):
        group.add([index], float(value), "REPLACE")

    modifier = obj.modifiers.new(name="SeamSmooth", type="SMOOTH")
    modifier.factor = 0.5
    modifier.iterations = SMOOTHING_ITERATIONS
    modifier.vertex_group = group.name  # weights the smoothing to the seam band only
    if hasattr(modifier, "use_vertex_group"):  # older Blender versions gate it behind a toggle
        modifier.use_vertex_group = True
    before = coords.reshape(-1, 3).astype(np.float64)
    with bpy.context.temp_override(object=obj, active_object=obj, selected_objects=[obj],
                                   selected_editable_objects=[obj]):
        bpy.ops.object.modifier_apply(modifier=modifier.name)
    after = np.empty(count * 3, dtype=np.float32)
    obj.data.vertices.foreach_get("co", after)
    after = after.reshape(-1, 3).astype(np.float64)
    delta = after - before
    moved = np.linalg.norm(delta, axis=1)
    limit = SMOOTH_MAX_DISPLACEMENT * blend_radius
    over = moved > limit
    if bool(over.any()):  # a runaway pass on sliver triangles must never relocate a vertex far
        after[over] = before[over] + delta[over] * (limit / moved[over])[:, None]
        _set_local_vertices(obj, after)
    return int(len(indices))


def main() -> None:
    args = _parse_args()
    import bpy

    for obj in list(bpy.data.objects):  # start from an empty scene (--factory-startup ships a cube/camera/light)
        bpy.data.objects.remove(obj, do_unlink=True)

    body = _import_glb(bpy, args.body, "Body")
    head = _import_glb(bpy, args.head, "Head")

    # Stray marching-cubes fragments would survive the neck cuts as sliver shells and pollute the
    # exact boolean union; reduce both meshes to their largest connected component first.
    _keep_largest_component(bpy, body, "Body")
    _keep_largest_component(bpy, head, "Head")

    body_lo, body_hi = _world_bounds(body)
    up = up_axis([body_hi[i] - body_lo[i] for i in range(3)])
    plan = plan_merge(
        _world_vertices(body), _world_vertices(head), up,
        args.body_cut_height, args.head_cut_height, args.blend_radius,
        args.head_scale_multiplier,
    )
    print(
        f"Neck cuts: body {plan.body_cut_fraction:.4f} of its height (z={plan.body_cut_z:.4f}), "
        f"head {plan.head_cut_fraction:.4f} of its height (z={plan.head_cut_z:.4f})."
    )
    multiplier_note = "" if plan.head_scale_multiplier == 1.0 else (
        f" x head-scale-multiplier {plan.head_scale_multiplier:g}"
    )
    print(
        f"Head scale {plan.scale:.4f} from {plan.scale_source}: auto ratio {plan.auto_scale:.4f}"
        f"{multiplier_note} (old neck-ratio scale was "
        f"{plan.neck_scale:.4f}); head-region heights {plan.head_region_heights[0]:.4f} body / "
        f"{plan.head_region_heights[1]:.4f} head, skull widths {plan.skull_widths[0]:.4f} / "
        f"{plan.skull_widths[1]:.4f}, neck rings {plan.neck_widths[0]:.4f} / "
        f"{plan.neck_widths[1]:.4f}."
    )

    # Cut the head at its own mid-neck plane in its own coordinates (exact bisect + cap):
    # everything below -- the bust's shoulders, chest and clothing -- is discarded.
    _bisect_cut(head, up, plan.head_cut_z, "above", "head")

    # Seat the cut head: uniform scale about the (now world-origin) object origin, then translate
    # so its neck ring's centroid lands on the body's neck ring's centroid.
    head.scale = (plan.scale, plan.scale, plan.scale)
    _apply_transforms(bpy, head)
    head.location = plan.translation
    _apply_transforms(bpy, head)

    # Funnel the body's neck onto the head ring, then cut it at its own neck plane, keeping
    # everything below it.
    _set_local_vertices(body, taper_body_neck(
        _world_vertices(body), up, plan.body_cut_z, plan.taper_height, plan.body_ring_centre,
        plan.taper_radii, plan.taper_factors,
    ))
    _bisect_cut(body, up, plan.body_cut_z, "below", "body")
    _clean_shell(body, "Body")
    _clean_shell(head, "Head")

    # Union the two parts into one watertight mesh.
    _boolean(bpy, body, head, "UNION")

    smoothed = _smooth_seam_band(bpy, body, up, plan.body_cut_z, plan.blend_width)

    # Belt-and-braces check that nothing but the merged mesh survives into the export: the boolean
    # operands delete themselves, but any leftover cutter box or temporary object is removed here.
    for stray in [obj for obj in bpy.data.objects if obj is not body]:
        print(f"Removing stray object from the export scene: {stray.name}", file=sys.stderr)
        stray_mesh = stray.data
        bpy.data.objects.remove(stray, do_unlink=True)
        if getattr(stray_mesh, "users", 0) == 0:
            bpy.data.meshes.remove(stray_mesh)

    # Mark all polygons smooth so exported vertex normals interpolate cleanly across curved creases.
    body.data.polygons.foreach_set("use_smooth", [True] * len(body.data.polygons))
    body.data.update()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    for obj in bpy.data.objects:
        obj.select_set(obj is body)
    bpy.context.view_layer.objects.active = body
    bpy.ops.export_scene.gltf(filepath=str(args.output), export_format="GLB", use_selection=True)

    lo, hi = _world_bounds(body)
    report = {
        "output": str(args.output),
        "vertices": len(body.data.vertices),
        "faces": len(body.data.polygons),
        "bounds_min": [round(float(v), 6) for v in lo],
        "bounds_max": [round(float(v), 6) for v in hi],
        "body_cut_fraction": round(plan.body_cut_fraction, 5),
        "head_cut_fraction": round(plan.head_cut_fraction, 5),
        "scale_anchor_fraction": round(plan.scale_anchor_fraction, 5),
        "scale_factor": round(plan.scale, 5),
        "scale_source": plan.scale_source,
        "auto_scale": round(plan.auto_scale, 5),
        "head_scale_multiplier": round(plan.head_scale_multiplier, 5),
        "neck_scale": round(plan.neck_scale, 5),
        "neck_widths": [round(plan.neck_widths[0], 5), round(plan.neck_widths[1], 5)],
        "head_region_heights": [round(plan.head_region_heights[0], 5), round(plan.head_region_heights[1], 5)],
        "skull_widths": [round(plan.skull_widths[0], 5), round(plan.skull_widths[1], 5)],
        "blend_radius": args.blend_radius,
        "embed": round(plan.embed, 5),
        "smoothed_vertices": smoothed,
        "body_cut_z": round(plan.body_cut_z, 5),
        "head_cut_z": round(plan.head_cut_z, 5),
        "taper_ratio": [round(plan.taper_ratio[0], 5), round(plan.taper_ratio[1], 5)],
    }
    if plan.chin_onset_fraction is not None:
        report["chin_onset_fraction"] = round(plan.chin_onset_fraction, 5)
    print(f"Merged {report['vertices']} vertices / {report['faces']} faces -> {args.output}")
    print(f"Seam band: smoothed {smoothed} vertices within {plan.blend_width:.4f} of the cut plane.")
    print(f"{REPORT_MARKER} {json.dumps(report)}")


if __name__ == "__main__":
    # Blender 5.x has no --python-raise and exits 0 even on uncaught exceptions, so report the
    # failure through the exit code explicitly; the dispatcher also requires the report marker.
    try:
        main()
    except SystemExit:
        raise
    except BaseException:  # noqa: BLE001 - any script failure must surface as a non-zero exit
        import traceback

        traceback.print_exc()
        sys.exit(1)