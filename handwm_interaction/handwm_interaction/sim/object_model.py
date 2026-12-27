"""Object mesh -> MJCF rigid body: CoACD convex decomposition and catalog mass."""

import fcntl
import os
import shutil
import subprocess
import sys
import hashlib
from pathlib import Path

import mujoco

from handwm_interaction.data.ycb import target_mass_kg_by_id


def _build_via_obj2mjcf(out_dir, source_obj_path, target_kg):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, ".build.lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _convert_mesh(out_dir, source_obj_path, target_kg)


def _convert_mesh(out_dir, source_obj_path, target_kg):
    """Stage the OBJ (with its .mtl/textures) as textured_simple.obj, run
    obj2mjcf (CoACD convex decomposition) and set the body mass to target_kg.
    Returns the generated MJCF path. A finished build (marked .complete after
    the mass fix) is reused; an interrupted one is redone."""
    mjcf_path = os.path.join(out_dir, "textured_simple", "textured_simple.xml")
    marker = os.path.join(out_dir, ".complete")
    if os.path.exists(marker) and os.path.exists(mjcf_path):
        return mjcf_path
    if os.path.exists(marker):
        os.remove(marker)
    shutil.rmtree(os.path.dirname(mjcf_path), ignore_errors=True)

    staged_obj = os.path.join(out_dir, "textured_simple.obj")
    shutil.copy2(source_obj_path, staged_obj)
    # Copy whatever material/texture files sit next to the OBJ: its mtllib line
    # refers to them by their original names.
    src_dir = os.path.dirname(source_obj_path)
    for fname in os.listdir(src_dir):
        if fname.lower().endswith((".mtl", ".png", ".jpg", ".jpeg")):
            shutil.copy2(os.path.join(src_dir, fname), os.path.join(out_dir, fname))

    # Use the console script next to this interpreter: PATH may belong to another
    # environment when the stage is launched by absolute interpreter path.
    obj2mjcf_bin = os.path.join(os.path.dirname(sys.executable), "obj2mjcf")
    command = [obj2mjcf_bin, "--obj-dir", out_dir, "--save-mjcf", "--decompose",
               "--add-free-joint", "--overwrite"]
    subprocess.run(command, check=True)
    # obj2mjcf nests the XML one level down and references textures by bare file
    # name without copying them there.
    nested_dir = os.path.dirname(mjcf_path)
    for fname in os.listdir(out_dir):
        if fname.lower().endswith((".png", ".jpg", ".jpeg")):
            shutil.copy2(os.path.join(out_dir, fname), os.path.join(nested_dir, fname))
    if not os.path.exists(mjcf_path):
        raise RuntimeError(f"obj2mjcf did not produce expected output at {mjcf_path}")

    _fix_mass(mjcf_path, target_kg)
    open(marker, "w").close()
    return mjcf_path


def build_object_asset_from_mesh(obj_path, ycb_id, tag, out_root):
    """Collision/visual MJCF asset for a metric-scaled mesh, with the YCB catalog
    mass of `ycb_id`. Cached under out_root by mesh path and content."""
    source = Path(obj_path)
    cache_key = str(source.resolve()).encode() + source.read_bytes()
    digest = hashlib.sha256(cache_key).hexdigest()[:16]
    out_dir = os.path.join(out_root, f'{tag}_{digest}')
    return _build_via_obj2mjcf(out_dir, obj_path, target_mass_kg_by_id(ycb_id))


def _fix_mass(mjcf_path, target_kg, tol=0.005):
    """Give the visual geom no mass and rescale the collision hulls' density so
    the compiled body mass equals the catalog mass (the default density would
    inflate it several-fold)."""
    spec = mujoco.MjSpec.from_file(mjcf_path)
    for g in spec.geoms:
        if g.classname.name == "visual":
            g.density = 0
    collision_only_mass = spec.compile().body_mass.sum()

    new_density = 1000.0 * target_kg / collision_only_mass
    for g in spec.geoms:
        if g.classname.name == "collision":
            g.density = new_density
    fixed_mass = spec.compile().body_mass.sum()
    if abs(fixed_mass - target_kg) > tol * target_kg:
        raise RuntimeError(f"mass fix for {mjcf_path} landed at {fixed_mass:.4f}kg, "
                            f"target was {target_kg:.4f}kg")

    with open(mjcf_path, "w") as f:
        f.write(spec.to_xml())
