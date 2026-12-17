"""Export the MuJoCo Burger's visual meshes as one web-ready GLB.

The geometry comes straight from sim/tb3sim/burger.xml (the ROBOTIS meshes placed as in
turtlebot3_burger.urdf), so the 3D viewer on the website shows exactly the model the
simulator draws. The base mesh is decimated for the web; colours come from the MJCF
materials (converted from sRGB to linear, as glTF expects). MuJoCo is Z-up and glTF is Y-up, so
vertices are rotated on export.

Run:  python website/media/export_burger_glb.py
Out:  docs/assets/model/burger.glb
"""
from pathlib import Path

import fast_simplification
import mujoco
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
XML = ROOT / "sim" / "tb3sim" / "burger.xml"
OUT = ROOT / "docs" / "assets" / "model" / "burger.glb"
TARGET_FACES = 60_000          # total budget across all meshes, split by size


def main():
    m = mujoco.MjModel.from_xml_path(str(XML))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    parts = []
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_group[g] != 2:
            continue
        mid = m.geom_dataid[g]
        va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
        v = m.mesh_vert[va:va + vn].astype(np.float64)
        f = m.mesh_face[fa:fa + fn].astype(np.int64)
        # mesh frame -> world (the default pose: robot at the origin, wheels on the floor)
        v = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        rgba = m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, mid)
        parts.append((name, v, f, rgba))

    total = sum(len(f) for _, _, f, _ in parts)
    scene = trimesh.Scene()
    kept = 0
    for name, v, f, rgba in parts:
        budget = max(2000, int(TARGET_FACES * len(f) / total))
        if len(f) > budget:
            v, f = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32),
                                                target_reduction=1 - budget / len(f))
        v = np.asarray(v, dtype=np.float64)
        v = np.stack([v[:, 0], v[:, 2], -v[:, 1]], axis=1)   # Z-up -> Y-up
        mesh = trimesh.Trimesh(vertices=v, faces=np.asarray(f), process=True)
        # MJCF colours are display (sRGB) values, glTF base colours are linear: convert, so the
        # near-black body and tyre materials stay as dark in the web viewer as MuJoCo draws them
        lin = [float(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4) for c in rgba[:3]]
        mesh.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
            name=name, baseColorFactor=lin + [float(rgba[3])],
            metallicFactor=0.1, roughnessFactor=0.55 if "tire" in name else 0.45))
        scene.add_geometry(mesh, node_name=name, geom_name=name)
        kept += len(mesh.faces)
        print(f"{name:12s} {len(mesh.faces):7d} faces")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(scene.export(file_type="glb"))
    print(f"{OUT.relative_to(ROOT)}: {kept} faces, {OUT.stat().st_size / 1e6:.2f} MB (source meshes: {total} faces)")


if __name__ == "__main__":
    main()
