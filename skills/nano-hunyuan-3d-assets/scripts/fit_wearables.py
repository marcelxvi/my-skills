"""Prepare and fit reference pairs. The project profile owns measurements and materials."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd
import trimesh


def prepare(jobs, stage):
    for job in jobs:
        for key in ("input", "back"):
            image = Image.open(job[key]).convert("RGB")
            labels, _ = nd.label(np.asarray(image).min(2) < 241)
            mask = (np.bincount(labels.ravel())[labels] > 80) & (labels != 0)
            if not mask.any():
                raise ValueError(f"No usable silhouette in {job[key]}")
            image.putalpha(Image.fromarray(np.uint8(mask) * 255))
            job[key] = str(stage / f"{job['name']}_{key}.png")
            image.save(job[key])
        job.setdefault("steps", 45)
        job["no_rembg"] = True
    (stage / "jobs.json").write_text(json.dumps(jobs, indent=2), encoding="utf-8")


def reference(stage,name,view):
    im = Image.open(stage / f'{name}_{view}.png')
    im = np.array(im.crop(im.getbbox()))
    # Bleed nearby colours under transparent edges for bilinear sampling.
    outside = ~nd.binary_erosion(im[:,:,3]>0,iterations=4)
    nearest = nd.distance_transform_edt(outside,return_distances=False,return_indices=True)
    return Image.fromarray(im[tuple(nearest)][:,:,:3])

def unit(v):
    return (v-v.min(axis=0))/np.maximum(np.ptp(v,axis=0),1e-8)

def project(stage,mesh,name,angle,back):
    atlas = Image.new('RGB',(512,512))
    uv = np.zeros((len(mesh.faces),3,2))
    for i,view in enumerate(('input','back')):
        image = reference(stage,name,view).resize((504,248),Image.Resampling.LANCZOS)
        atlas.paste(Image.fromarray(np.pad(np.array(image),((4,4),(4,4),(0,0)),mode='edge')),(0,256*i))
        sign = 1-2*i
        x,y,z = mesh.vertices.T
        xy = unit(np.column_stack((sign*x,-y+sign*z*np.tan(np.radians(angle)))))
        select = back==i
        uv[select] = (xy[mesh.faces[select]]*[503,247]+[4.5,4.5+i*256])/512
    atlas.save(stage/f'{name}.png')
    return uv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--item", action="append", default=[])
    args = parser.parse_args()
    stage = args.stage.resolve()
    stage.mkdir(exist_ok=True, parents=True)
    jobs = json.loads(args.manifest.read_text(encoding="utf-8"))
    for job in jobs:
        name = job["name"]
        if not name or Path(name).name != name or name in (".", ".."):
            parser.error(f"Invalid item name: {name!r}")
    if args.prepare:
        prepare(jobs, stage)
        return
    if not args.profile:
        parser.error("--profile is required when fitting meshes")
    spec = importlib.util.spec_from_file_location("wearable_profile", args.profile.resolve())
    profile = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(profile)

    def bake_projection(mesh, name, angle=0):
        return project(stage, mesh, name, angle, profile.back_faces(name, mesh))

    for job in jobs:
        name = job["name"]
        if args.item and name not in args.item:
            continue
        source_mesh = profile.repair(name, trimesh.load(job["output"]).to_geometry())
        reduced = source_mesh.simplify_quadric_decimation(face_count=profile.budgets[name], aggression=6)
        parts = [part for part in reduced.split(only_watertight=False, repair=False) if len(part.faces) > 12]
        if not parts:
            raise ValueError(f"No mesh components survive fitting {name}")
        mesh, uv, roughness, metallic = profile.fit(name, trimesh.util.concatenate(parts), bake_projection)
        np.savez(stage / f"{name}.npz", points=mesh.vertices, faces=mesh.faces,
                 uv=uv, rough=roughness, metal=metallic)
        print(name, len(mesh.faces), mesh.bounds.round(3))


if __name__ == "__main__":
    main()
