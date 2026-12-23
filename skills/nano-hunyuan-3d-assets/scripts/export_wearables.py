"""Export fitted meshes from the stage directory passed after Blender --."""
from pathlib import Path
import sys

import bpy
import numpy as np

stage = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
for path in stage.glob('*.npz'):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    data = np.load(path)
    name = path.stem
    mesh = bpy.data.meshes.new(name)
    x,y,z = data['points'].T
    mesh.from_pydata(np.stack((x,-z,y),axis=1).tolist(), [], data['faces'].tolist())
    mesh.update()
    assert not mesh.validate()
    obj = bpy.data.objects.new(name,mesh)
    bpy.context.collection.objects.link(obj)
    uv = mesh.uv_layers.new(name='Reference')
    coords = data['uv'].reshape(-1,2).astype('f')
    coords[:,1] = 1-coords[:,1]
    uv.data.foreach_set('uv',coords.ravel())
    mesh.polygons.foreach_set('use_smooth',np.ones(len(mesh.polygons),dtype=bool))
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    tex = tree.nodes.new('ShaderNodeTexImage')
    tex.image = bpy.data.images.load(str(path.with_suffix('.png')))
    shader = tree.nodes.get('Principled BSDF')
    shader.inputs['Roughness'].default_value = float(data['rough'])
    shader.inputs['Metallic'].default_value = float(data['metal'])
    tree.links.new(tex.outputs['Color'],shader.inputs['Base Color'])
    mesh.materials.append(mat)
    bpy.ops.export_scene.gltf(filepath=str(path.with_suffix('.glb')),export_format='GLB',export_yup=True,export_animations=False,export_tangents=True)
