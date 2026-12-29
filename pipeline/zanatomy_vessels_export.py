"""Export Z-Anatomy's blood vessels (Blender curves of collection "5: Cardiovascular system") as
centre lines: vertices and edges, for zvessels.py, which adds the vessels BodyParts3D lacks
(external carotid tree, brachiocephalic trunk...).
blender -b Startup.blend --python pipeline/zanatomy_vessels_export.py -- .cache/dl/zanat/vessels.npz"""
import bpy, numpy as np, sys
out = sys.argv[-1]
coll = [c for c in bpy.data.collections if c.name.startswith('5:')][0]
dg = bpy.context.evaluated_depsgraph_get()
data = {}
objs = [o for o in coll.all_objects if o.type == 'CURVE' and o.data.bevel_depth > 0]
for o in objs:
    o.data.bevel_depth = 0.0
    o.data.extrude = 0.0
dg.update()
for o in objs:
    oe = o.evaluated_get(dg)
    me = oe.to_mesh()
    v = np.array([o.matrix_world @ x.co for x in me.vertices], np.float32)
    e = np.array([tuple(x.vertices) for x in me.edges], np.int32)
    oe.to_mesh_clear()
    if len(e) == 0:
        continue
    data['v|' + o.name] = v
    data['e|' + o.name] = e
    groups = [c.name for c in o.users_collection if not c.name.startswith('5:')]
    data['g|' + o.name] = np.array(groups[0] if groups else '')
np.savez_compressed(out, **data)
print('EXPORTED', len(data) // 3)
