"""Export Z-Anatomy's bones (collection "1: Skeletal system"), as evaluated meshes, for the nerve
fit in zanatomy.add_nerves (bones are rigid and shared by both atlases: the most reliable anchors).
blender -b Startup.blend --python pipeline/zanatomy_bones_export.py -- .cache/dl/zanat/bones.npz"""
import bpy, re, numpy as np, sys
out = sys.argv[-1]
top = {c.name: set(o.name for o in c.all_objects) for c in bpy.data.collections if re.match(r'^\d+: ', c.name)}
print('COLLECTIONS', sorted(top))
skel = set().union(*[v for k, v in top.items() if k.startswith('1:')])
dg = bpy.context.evaluated_depsgraph_get()
data = {}
for o in bpy.data.objects:
    if o.type != 'MESH' or len(o.data.vertices) < 20 or o.name not in skel:
        continue
    if not re.search(r'\.(l|r)$', o.name) and '.' in o.name[-3:]:
        continue
    oe = o.evaluated_get(dg)
    me = oe.to_mesh()
    me.calc_loop_triangles()
    v = np.array([o.matrix_world @ x.co for x in me.vertices], np.float32)
    t = np.array([tuple(lt.vertices) for lt in me.loop_triangles], np.int32)
    oe.to_mesh_clear()
    if len(t) == 0:
        continue
    data['v|' + o.name] = v
    data['t|' + o.name] = t
np.savez_compressed(out, **data)
print('EXPORTED', len(data) // 2)
