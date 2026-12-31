"""Export Z-Anatomy's joint structures (collection "3: Joints": ligaments, capsules, menisci, labra,
discs) plus the bursae and patellar retinacula of "4: Muscular system", as evaluated meshes
(modifiers applied: the thin ligaments are solidified curves), for zjoints.py.
blender -b Startup.blend --python pipeline/zanatomy_joints_export.py -- .cache/dl/zanat/joints.npz"""
import bpy, re, numpy as np, sys
out = sys.argv[-1]
top = {c.name: set(o.name for o in c.all_objects) for c in bpy.data.collections if re.match(r'^\d+: ', c.name)}
EXTRA = re.compile(r'\bbursa\b|patellar retinaculum', re.I)
dg = bpy.context.evaluated_depsgraph_get()
data = {}
for o in bpy.data.objects:
    if o.type != 'MESH' or re.search(r'\.(j|g|i)$', o.name):
        continue
    if re.search(r'\.\w+$', o.name) and not re.search(r'\.(l|r)$', o.name):
        continue
    if o.name not in top['3: Joints'] and not (o.name in top['4: Muscular system'] and EXTRA.search(o.name)):
        continue
    oe = o.evaluated_get(dg)
    me = oe.to_mesh()
    me.calc_loop_triangles()
    v = np.array([o.matrix_world @ x.co for x in me.vertices], np.float32)
    t = np.array([tuple(lt.vertices) for lt in me.loop_triangles], np.int32)
    oe.to_mesh_clear()
    if len(t) < 4:
        continue
    data['v|' + o.name] = v
    data['t|' + o.name] = t
    groups = [c.name for c in o.users_collection if not re.match(r'^\d+: ', c.name)]
    data['g|' + o.name] = np.array(' / '.join(groups))
np.savez_compressed(out, **data)
print('EXPORTED', len(data) // 3)
