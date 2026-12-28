"""Export Z-Anatomy's visceral organs (collection "8: Visceral systems": lungs, thyroid gland,
pharynx, liver...) and the bones / cartilages used to place them (ribs, sternum, vertebrae,
laryngeal cartilages), as evaluated meshes (modifiers applied), for zviscera.py.
blender -b Startup.blend --python pipeline/zanatomy_viscera_export.py -- .cache/dl/zanat/viscera.npz"""
import bpy, re, numpy as np, sys
out = sys.argv[-1]
top = {c.name: set(o.name for o in c.all_objects) for c in bpy.data.collections if re.match(r'^\d+: ', c.name)}
ANCHOR = re.compile(r'\brib\b|costal cartilage|sternum|vertebra|cricoid|thyroid cartilage|arytenoid|hyoid', re.I)
dg = bpy.context.evaluated_depsgraph_get()
data = {}
for o in bpy.data.objects:
    if o.type != 'MESH' or len(o.data.vertices) < 20:
        continue
    if not re.search(r'\.(l|r)$', o.name) and '.' in o.name[-3:]:
        continue
    sysn = [k for k, v in top.items() if o.name in v]
    if not any(k.startswith('8:') for k in sysn) and not (any(k.startswith('1:') for k in sysn) and ANCHOR.search(o.name)):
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
    data['s|' + o.name] = np.array(sorted(sysn)[0])
np.savez_compressed(out, **data)
print('EXPORTED', len(data) // 3)
