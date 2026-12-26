import bpy, re, numpy as np, sys
out = sys.argv[-1]
def colls(o):
    s=set()
    for c in o.users_collection:
        s.add(c.name)
        # parents
        for p in bpy.data.collections:
            if c.name in [k.name for k in p.children_recursive]: s.add(p.name)
    return s
top = {c.name: set(o.name for o in c.all_objects) for c in bpy.data.collections if re.match(r'^\d+: ', c.name)}
dg = bpy.context.evaluated_depsgraph_get()
data = {}
for o in bpy.data.objects:
    if o.type != 'MESH' or len(o.data.vertices) < 30: continue
    if not re.search(r'\.(l|r)$', o.name) and '.' in o.name[-3:]: continue
    sysn = [k for k,v in top.items() if o.name in v]
    if not any(k.startswith(('4:', '1:')) for k in sysn): continue
    if any(k.startswith('1:') for k in sysn) and not re.search(r'frontal bone|mandible|maxilla|zygomatic|parietal|occipital bone|temporal bone|nasal bone|sternum|clavicle|hyoid', o.name, re.I): continue
    oe = o.evaluated_get(dg); me = oe.to_mesh()
    me.calc_loop_triangles()
    v = np.array([o.matrix_world @ x.co for x in me.vertices], np.float32)
    t = np.array([tuple(lt.vertices) for lt in me.loop_triangles], np.int32)
    oe.to_mesh_clear()
    if len(t)==0: continue
    key = o.name
    data['v|'+key] = v; data['t|'+key] = t; data['s|'+key] = np.array(sysn[0])
np.savez_compressed(out, **data)
print('EXPORTED', len(data)//3)
