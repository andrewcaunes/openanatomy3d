"""Check the Clinic region files: python pipeline/clinic_check.py [files...]  (default: every public/clinic/*.json)

Checks the schema, that every structure exists in BOTH the male and the female model on the side
asked, that landmarks exist in both, that poses use real joints within their ranges, that ids are
unique across all files, that test -> condition links resolve, and that EN and FR are complete.
"""
import glob, json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/'
SECTIONS = ['causes', 'symptoms', 'exam', 'imaging', 'differential', 'treatment', 'redflags', 'prognosis']
DOMAINS = {'msk', 'neuro', 'cardioresp', 'other'}

models = {}
for sex in ['male', 'female']:
    m = json.load(open(f'{ROOT}public/models/{sex}/manifest.json'))
    groups = {}
    for p in m['parts']:
        groups.setdefault(p['group'].lower(), set()).add(p.get('side') or 'mid')
    lms = {(l['name'], l.get('side') or 'mid') for l in json.load(open(f'{ROOT}public/models/{sex}/landmarks.json'))}
    dofs = {f"{j['id']}/{d['id']}": (d['min'], d['max']) for j in m['rig']['joints'] for d in j['dofs']}
    segs = {s['name'] for s in m['rig']['segments']}
    models[sex] = (groups, lms, dofs, segs)

errors, warnings = [], []
E = lambda f, msg: errors.append(f'{os.path.basename(f)}: {msg}')
W = lambda f, msg: warnings.append(f'{os.path.basename(f)}: {msg}')


def check_struct(f, where, name):
    if not isinstance(name, str):
        return E(f, f'{where}: not a string: {name!r}')
    base, _, suf = name.partition('@')
    if suf not in ('', 'L', 'B'):
        E(f, f'{where}: bad side suffix in {name!r} (use @L or @B)')
    for sex, (groups, *_ ) in models.items():
        sides = groups.get(base.lower())
        if sides is None:
            E(f, f'{where}: structure {base!r} missing in the {sex} model')
            continue
        if suf == '' and not (sides & {'right', 'mid'}):
            E(f, f'{where}: {base!r} has no right/midline part in {sex} (use @L or @B)')
        if suf == 'L' and 'left' not in sides:
            E(f, f'{where}: {base!r} has no left part in {sex}')


def check_mark(f, where, name):
    for sex, (_, lms, *_ ) in models.items():
        if not ({(name, 'right'), (name, 'mid')} & lms):
            E(f, f'{where}: landmark {name!r} missing (right/midline) in the {sex} model')


def check_pose(f, where, pose):
    if not isinstance(pose, dict):
        return E(f, f'{where}: a pose must be an object')
    for k, v in pose.items():
        for sex, (_, _, dofs, _) in models.items():
            if k not in dofs:
                E(f, f'{where}: unknown pose key {k!r}')
                break
            lo, hi = dofs[k]
            if not (lo <= v <= hi):
                E(f, f'{where}: {k}={v} outside [{lo}, {hi}]')
                break


def check_view(f, where, v):
    if v is not None and not (isinstance(v, list) and len(v) == 3 and all(isinstance(x, (int, float)) for x in v)):
        E(f, f'{where}: view must be [x, y, z]')


def nonempty(x):
    return isinstance(x, str) and x.strip() != ''


files = [os.path.abspath(f) for f in sys.argv[1:]] or sorted(glob.glob(f'{ROOT}public/clinic/*.json'))
all_files = sorted(set(glob.glob(f'{ROOT}public/clinic/*.json')) | set(files))
cond_ids, test_ids, region_ids = {}, {}, {}
data = {}
for f in all_files:
    try:
        data[f] = json.load(open(f))
    except Exception as e:
        E(f, f'cannot parse: {e}')
for f, d in data.items():
    region_ids.setdefault(d['region']['id'], []).append(f)
    for c in d.get('conditions', []):
        cond_ids.setdefault(c['id'], []).append(f)
    for x in d.get('tests', []):
        test_ids.setdefault(x['id'], []).append(f)
for kind, ids in (('region', region_ids), ('condition', cond_ids), ('test', test_ids)):
    for i, fs in ids.items():
        if len(fs) > 1:
            errors.append(f'duplicate {kind} id {i!r} in {", ".join(map(os.path.basename, fs))}')
both = set(cond_ids) & set(test_ids)
if both:
    warnings.append(f'ids used both as condition and test: {sorted(both)}')

for f in files:
    d = data.get(f)
    if d is None:
        continue
    r = d.get('region', {})
    for k in ('id', 'en', 'fr', 'domain'):
        if not nonempty(r.get(k)):
            E(f, f'region.{k} missing')
    if r.get('domain') not in DOMAINS:
        E(f, f'region.domain must be one of {sorted(DOMAINS)}')
    if r.get('bones') not in (None, 'faint', 'none', 'limb'):
        E(f, 'region.bones must be "faint", "none" or "limb"')
    limb = r.get('limb')
    if limb:
        for s in (limb.get('segs') or []) + ([limb['follow']] if limb.get('follow') else []):
            if s not in models['male'][3]:
                E(f, f'region.limb: unknown segment {s!r}')
        try:
            re.compile(limb.get('bones', ''))
        except re.error as e:
            E(f, f'region.limb.bones: bad regex {e}')
    levels = {1: 0, 2: 0, 3: 0}
    for c in d.get('conditions', []):
        w = f"condition {c.get('id')}"
        if c.get('level') not in (1, 2, 3):
            E(f, f'{w}: level must be 1, 2 or 3')
        else:
            levels[c['level']] += 1
        for k in ('affected', 'involved', 'marks'):
            if not isinstance(c.get(k), list):
                E(f, f'{w}: {k} must be a list')
        for n in c.get('affected', []) + c.get('involved', []):
            check_struct(f, w, n)
        if not c.get('affected') and not c.get('involved'):
            E(f, f'{w}: lights nothing up (affected and involved both empty)')
        for n in c.get('marks', []):
            check_mark(f, w, n)
        check_view(f, w, c.get('view'))
        if c.get('bones') not in (None, 'faint', 'none', 'limb'):
            E(f, f'{w}: bones must be "faint", "none" or "limb"')
        mv = c.get('move')
        if mv:
            if not mv.get('frames'):
                E(f, f'{w}: move without frames')
            for i, p in enumerate(mv.get('frames', [])):
                check_pose(f, f'{w} move frame {i}', p)
            for i in mv.get('hot', []):
                if not (0 <= i < len(mv.get('frames', []))):
                    E(f, f'{w}: hot index {i} out of range')
            if not (nonempty(mv.get('en')) and nonempty(mv.get('fr'))):
                E(f, f'{w}: move needs en and fr captions')
        for t in c.get('tests', []):
            if t not in test_ids:
                E(f, f'{w}: unknown test {t!r}')
        if not c.get('refs'):
            W(f, f'{w}: no refs')
        for lang in ('en', 'fr'):
            x = c.get(lang)
            if not x:
                E(f, f'{w}: no {lang} text')
                continue
            for k in ('name', 'summary', 'case'):
                if not nonempty(x.get(k)):
                    E(f, f'{w}: {lang}.{k} missing')
            secs = x.get('sections', {})
            for k in SECTIONS:
                if k not in secs:
                    E(f, f'{w}: {lang}.sections.{k} missing')
            for k in secs:
                if k not in SECTIONS:
                    E(f, f'{w}: {lang}.sections.{k} unknown')
            if not isinstance(secs.get('prognosis', ''), str):
                E(f, f'{w}: {lang}.sections.prognosis must be a string')
        if c.get('en') and c.get('fr'):
            for k in SECTIONS:
                a, b = c['en']['sections'].get(k), c['fr']['sections'].get(k)
                if isinstance(a, list) and isinstance(b, list) and len(a) != len(b):
                    W(f, f'{w}: sections.{k} has {len(a)} items in en, {len(b)} in fr')
    for x in d.get('tests', []):
        w = f"test {x.get('id')}"
        if x.get('level') not in (1, 2, 3):
            E(f, f'{w}: level must be 1, 2 or 3')
        for k in ('tested', 'involved', 'marks', 'frames', 'conditions'):
            if not isinstance(x.get(k), list):
                E(f, f'{w}: {k} must be a list')
        for n in x.get('tested', []) + x.get('involved', []):
            check_struct(f, w, n)
        for n in x.get('marks', []):
            check_mark(f, w, n)
        for i, p in enumerate(x.get('frames', [])):
            check_pose(f, f'{w} frame {i}', p)
        if len(x.get('frames', [])) == 1:
            W(f, f'{w}: a single frame (use [] for a test with no movement, or 2+ frames)')
        check_view(f, w, x.get('view'))
        for c in x.get('conditions', []):
            if c not in cond_ids:
                E(f, f'{w}: unknown condition {c!r}')
        if not x.get('conditions'):
            E(f, f'{w}: used for no condition')
        if not x.get('refs'):
            W(f, f'{w}: no refs')
        for lang in ('en', 'fr'):
            t = x.get(lang)
            if not t:
                E(f, f'{w}: no {lang} text')
                continue
            for k in ('name', 'purpose', 'positive'):
                if not nonempty(t.get(k)):
                    E(f, f'{w}: {lang}.{k} missing')
            if not t.get('how'):
                E(f, f'{w}: {lang}.how missing')
    if 'level' in str(d.get('conditions', [])[:1]):
        print(f'{os.path.basename(f)}: {len(d.get("conditions", []))} conditions, {len(d.get("tests", []))} tests; condition levels {levels}')

for x in warnings:
    print('warning:', x)
for x in errors:
    print('ERROR:', x)
print(f'{len(errors)} errors, {len(warnings)} warnings')
sys.exit(1 if errors else 0)
