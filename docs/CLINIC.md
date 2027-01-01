# Clinic content

The Clinic (`src/clinic/Clinic.ts`) reads one JSON file per region from `public/clinic/`, listed in
`REGION_FILES`. Each file holds the region, its condition cards and its clinical tests, in English and
French side by side. Check the files with:

```
python pipeline/clinic_check.py            # every region file
python pipeline/clinic_check.py public/clinic/hip.json
```

It checks the schema, that every structure and landmark exists in both human models, that poses are
within the rig's ranges, that ids are unique across files and that test -> condition links resolve.

The content follows what a physiotherapy course teaches (the French IFMK programme as a guide), with
evidence-based summaries and their sources. It is for students, not medical advice; a review by
practising physiotherapists is welcome.

## File format

```json
{
 "region": {"id": "elbow", "en": "Elbow", "fr": "Coude", "domain": "msk",
            "limb": {...optional...}, "bones": "faint" | "none" (optional)},
 "conditions": [ ... ],
 "tests": [ ... ]
}
```

- `domain`: `msk` (musculoskeletal), `neuro`, `cardioresp`, `other` (pelvic floor, head & jaw, rheumatology/general...).
- `limb` (optional, for limb regions): `{"segs": ["forearm.R","hand.R"], "tip": 0.17, "above": 0.4, "follow": "hand.R", "bones": "regex"}`.
  `bones` is a case-insensitive regex of bone part names always shown (right side and midline). `segs`: the two rig
  segments whose pivots frame a test's movement (+ `tip` metres past the second, `above` fraction up the parent
  segment). `follow`: the camera follows that segment while a condition's movement plays (and in tests if no `segs`,
  framed at `radius`). Segments: trunk, clavicle.R, girdle.R, humerus.R, forearm.R, hand.R, femur.R, leg.R, foot.R (and .L).
  Non-limb regions (spine, brain, lungs) can omit `limb`, or give only `bones` (e.g. "vertebra|sacrum|coccyx").
- `bones` at region or item level: `"faint"` shows the nearby bones translucent (use for the brain inside the skull,
  lungs inside the ribs, pelvic floor inside the pelvis), `"none"` hides them. Default: nearby bones opaque.

### Condition

```json
{"id": "tennis-elbow", "level": 1,
 "affected": ["Extensor carpi radialis brevis"], "involved": ["..."], "marks": ["Lateral epicondyle of humerus"],
 "view": [-0.9, 0.25, 0.35], "radius": 0.15, "bones": "faint",
 "move": {"frames": [{}, {"wrist.R/flex": -50}], "hot": [1], "en": "caption", "fr": "légende"},
 "refs": ["Author A et al. Title. Journal Year;Vol:pages", "..."],
 "en": {"name": "...", "aka": "...", "summary": "3-5 sentences",
        "sections": {"causes": [...], "symptoms": [...], "exam": [...], "imaging": [...],
                     "differential": [...], "treatment": [...], "redflags": [...], "prognosis": "one paragraph string"},
        "case": "A short clinical vignette that does NOT name the diagnosis (age, sex, story, key signs)"},
 "fr": { same keys, a real French translation using French clinical terms }}
```

- Every `sections` key is required (lists of short strings; `prognosis` is a string). Keep EN and FR lists the same length.
- `treatment` should be rich on physiotherapy (what the kiné does, progressions, return to sport/work), plus the medical/surgical options.
- `level`: **1 = Easy**: the very frequent classics every student learns first and meets daily (lateral ankle sprain,
  lombalgie commune, knee OA, tennis elbow, carpal tunnel, stroke hemiplegia, COPD...). **2 = Medium**: the rest of the
  standard syllabus. **3 = Hard**: rarer, specialist, or subtle conditions. Aim for roughly 35% / 40% / 25%.
- `radius` (optional): camera distance scale, default 0.15 (a joint). Brain ~0.13, spine segment ~0.2, lungs/heart ~0.3, whole body ~0.9.
- `view` (optional): direction from the target to the camera. **The right side of the body is at -x, its front at +z, up is +y.**
  Lateral view of the right limb: `[-0.9, 0.25, 0.35]`; medial: `[0.9, 0.25, 0.35]` (the left side of the body is hidden, so this works);
  posterior: `[0.08, 0.3, -0.95]`; front: `[-0.55, 0.3, 0.78]`; straight front `[0, 0.1, 1]`; from above `[0, 1, 0.2]`. Default `[-0.75, 0.3, 0.6]`.
- `move` (optional): poses played ~1.15 s each, then back to anatomical position; `hot`: frame indices where the red lights up stronger ("painful").
  Can also be a held posture (e.g. foot drop, hemiplegic posture: repeat the pose).
- `tests` on a condition is optional: the app links tests to conditions from the tests' `conditions` lists, across all files.
- Ids are global across all region files: make them descriptive and unique (prefix if needed: "hip-oa", not "oa").

### Test

```json
{"id": "phalen", "level": 1, "tested": ["Median nerve"], "involved": ["Flexor retinaculum of hand"], "marks": [],
 "frames": [{}, {"wrist.R/flex": 80}, {"wrist.R/flex": 80}], "conditions": ["carpal-tunnel"], "view": [...],
 "refs": [...],
 "en": {"name": "Phalen test", "aka": "...", "purpose": "what it tests (short)", "how": ["step", ...],
        "positive": "...", "notes": ["sensitivity/specificity, value, and what the model cannot show"]},
 "fr": {...}}
```

- `frames`: 2+ poses. Use `[]` for a test with no visible movement (Tinel, spirometry, 6-minute walk test,
  Ottawa-type decision rules...); those are not used in "name the test".
- Tests can be used for conditions of other regions (FABER for hip and sacroiliac) by id.

### Structures and landmarks

- Structures are **group names** from the `group` field of the parts in
  `public/models/{male,female}/manifest.json`. Use only groups present in both models.
- By default the **right** part is used (or the midline part). Suffix `@L` for the left one, `@B` for both sides
  (e.g. `"Superior lobe of lung@B"`, `"Precentral gyrus@L"`). The body shown is the right side (the left half is hidden
  unless an item uses `@L`/`@B`).
- Landmarks (circled, labelled points on bones) are the names in `public/models/<id>/landmarks.json`, computed by
  `pipeline/landmarks.py` (add one there, run `python pipeline/landmarks.py male female`, and give it a French name in
  `public/i18n/fr/names.json`; a landmark on a moving bone also needs its segment in `BONE_SEG` in `src/clinic/Clinic.ts`).
- Search the manifests: names follow Terminologia Anatomica in English ("Fibularis longus", "Calcaneal tendon",
  "Extensor carpi radialis brevis", "Intervertebral disc L4-L5", "Fifth lumbar vertebra", "Precentral gyrus"...).
  Some structures do not exist (no plantar fascia, no spinal cord except some roots/cauda equina...): then light up the
  nearest real structures and say so in the text (see `plantar-heel-pain` in ankle.json).

### The rig: what can move

Pose keys are `"<joint>.<R|L>/<dof>": degrees`. Joints and ranges (sign conventions!):

| key | range | meaning |
|---|---|---|
| shoulder.R/abd | -30..180 | + abduction, - adduction |
| shoulder.R/flex | -60..180 | + flexion, - extension |
| shoulder.R/rot | -70..90 | + external rotation, - internal |
| elbow.R/flex | 0..145 | flexion |
| wrist.R/flex | -70..80 | + flexion, - extension |
| wrist.R/dev | -30..20 | - ulnar deviation, + radial |
| hip.R/abd | -30..90 | + abduction, - adduction |
| hip.R/flex | -30..150 | + flexion, - extension |
| hip.R/rot | -40..45 | + external rotation, - internal |
| knee.R/flex | 0..140 | flexion |
| ankle.R/flex | -50..20 | + dorsiflexion, - plantarflexion |
| ankle.R/inv | -20..35 | + inversion, - eversion |

Same for `.L`. Several dofs of one joint compose (e.g. `{"shoulder.R/abd": 90, "shoulder.R/rot": 60}`).

The trunk, neck and pelvis have one set of keys (no side):

| key | range | meaning |
|---|---|---|
| trunk/flex | -30..85 | + flexion (bending forward), - extension |
| trunk/lat | -35..35 | + side bending to the right, - to the left |
| trunk/rot | -40..40 | + rotation to the right, - to the left |
| neck/flex | -70..50 | + flexion (chin to chest), - extension |
| neck/lat | -45..45 | + side bending to the right, - to the left |
| neck/rot | -80..80 | + rotation to the right (the face turns right), - to the left |
| pelvis/tilt | -15..90 | + the trunk bends forward at the hips (the legs stay), - backward |

Each movement is shared between the 25 joints of the spine (pipeline/spine.py): trunk movements mostly lumbar and
thoracic, neck movements cervical with half the rotation at C1-C2. The arms follow the thorax: when the trunk bends
90° forward (e.g. `{"pelvis/tilt": 50, "trunk/flex": 40}`), add about 90° of shoulder flexion for the arms to hang.
A sitting test is hip and knee flexion at 90°, with the trunk and neck free above.

**Nothing else moves**: not the jaw, fingers, thumb, toes, scapula alone, nor forearm pronation/supination, nor a
sideways tilt of the pelvis, nor any translation (drawers, glides, traction). The body always stands: a test done lying
down is shown by its joint angles only (the existing knee tests do this). When a test or mechanism needs what cannot
move, show what can (e.g. SLR = hip flexion with the knee straight; ULTT = shoulder abduction + external rotation +
elbow extension + wrist extension, then the head bending away) or use `frames: []`, and say in `notes` what the model
cannot show.

