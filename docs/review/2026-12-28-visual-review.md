# Visual review, 2026-12-28 (female + male, viewer at http://localhost:5173)

Status legend: [ ] open, [x] fixed, [~] partially / mitigated.

## A. Left behind when a limb moves
- [x] Oblique head of L/R adductor pollicis stays at rest hand position (rig.TEXTBOOK 'oblique' matched it -> trunk only)
- [x] Left flexor pollicis brevis (female) stays behind at elbow 90 (source name on the wrong side: common.fix_sides)
- [ ] L/R posterior femoral cutaneous nerve hang below buttock at rest

## B. Tearing / flaps
- [~] Shoulder abd 170: pectoralis major, latissimus shredded at axilla; deltoid flap (along-muscle weights: lat >3x edges 3040->490; correctives smoothed per structure)
- [ ] Shoulder abd 90: pec major flap; male gaps expose subscapularis, rib 1, intercostals, pec minor, subclavius
- [ ] Shoulder flex 180: spinal deltoid + long head triceps sheet behind head
- [ ] Elbow 90/145: humerus bare at lateral epicondyle; ECRL/ECRB, triceps torn; supinator visible
- [~] Knee 120: iliotibial tract torn; femoral condyles bare; patella drifts away from femur (patella: 0.5 femur/leg about an optimised centre, gap 1-4 mm; correctives smoothed; ITB along weights)
- [ ] Hip flex 120 + knee 140: ischial tuberosity pokes through gluteus maximus; hole near gluteus medius
- [x] Hip abd 45: gracilis / adductor magnus flap (along-muscle weights; hip flex 120 semimembranosus x9.1 -> x2.3)

## C. Vessels / nerves
- [~] Abd 170: medial brachial vein, basilic vein flattened/kinked; brachial artery bows off humerus (corrective tear x48 -> x2.3 with per-structure smoothing)
- [~] Knee 120: descending genicular artery loops out; popliteal vessels / tibial nerve kink (corrective tear x15 -> x1.5)

## D. Skin (skin removed from human builds for now, SKIN=1 to build it)

## E. Layers / muscularity
- [~] m=-1: sternocostal pec major shredded with slits (421 inside-out source pieces turned outward before the morph)
- [ ] m=+1: slits on deltoid/pec major; pec minor, coracobrachialis show through
- [ ] rest: gap latissimus / external oblique exposes ribs; transversus visible laterally
- [ ] rest: gap in descending trapezius shows axis + rectus capitis posterior major
- [ ] rest: no thoracolumbar fascia (iliocostalis exposed)
- [~] muscle-muscle crossings: robust check (layers.robust_crossings, winding numbers) finds 263 real pairs >5%/2mm, not 505 (lat 'crossings' were artifacts of its inside-out patches). resolve_crossings exists (263 -> 120) but pushes ~5% of moved vertices into bone and creases thin muscles: disabled (LAYERS=1 to try)

## F. Colours / systems
- [x] External oblique aponeurosis red (should be pale); palmaris longus/palmar aponeurosis red; finger/foot tendons red (tendons.py -> fib stream)
- [x] Spleen green, kidneys yellow
- [x] Liver only as "Hepatovenous segment I-VIII", blue, in venous (liver segments, digestive, liver colour)
- [x] Brain ventricles filed as cardiac; lacrimal bone and choroid plexus as sensory

## G. Missing / misplaced
- [x] Pregnancy layer: amnion, basal plate, umbilical cord float 15-20 cm in front of the body (dropped)
- [~] Missing: lungs, liver, thyroid added (Z-Anatomy); still missing: knee ligaments/menisci, capsules, retinacula, plantar aponeurosis, thoracolumbar fascia, ligamentum nuchae, breast tissue, pharynx as a whole
- [x] One side only: longus colli, digastric intermediate tendon, levator palpebrae tendon, cochlear nerve, ... (mirrored / named)
- [ ] Shoulder flex 90 + abd 45 puts the hand above the head (combination order)

## Audit (pipeline/audit.py) findings
- [x] bone inside/outside sign unreliable (nearest-vertex normal): collide.py winding-number grids
- [x] triceps / brachialis into humerus at elbow 90-145 (posebake._bone_push on SDF grids: medial head 25% -> 0% at 145)
- [x] baked correctives tear vessels and coracobrachialis at shoulder abd 180 (posebake.smooth_field, 2 cm)

## Audit after the rebuild (female, pipeline/audit.py --json)
- (structure, pose) with tear ratio > 8: 137 -> 53; > 4: 305 -> 180; edges stretched > 3x: 39k -> 15k
- remaining worst: small vessels / cutaneous nerves at extreme angles (anterior circumflex humeral vein x23 at flex 180, genicular / popliteal vessels at knee 140)
- [x] rest-pose crossings: layers.resolve_crossings now on by default. Pushes split into a translation
  and a thinning with a smooth inner/outer weight (no seam on thin sheets), then an exact guard
  (winding number against the bones, per-triangle fold/flip/collapse check) scales the move down
  where needed. Female: crossing pairs > 5% & > 2 mm 263 -> 151; vertices newly inside bone 0
  (was 3708 with the old push), flipped triangles 9 of 127k touched (was 9537), 99.9th-pct
  strain 0.77 (was 2.7). Rectus abdominis / external oblique and serratus posterior /
  latissimus patches gone.
- [x] duplicate quadratus plantae (Z-Anatomy import) dropped: BodyParts3D has it as flexor accessorius
- [ ] still crossing: overlaps the sources model as one block (adductor minimus within adductor
  magnus, plantaris / popliteus within soleus, triceps long / medial heads); a push of more than
  1 cm would be needed

## Hip abduction / range (user report: gracilis still bad in abduction, range limited)
- [x] gracilis kinked below the pubis in abduction (male mesh: pelvis weight ~0.5 down to 40% of
  its length, then a drop). skinweights._cord_ramp: for two-joint muscles over hip and knee
  (gracilis, sartorius, rectus femoris, hamstrings) the pelvis weight fades linearly from the
  end of the origin to where the knee hand-over begins. Skinning-only stretch (99.9th pct) at
  hip flexion 120: semitendinosus 7.2 -> 4.1, biceps femoris long head 7.3 -> 4.2; abduction 90:
  gracilis 4.7 -> 3.8. One-joint muscles keep the bone-heat hand-over (the ramp doubled the
  quadratus femoris / piriformis stretch). Shoulder muscles unchanged.
- [x] midline structures (perineal body, perineal membrane, linea alba) follow the trunk only:
  the perineal body was dragged 3 cm down by the thighs in abduction (tear x8.6 / x11 at 90)
- [x] hip range widened to a flexible person's: abduction 90 (was 45), flexion 150 (was 120),
  extension -30 (was -20); bake samples hip abd 30/60/90, flex 45/90/120/150; presets
  "Side split" and "High kick"
- [ ] no pelvic tilt / lumbar joint: true front splits need the pelvis to tilt

## Eyes (user report: nerves anterior to the eye)
- [x] maxillary and facial nerve (VII) twigs crossed in front of both eyeballs (about 900
  vertices per maxillary nerve, down to 0.3 mm from the corneal axis): Z-Anatomy trees fitted on
  the BodyParts3D head. build.clear_eyes cuts the nerve tubes lying in front of an eyeball and
  the crumbs left beside it (moving them onto the orbit rim flattened them into sheets)
- [x] stray patch of the right cornea (and right choroid) sitting on the left eye dropped

## Layers panel (user request)
- [x] "Hide all" next to "Show all" (Shift+A), and an "All layers" deep-to-surface slider: the
  parts of every layer in view ranked together by depth under the skin, one dissection through
  the whole body (after Hide all it rebuilds the default layers)

## Nerve network refit (user report: foot nerves floating above the feet, nerve in front of the eyes)
- Cause: the Z-Anatomy nerves were placed by ONE global similarity fit on the shared muscles plus a
  residual field built only from point pairs < 3 cm apart. The two figures' proportions differ (Z
  tibia 2.8 cm shorter, feet 5-6 cm higher after the global fit), so no pair qualified in the feet:
  plantar / digital nerves floated 8-10 cm above the foot bones (29 nerves > 30 % far from any
  muscle or bone).
- Fix (zanatomy.anchor_warp): Z-Anatomy's skeleton is now exported too (zanatomy_bones_export.py,
  202 bones matched by name); every bone is fitted onto its own counterpart (trimmed similarity ICP
  from a centroid start, no reach limit) and their displacements carry the nerves; then a short-range
  muscle correction (pairs < 1.5 cm, fading away from muscles). Whole-muscle fits were tried first
  and rejected: the atlases split tendons differently (tibialis anterior centroids 18 cm apart),
  which bent the knee nerves. Displacements are smoothed along each nerve; the centre line (not the
  tube) is kept off bone, against dense bone-surface samples (the BodyParts3D fibula has 278
  triangles: vertex-based pushes folded the fibular nerves into steps).
- Result: 1 nerve > 30 % far from muscle/bone (was 29); feet, legs, intercostals and the brachial
  plexus checked in renders.
- Eyes: the cut kept nerve vertices inside the eyeball radius; now everything in front of / through
  the front half of each eyeball (within its outline + 3 mm) is cut: 0 nerve vertices left there.

## Adductors in the side split (user report: adductor magnus weirdly shaped)
- Cause: along_muscle gives each cross-section the mean weights of its position; for a fan inserting
  along the whole femur that is mostly femur, so the bulk medial to the femur swung under it as a
  rigid bag in abduction.
- Fix: adductor longus / brevis / magnus / minimus and pectineus take fibre weights (each point's
  fraction between its pelvic and femoral attachment, smoothstep) with linear blending (centre of
  rotation = the point): the magnus becomes a taut band from the ischium to the knee in the split,
  compact behind the femur at hip flexion 150. Skinning-only stretch (p99.9) at abduction 90:
  magnus 3.7 -> 2.5, others unchanged.
- Note: the scratch stretch script used in the previous round subtracted the rest position twice
  from the centres of rotation; its absolute numbers were wrong (the browser checks stand).

## Genitals (user report: testicles warped)
- Testes, epididymis, spermatic cord and testicular vessels, penis, scrotal skin: trunk only and no
  pose corrective (skinweights.PELVIC_HANGING; they took up to 27 % femur weight).

## Trunk core (found by the audit)
- The bone-heat field reached deep into the trunk: lung segmental vessels, pulmonary arteries, the
  aortic arch, the superior vena cava, the thymus, even the coronary arteries took clavicle weights;
  seminal vesicles and deferent ducts femur weights; intercostal nerves up to 0.4 scapula weight.
- Fix (skinweights.trunk_core): viscera and axial structures (intercostal vessels / nerves, larynx,
  pelvic floor, pyramidalis) trunk only; any soft vertex > 5-15 mm inside the rib cage loses its
  limb weights; vessels / nerves nearer the trunk skeleton lose a limb's weight between 5 and 10 cm
  from its bones.
- Correctives: a structure moved by the trunk alone on the midline or across it no longer takes the
  correction of one hip / shoulder lattice (the right pyramidalis tore x11 at left hip flexion 42).

## Hip correctives (found in the per-pose renders and the audit)
- Tensor fasciae latae: weighted 100 % to the pelvis (it inserts into the iliotibial tract, not on a
  bone, so the bone heat never reached it): it stayed vertical while the thigh went out to a split.
  Now it blends from the pelvis at its origin to the tract's own weights at its insertion
  (skinweights.insert_via), with linear blending.
- Tears at the hip (audit, p99.9 edge stretch): gluteus maximus x16 at flexion 150, gluteus minimus
  x7.3 and medius x5 and the iliotibial tract x6.4 at abduction 90, gemelli x6.8 at flexion 90.
  Skinning alone stays at or below 3 for all of them; the lattice correction is smooth; the step
  came from the bone push (vertices pushed out of bone, the push diffused only a few edges from
  them). The push is now the smoothest field that gives the pushed vertices their clearance
  (screened over 2 cm of surface, 4 cm where that still tears), and a push that still tears more
  than the skinning does (+1) is scaled back. Gluteus maximus at flexion 150: x16 -> x3.2, with the
  muscle sliding up off the ischial tuberosity as in sitting.
- Pass-through: in a split the trochanter carries the gluteus minimus (a third of which lies in the
  ilium in the source data) right through the thin iliac wing: it showed on the front of the iliac
  fossa, outside the bone on the wrong side, which the distance to bone does not see. The push now
  follows the joint's path from rest: a vertex that enters a bone and leaves it on the other side
  is held where it entered. Only for muscles and fasciae lying within 1 cm of a bone at rest, and
  only to undo a wall's thickness (< 2.5 cm): along an arm raise the skinned veins and nerves sweep
  through the clavicle or the humeral head and end rightly on its far side (held, the cephalic vein
  was dragged 7 cm and the basilic vein pushed into the humerus).
- Audit after the rebuild (every dof sampled): structure-poses with tear > 3: 284 -> 38, worst
  x16 -> x3.9 (pectoralis major and forearm vessels at shoulder flexion 180, unchanged).
- Correctives are also guarded against the lattice itself tearing a structure more than its
  skinning does (posebake._tear_guard; none of the hip samples needed it after the push fix).

## Abdominal crossings (user report: still some crossings in the abs)
- BodyParts3D runs the internal oblique and transversus abdominis sheets straight through the
  rectus abdominis (25-28 % of the internal oblique inside it) and over its front, undulating through
  its surface: with the external oblique hidden the rectus showed through in patches, and the
  resolver could not separate them by moving a sheet ~1 cm.
- Fix (layers.EMBEDDED / trim_embedded): the resolver skips these pairs and the sheets are cut where
  they lie inside or within 6 mm of the rectus: they end at its border, as in most atlases. The
  internal-oblique spots through the external oblique are gone in renders.
