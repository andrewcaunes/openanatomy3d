/**
 * Curated muscle facts for the anatomy quiz: origin, insertion, main actions and innervation.
 * Sources: standard references (Gray's Anatomy, Moore's Clinically Oriented Anatomy, Netter).
 * `parts` are the model's muscular group names; `bones` are skeletal / connective group names.
 */
import type { Zone } from './zones';

/** A fact the player must name: `keys` are alternatives, each alternative a list of word stems that must ALL appear (case-insensitive, accents ignored) in one comma/semicolon/"and"-separated clause of the answer. Keep stems short and robust to wording: e.g. ['coracoid'] ; ['greater', 'tubercle'] or ['greater', 'tuberosity'] ; ['elbow', 'flex'] ; ['supinat'] . */
export interface Fact {
  label: string;          // the textbook phrasing shown on reveal, e.g. "Coracoid process of the scapula"
  keys: string[][];
  /** bone group names (exactly as in groups.json skeletal / connective lists) this attachment is on, for 3D highlighting; [] for actions / when none applies (fascia, skin) */
  bones?: string[];
  /** for actions only: the rig movement that demonstrates it, if one exists (see below) */
  move?: { joint: 'shoulder' | 'elbow' | 'wrist' | 'hip' | 'knee' | 'ankle'; dof: 'abd' | 'flex' | 'rot' | 'dev' | 'inv'; angle: number };
}
export interface MuscleFacts {
  name: string;            // textbook muscle name, e.g. "Biceps brachii"
  parts: string[];         // muscular group names from groups.json making up this muscle (exact strings; ≥1)
  zone: Zone;              // body zone of its textbook section (zones.ts)
  origin: Fact[];
  insertion: Fact[];
  actions: Fact[];         // main actions, most important first (2–5)
  nerve: Fact[];           // innervation (usually 1, sometimes 2), with root levels in label e.g. "Musculocutaneous nerve (C5–C6)"; keys on the nerve name only
}

// ---------------------------------------------------------------------------
// Compact builders (data below stays readable)
// ---------------------------------------------------------------------------

type Move = NonNullable<Fact['move']>;
type Region = Zone;

/** "a b | c" -> [['a','b'],['c']] : alternatives separated by '|', stems by spaces. */
const K = (s: string): string[][] =>
  s.split('|').map((alt) => alt.trim().toLowerCase().split(/\s+/).filter(Boolean)).filter((a) => a.length > 0);

/** Attachment fact. */
const at = (label: string, keys: string, bones: string[] = []): Fact => ({ label, keys: K(keys), bones });
/** Action fact, optionally with a rig move. */
const ac = (label: string, keys: string, move?: Move): Fact =>
  move ? { label, keys: K(keys), bones: [], move } : { label, keys: K(keys), bones: [] };
/** Nerve fact. */
const nv = (label: string, keys: string): Fact => ({ label, keys: K(keys) });
const mv = (joint: Move['joint'], dof: Move['dof'], angle: number): Move => ({ joint, dof, angle });

const mu = (
  name: string,
  region: Region,
  parts: string[],
  origin: Fact[],
  insertion: Fact[],
  actions: Fact[],
  nerve: Fact[],
): MuscleFacts => ({ name, parts, zone: region, origin, insertion, actions, nerve });

// Bone name helpers ----------------------------------------------------------
const ORD = ['First', 'Second', 'Third', 'Fourth', 'Fifth', 'Sixth', 'Seventh', 'Eighth', 'Ninth', 'Tenth', 'Eleventh', 'Twelfth'];
const span = (a: number, b: number): number[] => Array.from({ length: b - a + 1 }, (_, i) => a + i);
/** Cervical vertebrae a..b (1 = Atlas, 2 = Axis). */
const C = (a: number, b: number): string[] =>
  span(a, b).map((i) => (i === 1 ? 'Atlas' : i === 2 ? 'Axis' : `${ORD[i - 1]} cervical vertebra`));
const T = (a: number, b: number): string[] => span(a, b).map((i) => `${ORD[i - 1]} thoracic vertebra`);
const L = (a: number, b: number): string[] => span(a, b).map((i) => `${ORD[i - 1]} lumbar vertebra`);
const R = (a: number, b: number): string[] => span(a, b).map((i) => `${ORD[i - 1]} rib`);
const CC = (a: number, b: number): string[] => span(a, b).map((i) => `${ORD[i - 1]} costal cartilage`);
const MC = (...n: number[]): string[] => n.map((i) => `${ORD[i - 1]} metacarpal bone`);
const MT = (...n: number[]): string[] => n.map((i) => `${ORD[i - 1]} metatarsal bone`);
const FINGER = ['thumb', 'index finger', 'middle finger', 'ring finger', 'little finger'];
const TOE = ['big toe', 'second toe', 'third toe', 'fourth toe', 'little toe'];
type Row = 'Proximal' | 'Middle' | 'Distal';
/** Finger phalanges of a row for digits (1 = thumb); thumb has no middle phalanx. */
const PF = (row: Row, ...d: number[]): string[] =>
  d.filter((i) => !(row === 'Middle' && i === 1)).map((i) => `${row} phalanx of ${FINGER[i - 1]}`);
/** Toe phalanges of a row for digits (1 = big toe); big toe has no middle phalanx. */
const PT = (row: Row, ...d: number[]): string[] =>
  d.filter((i) => !(row === 'Middle' && i === 1)).map((i) => `${row} phalanx of ${TOE[i - 1]}`);
const STERNUM = ['Manubrium', 'Body of sternum'];
const IOM_F = 'Interosseous membrane of forearm';
const IOM_L = 'Interosseous membrane of leg';
const FR = 'Flexor retinaculum of wrist';
const CTR = 'Common tendinous ring';

// Shared key strings -----------------------------------------------------------
const kMedEpi = 'medial epicondyl | common flexor';
const kLatEpi = 'lateral epicondyl | common extensor';
const kGreatToe = 'great toe | big toe | hallu | first toe | 1st toe';
const kPostRami = 'dorsal rami | posterior rami | dorsal ramus | posterior ramus | dorsal primary | posterior primary';
const kAntRami = 'ventral rami | anterior rami | ventral ramus | anterior ramus';
const kFacial = 'facial | vii';
const kV3 = 'mandibular !marginal !facial | trigemin | v3 | cn v | cranial v';
const kVagus = 'vagus | vagal | pharyngeal plexus | cn x | cranial x';
const kRecLar = 'recurrent laryngeal | inferior laryngeal';
const kOculomotor = 'oculomotor | cn iii | cranial iii | third cranial';
const kAnsa = 'ansa';
const kThoracoAbd = 'thoracoabdominal | thoraco abdominal | intercostal | subcostal | thoracic spinal | thoracic anterior | thoracic ventral | t7';

// Shared action facts ---------------------------------------------------------
const SH_FLEX = (label = 'Flexion of the shoulder (arm)') => ac(label, 'shoulder flex | humer flex | arm flex | glenohumeral flex', mv('shoulder', 'flex', 90));
const SH_EXT = (label = 'Extension of the shoulder (arm)') => ac(label, 'shoulder exten | humer exten | arm exten | glenohumeral exten', mv('shoulder', 'flex', -45));
const SH_ABD = (label = 'Abduction of the shoulder (arm)') => ac(label, 'abduct', mv('shoulder', 'abd', 90));
const SH_ADD = (label = 'Adduction of the shoulder (arm)') => ac(label, 'adduct', mv('shoulder', 'abd', -25));
const SH_MROT = (label = 'Medial (internal) rotation of the shoulder (arm)') =>
  ac(label, 'medial rotat | internal rotat | medially rotat | internally rotat', mv('shoulder', 'rot', -60));
const SH_LROT = (label = 'Lateral (external) rotation of the shoulder (arm)') =>
  ac(label, 'lateral rotat | external rotat | laterally rotat | externally rotat', mv('shoulder', 'rot', 60));
const SH_STAB = ac('Stabilises the humeral head in the glenoid cavity (rotator cuff)', 'stabili | rotator cuff | glenoid | humeral head | steady');
const EL_FLEX = (label = 'Flexion of the elbow (forearm)', angle = 110) => ac(label, 'elbow flex | forearm flex', mv('elbow', 'flex', angle));
const EL_EXT = (label = 'Extension of the elbow (forearm)') => ac(label, 'elbow exten | forearm exten');
const WR_FLEX = (label = 'Flexion of the wrist', angle = 60) => ac(label, 'wrist flex | hand flex', mv('wrist', 'flex', angle));
const WR_EXT = (label = 'Extension of the wrist', angle = -50) => ac(label, 'wrist exten | hand exten', mv('wrist', 'flex', angle));
const WR_RAD = (label = 'Radial deviation (abduction) of the wrist') => ac(label, 'radial deviat | abduct | radially deviat', mv('wrist', 'dev', 15));
const WR_ULN = (label = 'Ulnar deviation (adduction) of the wrist') => ac(label, 'ulnar deviat | adduct | ulnarly deviat', mv('wrist', 'dev', -25));
const PRON = (label = 'Pronation of the forearm') => ac(label, 'pronat');
const SUP = (label = 'Supination of the forearm') => ac(label, 'supinat');
const HIP_FLEX = (label = 'Flexion of the hip (thigh)', angle = 90) => ac(label, 'hip flex | thigh flex', mv('hip', 'flex', angle));
const HIP_EXT = (label = 'Extension of the hip (thigh)') => ac(label, 'hip exten | thigh exten', mv('hip', 'flex', -20));
const HIP_ABD = (label = 'Abduction of the hip (thigh)') => ac(label, 'abduct', mv('hip', 'abd', 40));
const HIP_ADD = (label = 'Adduction of the hip (thigh)') => ac(label, 'adduct', mv('hip', 'abd', -20));
const HIP_LROT = (label = 'Lateral (external) rotation of the hip (thigh)') =>
  ac(label, 'lateral rotat | external rotat | laterally rotat | externally rotat', mv('hip', 'rot', 35));
const HIP_MROT = (label = 'Medial (internal) rotation of the hip (thigh)') =>
  ac(label, 'medial rotat | internal rotat | medially rotat | internally rotat', mv('hip', 'rot', -30));
const KN_FLEX = (label = 'Flexion of the knee (leg)', angle = 90) => ac(label, 'knee flex | leg flex', mv('knee', 'flex', angle));
const KN_EXT = (label = 'Extension of the knee (leg)') => ac(label, 'knee exten | leg exten');
const DORSI = (label = 'Dorsiflexion of the ankle') => ac(label, 'dorsi flex | dorsal flex | ankle exten', mv('ankle', 'flex', 15));
const PLANTAR = (label = 'Plantarflexion of the ankle') => ac(label, 'plantar flex', mv('ankle', 'flex', -40));
const EVERT = (label = 'Eversion of the foot') => ac(label, 'ever', mv('ankle', 'inv', -20));
const INVERT = (label = 'Inversion of the foot') => ac(label, 'inver', mv('ankle', 'inv', 30));

// Shared attachment facts -----------------------------------------------------
const PES = at('Superior part of the medial surface of the tibia (pes anserinus)', 'pes | anserin | medial surface tibia | medial side tibia | superomedial tibia', ['Tibia']);
const ISCH_TUB = at('Ischial tuberosity', 'tuber ischi', ['Hip bone']);
const QUAD_INS = [
  at('Base of the patella (via the quadriceps tendon)', 'patell | quadriceps tendon', ['Patella']),
  at('Tibial tuberosity (via the patellar ligament)', 'tibial tuber | tuberosity of tibia | tibia', ['Tibia']),
];
const CALC_INS = at('Posterior surface of the calcaneus via the calcaneal (Achilles) tendon', 'calcane | achilles | heel', ['Calcaneal tendon', 'Calcaneus']);
const SCLERA = (where: string) => at(`Sclera, ${where} of the eyeball, posterior to the corneoscleral junction`, 'sclera | eyeball | globe');
const CTR_ORIG = at('Common tendinous ring (annulus of Zinn)', 'common tendinous | tendinous ring | common tendon | annul | zinn', [CTR]);
const ANGLE_MOUTH = at('Angle of the mouth (modiolus)', 'angle mouth | corner mouth | modiol | mouth', []);
const SPINOUS = 'spinous | spine | vertebra';
const EXT_SPINE = ac('Extension of the vertebral column', 'exten');
const LAT_FLEX_SPINE = ac('Lateral flexion of the vertebral column', 'lateral flex | side bend | lateral bend | laterally flex');

export const MUSCLES: MuscleFacts[] = [
  // =========================================================================
  // TRUNK — superficial back / pectoral region (axio-appendicular)
  // =========================================================================
  mu('Trapezius', 'back',
    ['Descending part of trapezius', 'Transverse part of trapezius', 'Ascending part of trapezius'],
    [
      at('External occipital protuberance and medial third of the superior nuchal line', 'occipit | nuchal line | superior nuchal', ['Occipital bone']),
      at('Ligamentum nuchae', 'nuch', C(1, 7)),
      at('Spinous processes of C7–T12', 'spinous | thoracic vertebra | c7 | t12', [...C(7, 7), ...T(1, 12)]),
    ],
    [
      at('Lateral third of the clavicle', 'clavic', ['Clavicle']),
      at('Acromion', 'acromi', ['Scapula']),
      at('Spine of the scapula', 'spine | scapular spine', ['Scapula']),
    ],
    [
      ac('Elevation of the scapula (descending fibres)', 'elevat | shrug'),
      ac('Retraction of the scapula (transverse fibres)', 'retract | adduct scapul'),
      ac('Depression of the scapula (ascending fibres)', 'depress'),
      ac('Upward rotation of the scapula (descending + ascending fibres)', 'upward rotat | superior rotat | upwards rotat | glenoid superior | lateral rotat scapul'),
    ],
    [nv('Spinal accessory nerve (CN XI), with C3–C4 proprioceptive fibres', 'accessory | cn xi | cranial xi')],
  ),
  mu('Latissimus dorsi', 'back', ['Latissimus dorsi'],
    [
      at('Spinous processes of the inferior six thoracic vertebrae (T7–T12)', 'spinous | thoracic vertebra | t7', T(7, 12)),
      at('Thoracolumbar fascia (to lumbar and sacral spines)', 'thoracolumbar | lumbodorsal | lumbar fascia', [...L(1, 5), 'Sacrum']),
      at('Iliac crest (posterior third)', 'ili crest | iliac', ['Hip bone']),
      at('Inferior 3–4 ribs', 'rib', R(9, 12)),
    ],
    [at('Floor of the intertubercular sulcus (bicipital groove) of the humerus', 'floor | intertubercular | bicipital', ['Humerus'])],
    [SH_EXT(), SH_ADD(), SH_MROT()],
    [nv('Thoracodorsal nerve (C6–C8)', 'thoracodorsal | middle subscapular')],
  ),
  mu('Rhomboid major', 'back', ['Rhomboid major'],
    [at('Spinous processes of T2–T5', 'spinous | thoracic vertebra | t2', T(2, 5))],
    [at('Medial border of the scapula, from the root of the spine to the inferior angle', 'medial border | vertebral border | medial scapul', ['Scapula'])],
    [
      ac('Retraction of the scapula', 'retract | adduct scapul'),
      ac('Downward rotation of the scapula (glenoid cavity)', 'downward rotat | inferior rotat | downwards rotat | depress glenoid | glenoid inferior | tilt glenoid'),
      ac('Fixes the scapula to the thoracic wall', 'fix | stabili | against | hold'),
    ],
    [nv('Dorsal scapular nerve (C4–C5)', 'dorsal scapular')],
  ),
  mu('Rhomboid minor', 'back', ['Rhomboid minor'],
    [
      at('Ligamentum nuchae', 'nuch', C(7, 7)),
      at('Spinous processes of C7 and T1', 'spinous | c7 | t1 | vertebra', [...C(7, 7), ...T(1, 1)]),
    ],
    [at('Medial border of the scapula at the root (base) of the scapular spine', 'medial border | vertebral border | root spine | medial scapul', ['Scapula'])],
    [
      ac('Retraction of the scapula', 'retract | adduct scapul'),
      ac('Downward rotation of the scapula (glenoid cavity)', 'downward rotat | inferior rotat | downwards rotat | depress glenoid | glenoid inferior | tilt glenoid'),
      ac('Fixes the scapula to the thoracic wall', 'fix | stabili | against | hold'),
    ],
    [nv('Dorsal scapular nerve (C4–C5)', 'dorsal scapular')],
  ),
  mu('Levator scapulae', 'back', ['Levator scapulae'],
    [at('Posterior tubercles of the transverse processes of C1–C4', 'transverse | cervical | c1 | atlas', C(1, 4))],
    [at('Medial border of the scapula, from the superior angle to the root of the spine', 'superior angle | medial border | vertebral border', ['Scapula'])],
    [
      ac('Elevation of the scapula', 'elevat | shrug'),
      ac('Downward rotation of the scapula (glenoid cavity)', 'downward rotat | inferior rotat | downwards rotat | depress glenoid | glenoid inferior | tilt glenoid'),
      ac('Lateral flexion of the neck (when the scapula is fixed)', 'lateral flex | side bend | lateral bend | neck flex'),
    ],
    [
      nv('Dorsal scapular nerve (C5)', 'dorsal scapular'),
      nv('Cervical spinal nerves (C3–C4)', 'cervical spinal | cervical nerve | cervical plexus | c3 | c4'),
    ],
  ),
  mu('Serratus anterior', 'thorax', ['Serratus anterior'],
    [at('External surfaces of the lateral parts of ribs 1–8', 'rib', R(1, 8))],
    [at('Anterior (costal) surface of the medial border of the scapula', 'medial border | vertebral border | medial scapul', ['Scapula'])],
    [
      ac('Protraction of the scapula', 'protract | abduct scapul | protrus'),
      ac('Upward rotation of the scapula (glenoid cavity)', 'upward rotat | superior rotat | upwards rotat | glenoid superior | lateral rotat scapul'),
      ac('Holds the scapula against the thoracic wall', 'hold | against | fix | stabili | wing'),
    ],
    [nv('Long thoracic nerve (C5–C7)', 'long thoracic | bell')],
  ),
  mu('Pectoralis major', 'thorax',
    ['Clavicular part of pectoralis major', 'Sternocostal part of pectoralis major', 'Abdominal part of pectoralis major'],
    [
      at('Clavicular head: anterior surface of the medial half of the clavicle', 'clavic', ['Clavicle']),
      at('Sternocostal head: anterior surface of the sternum', 'stern | manubri', STERNUM),
      at('Superior six costal cartilages', 'costal | cartilag | rib', CC(1, 6)),
      at('Abdominal part: aponeurosis of the external oblique', 'oblique | aponeuro | rectus sheath | abdominal'),
    ],
    [at('Lateral lip of the intertubercular sulcus (crest of the greater tubercle) of the humerus', 'lateral lip | crest greater', ['Humerus'])],
    [
      SH_ADD(),
      SH_MROT(),
      SH_FLEX('Flexion of the shoulder (clavicular head)'),
      ac('Extension of the flexed arm back to the side (sternocostal head)', 'exten'),
    ],
    [
      nv('Lateral pectoral nerve (C5–C7)', 'lateral pectoral'),
      nv('Medial pectoral nerve (C8–T1)', 'medial pectoral'),
    ],
  ),
  mu('Pectoralis minor', 'thorax', ['Pectoralis minor'],
    [at('Ribs 3–5, near their costal cartilages', 'rib', R(3, 5))],
    [at('Medial border and superior surface of the coracoid process of the scapula', 'coracoid', ['Scapula'])],
    [
      ac('Stabilises the scapula by drawing it inferiorly and anteriorly against the thoracic wall', 'depress | protract | stabili | anterior | forward | inferior'),
      ac('Elevates ribs 3–5 in forced inspiration (when the scapula is fixed)', 'rib | inspir | respir | breath'),
    ],
    [nv('Medial pectoral nerve (C8–T1)', 'medial pectoral')],
  ),
  mu('Subclavius', 'thorax', ['Subclavius'],
    [at('Junction of the first rib and its costal cartilage', 'first rib | 1st rib | rib | costal', ['First rib', 'First costal cartilage'])],
    [at('Inferior surface of the middle third of the clavicle', 'clavic', ['Clavicle'])],
    [
      ac('Anchors and depresses the clavicle', 'depress | anchor | stabili | clavic'),
      ac('Protects the subclavian vessels in clavicle fractures', 'protect | vessel | subclavian'),
    ],
    [nv('Nerve to subclavius (C5–C6)', 'subclavi')],
  ),

  // =========================================================================
  // UPPER LIMB — scapulohumeral
  // =========================================================================
  mu('Deltoid', 'shoulder',
    ['Clavicular part of deltoid', 'Acromial part of deltoid', 'Spinal part of deltoid'],
    [
      at('Lateral third of the clavicle', 'clavic', ['Clavicle']),
      at('Acromion', 'acromi', ['Scapula']),
      at('Spine of the scapula', 'spine', ['Scapula']),
    ],
    [at('Deltoid tuberosity of the humerus', 'deltoid', ['Humerus'])],
    [
      SH_ABD('Abduction of the shoulder beyond the first 15° (acromial fibres)'),
      SH_FLEX('Flexion of the shoulder (clavicular fibres)'),
      SH_EXT('Extension of the shoulder (spinal fibres)'),
      SH_MROT('Medial rotation of the shoulder (clavicular fibres)'),
      SH_LROT('Lateral rotation of the shoulder (spinal fibres)'),
    ],
    [nv('Axillary nerve (C5–C6)', 'axillary | circumflex')],
  ),
  mu('Supraspinatus', 'shoulder', ['Supraspinatus'],
    [at('Supraspinous fossa of the scapula', 'supraspin', ['Scapula'])],
    [at('Superior facet of the greater tubercle of the humerus', 'greater tuber', ['Humerus'])],
    [
      ac('Initiates abduction of the shoulder (first ~15°)', 'abduct | initiat', mv('shoulder', 'abd', 30)),
      SH_STAB,
    ],
    [nv('Suprascapular nerve (C5–C6)', 'suprascapular')],
  ),
  mu('Infraspinatus', 'shoulder', ['Infraspinatus muscle'],
    [at('Infraspinous fossa of the scapula', 'infraspin', ['Scapula'])],
    [at('Middle facet of the greater tubercle of the humerus', 'greater tuber', ['Humerus'])],
    [SH_LROT(), SH_STAB],
    [nv('Suprascapular nerve (C5–C6)', 'suprascapular')],
  ),
  mu('Teres minor', 'shoulder', ['Teres minor'],
    [at('Middle part of the lateral border of the scapula', 'lateral border | axillary border | lateral scapul', ['Scapula'])],
    [at('Inferior facet of the greater tubercle of the humerus', 'greater tuber', ['Humerus'])],
    [SH_LROT(), SH_STAB],
    [nv('Axillary nerve (C5–C6)', 'axillary | circumflex')],
  ),
  mu('Subscapularis', 'shoulder', ['Subscapularis'],
    [at('Subscapular fossa (anterior/costal surface of the scapula)', 'subscapular | costal surface | anterior surface', ['Scapula'])],
    [at('Lesser tubercle of the humerus', 'lesser tuber', ['Humerus'])],
    [SH_MROT(), SH_ADD(), SH_STAB],
    [nv('Upper and lower subscapular nerves (C5–C6)', 'subscapular')],
  ),
  mu('Teres major', 'shoulder', ['Teres major'],
    [at('Posterior surface of the inferior angle of the scapula', 'inferior angle | lateral border', ['Scapula'])],
    [at('Medial lip of the intertubercular sulcus of the humerus', 'medial lip', ['Humerus'])],
    [SH_ADD(), SH_MROT(), SH_EXT()],
    [nv('Lower subscapular nerve (C5–C6)', 'lower subscapular')],
  ),

  // =========================================================================
  // UPPER LIMB — arm
  // =========================================================================
  mu('Coracobrachialis', 'arm', ['Coracobrachialis'],
    [at('Tip of the coracoid process of the scapula', 'coracoid', ['Scapula'])],
    [at('Middle third of the medial surface of the humerus', 'humer | shaft', ['Humerus'])],
    [
      ac('Flexion of the shoulder', 'shoulder flex | humer flex | arm flex | glenohumeral flex', mv('shoulder', 'flex', 60)),
      SH_ADD(),
    ],
    [nv('Musculocutaneous nerve (C5–C7)', 'musculocutaneous')],
  ),
  mu('Biceps brachii', 'arm', ['Long head of biceps brachii', 'Short head of biceps brachii'],
    [
      at('Short head: tip of the coracoid process of the scapula', 'coracoid', ['Scapula']),
      at('Long head: supraglenoid tubercle of the scapula', 'supraglenoid', ['Scapula']),
    ],
    [
      at('Radial tuberosity', 'radi tuber | radius | bicipital tuber', ['Radius']),
      at('Deep fascia of the forearm via the bicipital aponeurosis', 'aponeuro | lacertus | fascia', ['Ulna']),
    ],
    [
      SUP('Supination of the forearm (powerful, with the elbow flexed)'),
      EL_FLEX(),
      ac('Weak flexion of the shoulder', 'shoulder flex | humer flex', mv('shoulder', 'flex', 45)),
    ],
    [nv('Musculocutaneous nerve (C5–C6)', 'musculocutaneous')],
  ),
  mu('Brachialis', 'arm', ['Brachialis'],
    [at('Distal half of the anterior surface of the humerus', 'humer', ['Humerus'])],
    [at('Coronoid process and tuberosity of the ulna', 'coronoid | ulna', ['Ulna'])],
    [
      EL_FLEX('Flexion of the elbow in all positions (main elbow flexor)'),
      ac('Stabilises the elbow (holds flexion during slow extension)', 'stabili | hold'),
    ],
    [nv('Musculocutaneous nerve (C5–C6); small lateral part from the radial nerve (C7)', 'musculocutaneous')],
  ),
  mu('Triceps brachii', 'arm',
    ['Long head of triceps brachii', 'Lateral head of triceps brachii', 'Medial head of triceps brachii'],
    [
      at('Long head: infraglenoid tubercle of the scapula', 'infraglenoid', ['Scapula']),
      at('Lateral head: posterior surface of the humerus, superior to the radial groove', 'humer | radial groove | spiral groove', ['Humerus']),
      at('Medial head: posterior surface of the humerus, inferior to the radial groove', 'humer | radial groove | spiral groove', ['Humerus']),
    ],
    [at('Olecranon of the ulna', 'olecran', ['Ulna'])],
    [
      EL_EXT('Extension of the elbow (chief extensor)'),
      SH_EXT('Extension of the shoulder (long head)'),
      ac('Stabilises the head of the humerus when the arm is adducted (long head)', 'stabili | steady | dislocat'),
    ],
    [nv('Radial nerve (C6–C8)', 'radial')],
  ),
  mu('Anconeus', 'arm', ['Anconeus'],
    [at('Lateral epicondyle of the humerus', kLatEpi, ['Humerus'])],
    [at('Lateral surface of the olecranon and superior part of the posterior surface of the ulna', 'olecran | ulna', ['Ulna'])],
    [
      ac('Assists triceps in extension of the elbow', 'elbow exten | forearm exten | exten'),
      ac('Stabilises the elbow joint', 'stabili'),
      ac('Abducts the ulna during pronation', 'abduct | pronat'),
    ],
    [nv('Radial nerve (C7–T1)', 'radial')],
  ),

  // =========================================================================
  // UPPER LIMB — anterior forearm
  // =========================================================================
  mu('Pronator teres', 'forearm', ['Humeral head of pronator teres', 'Ulnar head of pronator teres'],
    [
      at('Humeral head: medial epicondyle of the humerus (common flexor origin)', kMedEpi, ['Humerus']),
      at('Ulnar head: coronoid process of the ulna', 'coronoid | ulna', ['Ulna']),
    ],
    [at('Middle of the lateral surface of the radius (pronator tuberosity)', 'radi', ['Radius'])],
    [PRON(), EL_FLEX('Weak flexion of the elbow', 60)],
    [nv('Median nerve (C6–C7)', 'median')],
  ),
  mu('Flexor carpi radialis', 'forearm', ['Flexor carpi radialis'],
    [at('Medial epicondyle of the humerus (common flexor origin)', kMedEpi, ['Humerus'])],
    [at('Base of the second metacarpal (and third)', 'metacarp', MC(2, 3))],
    [WR_FLEX(), WR_RAD()],
    [nv('Median nerve (C6–C7)', 'median')],
  ),
  mu('Palmaris longus', 'forearm', ['Palmaris longus'],
    [at('Medial epicondyle of the humerus (common flexor origin)', kMedEpi, ['Humerus'])],
    [at('Distal half of the flexor retinaculum and apex of the palmar aponeurosis', 'palmar aponeuro | aponeuro | retinacul | palmar fascia', [FR])],
    [WR_FLEX('Flexion of the wrist', 50), ac('Tenses the palmar aponeurosis', 'tens | aponeuro')],
    [nv('Median nerve (C7–C8)', 'median')],
  ),
  mu('Flexor carpi ulnaris', 'forearm', ['Humeral head of flexor carpi ulnaris', 'Ulnar head of flexor carpi ulnaris'],
    [
      at('Humeral head: medial epicondyle of the humerus (common flexor origin)', kMedEpi, ['Humerus']),
      at('Ulnar head: olecranon and posterior border of the ulna', 'olecran | ulna', ['Ulna']),
    ],
    [
      at('Pisiform', 'pisiform', ['Pisiform']),
      at('Hook of the hamate and base of the fifth metacarpal', 'hamat | metacarp', ['Hamate', ...MC(5)]),
    ],
    [WR_FLEX(), WR_ULN()],
    [nv('Ulnar nerve (C7–C8)', 'ulnar')],
  ),
  mu('Flexor digitorum superficialis', 'forearm', ['Flexor digitorum superficialis'],
    [
      at('Humero-ulnar head: medial epicondyle of the humerus and coronoid process of the ulna', `${kMedEpi} | coronoid`, ['Humerus', 'Ulna']),
      at('Radial head: superior half of the anterior border of the radius', 'radi', ['Radius']),
    ],
    [at('Bodies (shafts) of the middle phalanges of the medial four digits', 'middle phalan', PF('Middle', 2, 3, 4, 5))],
    [
      ac('Flexion of the proximal interphalangeal (PIP) joints of the medial four digits', 'pip | proximal interphalang | finger flex | digit flex | flex finger | flex digit'),
      ac('Flexion of the metacarpophalangeal joints', 'mcp | metacarpophalang'),
      WR_FLEX('Flexion of the wrist', 50),
    ],
    [nv('Median nerve (C7–T1)', 'median')],
  ),
  mu('Flexor digitorum profundus', 'forearm', ['Flexor digitorum profundus'],
    [
      at('Proximal three-quarters of the medial and anterior surfaces of the ulna', 'ulna', ['Ulna']),
      at('Interosseous membrane', 'interosseous', [IOM_F]),
    ],
    [at('Bases of the distal phalanges of the medial four digits', 'distal phalan', PF('Distal', 2, 3, 4, 5))],
    [
      ac('Flexion of the distal interphalangeal (DIP) joints of the medial four digits', 'dip | distal interphalang | finger flex | digit flex | flex finger | flex digit'),
      ac('Assists flexion of the PIP and metacarpophalangeal joints', 'pip | proximal interphalang | mcp | metacarpophalang'),
      WR_FLEX('Assists flexion of the wrist', 40),
    ],
    [
      nv('Medial part (digits 4–5): ulnar nerve (C8–T1)', 'ulnar'),
      nv('Lateral part (digits 2–3): anterior interosseous branch of the median nerve (C8–T1)', 'median | anterior interosseous'),
    ],
  ),
  mu('Flexor pollicis longus', 'forearm', ['Flexor pollicis longus'],
    [
      at('Anterior surface of the radius', 'radi', ['Radius']),
      at('Adjacent interosseous membrane', 'interosseous', [IOM_F]),
    ],
    [at('Base of the distal phalanx of the thumb', 'distal phalan | terminal phalan | distal thumb | distal pollic | distal pollex', PF('Distal', 1))],
    [
      ac('Flexion of the interphalangeal joint of the thumb', 'thumb flex | flex thumb | interphalang | pollex flex'),
      ac('Assists flexion of the MCP and carpometacarpal joints of the thumb', 'flex mcp | flex metacarpophalang | flex carpometacarp | flex cmc'),
    ],
    [nv('Anterior interosseous nerve, branch of the median nerve (C8–T1)', 'anterior interosseous | median')],
  ),
  mu('Pronator quadratus', 'forearm', ['Pronator quadratus'],
    [at('Distal quarter of the anterior surface of the ulna', 'ulna', ['Ulna'])],
    [at('Distal quarter of the anterior surface of the radius', 'radi', ['Radius'])],
    [PRON('Pronation of the forearm (prime pronator)'), ac('Binds the radius and ulna together (resists separation)', 'bind | hold | together | stabili')],
    [nv('Anterior interosseous nerve, branch of the median nerve (C8–T1)', 'anterior interosseous | median')],
  ),

  // =========================================================================
  // UPPER LIMB — posterior forearm
  // =========================================================================
  mu('Brachioradialis', 'forearm', ['Brachioradialis'],
    [at('Proximal two-thirds of the lateral supracondylar ridge of the humerus', 'supracondyl | humer', ['Humerus'])],
    [at('Lateral surface of the distal radius, proximal to the styloid process', 'styloid | radi', ['Radius'])],
    [
      EL_FLEX('Flexion of the elbow, especially with the forearm mid-pronated', 90),
      ac('Brings the forearm to the mid-prone (neutral) position', 'midpro | mid pron | neutral | semipron | semi pron'),
    ],
    [nv('Radial nerve (C5–C6)', 'radial')],
  ),
  mu('Extensor carpi radialis longus', 'forearm', ['Extensor carpi radialis longus'],
    [at('Lateral supracondylar ridge of the humerus', 'supracondyl | humer', ['Humerus'])],
    [at('Dorsal surface of the base of the second metacarpal', 'metacarp', MC(2))],
    [WR_EXT(), WR_RAD()],
    [nv('Radial nerve (C6–C7)', 'radial')],
  ),
  mu('Extensor carpi radialis brevis', 'forearm', ['Extensor carpi radialis brevis'],
    [at('Lateral epicondyle of the humerus (common extensor origin)', kLatEpi, ['Humerus'])],
    [at('Dorsal surface of the base of the third metacarpal', 'metacarp', MC(3))],
    [WR_EXT(), WR_RAD()],
    [nv('Deep branch of the radial nerve (C7–C8)', 'radial | posterior interosseous')],
  ),
  mu('Extensor digitorum', 'forearm', ['Extensor digitorum'],
    [at('Lateral epicondyle of the humerus (common extensor origin)', kLatEpi, ['Humerus'])],
    [at('Extensor expansions of the medial four digits (to middle and distal phalanges)', 'expans | hood | phalan', [...PF('Middle', 2, 3, 4, 5), ...PF('Distal', 2, 3, 4, 5)])],
    [
      ac('Extension of the medial four digits, mainly at the metacarpophalangeal joints', 'finger exten | digit exten | exten finger | exten digit | mcp | metacarpophalang'),
      WR_EXT('Extension of the wrist', -40),
    ],
    [nv('Posterior interosseous nerve, branch of the radial nerve (C7–C8)', 'posterior interosseous | radial')],
  ),
  mu('Extensor digiti minimi', 'forearm', ['Extensor digiti minimi'],
    [at('Lateral epicondyle of the humerus (common extensor origin)', kLatEpi, ['Humerus'])],
    [at('Extensor expansion of the fifth digit', 'expans | hood | little finger | little digit | fifth digit | fifth finger | 5th digit | 5th finger | minimi', [...PF('Proximal', 5), ...PF('Middle', 5), ...PF('Distal', 5)])],
    [
      ac('Extension of the little finger (MCP and IP joints)', 'exten little | exten fifth | exten 5th | exten minimi | exten finger | exten digit'),
      WR_EXT('Assists extension of the wrist', -30),
    ],
    [nv('Posterior interosseous nerve, branch of the radial nerve (C7–C8)', 'posterior interosseous | radial')],
  ),
  mu('Extensor carpi ulnaris', 'forearm', ['Extensor carpi ulnaris'],
    [
      at('Lateral epicondyle of the humerus (common extensor origin)', kLatEpi, ['Humerus']),
      at('Posterior border of the ulna', 'ulna', ['Ulna']),
    ],
    [at('Base of the fifth metacarpal', 'metacarp', MC(5))],
    [WR_EXT(), WR_ULN()],
    [nv('Posterior interosseous nerve, branch of the radial nerve (C7–C8)', 'posterior interosseous | radial')],
  ),
  mu('Supinator', 'forearm', ['Supinator'],
    [
      at('Lateral epicondyle of the humerus', kLatEpi, ['Humerus']),
      at('Radial collateral and annular ligaments', 'annular | collateral | ligament'),
      at('Supinator fossa and crest of the ulna', 'supinator crest | supinator fossa | ulna', ['Ulna']),
    ],
    [at('Lateral, posterior and anterior surfaces of the proximal third of the radius', 'radi', ['Radius'])],
    [SUP('Supination of the forearm (especially with the elbow extended)'), ac('Holds the forearm supinated (slow, unopposed supination)', 'hold | slow | unresist')],
    [nv('Deep branch of the radial nerve (C5–C6)', 'radial | posterior interosseous')],
  ),
  mu('Abductor pollicis longus', 'forearm', ['Abductor pollicis longus'],
    [
      at('Posterior surface of the proximal half of the ulna', 'ulna', ['Ulna']),
      at('Posterior surface of the proximal half of the radius', 'radi', ['Radius']),
      at('Interosseous membrane', 'interosseous', [IOM_F]),
    ],
    [at('Base of the first metacarpal', 'metacarp', MC(1))],
    [
      ac('Abduction of the thumb', 'abduct'),
      ac('Extension of the thumb at the carpometacarpal joint', 'thumb exten | exten thumb | carpometacarp | cmc'),
      ac('Assists radial deviation (abduction) of the wrist', 'radial deviat | radially deviat | wrist abduct | abduct wrist | hand abduct', mv('wrist', 'dev', 15)),
    ],
    [nv('Posterior interosseous nerve, branch of the radial nerve (C7–C8)', 'posterior interosseous | radial')],
  ),
  mu('Extensor pollicis brevis', 'forearm', ['Extensor pollicis brevis'],
    [
      at('Posterior surface of the distal third of the radius', 'radi', ['Radius']),
      at('Interosseous membrane', 'interosseous', [IOM_F]),
    ],
    [at('Dorsal surface of the base of the proximal phalanx of the thumb', 'proximal phalan | proximal thumb | proximal pollic | proximal pollex', PF('Proximal', 1))],
    [
      ac('Extension of the thumb at the metacarpophalangeal and carpometacarpal joints', 'thumb exten | exten thumb | mcp | metacarpophalang | pollex exten'),
      ac('Assists abduction of the thumb', 'abduct'),
    ],
    [nv('Posterior interosseous nerve, branch of the radial nerve (C7–C8)', 'posterior interosseous | radial')],
  ),
  mu('Extensor pollicis longus', 'forearm', ['Extensor pollicis longus'],
    [
      at('Posterior surface of the middle third of the ulna', 'ulna', ['Ulna']),
      at('Interosseous membrane', 'interosseous', [IOM_F]),
    ],
    [at('Dorsal surface of the base of the distal phalanx of the thumb', 'distal phalan | terminal phalan | distal thumb | distal pollic | distal pollex', PF('Distal', 1))],
    [
      ac('Extension of the thumb at all joints (interphalangeal, MCP, CMC)', 'thumb exten | exten thumb | interphalang | pollex exten'),
      ac('Adducts the extended thumb', 'adduct'),
    ],
    [nv('Posterior interosseous nerve, branch of the radial nerve (C7–C8)', 'posterior interosseous | radial')],
  ),
  mu('Extensor indicis', 'forearm', ['Extensor indicis'],
    [
      at('Posterior surface of the distal third of the ulna', 'ulna', ['Ulna']),
      at('Interosseous membrane', 'interosseous', [IOM_F]),
    ],
    [at('Extensor expansion of the index finger', 'expans | hood | index | second digit | second finger', [...PF('Proximal', 2), ...PF('Middle', 2), ...PF('Distal', 2)])],
    [
      ac('Extension of the index finger (independent extension, pointing)', 'exten index | exten second | point'),
      WR_EXT('Assists extension of the wrist', -30),
    ],
    [nv('Posterior interosseous nerve, branch of the radial nerve (C7–C8)', 'posterior interosseous | radial')],
  ),

  // =========================================================================
  // UPPER LIMB — hand
  // =========================================================================
  mu('Abductor pollicis brevis', 'hand', ['Abductor pollicis brevis'],
    [
      at('Flexor retinaculum', 'retinacul | transverse carpal', [FR]),
      at('Tubercles of the scaphoid and trapezium', 'scaphoid | trapezium', ['Scaphoid', 'Trapezium']),
    ],
    [at('Lateral side of the base of the proximal phalanx of the thumb', 'proximal phalan | proximal thumb | proximal pollic | proximal pollex', PF('Proximal', 1))],
    [ac('Abduction of the thumb', 'abduct'), ac('Assists opposition of the thumb', 'oppos')],
    [nv('Recurrent (thenar) branch of the median nerve (C8–T1)', 'median | recurrent | thenar')],
  ),
  mu('Flexor pollicis brevis', 'hand', ['Flexor pollicis brevis', 'Superficial head of flexor pollicis brevis'],
    [
      at('Superficial head: flexor retinaculum and tubercle of the trapezium', 'retinacul | trapezium | transverse carpal', [FR, 'Trapezium']),
      at('Deep head: trapezoid and capitate', 'trapezoid | capitat', ['Trapezoid', 'Capitate']),
    ],
    [at('Lateral side of the base of the proximal phalanx of the thumb', 'proximal phalan | proximal thumb | proximal pollic | proximal pollex', PF('Proximal', 1))],
    [ac('Flexion of the thumb at the metacarpophalangeal joint', 'flex thumb | flex pollic | flex mcp | flex metacarpophalang'), ac('Assists opposition of the thumb', 'oppos')],
    [nv('Recurrent (thenar) branch of the median nerve (C8–T1); deep head often ulnar nerve', 'median | recurrent | thenar')],
  ),
  mu('Opponens pollicis', 'hand', ['Opponens pollicis'],
    [
      at('Flexor retinaculum', 'retinacul | transverse carpal', [FR]),
      at('Tubercle of the trapezium', 'trapezium', ['Trapezium']),
    ],
    [at('Lateral side of the first metacarpal', 'metacarp', MC(1))],
    [ac('Opposition of the thumb (draws the first metacarpal medially, rotates it medially)', 'oppos')],
    [nv('Recurrent (thenar) branch of the median nerve (C8–T1)', 'median | recurrent | thenar')],
  ),
  mu('Adductor pollicis', 'hand', ['Oblique head of adductor pollicis', 'Transverse head of adductor pollicis'],
    [
      at('Oblique head: bases of the 2nd and 3rd metacarpals, capitate and adjacent carpals', 'capitat | metacarp', [...MC(2, 3), 'Capitate']),
      at('Transverse head: anterior surface of the shaft of the 3rd metacarpal', 'third metacarp | 3rd metacarp | metacarp 3 | metacarp three', MC(3)),
    ],
    [at('Medial side of the base of the proximal phalanx of the thumb', 'proximal phalan | proximal thumb | proximal pollic | proximal pollex | sesamoid', PF('Proximal', 1))],
    [ac('Adduction of the thumb (toward the palm)', 'adduct'), ac('Gives power to the grip (pinch)', 'grip | grasp | pinch')],
    [nv('Deep branch of the ulnar nerve (C8–T1)', 'ulnar')],
  ),
  mu('Abductor digiti minimi (hand)', 'hand', ['Abductor digiti minimi of hand'],
    [at('Pisiform', 'pisiform', ['Pisiform'])],
    [at('Medial side of the base of the proximal phalanx of the fifth digit', 'proximal phalan | little finger | little digit | fifth digit | fifth finger | 5th digit | 5th finger', PF('Proximal', 5))],
    [ac('Abduction of the little finger', 'abduct'), ac('Assists flexion of its metacarpophalangeal joint', 'flex mcp | flex metacarpophalang | flex little | flex finger | flex digit')],
    [nv('Deep branch of the ulnar nerve (C8–T1)', 'ulnar')],
  ),
  mu('Flexor digiti minimi brevis (hand)', 'hand', ['Flexor digiti minimi brevis of hand'],
    [
      at('Hook of the hamate', 'hamat | hamulus', ['Hamate']),
      at('Flexor retinaculum', 'retinacul | transverse carpal', [FR]),
    ],
    [at('Medial side of the base of the proximal phalanx of the fifth digit', 'proximal phalan | little finger | little digit | fifth digit | fifth finger | 5th digit | 5th finger', PF('Proximal', 5))],
    [ac('Flexion of the proximal phalanx of the little finger (MCP joint)', 'flex little | flex fifth | flex 5th | flex mcp | flex metacarpophalang | flex finger | flex digit')],
    [nv('Deep branch of the ulnar nerve (C8–T1)', 'ulnar')],
  ),
  mu('Opponens digiti minimi (hand)', 'hand', ['Opponens digiti minimi of hand'],
    [
      at('Hook of the hamate', 'hamat | hamulus', ['Hamate']),
      at('Flexor retinaculum', 'retinacul | transverse carpal', [FR]),
    ],
    [at('Medial border of the fifth metacarpal', 'metacarp', MC(5))],
    [ac('Draws the fifth metacarpal anteriorly and rotates it laterally, bringing the little finger into opposition with the thumb', 'oppos | cup')],
    [nv('Deep branch of the ulnar nerve (C8–T1)', 'ulnar')],
  ),
  mu('Lumbricals (hand)', 'hand', ['Set of lumbricals of hand'],
    [at('Tendons of flexor digitorum profundus (lateral two: unipennate; medial two: bipennate)', 'profundus | fdp | tendon')],
    [at('Lateral sides of the extensor expansions of digits 2–5', 'expans | hood', PF('Proximal', 2, 3, 4, 5))],
    [
      ac('Flexion of the metacarpophalangeal joints', 'mcp flex | metacarpophalang flex | flex mcp | flex metacarpophalang'),
      ac('Extension of the interphalangeal joints', 'interphalang exten | ip exten | pip exten | exten interphalang | exten ip | exten pip'),
    ],
    [
      nv('Lateral two (1st and 2nd): median nerve (C8–T1)', 'median'),
      nv('Medial two (3rd and 4th): deep branch of the ulnar nerve (C8–T1)', 'ulnar'),
    ],
  ),
  mu('Dorsal interossei (hand)', 'hand', ['Set of dorsal interossei of hand'],
    [at('Adjacent sides of two metacarpals (bipennate)', 'metacarp', MC(1, 2, 3, 4, 5))],
    [at('Bases of the proximal phalanges and extensor expansions of digits 2–4', 'proximal phalan | expans | hood | phalan', PF('Proximal', 2, 3, 4))],
    [
      ac('Abduction of digits 2–4 from the axial line of the middle finger (DAB)', 'abduct'),
      ac('Assist lumbricals: MCP flexion and IP extension', 'mcp | metacarpophalang | interphalang'),
    ],
    [nv('Deep branch of the ulnar nerve (C8–T1)', 'ulnar')],
  ),
  mu('Palmar interossei (hand)', 'hand', ['Set of palmar interossei of hand'],
    [at('Palmar surfaces of the 2nd, 4th and 5th metacarpals (unipennate)', 'metacarp', MC(2, 4, 5))],
    [at('Extensor expansions and bases of the proximal phalanges of digits 2, 4 and 5', 'proximal phalan | expans | hood | phalan', PF('Proximal', 2, 4, 5))],
    [
      ac('Adduction of digits 2, 4 and 5 toward the axial line (PAD)', 'adduct'),
      ac('Assist lumbricals: MCP flexion and IP extension', 'mcp | metacarpophalang | interphalang'),
    ],
    [nv('Deep branch of the ulnar nerve (C8–T1)', 'ulnar')],
  ),

  // =========================================================================
  // TRUNK — posterior abdominal wall / hip flexors
  // =========================================================================
  mu('Psoas major', 'abdomen', ['Psoas major'],
    [
      at('Sides of the bodies of T12–L5 and the intervening intervertebral discs', 'bod | disc | disk | t12', [...T(12, 12), ...L(1, 5)]),
      at('Transverse processes of the lumbar vertebrae', 'transverse | lumbar', L(1, 5)),
    ],
    [at('Lesser trochanter of the femur (via the iliopsoas tendon)', 'lesser trochanter', ['Femur'])],
    [
      HIP_FLEX(),
      ac('Flexion of the trunk / lumbar spine (bilaterally), lateral flexion (unilaterally)', 'flex trunk | flex lumbar | flex spine | flex vertebra | lateral flex | side bend'),
      ac('Stabilises the hip joint and maintains posture', 'stabili | postur'),
    ],
    [nv('Anterior rami of lumbar nerves (L1–L3)', `${kAntRami} | lumbar plexus | lumbar ramus | lumbar rami | lumbar nerve | lumbar spinal`)],
  ),
  mu('Iliacus', 'abdomen', ['Iliacus'],
    [
      at('Iliac fossa (superior two-thirds)', 'iliac fossa | fossa | ili', ['Hip bone']),
      at('Iliac crest and ala of the sacrum', 'crest | ala | sacr', ['Hip bone', 'Sacrum']),
    ],
    [at('Lesser trochanter of the femur (via the iliopsoas tendon)', 'lesser trochanter | psoas tendon', ['Femur'])],
    [HIP_FLEX(), ac('Stabilises the hip joint', 'stabili | postur')],
    [nv('Femoral nerve (L2–L4)', 'femoral')],
  ),

  // =========================================================================
  // LOWER LIMB — gluteal region
  // =========================================================================
  mu('Gluteus maximus', 'hip', ['Gluteus maximus'],
    [
      at('Ilium posterior to the posterior gluteal line', 'ilium | iliac | gluteal line', ['Hip bone']),
      at('Dorsal surface of the sacrum and coccyx', 'sacr | coccy', ['Sacrum']),
      at('Sacrotuberous ligament', 'sacrotuberous'),
    ],
    [
      at('Iliotibial tract (most fibres), to the lateral condyle of the tibia', 'iliotibial | itb | it band | tract', ['Iliotibial tract']),
      at('Gluteal tuberosity of the femur (deep fibres)', 'gluteal tuber | gluteal ridge', ['Femur']),
    ],
    [
      HIP_EXT('Extension of the hip (especially from flexion: rising, climbing)'),
      HIP_LROT(),
      ac('Steadies the femur and stabilises the extended knee via the iliotibial tract', 'stabili | steady | iliotibial'),
    ],
    [nv('Inferior gluteal nerve (L5–S2)', 'inferior gluteal')],
  ),
  mu('Gluteus medius', 'hip', ['Gluteus medius'],
    [at('External surface of the ilium between the anterior and posterior gluteal lines', 'ilium | iliac | gluteal line', ['Hip bone'])],
    [at('Lateral surface of the greater trochanter of the femur', 'greater trochanter', ['Femur'])],
    [
      HIP_ABD(),
      HIP_MROT('Medial rotation of the hip (anterior fibres)'),
      ac('Keeps the pelvis level when the opposite foot is raised (stance phase)', 'pelvi | level | stabili | trendelenburg'),
    ],
    [nv('Superior gluteal nerve (L4–S1)', 'superior gluteal')],
  ),
  mu('Gluteus minimus', 'hip', ['Gluteus minimus'],
    [at('External surface of the ilium between the anterior and inferior gluteal lines', 'ilium | iliac | gluteal line', ['Hip bone'])],
    [at('Anterior surface of the greater trochanter of the femur', 'greater trochanter', ['Femur'])],
    [
      HIP_ABD(),
      HIP_MROT(),
      ac('Keeps the pelvis level when the opposite foot is raised (stance phase)', 'pelvi | level | stabili | trendelenburg'),
    ],
    [nv('Superior gluteal nerve (L4–S1)', 'superior gluteal')],
  ),
  mu('Tensor fasciae latae', 'hip', ['Tensor fasciae latae'],
    [
      at('Anterior superior iliac spine (ASIS)', 'asis | anterior superior iliac | anterior superior spine', ['Hip bone']),
      at('Anterior part of the external lip of the iliac crest', 'iliac crest | ili crest', ['Hip bone']),
    ],
    [at('Iliotibial tract, which attaches to the lateral condyle of the tibia (Gerdy tubercle)', 'iliotibial | itb | it band | tract | gerdy', ['Iliotibial tract', 'Tibia'])],
    [
      HIP_ABD(),
      HIP_MROT(),
      HIP_FLEX('Flexion of the hip', 30),
      ac('Tenses the fascia lata / iliotibial tract, stabilising the extended knee', 'tens | stabili | fascia | iliotibial'),
    ],
    [nv('Superior gluteal nerve (L4–S1)', 'superior gluteal')],
  ),
  mu('Piriformis', 'hip', ['Piriformis'],
    [
      at('Anterior (pelvic) surface of the sacrum (S2–S4)', 'sacr', ['Sacrum']),
      at('Superior margin of the greater sciatic notch and sacrotuberous ligament', 'sciatic notch | sacrotuberous | ili', ['Hip bone']),
    ],
    [at('Superior border of the greater trochanter of the femur', 'greater trochanter', ['Femur'])],
    [
      HIP_LROT('Lateral rotation of the extended hip'),
      ac('Abduction of the flexed hip', 'abduct'),
      ac('Steadies the femoral head in the acetabulum', 'stabili | steady | acetabul'),
    ],
    [nv('Nerve to piriformis, anterior rami of S1–S2', `piriformis | ${kAntRami} | s1 | s2 | sacral`)],
  ),
  mu('Obturator internus', 'hip', ['Obturator internus'],
    [at('Pelvic surface of the obturator membrane and surrounding bones', 'obturator | ischi | pubi | ili', ['Hip bone'])],
    [at('Medial surface of the greater trochanter (trochanteric fossa)', 'greater trochanter | trochanteric fossa', ['Femur'])],
    [HIP_LROT('Lateral rotation of the extended hip'), ac('Abduction of the flexed hip', 'abduct'), ac('Steadies the femoral head in the acetabulum', 'stabili | steady | acetabul')],
    [nv('Nerve to obturator internus (L5–S2)', 'internus')],
  ),
  mu('Gemellus superior', 'hip', ['Gemellus superior'],
    [at('Ischial spine', 'spine ischi', ['Hip bone'])],
    [at('Medial surface of the greater trochanter (via the obturator internus tendon)', 'greater trochanter | trochanteric fossa | internus', ['Femur'])],
    [HIP_LROT('Lateral rotation of the extended hip'), ac('Steadies the femoral head in the acetabulum', 'stabili | steady | acetabul')],
    [nv('Nerve to obturator internus (L5–S2)', 'internus')],
  ),
  mu('Gemellus inferior', 'hip', ['Gemellus inferior'],
    [at('Ischial tuberosity (upper part)', 'tuber ischi', ['Hip bone'])],
    [at('Medial surface of the greater trochanter (via the obturator internus tendon)', 'greater trochanter | trochanteric fossa | internus', ['Femur'])],
    [HIP_LROT('Lateral rotation of the extended hip'), ac('Steadies the femoral head in the acetabulum', 'stabili | steady | acetabul')],
    [nv('Nerve to quadratus femoris (L4–S1)', 'quadratus')],
  ),
  mu('Quadratus femoris', 'hip', ['Quadratus femoris'],
    [at('Lateral border of the ischial tuberosity', 'tuber ischi', ['Hip bone'])],
    [at('Quadrate tubercle on the intertrochanteric crest of the femur', 'quadrate | intertrochanteric crest | trochanteric crest', ['Femur'])],
    [HIP_LROT(), ac('Steadies the femoral head in the acetabulum', 'stabili | steady | acetabul')],
    [nv('Nerve to quadratus femoris (L4–S1)', 'quadratus')],
  ),
  mu('Obturator externus', 'hip', ['Obturator externus'],
    [at('External surface of the obturator membrane and margins of the obturator foramen', 'obturator | pubi | ischi', ['Hip bone'])],
    [at('Trochanteric fossa of the femur', 'trochanteric fossa', ['Femur'])],
    [HIP_LROT(), ac('Steadies the femoral head in the acetabulum', 'stabili | steady | acetabul')],
    [nv('Obturator nerve (L3–L4)', 'obturator')],
  ),

  // =========================================================================
  // LOWER LIMB — anterior thigh
  // =========================================================================
  mu('Sartorius', 'thigh', ['Sartorius'],
    [at('Anterior superior iliac spine (ASIS)', 'asis | anterior superior iliac | anterior superior spine', ['Hip bone'])],
    [PES],
    [
      HIP_FLEX('Flexion of the hip', 45),
      ac('Abduction of the hip', 'abduct', mv('hip', 'abd', 20)),
      HIP_LROT('Lateral rotation of the hip'),
      KN_FLEX('Flexion of the knee', 45),
    ],
    [nv('Femoral nerve (L2–L3)', 'femoral')],
  ),
  mu('Rectus femoris', 'thigh', ['Rectus femoris'],
    [
      at('Straight head: anterior inferior iliac spine (AIIS)', 'aiis | anterior inferior iliac | anterior inferior spine', ['Hip bone']),
      at('Reflected head: ilium superior to the acetabulum', 'acetabul', ['Hip bone']),
    ],
    QUAD_INS,
    [KN_EXT(), HIP_FLEX('Flexion of the hip', 45)],
    [nv('Femoral nerve (L2–L4)', 'femoral')],
  ),
  mu('Vastus lateralis', 'thigh', ['Vastus lateralis'],
    [
      at('Greater trochanter of the femur', 'greater trochanter', ['Femur']),
      at('Lateral lip of the linea aspera', 'lateral lip | lateral aspera', ['Femur']),
    ],
    QUAD_INS,
    [KN_EXT()],
    [nv('Femoral nerve (L2–L4)', 'femoral')],
  ),
  mu('Vastus medialis', 'thigh', ['Vastus medialis'],
    [
      at('Intertrochanteric line of the femur', 'intertrochanteric', ['Femur']),
      at('Medial lip of the linea aspera', 'medial lip | medial aspera', ['Femur']),
    ],
    QUAD_INS,
    [KN_EXT(), ac('Stabilises the patella (resists lateral displacement)', 'patell | stabili')],
    [nv('Femoral nerve (L2–L4)', 'femoral')],
  ),
  mu('Vastus intermedius', 'thigh', ['Vastus intermedius'],
    [at('Anterior and lateral surfaces of the shaft of the femur', 'femur | femoral | shaft', ['Femur'])],
    QUAD_INS,
    [KN_EXT()],
    [nv('Femoral nerve (L2–L4)', 'femoral')],
  ),

  // =========================================================================
  // LOWER LIMB — medial thigh
  // =========================================================================
  mu('Pectineus', 'thigh', ['Pectineus'],
    [at('Superior ramus of the pubis (pecten pubis)', 'pubi | pecten | pectineal', ['Hip bone'])],
    [at('Pectineal line of the femur, just inferior to the lesser trochanter', 'pectineal | lesser trochanter', ['Femur'])],
    [HIP_ADD(), HIP_FLEX('Flexion of the hip', 45)],
    [nv('Femoral nerve (L2–L3); may receive a branch of the obturator nerve', 'femoral')],
  ),
  mu('Adductor longus', 'thigh', ['Adductor longus'],
    [at('Body of the pubis, inferior to the pubic crest', 'pubi', ['Hip bone'])],
    [at('Middle third of the linea aspera of the femur', 'aspera', ['Femur'])],
    [HIP_ADD(), HIP_FLEX('Assists flexion of the hip', 30)],
    [nv('Obturator nerve, anterior branch (L2–L4)', 'obturator')],
  ),
  mu('Adductor brevis', 'thigh', ['Adductor brevis'],
    [at('Body and inferior ramus of the pubis', 'pubi', ['Hip bone'])],
    [at('Pectineal line and proximal part of the linea aspera of the femur', 'pectineal | aspera', ['Femur'])],
    [HIP_ADD(), HIP_FLEX('Assists flexion of the hip', 30)],
    [nv('Obturator nerve (L2–L4)', 'obturator')],
  ),
  mu('Adductor magnus', 'thigh', ['Adductor magnus', 'Adductor minimus'],
    [
      at('Adductor part: inferior ramus of the pubis and ramus of the ischium', 'pubi | ischi | ramus', ['Hip bone']),
      at('Hamstring part: ischial tuberosity', 'tuber ischi', ['Hip bone']),
    ],
    [
      at('Adductor part: gluteal tuberosity, linea aspera and medial supracondylar line', 'aspera | gluteal tuber | supracondyl', ['Femur']),
      at('Hamstring part: adductor tubercle of the femur', 'adductor tubercle | tubercle', ['Femur']),
    ],
    [
      HIP_ADD(),
      HIP_FLEX('Flexion of the hip (adductor part)', 30),
      HIP_EXT('Extension of the hip (hamstring part)'),
    ],
    [
      nv('Adductor part: obturator nerve, posterior branch (L2–L4)', 'obturator'),
      nv('Hamstring part: tibial division of the sciatic nerve (L4)', 'tibial | sciatic'),
    ],
  ),
  mu('Gracilis', 'thigh', ['Gracilis'],
    [at('Body and inferior ramus of the pubis', 'pubi', ['Hip bone'])],
    [PES],
    [HIP_ADD(), KN_FLEX('Flexion of the knee', 60), ac('Medial rotation of the leg at the flexed knee', 'medial rotat | internal rotat')],
    [nv('Obturator nerve (L2–L3)', 'obturator')],
  ),

  // =========================================================================
  // LOWER LIMB — posterior thigh (hamstrings)
  // =========================================================================
  mu('Semitendinosus', 'thigh', ['Semitendinosus'],
    [ISCH_TUB],
    [PES],
    [HIP_EXT(), KN_FLEX(), ac('Medial rotation of the tibia at the flexed knee', 'medial rotat | internal rotat')],
    [nv('Tibial division of the sciatic nerve (L5–S2)', 'tibial | sciatic')],
  ),
  mu('Semimembranosus', 'thigh', ['Semimembranosus'],
    [ISCH_TUB],
    [at('Posterior part of the medial condyle of the tibia', 'medial condyl | posteromedial', ['Tibia'])],
    [HIP_EXT(), KN_FLEX(), ac('Medial rotation of the tibia at the flexed knee', 'medial rotat | internal rotat')],
    [nv('Tibial division of the sciatic nerve (L5–S2)', 'tibial | sciatic')],
  ),
  mu('Biceps femoris', 'thigh', ['Long head of biceps femoris', 'Short head of biceps femoris'],
    [
      at('Long head: ischial tuberosity', 'tuber ischi', ['Hip bone']),
      at('Short head: lateral lip of the linea aspera and lateral supracondylar line of the femur', 'aspera | supracondyl | femur', ['Femur']),
    ],
    [at('Lateral side of the head of the fibula', 'fibul', ['Fibula'])],
    [
      KN_FLEX(),
      HIP_EXT('Extension of the hip (long head)'),
      ac('Lateral rotation of the tibia at the flexed knee', 'lateral rotat | external rotat'),
    ],
    [
      nv('Long head: tibial division of the sciatic nerve (L5–S2)', 'tibial | sciatic'),
      nv('Short head: common fibular (peroneal) division of the sciatic nerve (L5–S2)', 'fibular | peroneal'),
    ],
  ),

  // =========================================================================
  // LOWER LIMB — anterior and lateral leg
  // =========================================================================
  mu('Tibialis anterior', 'leg', ['Tibialis anterior'],
    [
      at('Lateral condyle and superior half of the lateral surface of the tibia', 'tibia | lateral condyl', ['Tibia']),
      at('Interosseous membrane', 'interosseous', [IOM_L]),
    ],
    [
      at('Medial and inferior surfaces of the medial cuneiform', 'cuneiform', ['Medial cuneiform bone']),
      at('Base of the first metatarsal', 'first metatars | 1st metatars | metatars 1 | metatars one', MT(1)),
    ],
    [DORSI(), INVERT(), ac('Supports the medial longitudinal arch', 'arch')],
    [nv('Deep fibular (peroneal) nerve (L4–L5)', 'deep fibular | deep peroneal | anterior tibial')],
  ),
  mu('Extensor hallucis longus', 'leg', ['Extensor hallucis longus'],
    [
      at('Middle part of the anterior surface of the fibula', 'fibul', ['Fibula']),
      at('Interosseous membrane', 'interosseous', [IOM_L]),
    ],
    [at('Dorsal aspect of the base of the distal phalanx of the great toe', `distal phalan | ${kGreatToe}`, PT('Distal', 1))],
    [ac('Extension of the great toe', 'exten great toe | exten big toe | exten hallu | exten first toe | exten 1st toe'), DORSI()],
    [nv('Deep fibular (peroneal) nerve (L5–S1)', 'deep fibular | deep peroneal | anterior tibial')],
  ),
  mu('Extensor digitorum longus', 'leg', ['Extensor digitorum longus'],
    [
      at('Lateral condyle of the tibia', 'lateral condyl | tibia', ['Tibia']),
      at('Superior three-quarters of the anterior surface of the fibula', 'fibul', ['Fibula']),
      at('Interosseous membrane', 'interosseous', [IOM_L]),
    ],
    [at('Middle and distal phalanges of the lateral four toes (via extensor expansions)', 'phalan | toe | expans', [...PT('Middle', 2, 3, 4, 5), ...PT('Distal', 2, 3, 4, 5)])],
    [ac('Extension of the lateral four toes', 'exten toe | exten digit'), DORSI()],
    [nv('Deep fibular (peroneal) nerve (L5–S1)', 'deep fibular | deep peroneal | anterior tibial')],
  ),
  mu('Fibularis tertius', 'leg', ['Fibularis tertius'],
    [
      at('Inferior third of the anterior surface of the fibula', 'fibul', ['Fibula']),
      at('Interosseous membrane', 'interosseous', [IOM_L]),
    ],
    [at('Dorsum of the base of the fifth metatarsal', 'fifth metatars | 5th metatars | metatars 5 | metatars five', MT(5))],
    [DORSI(), EVERT()],
    [nv('Deep fibular (peroneal) nerve (L5–S1)', 'deep fibular | deep peroneal | anterior tibial')],
  ),
  mu('Fibularis (peroneus) longus', 'leg', ['Fibularis longus'],
    [at('Head and superior two-thirds of the lateral surface of the fibula', 'fibul', ['Fibula'])],
    [
      at('Base of the first metatarsal', 'first metatars | 1st metatars | metatars 1 | metatars one', MT(1)),
      at('Medial cuneiform', 'cuneiform', ['Medial cuneiform bone']),
    ],
    [EVERT(), PLANTAR('Weak plantarflexion of the ankle'), ac('Supports the transverse (and lateral longitudinal) arch', 'arch')],
    [nv('Superficial fibular (peroneal) nerve (L5–S2)', 'superficial fibular | superficial peroneal')],
  ),
  mu('Fibularis (peroneus) brevis', 'leg', ['Fibularis brevis'],
    [at('Inferior two-thirds of the lateral surface of the fibula', 'fibul', ['Fibula'])],
    [at('Tuberosity on the lateral side of the base of the fifth metatarsal', 'fifth metatars | 5th metatars | metatars 5 | metatars five | styloid', MT(5))],
    [EVERT(), PLANTAR('Weak plantarflexion of the ankle')],
    [nv('Superficial fibular (peroneal) nerve (L5–S2)', 'superficial fibular | superficial peroneal')],
  ),

  // =========================================================================
  // LOWER LIMB — posterior leg
  // =========================================================================
  mu('Gastrocnemius', 'leg', ['Lateral head of gastrocnemius', 'Medial head of gastrocnemius'],
    [
      at('Lateral head: lateral aspect of the lateral condyle of the femur', 'lateral condyl | lateral femoral | femur', ['Femur']),
      at('Medial head: popliteal surface of the femur, superior to the medial condyle', 'medial condyl | medial femoral | popliteal | femur', ['Femur']),
    ],
    [CALC_INS],
    [PLANTAR(), KN_FLEX('Flexion of the knee', 45), ac('Raises the heel during walking / running', 'heel | walk | run | jump | propul')],
    [nv('Tibial nerve (S1–S2)', 'tibial')],
  ),
  mu('Soleus', 'leg', ['Soleus'],
    [
      at('Posterior aspect of the head and superior quarter of the posterior surface of the fibula', 'fibul', ['Fibula']),
      at('Soleal line and medial border of the tibia', 'soleal | tibia', ['Tibia']),
    ],
    [CALC_INS],
    [PLANTAR(), ac('Steadies the leg on the foot during standing (posture)', 'postur | stead | stabili | stand | balanc')],
    [nv('Tibial nerve (S1–S2)', 'tibial')],
  ),
  mu('Plantaris', 'leg', ['Plantaris'],
    [at('Inferior end of the lateral supracondylar line of the femur and oblique popliteal ligament', 'supracondyl | femur | popliteal', ['Femur'])],
    [CALC_INS],
    [PLANTAR('Weakly assists plantarflexion of the ankle'), KN_FLEX('Weakly assists flexion of the knee', 45)],
    [nv('Tibial nerve (S1–S2)', 'tibial')],
  ),
  mu('Popliteus', 'leg', ['Popliteus'],
    [
      at('Lateral surface of the lateral condyle of the femur', 'lateral condyl | femur', ['Femur']),
      at('Lateral meniscus', 'menisc'),
    ],
    [at('Posterior surface of the tibia, superior to the soleal line', 'tibia | soleal', ['Tibia'])],
    [
      ac('Unlocks the fully extended knee (laterally rotates the femur on the fixed tibia)', 'unlock'),
      ac('Medial rotation of the tibia (non-weight-bearing)', 'medial rotat | internal rotat'),
      KN_FLEX('Weak flexion of the knee', 30),
    ],
    [nv('Tibial nerve (L4–S1)', 'tibial')],
  ),
  mu('Flexor hallucis longus', 'leg', ['Flexor hallucis longus'],
    [
      at('Inferior two-thirds of the posterior surface of the fibula', 'fibul', ['Fibula']),
      at('Interosseous membrane', 'interosseous', [IOM_L]),
    ],
    [at('Base of the distal phalanx of the great toe', `distal phalan | ${kGreatToe}`, PT('Distal', 1))],
    [ac('Flexion of the great toe (all joints)', 'flex great toe | flex big toe | flex hallu | flex first toe | flex 1st toe'), PLANTAR('Weak plantarflexion of the ankle'), ac('Supports the medial longitudinal arch', 'arch')],
    [nv('Tibial nerve (S2–S3)', 'tibial')],
  ),
  mu('Flexor digitorum longus', 'leg', ['Flexor digitorum longus'],
    [at('Medial part of the posterior surface of the tibia, inferior to the soleal line', 'tibia', ['Tibia'])],
    [at('Bases of the distal phalanges of the lateral four toes', 'distal phalan | toe', PT('Distal', 2, 3, 4, 5))],
    [ac('Flexion of the lateral four toes', 'flex toe | flex digit'), PLANTAR('Weak plantarflexion of the ankle'), ac('Supports the longitudinal arches', 'arch')],
    [nv('Tibial nerve (S2–S3)', 'tibial')],
  ),
  mu('Tibialis posterior', 'leg', ['Tibialis posterior'],
    [
      at('Interosseous membrane', 'interosseous', [IOM_L]),
      at('Posterior surface of the tibia, inferior to the soleal line', 'tibia', ['Tibia']),
      at('Posterior surface of the fibula', 'fibul', ['Fibula']),
    ],
    [
      at('Tuberosity of the navicular', 'navicul', ['Navicular bone of foot']),
      at('Cuneiforms, cuboid and bases of metatarsals 2–4', 'cuneiform | cuboid | metatars',
        ['Medial cuneiform bone', 'Intermediate cuneiform bone', 'Lateral cuneiform bone', 'Cuboid bone', ...MT(2, 3, 4)]),
    ],
    [INVERT(), PLANTAR(), ac('Supports the medial longitudinal arch', 'arch')],
    [nv('Tibial nerve (L4–L5)', 'tibial')],
  ),

  // =========================================================================
  // LOWER LIMB — foot
  // =========================================================================
  mu('Extensor digitorum brevis', 'foot', ['Extensor digitorum brevis'],
    [at('Superolateral surface of the calcaneus (floor of the tarsal sinus)', 'calcane', ['Calcaneus'])],
    [at('Long extensor (EDL) tendons of toes 2–4', 'tendon | toe | phalan | expans', [...PT('Middle', 2, 3, 4), ...PT('Distal', 2, 3, 4)])],
    [ac('Assists extension of toes 2–4', 'exten toe | exten digit')],
    [nv('Deep fibular (peroneal) nerve (L5–S1)', 'deep fibular | deep peroneal | anterior tibial')],
  ),
  mu('Extensor hallucis brevis', 'foot', ['Extensor hallucis brevis'],
    [at('Superolateral surface of the calcaneus', 'calcane', ['Calcaneus'])],
    [at('Dorsal surface of the base of the proximal phalanx of the great toe', `proximal phalan | ${kGreatToe}`, PT('Proximal', 1))],
    [ac('Extension of the great toe at the metatarsophalangeal joint', 'exten great toe | exten big toe | exten hallu | exten first toe | exten metatarsophalang | exten mtp')],
    [nv('Deep fibular (peroneal) nerve (L5–S1)', 'deep fibular | deep peroneal | anterior tibial')],
  ),
  mu('Abductor hallucis', 'foot', ['Abductor hallucis'],
    [
      at('Medial process of the calcaneal tuberosity', 'calcane', ['Calcaneus']),
      at('Flexor retinaculum and plantar aponeurosis', 'retinacul | aponeuro | plantar fascia'),
    ],
    [at('Medial side of the base of the proximal phalanx of the great toe', `proximal phalan | ${kGreatToe}`, PT('Proximal', 1))],
    [ac('Abduction of the great toe', 'abduct'), ac('Flexion of the great toe (MTP joint)', 'flex'), ac('Supports the medial longitudinal arch', 'arch')],
    [nv('Medial plantar nerve (S2–S3)', 'medial plantar')],
  ),
  mu('Flexor digitorum brevis', 'foot', ['Flexor digitorum brevis'],
    [
      at('Medial process of the calcaneal tuberosity', 'calcane', ['Calcaneus']),
      at('Plantar aponeurosis', 'aponeuro | plantar fascia'),
    ],
    [at('Both sides of the middle phalanges of the lateral four toes', 'middle phalan | phalan | toe', PT('Middle', 2, 3, 4, 5))],
    [ac('Flexion of the lateral four toes (PIP joints)', 'flex'), ac('Supports the longitudinal arches', 'arch')],
    [nv('Medial plantar nerve (S2–S3)', 'medial plantar')],
  ),
  mu('Abductor digiti minimi (foot)', 'foot', ['Abductor digiti minimi of foot'],
    [at('Medial and lateral processes of the calcaneal tuberosity', 'calcane', ['Calcaneus'])],
    [at('Lateral side of the base of the proximal phalanx of the fifth toe', 'proximal phalan | little toe | fifth | 5th', PT('Proximal', 5))],
    [ac('Abduction of the little toe', 'abduct'), ac('Flexion of the little toe', 'flex'), ac('Supports the lateral longitudinal arch', 'arch')],
    [nv('Lateral plantar nerve (S2–S3)', 'lateral plantar')],
  ),
  mu('Quadratus plantae (flexor accessorius)', 'foot', ['Flexor accessorius'],
    [at('Medial surface and lateral margin of the plantar surface of the calcaneus', 'calcane', ['Calcaneus'])],
    [at('Posterolateral margin of the flexor digitorum longus tendon', 'flexor digitorum longus | fdl | tendon')],
    [ac('Assists flexor digitorum longus in flexing the lateral four toes (corrects its oblique pull)', 'assist | fdl | flexor digitorum longus | toe | oblique')],
    [nv('Lateral plantar nerve (S2–S3)', 'lateral plantar')],
  ),
  mu('Lumbricals (foot)', 'foot',
    ['First lumbrical of foot', 'Second lumbrical of foot', 'Third lumbrical of foot', 'Fourth lumbrical of foot'],
    [at('Tendons of flexor digitorum longus', 'flexor digitorum longus | fdl | tendon')],
    [at('Medial aspect of the extensor expansions of the lateral four toes', 'expans | hood | phalan', PT('Proximal', 2, 3, 4, 5))],
    [
      ac('Flexion of the metatarsophalangeal joints', 'flex metatarsophalang | flex mtp'),
      ac('Extension of the interphalangeal joints', 'interphalang exten | ip exten | exten interphalang | exten ip'),
    ],
    [
      nv('First lumbrical: medial plantar nerve (S2–S3)', 'medial plantar'),
      nv('Lateral three lumbricals: lateral plantar nerve (S2–S3)', 'lateral plantar'),
    ],
  ),
  mu('Flexor hallucis brevis', 'foot', ['Medial head of flexor hallucis brevis', 'Lateral head of flexor hallucis brevis'],
    [at('Plantar surfaces of the cuboid and lateral cuneiform', 'cuboid | cuneiform', ['Cuboid bone', 'Lateral cuneiform bone'])],
    [at('Both sides of the base of the proximal phalanx of the great toe (via sesamoid bones)', `proximal phalan | sesamoid | ${kGreatToe}`, [...PT('Proximal', 1), 'Sesamoid bone of foot'])],
    [ac('Flexion of the proximal phalanx of the great toe (MTP joint)', 'flex')],
    [nv('Medial plantar nerve (S2–S3)', 'medial plantar')],
  ),
  mu('Adductor hallucis', 'foot', ['Oblique head of adductor hallucis', 'Transverse head of adductor hallucis'],
    [
      at('Oblique head: bases of metatarsals 2–4', 'metatars', MT(2, 3, 4)),
      at('Transverse head: plantar ligaments of the metatarsophalangeal joints 3–5', 'ligament | metatarsophalang | mtp | head metatars', MT(3, 4, 5)),
    ],
    [at('Lateral side of the base of the proximal phalanx of the great toe (via lateral sesamoid)', `proximal phalan | sesamoid | ${kGreatToe}`, [...PT('Proximal', 1), 'Sesamoid bone of foot'])],
    [ac('Adduction of the great toe', 'adduct'), ac('Assists in maintaining the transverse arch', 'arch')],
    [nv('Deep branch of the lateral plantar nerve (S2–S3)', 'lateral plantar')],
  ),
  mu('Flexor digiti minimi brevis (foot)', 'foot', ['Flexor digiti minimi brevis of foot', 'Opponens digiti minimi of foot'],
    [at('Base of the fifth metatarsal', 'metatars', MT(5))],
    [at('Base of the proximal phalanx of the fifth toe', 'proximal phalan | little toe | fifth | 5th', PT('Proximal', 5))],
    [ac('Flexion of the little toe at the metatarsophalangeal joint', 'flex')],
    [nv('Superficial branch of the lateral plantar nerve (S2–S3)', 'lateral plantar')],
  ),
  mu('Plantar interossei (foot)', 'foot',
    ['First plantar interosseous of foot', 'Second plantar interosseous of foot', 'Third plantar interosseous of foot'],
    [at('Bases and medial sides of metatarsals 3–5', 'metatars', MT(3, 4, 5))],
    [at('Medial sides of the bases of the proximal phalanges of toes 3–5', 'proximal phalan | phalan', PT('Proximal', 3, 4, 5))],
    [ac('Adduction of toes 3–5 toward the second toe (PAD)', 'adduct'), ac('Flexion of the metatarsophalangeal joints', 'flex metatarsophalang | flex mtp')],
    [nv('Lateral plantar nerve (S2–S3)', 'lateral plantar')],
  ),
  mu('Dorsal interossei (foot)', 'foot', ['Dorsal interossei of foot'],
    [at('Adjacent sides of metatarsals 1–5 (bipennate)', 'metatars', MT(1, 2, 3, 4, 5))],
    [at('Bases of the proximal phalanges of toes 2–4 (first: medial side of 2nd toe; others: lateral sides of 2–4)', 'proximal phalan | phalan | expans', PT('Proximal', 2, 3, 4))],
    [ac('Abduction of toes 2–4 from the axis of the second toe (DAB)', 'abduct'), ac('Flexion of the metatarsophalangeal joints', 'flex metatarsophalang | flex mtp')],
    [nv('Lateral plantar nerve (S2–S3)', 'lateral plantar')],
  ),

  // =========================================================================
  // TRUNK — anterolateral abdominal wall
  // =========================================================================
  mu('Rectus abdominis', 'abdomen', ['Rectus abdominis'],
    [at('Pubic symphysis and pubic crest', 'pubi | symphys', ['Hip bone'])],
    [
      at('Xiphoid process', 'xiphoid', ['Xiphoid process']),
      at('Costal cartilages 5–7', 'costal | cartilag | rib', CC(5, 7)),
    ],
    [
      ac('Flexion of the trunk (lumbar vertebral column)', 'flex'),
      ac('Compresses the abdominal viscera (raises intra-abdominal pressure)', 'compress | pressure'),
      ac('Stabilises and controls tilt of the pelvis', 'pelvi | tilt'),
    ],
    [nv('Thoraco-abdominal nerves (anterior rami of T7–T11) and subcostal nerve (T12)', kThoracoAbd)],
  ),
  mu('Pyramidalis', 'abdomen', ['Pyramidalis'],
    [at('Anterior surface of the pubis and pubic symphysis (pubic crest)', 'pubi | symphys', ['Hip bone'])],
    [at('Linea alba', 'linea alba | alba', ['Linea alba'])],
    [ac('Tenses the linea alba', 'tens | alba')],
    [nv('Subcostal nerve (T12)', 'subcostal | t12 | iliohypogastric')],
  ),
  mu('External oblique', 'abdomen', ['External oblique'],
    [at('External surfaces of ribs 5–12', 'rib', R(5, 12))],
    [
      at('Linea alba (via its aponeurosis)', 'linea alba | alba | aponeuro', ['Linea alba']),
      at('Pubic tubercle', 'pubi', ['Hip bone']),
      at('Anterior half of the iliac crest', 'iliac crest | ili crest | iliac', ['Hip bone']),
    ],
    [
      ac('Compresses and supports the abdominal viscera', 'compress | support | pressure'),
      ac('Flexion of the trunk (bilateral) and lateral flexion (unilateral)', 'flex'),
      ac('Rotation of the trunk to the opposite side', 'rotat opposite | rotat contralateral | turn opposite | turn contralateral'),
    ],
    [nv('Thoraco-abdominal nerves (T7–T11) and subcostal nerve (T12)', kThoracoAbd)],
  ),
  mu('Internal oblique', 'abdomen', ['Internal oblique'],
    [
      at('Thoracolumbar fascia', 'thoracolumbar | lumbodorsal | lumbar fascia'),
      at('Anterior two-thirds of the iliac crest', 'iliac crest | ili crest | iliac', ['Hip bone']),
      at('Connective tissue deep to the lateral third of the inguinal ligament', 'inguinal'),
    ],
    [
      at('Inferior borders of ribs 10–12', 'rib', R(10, 12)),
      at('Linea alba (via its aponeurosis)', 'linea alba | alba | aponeuro', ['Linea alba']),
      at('Pecten pubis via the conjoint tendon', 'pubi | pecten | conjoint', ['Hip bone']),
    ],
    [
      ac('Compresses and supports the abdominal viscera', 'compress | support | pressure'),
      ac('Flexion of the trunk (bilateral) and lateral flexion (unilateral)', 'flex'),
      ac('Rotation of the trunk to the same side', 'rotat same | rotat ipsilateral | turn same | turn ipsilateral'),
    ],
    [nv('Thoraco-abdominal nerves (T7–T11), subcostal nerve (T12) and first lumbar nerve (L1)', `${kThoracoAbd} | iliohypogastric | ilioinguinal | l1`)],
  ),
  mu('Transversus abdominis', 'abdomen', ['Transversus abdominis'],
    [
      at('Internal surfaces of costal cartilages 7–12', 'costal | cartilag | rib', [...CC(7, 7), ...R(8, 12)]),
      at('Thoracolumbar fascia', 'thoracolumbar | lumbodorsal | lumbar fascia'),
      at('Iliac crest', 'iliac crest | ili crest | iliac', ['Hip bone']),
      at('Connective tissue deep to the lateral third of the inguinal ligament', 'inguinal'),
    ],
    [
      at('Linea alba with the aponeurosis of the internal oblique', 'linea alba | alba | aponeuro', ['Linea alba']),
      at('Pubic crest and pecten pubis via the conjoint tendon', 'pubi | pecten | conjoint', ['Hip bone']),
    ],
    [
      ac('Compresses and supports the abdominal viscera (raises intra-abdominal pressure)', 'compress | support | pressure'),
      ac('Stabilises the lumbar spine (core stability)', 'stabili | core'),
    ],
    [nv('Thoraco-abdominal nerves (T7–T11), subcostal nerve (T12) and first lumbar nerve (L1)', `${kThoracoAbd} | iliohypogastric | ilioinguinal | l1`)],
  ),
  mu('Quadratus lumborum', 'abdomen', ['Quadratus lumborum'],
    [at('Iliolumbar ligament and internal lip of the iliac crest', 'ili | iliolumbar', ['Hip bone'])],
    [
      at('Medial half of the inferior border of the 12th rib', 'twelfth | 12th | rib', ['Twelfth rib']),
      at('Tips of the transverse processes of L1–L4', 'transverse | lumbar', L(1, 4)),
    ],
    [
      LAT_FLEX_SPINE,
      ac('Extension of the lumbar vertebral column (bilateral)', 'exten'),
      ac('Fixes the 12th rib during inspiration', 'fix | inspir | stabili rib | depress rib | anchor rib'),
    ],
    [nv('Anterior rami of T12 and L1–L4', `${kAntRami} | t12 | lumbar | subcostal`)],
  ),

  // =========================================================================
  // TRUNK — thoracic wall and diaphragm
  // =========================================================================
  mu('Diaphragm', 'thorax', ['Diaphragm'],
    [
      at('Sternal part: posterior surface of the xiphoid process', 'xiphoid | stern', ['Xiphoid process']),
      at('Costal part: internal surfaces of the inferior six costal cartilages and adjacent ribs', 'rib | costal | cartilag', [...CC(7, 7), ...R(7, 12)]),
      at('Lumbar part: medial and lateral arcuate ligaments and bodies of L1–L3 (crura)', 'crus | crura | lumbar | vertebra | arcuate', L(1, 3)),
    ],
    [at('Central tendon of the diaphragm', 'central tendon | tendon')],
    [
      ac('Inspiration: descends, increasing the vertical dimension of the thorax (main muscle of inspiration)', 'inspir | breath | respir | inhal'),
      ac('Raises intra-abdominal pressure (with the abdominal wall), e.g. defecation, parturition', 'pressure | abdominal | strain'),
    ],
    [nv('Phrenic nerve (C3–C5)', 'phrenic')],
  ),
  mu('External intercostal', 'thorax', ['External intercostal muscle'],
    [at('Inferior border of the rib above', 'rib', R(1, 11))],
    [at('Superior border of the rib below (fibres run inferoanteriorly)', 'rib', R(2, 12))],
    [
      ac('Elevates the ribs in forced inspiration', 'elevat | inspir | inhal'),
      ac('Supports (stiffens) the intercostal space', 'support | stiff | intercostal space'),
    ],
    [nv('Intercostal nerves (T1–T11)', 'intercostal')],
  ),
  mu('Internal intercostal', 'thorax', ['Internal intercostal muscle'],
    [at('Inferior border of the rib above (costal groove)', 'rib', R(1, 11))],
    [at('Superior border of the rib below (fibres run inferoposteriorly)', 'rib', R(2, 12))],
    [
      ac('Depresses the ribs in forced expiration (interosseous part)', 'depress | expir | exhal'),
      ac('Elevates the ribs (interchondral part)', 'elevat | inspir'),
      ac('Supports (stiffens) the intercostal space', 'support | stiff | intercostal space'),
    ],
    [nv('Intercostal nerves (T1–T11)', 'intercostal')],
  ),
  mu('Innermost intercostal', 'thorax', ['Innermost intercostal muscle'],
    [at('Internal surface of the rib above (near the costal groove)', 'rib', R(1, 11))],
    [at('Superior border of the rib below', 'rib', R(2, 12))],
    [
      ac('Assists the internal intercostals in forced expiration', 'depress | expir | exhal'),
      ac('Supports (stiffens) the intercostal space', 'support | stiff | intercostal space'),
    ],
    [nv('Intercostal nerves (T1–T11)', 'intercostal')],
  ),
  mu('Transversus thoracis', 'thorax', ['Transversus thoracis'],
    [at('Posterior surface of the inferior sternum (body and xiphoid process)', 'stern | xiphoid', ['Body of sternum', 'Xiphoid process'])],
    [at('Internal surfaces of costal cartilages 2–6', 'costal | cartilag | rib', CC(2, 6))],
    [ac('Weakly depresses the ribs and costal cartilages (expiration)', 'depress | expir | exhal')],
    [nv('Intercostal nerves (T2–T6)', 'intercostal')],
  ),
  mu('Serratus posterior superior', 'back', ['Serratus posterior superior'],
    [at('Ligamentum nuchae and spinous processes of C7–T3', `nuch | ${SPINOUS}`, [...C(7, 7), ...T(1, 3)])],
    [at('Superior borders of ribs 2–5', 'rib', R(2, 5))],
    [ac('Elevates the ribs (traditionally); now thought mainly proprioceptive', 'elevat | inspir | proprio')],
    [nv('Intercostal nerves (T2–T5)', 'intercostal | thoracic')],
  ),
  mu('Serratus posterior inferior', 'back', ['Serratus posterior inferior'],
    [at('Spinous processes of T11–L2 (via the thoracolumbar fascia)', `${SPINOUS} | thoracolumbar`, [...T(11, 12), ...L(1, 2)])],
    [at('Inferior borders of ribs 9–12', 'rib', R(9, 12))],
    [ac('Depresses the ribs (traditionally); now thought mainly proprioceptive', 'depress | expir | proprio')],
    [nv('Anterior rami of T9–T12 (intercostal and subcostal nerves)', `intercostal | subcostal | thoracic | ${kAntRami}`)],
  ),
  mu('Levatores costarum', 'back', ['Set of levatores costarum breves', 'Set of levatores costarum longi'],
    [at('Tips of the transverse processes of C7–T11', 'transverse', [...C(7, 7), ...T(1, 11)])],
    [at('Rib below (breves) or two below (longi), between the tubercle and the angle', 'rib', R(1, 12))],
    [ac('Elevates the ribs', 'elevat | inspir'), ac('Assists lateral flexion and rotation of the vertebral column', 'lateral flex | rotat')],
    [nv('Posterior rami of C8–T11', kPostRami)],
  ),

  // =========================================================================
  // TRUNK — deep (intrinsic) back muscles
  // =========================================================================
  mu('Splenius capitis', 'back', ['Splenius capitis'],
    [at('Inferior half of the ligamentum nuchae and spinous processes of C7–T3/T4', `nuch | ${SPINOUS}`, [...C(7, 7), ...T(1, 4)])],
    [
      at('Mastoid process of the temporal bone', 'mastoid', ['Temporal bone']),
      at('Lateral third of the superior nuchal line', 'nuchal | occipit', ['Occipital bone']),
    ],
    [
      ac('Extension of the head and neck (bilateral)', 'exten'),
      ac('Lateral flexion and rotation of the head to the same side (unilateral)', 'lateral flex | side bend | lateral bend | rotat same | rotat ipsilateral | turn same | turn ipsilateral'),
    ],
    [nv('Posterior rami of the middle cervical spinal nerves (C3–C4)', kPostRami)],
  ),
  mu('Splenius cervicis', 'back', ['Splenius cervicis'],
    [at('Spinous processes of T3–T6', SPINOUS, T(3, 6))],
    [at('Posterior tubercles of the transverse processes of C1–C3', 'transverse | atlas | c1 | cervical', C(1, 3))],
    [
      ac('Extension of the neck (bilateral)', 'exten'),
      ac('Lateral flexion and rotation of the neck to the same side (unilateral)', 'lateral flex | side bend | lateral bend | rotat same | rotat ipsilateral | turn same | turn ipsilateral'),
    ],
    [nv('Posterior rami of the lower cervical spinal nerves', kPostRami)],
  ),
  mu('Iliocostalis', 'back', ['Iliocostalis lumborum', 'Iliocostalis thoracis', 'Iliocostalis cervicis'],
    [
      at('Common tendon from the posterior iliac crest', 'iliac crest | ili | common tendon', ['Hip bone']),
      at('Posterior surface of the sacrum', 'sacr', ['Sacrum']),
      at('Spinous processes of the lumbar vertebrae (common erector spinae tendon)', `${SPINOUS} | lumbar`, L(1, 5)),
    ],
    [
      at('Angles of the ribs (lumborum: lower 6; thoracis: upper 6)', 'rib | angle', R(1, 12)),
      at('Transverse processes of C4–C6 (cervicis)', 'transverse | cervical', C(4, 6)),
    ],
    [EXT_SPINE, LAT_FLEX_SPINE],
    [nv('Posterior rami of the spinal nerves (segmental)', kPostRami)],
  ),
  mu('Longissimus', 'back', ['Longissimus thoracis', 'Longissimus cervicis', 'Longissimus capitis'],
    [
      at('Common erector spinae tendon (iliac crest, sacrum, lumbar spinous processes)', 'ili | sacr | common tendon | lumbar | spinous', ['Hip bone', 'Sacrum', ...L(1, 5)]),
      at('Transverse processes of the upper thoracic and lower cervical vertebrae (cervicis, capitis)', 'transverse | thoracic | cervical', [...C(4, 7), ...T(1, 5)]),
    ],
    [
      at('Tips of the thoracic transverse processes and ribs between tubercles and angles (thoracis)', 'transverse | rib', [...T(1, 12), ...R(3, 12)]),
      at('Transverse processes of C2–C6 (cervicis)', 'transverse | cervical', C(2, 6)),
      at('Mastoid process of the temporal bone (capitis)', 'mastoid', ['Temporal bone']),
    ],
    [EXT_SPINE, LAT_FLEX_SPINE, ac('Extension, lateral flexion and rotation of the head to the same side (capitis)', 'exten head | head rotat | lateral flex head | rotat same | rotat ipsilateral')],
    [nv('Posterior rami of the spinal nerves (segmental)', kPostRami)],
  ),
  mu('Spinalis', 'back', ['Spinalis', 'Spinalis thoracis'],
    [at('Spinous processes of the upper lumbar and lower thoracic vertebrae (T11–L2)', SPINOUS, [...T(11, 12), ...L(1, 2)])],
    [at('Spinous processes of the upper thoracic vertebrae (T1–T8) and cervical vertebrae', SPINOUS, [...C(2, 7), ...T(1, 8)])],
    [EXT_SPINE, LAT_FLEX_SPINE],
    [nv('Posterior rami of the spinal nerves (segmental)', kPostRami)],
  ),
  mu('Semispinalis capitis', 'back', ['Semispinalis capitis'],
    [at('Transverse processes of C7–T6 and articular processes of C4–C6', 'transverse | articular', [...C(4, 7), ...T(1, 6)])],
    [at('Occipital bone between the superior and inferior nuchal lines', 'occipit | nuchal', ['Occipital bone'])],
    [
      ac('Extension of the head (bilateral)', 'exten'),
      ac('Rotation of the head to the opposite side (unilateral)', 'rotat opposite | rotat contralateral | turn opposite | turn contralateral'),
    ],
    [nv('Posterior rami of the cervical spinal nerves (incl. the greater occipital nerve, C2)', `${kPostRami} | greater occipital`)],
  ),
  mu('Semispinalis cervicis', 'back', ['Semispinalis cervicis'],
    [at('Transverse processes of T1–T6', 'transverse | thoracic', T(1, 6))],
    [at('Spinous processes of C2–C5', SPINOUS, C(2, 5))],
    [ac('Extension of the cervical spine (bilateral)', 'exten'), ac('Rotation to the opposite side (unilateral)', 'rotat opposite | rotat contralateral | turn opposite | turn contralateral')],
    [nv('Posterior rami of the spinal nerves (segmental)', kPostRami)],
  ),
  mu('Semispinalis thoracis', 'back', ['Semispinalis thoracis'],
    [at('Transverse processes of T6–T10', 'transverse | thoracic', T(6, 10))],
    [at('Spinous processes of C6–T4', SPINOUS, [...C(6, 7), ...T(1, 4)])],
    [ac('Extension of the thoracic spine (bilateral)', 'exten'), ac('Rotation to the opposite side (unilateral)', 'rotat opposite | rotat contralateral | turn opposite | turn contralateral')],
    [nv('Posterior rami of the spinal nerves (segmental)', kPostRami)],
  ),
  mu('Multifidus', 'back', ['Multifidus lumborum', 'Multifidus thoracis'],
    [
      at('Posterior sacrum, posterior superior iliac spine and aponeurosis of erector spinae', 'sacr | psis | ili', ['Sacrum', 'Hip bone']),
      at('Mammillary processes of lumbar vertebrae, transverse processes of thoracic vertebrae, articular processes of C4–C7', 'mam | transverse | articular', [...C(4, 7), ...T(1, 12), ...L(1, 5)]),
    ],
    [at('Spinous processes of vertebrae 2–4 segments above', SPINOUS, [...C(2, 7), ...T(1, 12), ...L(1, 5)])],
    [
      ac('Stabilises the vertebrae during local movements of the vertebral column', 'stabili'),
      EXT_SPINE,
      ac('Rotation of the vertebral column to the opposite side', 'rotat opposite | rotat contralateral | turn opposite | turn contralateral'),
    ],
    [nv('Posterior rami of the spinal nerves (segmental)', kPostRami)],
  ),
  mu('Rotatores', 'back', ['Rotatores', 'Cervical rotator', 'Thoracic rotator', 'Lumbar rotator'],
    [at('Transverse processes of the vertebrae (best developed in the thoracic region)', 'transverse', [...C(3, 7), ...T(1, 12), ...L(1, 5)])],
    [at('Junction of the lamina and transverse process, or spinous process, of the vertebra 1–2 levels above', `lamina | ${SPINOUS}`, [...C(2, 7), ...T(1, 12), ...L(1, 4)])],
    [
      ac('Stabilise the vertebrae; proprioception', 'stabili | proprio'),
      ac('Assist extension and rotation of the vertebral column to the opposite side', 'exten | rotat opposite | rotat contralateral | rotat other | turn opposite | turn contralateral | turn other'),
    ],
    [nv('Posterior rami of the spinal nerves (segmental)', kPostRami)],
  ),
  mu('Interspinales', 'back', ['Interspinalis thoracis', 'Set of interspinales cervicis', 'Set of interspinales lumborum'],
    [at('Superior surfaces of the spinous processes (cervical and lumbar regions)', SPINOUS, [...C(3, 7), ...T(1, 2), ...L(1, 5)])],
    [at('Inferior surfaces of the spinous processes of the vertebra above', SPINOUS, [...C(2, 7), ...T(1, 1), ...L(1, 4), ...T(12, 12)])],
    [ac('Aid extension of the vertebral column', 'exten'), ac('Stabilise the vertebral column; proprioception', 'stabili | proprio')],
    [nv('Posterior rami of the spinal nerves (segmental)', kPostRami)],
  ),
  mu('Intertransversarii', 'back',
    ['Set of anterior cervical intertransversarii', 'Set of posterior cervical intertransversarii', 'Lateral lumbar intertransversarius', 'Medial lumbar intertransversarius'],
    [at('Transverse processes of cervical and lumbar vertebrae', 'transverse', [...C(1, 7), ...L(1, 5)])],
    [at('Transverse processes of the adjacent vertebra', 'transverse', [...C(1, 7), ...T(1, 1), ...L(1, 5)])],
    [ac('Aid lateral flexion of the vertebral column', 'lateral flex | side bend'), ac('Stabilise the vertebral column; proprioception', 'stabili | proprio')],
    [nv('Posterior and anterior rami of the spinal nerves', `${kPostRami} | ${kAntRami}`)],
  ),

  // =========================================================================
  // TRUNK — suboccipital muscles
  // =========================================================================
  mu('Rectus capitis posterior major', 'neck', ['Rectus capitis posterior major'],
    [at('Spinous process of the axis (C2)', 'axis | c2 | spinous', ['Axis'])],
    [at('Lateral part of the inferior nuchal line of the occipital bone', 'nuchal | occipit', ['Occipital bone'])],
    [ac('Extension of the head', 'exten'), ac('Rotation of the head to the same side', 'rotat same | rotat ipsilateral | turn same | turn ipsilateral')],
    [nv('Suboccipital nerve (posterior ramus of C1)', 'suboccipital | c1')],
  ),
  mu('Rectus capitis posterior minor', 'neck', ['Rectus capitis posterior minor'],
    [at('Posterior tubercle of the posterior arch of the atlas (C1)', 'atlas | c1 | posterior tubercle', ['Atlas'])],
    [at('Medial part of the inferior nuchal line of the occipital bone', 'nuchal | occipit', ['Occipital bone'])],
    [ac('Extension of the head', 'exten'), ac('Proprioception of the atlanto-occipital joint', 'proprio | stabili')],
    [nv('Suboccipital nerve (posterior ramus of C1)', 'suboccipital | c1')],
  ),
  mu('Obliquus capitis inferior', 'neck', ['Obliquus capitis inferior'],
    [at('Spinous process of the axis (C2)', 'axis | c2 | spinous', ['Axis'])],
    [at('Transverse process of the atlas (C1)', 'atlas | c1 | transverse', ['Atlas'])],
    [ac('Rotation of the head (atlas) to the same side at the atlanto-axial joint', 'rotat same | rotat ipsilateral | turn same | turn ipsilateral')],
    [nv('Suboccipital nerve (posterior ramus of C1)', 'suboccipital | c1')],
  ),
  mu('Obliquus capitis superior', 'neck', ['Obliquus capitis superior'],
    [at('Transverse process of the atlas (C1)', 'atlas | c1 | transverse', ['Atlas'])],
    [at('Occipital bone between the superior and inferior nuchal lines', 'occipit | nuchal', ['Occipital bone'])],
    [ac('Extension of the head', 'exten'), ac('Lateral flexion of the head to the same side', 'lateral flex | side bend | tilt')],
    [nv('Suboccipital nerve (posterior ramus of C1)', 'suboccipital | c1')],
  ),

  // =========================================================================
  // TRUNK — pelvic floor and perineum
  // =========================================================================
  mu('Levator ani', 'pelvis', ['Pubococcygeus', 'Puborectalis', 'Iliococcygeus'],
    [
      at('Body of the pubis (pubococcygeus, puborectalis)', 'pubi', ['Hip bone']),
      at('Tendinous arch of the obturator fascia (iliococcygeus)', 'tendinous arch | arcus | obturator fascia', ['Tendinous arch of levator ani']),
      at('Ischial spine (iliococcygeus)', 'spin ischi', ['Hip bone']),
    ],
    [
      at('Perineal body', 'perineal body | perine'),
      at('Coccyx and anococcygeal body (ligament)', 'coccy | anococcygeal'),
      at('Puborectalis: sling around the anorectal junction (with the opposite side)', 'rect | anal | anorectal | sling'),
    ],
    [
      ac('Supports the pelvic viscera (forms most of the pelvic floor)', 'support | pelvic floor | viscera'),
      ac('Resists increases in intra-abdominal pressure', 'pressure'),
      ac('Maintains faecal continence (puborectalis, anorectal angle)', 'contin | anorectal | angle'),
    ],
    [
      nv('Nerve to levator ani (branches of S4)', 'levator ani | s4 | sacral'),
      nv('Inferior anal (rectal) nerve and coccygeal plexus', 'pudendal | inferior anal | inferior rectal | coccygeal'),
    ],
  ),
  mu('Coccygeus (ischiococcygeus)', 'pelvis', ['Coccygeus'],
    [at('Ischial spine', 'spin ischi | sacrospin', ['Hip bone'])],
    [at('Inferior end of the sacrum and the coccyx', 'sacr | coccy', ['Sacrum'])],
    [ac('Supports the pelvic viscera (forms part of the pelvic floor)', 'support | pelvic floor | viscera'), ac('Flexes the coccyx', 'coccy | flex')],
    [nv('Branches of the anterior rami of S4–S5', `s4 | s5 | sacral | ${kAntRami}`)],
  ),
  mu('External anal sphincter', 'pelvis', ['External anal sphincter'],
    [at('Skin and fascia surrounding the anus; coccyx via the anococcygeal ligament', 'skin | fascia | coccy | anococcygeal | anus')],
    [at('Perineal body', 'perineal body | perine')],
    [ac('Constricts the anal canal (voluntary faecal continence)', 'constrict | clos | contin | squeez')],
    [nv('Inferior anal (rectal) nerve, branch of the pudendal nerve (S2–S4)', 'pudendal | inferior anal | inferior rectal')],
  ),
  mu('Superficial transverse perineal', 'pelvis', ['Superficial transverse perineal muscle'],
    [at('Internal surface of the ischial ramus and ischial tuberosity', 'ischi', ['Hip bone'])],
    [at('Perineal body', 'perineal body | perine')],
    [ac('Supports and fixes the perineal body (pelvic floor support)', 'support | fix | perineal body | stabili')],
    [nv('Perineal branch of the pudendal nerve (S2–S4)', 'pudendal | perineal')],
  ),
  mu('Bulbospongiosus', 'pelvis', ['Bulbospongiosus'],
    [at('Perineal body (and, in the male, the median raphe of the bulb of the penis)', 'perineal body | perine | raphe')],
    [at('Perineal membrane, corpus spongiosum and fascia of the penis / around the vestibular bulb to the corpora cavernosa of the clitoris', 'perineal membrane | spongios | bulb | clitori | penis | cavernos | fascia')],
    [
      ac('Compresses the bulb: empties the urethra after urination / ejaculation (male), constricts the vaginal orifice (female)', 'compress | empt | constrict | urethra | vagin'),
      ac('Assists erection of the penis / clitoris', 'erect'),
    ],
    [nv('Perineal branch of the pudendal nerve (S2–S4)', 'pudendal | perineal')],
  ),
  mu('Ischiocavernosus', 'pelvis', ['Ischiocavernosus'],
    [at('Inner surface of the ischial tuberosity and ischial ramus', 'ischi', ['Hip bone'])],
    [at('Crus of the penis / clitoris and the perineal membrane', 'crus | crura | clitori | penis | perineal membrane')],
    [ac('Maintains erection by compressing the crus and slowing its venous outflow', 'erect | compress | crus')],
    [nv('Perineal branch of the pudendal nerve (S2–S4)', 'pudendal | perineal')],
  ),
  mu('Deep transverse perineal', 'pelvis', ['Deep transverse perineal muscle'],
    [at('Internal surface of the ischial ramus', 'ischi', ['Hip bone'])],
    [at('Perineal body and the opposite muscle', 'perineal body | perine')],
    [ac('Fixes the perineal body and supports the pelvic floor', 'support | fix | perineal body | stabili | pelvic floor')],
    [nv('Perineal (deep) branches of the pudendal nerve (S2–S4)', 'pudendal | perineal | dorsal nerve')],
  ),
  mu('External urethral sphincter', 'pelvis', ['External urethral sphincter'],
    [at('Encircles the membranous (male) / middle (female) urethra; fibres from the ischiopubic ramus and perineal membrane', 'urethra | ischi | pub | perineal membrane | encircl', ['Hip bone'])],
    [at('Encircles the urethra (in the female, some fibres reach the vaginal wall)', 'urethra | encircl | vagin | ring')],
    [ac('Compresses the urethra: voluntary urinary continence', 'compress | constrict | contin | clos | urin')],
    [nv('Dorsal nerve of the penis / clitoris and perineal branches of the pudendal nerve (S2–S4)', 'pudendal | dorsal nerve | perineal')],
  ),
  mu('Compressor urethrae', 'pelvis', ['Compressor urethrae'],
    [at('Ischiopubic rami', 'ischi | pub', ['Hip bone'])],
    [at('Joins the opposite muscle in front of the urethra', 'urethra | opposite | anterior')],
    [ac('Compresses the urethra (urinary continence)', 'compress | constrict | contin | urin')],
    [nv('Perineal branches of the pudendal nerve (S2–S4)', 'pudendal | perineal | dorsal nerve')],
  ),
  mu('Sphincter urethrovaginalis', 'pelvis', ['Sphincter urethrovaginalis'],
    [at('Perineal body', 'perineal body | perine')],
    [at('Passes beside the vagina and urethra to join the opposite muscle in front of the urethra', 'urethra | vagin | opposite')],
    [ac('Compresses the urethra and the vagina', 'compress | constrict | urethra | vagin')],
    [nv('Perineal branches of the pudendal nerve (S2–S4)', 'pudendal | perineal | dorsal nerve')],
  ),
  mu('Papillary muscles', 'thorax', ['Anterior papillary muscle of ventricle', 'Posterior papillary muscle of ventricle', 'Septal papillary muscle of ventricle', 'Lateral papillary muscle of ventricle', 'Anterolateral head of lateral papillary muscle of ventricle'],
    [at('Inner wall of the ventricles (trabeculated myocardium)', 'ventric | myocard | wall | trabecul')],
    [at('Chordae tendineae, which hold the cusps of the tricuspid and mitral valves', 'chord | cusp | valv | tricusp | mitral')],
    [ac('Tense the chordae tendineae in systole, stopping the valve cusps from everting into the atria', 'tens | chord | prolap | evert | valv | prevent')],
    [nv('No motor nerve: cardiac muscle, driven by the conducting system (autonomic nerves only modulate it)', 'none | no nerve | cardiac | conduct | autonom | intrinsic')],
  ),
  mu('Temporoparietalis', 'head', ['Temporoparietalis'],
    [at('Epicranial aponeurosis (galea aponeurotica), lateral part', 'aponeuro | galea | epicran', ['Epicranial aponeurosis'])],
    [at('Cartilage of the auricle above the ear and the temporal fascia', 'auric | ear | temporal fascia | fascia')],
    [ac('Tenses the scalp; raises the ear', 'tens | scalp | ear | rais | elevat')],
    [nv('Temporal branches of the facial nerve (CN VII)', 'facial | vii | seventh | temporal branch')],
  ),
  mu('Aryepiglotticus', 'neck', ['Aryepiglotticus'],
    [at('Apex of the arytenoid cartilage (continuing the oblique arytenoid)', 'arytenoid', ['Arytenoid cartilage'])],
    [at('Lateral margin of the epiglottis, in the aryepiglottic fold', 'epiglott | aryepiglottic fold')],
    [ac('Closes the laryngeal inlet (draws the epiglottis down and the aryepiglottic folds together)', 'clos | inlet | aditus | sphinct | epiglott | swallow')],
    [nv('Recurrent (inferior) laryngeal nerve, from the vagus (CN X)', 'recurrent laryn | inferior laryn | vagus | x | tenth')],
  ),

  // =========================================================================
  // NECK — superficial and lateral
  // =========================================================================
  mu('Platysma', 'neck', ['Platysma'],
    [at('Subcutaneous tissue / fascia over the upper pectoral and deltoid regions', 'fascia | pectoral | deltoid | skin | subcutaneous | chest')],
    [
      at('Inferior border of the mandible', 'mandibl | jaw', ['Mandible']),
      at('Skin of the cheek and lower lip, angle of the mouth (modiolus)', 'mouth | lip | skin | cheek | modiol'),
    ],
    [
      ac('Draws the corners of the mouth inferiorly and depresses the mandible', 'depress | mouth | lip | down | mandibl'),
      ac('Tenses the skin of the neck (grimace)', 'tens | skin | neck | grimac'),
    ],
    [nv('Cervical branch of the facial nerve (CN VII)', kFacial)],
  ),
  mu('Sternocleidomastoid', 'neck', ['Sternocleidomastoid'],
    [
      at('Sternal head: anterior surface of the manubrium', 'manubri | stern', ['Manubrium']),
      at('Clavicular head: superior surface of the medial third of the clavicle', 'clavic', ['Clavicle']),
    ],
    [
      at('Lateral surface of the mastoid process of the temporal bone', 'mastoid', ['Temporal bone']),
      at('Lateral half of the superior nuchal line of the occipital bone', 'nuchal | occipit', ['Occipital bone']),
    ],
    [
      ac('Unilateral: rotation of the face to the opposite side', 'rotat opposite | rotat contralateral | turn opposite | turn contralateral | face opposite'),
      ac('Unilateral: lateral flexion of the neck to the same side', 'lateral flex | tilt | side bend'),
      ac('Bilateral: flexion of the neck / protraction of the head', 'neck flex | flex neck | flex head | head flex | protract | bilateral'),
      ac('Elevates the sternum in forced inspiration (accessory muscle)', 'inspir | stern | breath | elevat'),
    ],
    [nv('Spinal accessory nerve (CN XI), with proprioceptive fibres from C2–C3', 'accessory | cn xi | cranial xi')],
  ),
  mu('Scalenus anterior', 'neck', ['Scalenus anterior'],
    [at('Anterior tubercles of the transverse processes of C3–C6', 'transverse | cervical', C(3, 6))],
    [at('Scalene tubercle of the first rib', 'first rib | 1st rib | rib | scalene tubercle', ['First rib'])],
    [
      ac('Elevates the first rib (accessory inspiration)', 'elevat | rib | inspir'),
      ac('Lateral flexion of the neck (unilateral)', 'lateral flex | side bend | lateral bend'),
      ac('Flexion of the neck (bilateral)', 'neck flex | flex neck | flex'),
    ],
    [nv('Anterior rami of cervical spinal nerves (C4–C6)', `${kAntRami} | cervical plexus | cervical spinal !posterior !dorsal`)],
  ),
  mu('Scalenus medius', 'neck', ['Scalenus medius'],
    [at('Posterior tubercles of the transverse processes of C2–C7', 'transverse | cervical', C(2, 7))],
    [at('Superior surface of the first rib, posterior to the groove for the subclavian artery', 'first rib | 1st rib | rib', ['First rib'])],
    [
      ac('Elevates the first rib (accessory inspiration)', 'elevat | rib | inspir'),
      ac('Lateral flexion of the neck (unilateral)', 'lateral flex | side bend | lateral bend'),
    ],
    [nv('Anterior rami of cervical spinal nerves (C3–C8)', `${kAntRami} | cervical plexus | brachial plexus | cervical spinal !posterior !dorsal`)],
  ),
  mu('Scalenus posterior', 'neck', ['Scalenus posterior'],
    [at('Posterior tubercles of the transverse processes of C4–C6', 'transverse | cervical', C(4, 6))],
    [at('External border of the second rib', 'second rib | 2nd rib | rib', ['Second rib'])],
    [
      ac('Elevates the second rib (accessory inspiration)', 'elevat | rib | inspir'),
      ac('Lateral flexion of the neck (unilateral)', 'lateral flex | side bend | lateral bend'),
    ],
    [nv('Anterior rami of cervical spinal nerves (C6–C8)', `${kAntRami} | cervical plexus | brachial plexus | cervical spinal !posterior !dorsal`)],
  ),

  // =========================================================================
  // NECK — suprahyoid
  // =========================================================================
  mu('Digastric', 'neck', ['Digastric'],
    [
      at('Anterior belly: digastric fossa of the mandible', 'digastric fossa | mandibl', ['Mandible']),
      at('Posterior belly: mastoid notch of the temporal bone', 'mastoid', ['Temporal bone']),
    ],
    [at('Intermediate tendon, slung to the body and greater horn of the hyoid bone', 'hyoid | intermediate tendon', ['Hyoid bone', 'Intermediate tendon'])],
    [
      ac('Depresses the mandible (opens the mouth) against resistance', 'depress | open'),
      ac('Elevates and steadies the hyoid bone (swallowing, speaking)', 'hyoid | elevat | swallow'),
    ],
    [
      nv('Anterior belly: nerve to mylohyoid, from the inferior alveolar nerve (CN V3)', `mylohyoid | inferior alveolar | ${kV3}`),
      nv('Posterior belly: facial nerve (CN VII)', kFacial),
    ],
  ),
  mu('Stylohyoid', 'neck', ['Stylohyoid'],
    [at('Styloid process of the temporal bone', 'styloid', ['Temporal bone'])],
    [at('Body of the hyoid bone', 'hyoid', ['Hyoid bone'])],
    [ac('Elevates and retracts the hyoid bone (elongates the floor of the mouth)', 'elevat | retract | hyoid')],
    [nv('Stylohyoid branch of the facial nerve (CN VII)', kFacial)],
  ),
  mu('Mylohyoid', 'neck', ['Mylohyoid'],
    [at('Mylohyoid line of the mandible', 'mylohyoid line | mandibl', ['Mandible'])],
    [at('Mylohyoid raphe and body of the hyoid bone', 'raphe | hyoid', ['Hyoid bone'])],
    [
      ac('Elevates the hyoid bone, floor of the mouth and tongue (swallowing, speaking)', 'elevat | floor | hyoid | tongue | swallow'),
      ac('Depresses the mandible (when the hyoid is fixed)', 'depress | open'),
    ],
    [nv('Nerve to mylohyoid, from the inferior alveolar nerve (CN V3)', `mylohyoid | inferior alveolar | ${kV3}`)],
  ),
  mu('Geniohyoid', 'neck', ['Geniohyoid'],
    [at('Inferior mental spine (genial tubercle) of the mandible', 'mental spine | genial | mandibl', ['Mandible'])],
    [at('Body of the hyoid bone', 'hyoid', ['Hyoid bone'])],
    [
      ac('Pulls the hyoid bone anterosuperiorly (shortens the floor of the mouth)', 'hyoid | elevat | anterior | forward'),
      ac('Depresses the mandible (when the hyoid is fixed)', 'depress | open'),
    ],
    [nv('C1 fibres carried by the hypoglossal nerve (CN XII)', 'hypoglossal | cn xii | cranial xii | c1 !ansa')],
  ),

  // =========================================================================
  // NECK — infrahyoid
  // =========================================================================
  mu('Sternohyoid', 'neck', ['Sternohyoid'],
    [at('Manubrium of the sternum and medial end of the clavicle', 'manubri | stern | clavic', ['Manubrium', 'Clavicle'])],
    [at('Body of the hyoid bone', 'hyoid', ['Hyoid bone'])],
    [ac('Depresses the hyoid bone after swallowing', 'depress')],
    [nv('Ansa cervicalis (C1–C3)', kAnsa)],
  ),
  mu('Omohyoid', 'neck', ['Omohyoid'],
    [at('Inferior belly: superior border of the scapula near the suprascapular notch', 'scapul | suprascapular', ['Scapula'])],
    [at('Superior belly: inferior border of the hyoid bone', 'hyoid', ['Hyoid bone'])],
    [ac('Depresses, retracts and steadies the hyoid bone', 'depress | retract | stead')],
    [nv('Ansa cervicalis (C1–C3)', kAnsa)],
  ),
  mu('Sternothyroid', 'neck', ['Sternothyroid'],
    [at('Posterior surface of the manubrium of the sternum', 'manubri | stern', ['Manubrium'])],
    [at('Oblique line of the thyroid cartilage', 'thyroid', ['Thyroid cartilage'])],
    [ac('Depresses the hyoid bone and larynx', 'depress | larynx')],
    [nv('Ansa cervicalis (C2–C3)', kAnsa)],
  ),
  mu('Thyrohyoid', 'neck', ['Thyrohyoid'],
    [at('Oblique line of the thyroid cartilage', 'thyroid', ['Thyroid cartilage'])],
    [at('Inferior border of the body and greater horn of the hyoid bone', 'hyoid', ['Hyoid bone'])],
    [
      ac('Depresses the hyoid bone', 'depress'),
      ac('Elevates the larynx (when the hyoid is fixed)', 'elevat | larynx'),
    ],
    [nv('C1 fibres carried by the hypoglossal nerve (CN XII)', 'hypoglossal | cn xii | cranial xii | c1 !ansa')],
  ),

  // =========================================================================
  // NECK — prevertebral
  // =========================================================================
  mu('Longus colli', 'neck',
    ['Superior oblique part of longus colli', 'Vertical intermediate part of longus colli', 'Inferior oblique part of longus colli'],
    [at('Bodies of C5–T3 and transverse processes of C3–C5', 'bod | vertebra | transverse', [...C(3, 7), ...T(1, 3)])],
    [at('Anterior tubercle of the atlas, bodies of C2–C4 and transverse processes of C5–C6', 'atlas | tubercle | bod | vertebra | transverse', C(1, 6))],
    [
      ac('Flexion of the neck', 'neck flex | flex'),
      ac('Rotation and lateral flexion of the neck (unilateral)', 'rotat | lateral flex'),
    ],
    [nv('Anterior rami of cervical spinal nerves (C2–C6)', `${kAntRami} | cervical plexus | cervical spinal !posterior !dorsal`)],
  ),
  mu('Longus capitis', 'neck', ['Longus capitis'],
    [at('Anterior tubercles of the transverse processes of C3–C6', 'transverse | cervical', C(3, 6))],
    [at('Basilar part of the occipital bone', 'occipit | basilar | basi', ['Occipital bone'])],
    [ac('Flexion of the head (and neck)', 'flex'), ac('Rotation of the head (unilateral)', 'rotat')],
    [nv('Anterior rami of cervical spinal nerves (C1–C3)', `${kAntRami} | cervical plexus | cervical spinal !posterior !dorsal`)],
  ),
  mu('Rectus capitis anterior', 'neck', ['Rectus capitis anterior'],
    [at('Anterior surface of the lateral mass of the atlas (C1)', 'atlas | c1 | lateral mass', ['Atlas'])],
    [at('Base of the skull, anterior to the occipital condyle', 'occipit | condyl | skull', ['Occipital bone'])],
    [ac('Flexion of the head at the atlanto-occipital joint', 'flex'), ac('Stabilises the atlanto-occipital joint', 'stabili')],
    [nv('Anterior rami of C1–C2', `${kAntRami} | c1 !ansa | cervical plexus`)],
  ),
  mu('Rectus capitis lateralis', 'neck', ['Rectus capitis lateralis'],
    [at('Transverse process of the atlas (C1)', 'atlas | c1 | transverse', ['Atlas'])],
    [at('Jugular process of the occipital bone', 'jugular | occipit', ['Occipital bone'])],
    [ac('Lateral flexion of the head to the same side', 'lateral flex | side bend | tilt'), ac('Stabilises the atlanto-occipital joint', 'stabili')],
    [nv('Anterior rami of C1–C2', `${kAntRami} | c1 !ansa | cervical plexus`)],
  ),

  // =========================================================================
  // NECK — pharynx and larynx
  // =========================================================================
  mu('Superior pharyngeal constrictor', 'neck', ['Superior pharyngeal constrictor'],
    [
      at('Pterygoid hamulus (medial pterygoid plate)', 'hamulus | pterygoid', ['Sphenoid bone']),
      at('Pterygomandibular raphe and posterior end of the mylohyoid line of the mandible', 'pterygomandibular | raphe | mandibl | mylohyoid', ['Pterygomandibular raphe', 'Mandible']),
    ],
    [at('Pharyngeal raphe and pharyngeal tubercle of the occipital bone', 'raphe | pharyngeal tubercle | occipit', ['Pharyngeal raphe', 'Occipital bone'])],
    [ac('Constricts the wall of the pharynx during swallowing', 'constrict | swallow | degluti | propel')],
    [nv('Pharyngeal plexus — pharyngeal branch of the vagus nerve (CN X)', kVagus)],
  ),
  mu('Middle pharyngeal constrictor', 'neck', ['Middle pharyngeal constrictor'],
    [at('Stylohyoid ligament and greater and lesser horns of the hyoid bone', 'hyoid | stylohyoid', ['Hyoid bone', 'Stylohyoid ligament'])],
    [at('Pharyngeal raphe', 'raphe', ['Pharyngeal raphe'])],
    [ac('Constricts the wall of the pharynx during swallowing', 'constrict | swallow | degluti | propel')],
    [nv('Pharyngeal plexus — pharyngeal branch of the vagus nerve (CN X)', kVagus)],
  ),
  mu('Inferior pharyngeal constrictor', 'neck', ['Inferior pharyngeal constrictor'],
    [
      at('Oblique line of the thyroid cartilage (thyropharyngeus)', 'thyroid', ['Thyroid cartilage']),
      at('Side of the cricoid cartilage (cricopharyngeus)', 'cricoid', ['Cricoid cartilage']),
    ],
    [at('Pharyngeal raphe (cricopharyngeal fibres encircle the pharyngo-oesophageal junction)', 'raphe | oesophag | esophag', ['Pharyngeal raphe'])],
    [
      ac('Constricts the wall of the pharynx during swallowing', 'constrict | swallow | degluti | propel'),
      ac('Cricopharyngeus acts as the upper oesophageal sphincter', 'sphincter | oesophag | esophag'),
    ],
    [nv('Pharyngeal plexus (CN X), plus external and recurrent laryngeal nerves', `${kVagus} | laryngeal`)],
  ),
  mu('Stylopharyngeus', 'neck', ['Stylopharyngeus'],
    [at('Medial side of the styloid process of the temporal bone', 'styloid', ['Temporal bone'])],
    [at('Posterior and superior borders of the thyroid cartilage, with palatopharyngeus', 'thyroid | pharyn', ['Thyroid cartilage'])],
    [ac('Elevates (and widens) the pharynx and larynx during swallowing and speaking', 'elevat | rais | widen | dilat | shorten')],
    [nv('Glossopharyngeal nerve (CN IX)', 'glossopharyngeal | cn ix | cranial ix')],
  ),
  mu('Cricothyroid', 'neck', ['Straight part of cricothyroid', 'Oblique part of cricothyroid'],
    [at('Anterolateral part of the cricoid cartilage', 'cricoid', ['Cricoid cartilage'])],
    [at('Inferior margin and inferior horn of the thyroid cartilage', 'thyroid', ['Thyroid cartilage'])],
    [ac('Stretches and tenses the vocal ligaments (raises pitch)', 'tens | stretch | lengthen | elongat | high pitch | rais pitch | increas pitch')],
    [nv('External branch of the superior laryngeal nerve (CN X)', 'external laryngeal | external branch')],
  ),
  mu('Posterior crico-arytenoid', 'neck', ['Posterior crico-arytenoid'],
    [at('Posterior surface of the lamina of the cricoid cartilage', 'cricoid', ['Cricoid cartilage'])],
    [at('Muscular process of the arytenoid cartilage', 'arytenoid | muscular process', ['Arytenoid cartilage'])],
    [ac('Abducts the vocal folds (opens the rima glottidis) — the only abductor', 'abduct | open | widen')],
    [nv('Recurrent (inferior) laryngeal nerve (CN X)', kRecLar)],
  ),
  mu('Lateral crico-arytenoid', 'neck', ['Lateral crico-arytenoid'],
    [at('Arch of the cricoid cartilage', 'cricoid', ['Cricoid cartilage'])],
    [at('Muscular process of the arytenoid cartilage', 'arytenoid | muscular process', ['Arytenoid cartilage'])],
    [ac('Adducts the vocal folds (closes the interligamentous part of the rima glottidis)', 'adduct | clos')],
    [nv('Recurrent (inferior) laryngeal nerve (CN X)', kRecLar)],
  ),
  mu('Arytenoid (transverse and oblique)', 'neck', ['Transverse arytenoid', 'Oblique arytenoid'],
    [at('One arytenoid cartilage', 'arytenoid', ['Arytenoid cartilage'])],
    [at('Opposite arytenoid cartilage (oblique fibres continue as aryepiglottic fold)', 'arytenoid | opposite', ['Arytenoid cartilage'])],
    [ac('Adducts the arytenoid cartilages (closes the intercartilaginous part of the rima glottidis)', 'adduct | clos')],
    [nv('Recurrent (inferior) laryngeal nerve (CN X)', kRecLar)],
  ),
  mu('Thyro-arytenoid', 'neck', ['Thyro-arytenoid'],
    [at('Posterior surface of the thyroid cartilage (near the midline)', 'thyroid', ['Thyroid cartilage'])],
    [at('Anterolateral surface of the arytenoid cartilage', 'arytenoid', ['Arytenoid cartilage'])],
    [ac('Relaxes (shortens) the vocal ligaments (lowers pitch)', 'relax | shorten | slacken | low pitch | decreas pitch | reduc pitch'), ac('Sphincteric closure of the laryngeal inlet', 'clos | sphincter')],
    [nv('Recurrent (inferior) laryngeal nerve (CN X)', kRecLar)],
  ),
  mu('Vocalis', 'neck', ['Vocalis'],
    [at('Angle between the laminae of the thyroid cartilage', 'thyroid', ['Thyroid cartilage'])],
    [at('Vocal ligament and vocal process of the arytenoid cartilage', 'vocal | arytenoid', ['Vocal ligament', 'Arytenoid cartilage'])],
    [ac('Fine adjustment of tension of the vocal ligament (relaxes posterior / tenses anterior parts)', 'tens | relax | adjust | pitch')],
    [nv('Recurrent (inferior) laryngeal nerve (CN X)', kRecLar)],
  ),

  // =========================================================================
  // HEAD — soft palate and tongue
  // =========================================================================
  mu('Tensor veli palatini', 'head', ['Tensor veli palatini'],
    [at('Scaphoid fossa of the medial pterygoid plate, spine of the sphenoid and cartilage of the auditory tube', 'scaphoid fossa | sphenoid | pterygoid | auditory tube | eustachian', ['Sphenoid bone'])],
    [at('Palatine aponeurosis (tendon hooks around the pterygoid hamulus)', 'palatine aponeuro | aponeuro | palate', ['Palatine bone'])],
    [ac('Tenses the soft palate', 'tens'), ac('Opens the auditory tube (during swallowing, yawning)', 'auditory tube | eustachian | pharyngotympanic | open')],
    [nv('Nerve to medial pterygoid (CN V3)', `medial pterygoid | ${kV3}`)],
  ),
  mu('Levator veli palatini', 'head', ['Levator veli palatini'],
    [at('Cartilage of the auditory tube and petrous part of the temporal bone', 'auditory tube | eustachian | petrous | temporal', ['Temporal bone'])],
    [at('Palatine aponeurosis', 'palatine aponeuro | aponeuro | palate')],
    [ac('Elevates the soft palate during swallowing and yawning (closes the nasopharynx)', 'elevat')],
    [nv('Pharyngeal branch of the vagus nerve via the pharyngeal plexus (CN X)', kVagus)],
  ),
  mu('Palatopharyngeus', 'head', ['Palatopharyngeus'],
    [at('Hard palate and palatine aponeurosis', 'palat | aponeuro', ['Palatine bone'])],
    [at('Lateral wall of the pharynx and posterior border of the thyroid cartilage', 'pharyn | thyroid', ['Thyroid cartilage'])],
    [ac('Tenses the soft palate and pulls the walls of the pharynx superiorly, anteriorly and medially during swallowing', 'elevat | tens | swallow | pharyn')],
    [nv('Pharyngeal branch of the vagus nerve via the pharyngeal plexus (CN X)', kVagus)],
  ),
  mu('Salpingopharyngeus', 'head', ['Salpingopharyngeus'],
    [at('Cartilaginous part of the auditory (pharyngotympanic) tube', 'auditory tube | eustachian | pharyngotympanic | tube')],
    [at('Blends with palatopharyngeus in the lateral pharyngeal wall', 'palatopharyngeus | pharyn')],
    [ac('Elevates the pharynx and larynx during swallowing; opens the auditory tube', 'elevat | swallow | auditory tube | open')],
    [nv('Pharyngeal branch of the vagus nerve via the pharyngeal plexus (CN X)', kVagus)],
  ),
  mu('Musculus uvulae', 'head', ['Uvular muscle'],
    [at('Posterior nasal spine and palatine aponeurosis', 'nasal spine | palatine | aponeuro', ['Palatine bone'])],
    [at('Mucosa of the uvula', 'uvula | mucos')],
    [ac('Shortens and elevates the uvula (helps close the nasopharynx)', 'shorten | elevat | retract')],
    [nv('Pharyngeal branch of the vagus nerve via the pharyngeal plexus (CN X)', kVagus)],
  ),
  mu('Genioglossus', 'head', ['Genioglossus'],
    [at('Superior mental spine (genial tubercle) of the mandible', 'mental spine | genial | mandibl', ['Mandible'])],
    [at('Dorsum of the tongue and body of the hyoid bone', 'tongue | hyoid', ['Hyoid bone'])],
    [ac('Protrudes the tongue (bilateral)', 'protru | stick out | protract'), ac('Depresses the centre of the tongue', 'depress')],
    [nv('Hypoglossal nerve (CN XII)', 'hypoglossal | cn xii | cranial xii')],
  ),
  mu('Hyoglossus', 'head', ['Hyoglossus'],
    [at('Body and greater horn of the hyoid bone', 'hyoid', ['Hyoid bone'])],
    [at('Side and inferior aspect of the tongue', 'tongue')],
    [ac('Depresses the tongue', 'depress'), ac('Retracts the tongue', 'retract | retrud')],
    [nv('Hypoglossal nerve (CN XII)', 'hypoglossal | cn xii | cranial xii')],
  ),

  // =========================================================================
  // HEAD — muscles of mastication
  // =========================================================================
  mu('Masseter', 'head', ['Superficial part of masseter', 'Deep part of masseter'],
    [at('Inferior border and medial surface of the zygomatic arch (maxillary process of zygomatic bone)', 'zygomat', ['Zygomatic bone', 'Maxilla', 'Temporal bone'])],
    [at('Angle and lateral surface of the ramus of the mandible', 'ramus | angle | mandibl', ['Mandible'])],
    [
      ac('Elevates the mandible (closes the jaw)', 'elevat | clos | bite | clench'),
      ac('Protrudes the mandible (superficial fibres)', 'protru | protract'),
    ],
    [nv('Masseteric nerve, branch of the mandibular nerve (CN V3)', `masseteric | ${kV3}`)],
  ),
  mu('Temporalis', 'head', ['Temporalis'],
    [at('Floor of the temporal fossa and deep surface of the temporal fascia', 'temporal', ['Temporal bone', 'Parietal bone', 'Frontal bone', 'Sphenoid bone'])],
    [at('Tip and medial surface of the coronoid process and anterior border of the ramus of the mandible', 'coronoid | ramus', ['Mandible'])],
    [
      ac('Elevates the mandible (closes the jaw)', 'elevat | clos | bite | clench'),
      ac('Retrudes the mandible (posterior fibres)', 'retract | retrud'),
    ],
    [nv('Deep temporal nerves, branches of the mandibular nerve (CN V3)', `deep temporal | ${kV3}`)],
  ),
  mu('Lateral pterygoid', 'head', ['Superior head of lateral pterygoid', 'Inferior head of lateral pterygoid'],
    [
      at('Superior head: infratemporal surface and crest of the greater wing of the sphenoid', 'greater wing | infratemporal | sphenoid', ['Sphenoid bone']),
      at('Inferior head: lateral surface of the lateral pterygoid plate', 'pterygoid plate | lateral pterygoid', ['Sphenoid bone']),
    ],
    [
      at('Neck of the mandible (pterygoid fovea)', 'neck | condyl | fovea', ['Mandible']),
      at('Articular disc and capsule of the temporomandibular joint', 'disc | disk | capsule | tmj | temporomandibular'),
    ],
    [
      ac('Protrudes the mandible (bilateral)', 'protru | protract'),
      ac('Depresses the mandible (opens the mouth, pulls the condyle forward)', 'depress | open'),
      ac('Side-to-side (grinding) movements of the mandible (unilateral)', 'side | grind | lateral'),
    ],
    [nv('Nerve to lateral pterygoid, from the mandibular nerve (CN V3)', `lateral pterygoid | ${kV3}`)],
  ),
  mu('Medial pterygoid', 'head', ['Medial pterygoid'],
    [
      at('Deep head: medial surface of the lateral pterygoid plate (and pyramidal process of the palatine bone)', 'lateral pterygoid | lateral plate | palatine | pyramidal', ['Sphenoid bone', 'Palatine bone']),
      at('Superficial head: tuberosity of the maxilla', 'maxill', ['Maxilla']),
    ],
    [at('Medial surface of the ramus of the mandible, inferior to the mandibular foramen (near the angle)', 'ramus | angle | mandibl', ['Mandible'])],
    [
      ac('Elevates the mandible (closes the jaw)', 'elevat | clos | bite | clench'),
      ac('Protrudes the mandible (with the lateral pterygoid)', 'protru | protract'),
      ac('Side-to-side (grinding) movements of the mandible (unilateral)', 'side | grind | lateral'),
    ],
    [nv('Nerve to medial pterygoid, from the mandibular nerve (CN V3)', `medial pterygoid | ${kV3}`)],
  ),

  // =========================================================================
  // HEAD — muscles of facial expression
  // =========================================================================
  mu('Frontalis (occipitofrontalis, frontal belly)', 'head', ['Frontalis'],
    [at('Epicranial aponeurosis (galea aponeurotica)', 'epicranial | galea | aponeuro', ['Epicranial aponeurosis'])],
    [at('Skin and subcutaneous tissue of the eyebrows and forehead', 'skin | eyebrow | brow | forehead')],
    [ac('Elevates the eyebrows and wrinkles the forehead', 'eyebrow | brow | forehead | wrinkl | elevat | rais'), ac('Draws the scalp forward', 'scalp | forward')],
    [nv('Temporal branch of the facial nerve (CN VII)', kFacial)],
  ),
  mu('Occipitalis (occipitofrontalis, occipital belly)', 'head', ['Occipitalis'],
    [at('Lateral two-thirds of the superior nuchal line (and mastoid part of the temporal bone)', 'nuchal | occipit | mastoid', ['Occipital bone', 'Temporal bone'])],
    [at('Epicranial aponeurosis (galea aponeurotica)', 'epicranial | galea | aponeuro', ['Epicranial aponeurosis'])],
    [ac('Retracts (draws back) the scalp', 'scalp | retract | back'), ac('Assists frontalis in elevating the eyebrows', 'eyebrow | brow | forehead')],
    [nv('Posterior auricular branch of the facial nerve (CN VII)', kFacial)],
  ),
  mu('Orbicularis oculi', 'head', ['Orbital part of orbicularis oculi', 'Palpebral part of orbicularis oculi'],
    [
      at('Medial orbital margin (frontal process of maxilla, nasal part of frontal bone)', 'orbit | frontal | maxill', ['Frontal bone', 'Maxilla']),
      at('Medial palpebral ligament and lacrimal bone (lacrimal part)', 'palpebral ligament | lacrimal | ligament', ['Lacrimal bone']),
    ],
    [at('Skin around the margin of the orbit; lateral palpebral raphe; tarsal plates', 'skin | raphe | eyelid | palpebral | tarsal | orbit')],
    [
      ac('Gently closes the eyelids — blinking (palpebral part)', 'blink | gentl | clos | shut'),
      ac('Tightly closes the eyelids — squinting (orbital part)', 'tight | squint | forceful | screw | wink'),
      ac('Aids drainage of tears (lacrimal part)', 'tear | lacrima | drain'),
    ],
    [nv('Temporal and zygomatic branches of the facial nerve (CN VII)', kFacial)],
  ),
  mu('Corrugator supercilii', 'head', ['Corrugator supercilii'],
    [at('Medial end of the superciliary arch of the frontal bone', 'superciliary | frontal | brow', ['Frontal bone'])],
    [at('Skin superior to the middle of the supraorbital margin and eyebrow', 'skin | eyebrow | brow')],
    [ac('Draws the eyebrows medially and inferiorly (frowning, vertical wrinkles)', 'frown | medial | together | wrinkl | down')],
    [nv('Temporal branch of the facial nerve (CN VII)', kFacial)],
  ),
  mu('Procerus', 'head', ['Procerus'],
    [at('Fascia over the nasal bone and upper lateral nasal cartilage', 'nasal | nose', ['Nasal bone'])],
    [at('Skin of the lower forehead between the eyebrows (glabella)', 'skin | forehead | glabella | eyebrow | brow')],
    [ac('Depresses the medial ends of the eyebrows; wrinkles the skin over the bridge of the nose', 'wrinkl | frown | depress | eyebrow | brow | nose')],
    [nv('Temporal and buccal branches of the facial nerve (CN VII)', kFacial)],
  ),
  mu('Nasalis', 'head', ['Nasalis'],
    [at('Maxilla, superior to the canine and incisor teeth', 'maxill', ['Maxilla'])],
    [at('Nasal cartilages (transverse part: aponeurosis over the bridge; alar part: alar cartilage)', 'nasal | nose | ala | cartilag | bridge', ['Major alar cartilage'])],
    [ac('Compresses the nostrils (transverse part) / dilates (flares) them (alar part)', 'nostril | nare | flar | compress | dilat')],
    [nv('Buccal branches of the facial nerve (CN VII)', kFacial)],
  ),
  mu('Depressor septi nasi', 'head', ['Depressor septi nasi'],
    [at('Maxilla, above the central incisor (incisive fossa)', 'maxill | incisive', ['Maxilla'])],
    [at('Mobile part of the nasal septum', 'septum | nasal | nose', ['Major alar cartilage'])],
    [ac('Draws the nasal septum inferiorly (widens the nostrils)', 'septum | depress | down | nostril')],
    [nv('Buccal branches of the facial nerve (CN VII)', kFacial)],
  ),
  mu('Levator labii superioris', 'head', ['Levator labii superioris'],
    [at('Infraorbital margin of the maxilla (and zygomatic bone)', 'infraorbital | maxill | zygomat', ['Maxilla', 'Zygomatic bone'])],
    [at('Skin of the upper lip', 'upper lip | lip | skin')],
    [ac('Elevates the upper lip', 'elevat | upper lip | rais')],
    [nv('Buccal branches of the facial nerve (CN VII)', kFacial)],
  ),
  mu('Levator labii superioris alaeque nasi', 'head', ['Levator nasolabialis'],
    [at('Frontal process of the maxilla', 'frontal process | maxill', ['Maxilla'])],
    [at('Alar cartilage of the nose and skin of the upper lip', 'ala | nose | nostril | lip', ['Major alar cartilage'])],
    [ac('Elevates the upper lip', 'elevat | upper lip | rais'), ac('Dilates (flares) the nostril', 'nostril | nare | flar | dilat')],
    [nv('Buccal branches of the facial nerve (CN VII)', kFacial)],
  ),
  mu('Zygomaticus major', 'head', ['Zygomaticus major'],
    [at('Lateral surface of the zygomatic bone', 'zygomat', ['Zygomatic bone'])],
    [ANGLE_MOUTH],
    [ac('Draws the angle of the mouth superolaterally (smiling)', 'smil | laugh | upward | elevat | lateral')],
    [nv('Zygomatic and buccal branches of the facial nerve (CN VII)', kFacial)],
  ),
  mu('Zygomaticus minor', 'head', ['Zygomaticus minor'],
    [at('Anterior surface of the zygomatic bone', 'zygomat', ['Zygomatic bone'])],
    [at('Skin of the upper lip (lateral part)', 'upper lip | lip | skin')],
    [ac('Elevates the upper lip (deepens the nasolabial furrow)', 'elevat | upper lip | rais | nasolabial')],
    [nv('Zygomatic and buccal branches of the facial nerve (CN VII)', kFacial)],
  ),
  mu('Levator anguli oris', 'head', ['Levator anguli oris'],
    [at('Canine fossa of the maxilla, inferior to the infraorbital foramen', 'canine | maxill | infraorbital', ['Maxilla'])],
    [ANGLE_MOUTH],
    [ac('Elevates the angle of the mouth', 'elevat | rais | angle | corner | smil')],
    [nv('Buccal branches of the facial nerve (CN VII)', kFacial)],
  ),
  mu('Risorius', 'head', ['Risorius'],
    [at('Parotid and masseteric fascia', 'fascia | parotid | masseter')],
    [ANGLE_MOUTH],
    [ac('Draws the angle of the mouth laterally (grinning)', 'lateral | grin | smil | retract')],
    [nv('Buccal branches of the facial nerve (CN VII)', kFacial)],
  ),
  mu('Depressor anguli oris', 'head', ['Depressor anguli oris'],
    [at('Oblique line of the mandible', 'mandibl | oblique line', ['Mandible'])],
    [ANGLE_MOUTH],
    [ac('Depresses the angle of the mouth (frowning, sadness)', 'depress | frown | down | sad')],
    [nv('Marginal mandibular branch of the facial nerve (CN VII)', kFacial)],
  ),
  mu('Depressor labii inferioris', 'head', ['Depressor labii inferioris'],
    [at('Oblique line of the mandible (with platysma)', 'mandibl | oblique line | platysma', ['Mandible'])],
    [at('Skin and mucosa of the lower lip', 'lower lip | lip | skin')],
    [ac('Depresses the lower lip (and draws it laterally)', 'depress | lower lip | down')],
    [nv('Marginal mandibular branch of the facial nerve (CN VII)', kFacial)],
  ),
  mu('Orbicularis oris', 'head', ['Orbicularis oris'],
    [at('Maxilla and mandible near the midline, modiolus, and deep surface of the skin', 'maxill | mandibl | modiol | angle | skin', ['Maxilla', 'Mandible'])],
    [at('Mucous membrane of the lips', 'lip | mucous | mucos | skin')],
    [
      ac('Closes the lips (oral sphincter)', 'clos | sphincter | lip'),
      ac('Protrudes (purses) the lips — kissing, whistling', 'protru | pucker | purs | kiss | whistl'),
    ],
    [nv('Buccal and marginal mandibular branches of the facial nerve (CN VII)', kFacial)],
  ),
  mu('Buccinator', 'head', ['Buccinator'],
    [
      at('Alveolar processes of the maxilla and mandible, opposite the molar teeth', 'alveolar | maxill | mandibl | molar', ['Maxilla', 'Mandible']),
      at('Pterygomandibular raphe', 'pterygomandibular | raphe', ['Pterygomandibular raphe']),
    ],
    [at('Angle of the mouth (modiolus), blending with orbicularis oris', 'angle | mouth | modiol | orbicularis | lip')],
    [
      ac('Presses the cheek against the molar teeth (keeps food between the teeth when chewing)', 'cheek | food | chew | mastica | teeth'),
      ac('Expels air from the oral cavity (blowing, whistling)', 'blow | whistl | air | trumpet | expel'),
    ],
    [nv('Buccal branches of the facial nerve (CN VII)', kFacial)],
  ),

  // =========================================================================
  // HEAD — extra-ocular muscles
  // =========================================================================
  mu('Levator palpebrae superioris', 'head', ['Levator palpebrae superioris'],
    [at('Lesser wing of the sphenoid, superior and anterior to the optic canal', 'lesser wing | sphenoid | optic', ['Sphenoid bone'])],
    [at('Superior tarsal plate and skin of the upper eyelid', 'tarsal | eyelid | lid | skin', ['Tendon of levator palpebrae superioris'])],
    [ac('Elevates the upper eyelid (opens the eye)', 'elevat | rais | eyelid | lid | open')],
    [nv('Oculomotor nerve (CN III); superior tarsal part by sympathetic fibres', kOculomotor)],
  ),
  mu('Superior rectus', 'head', ['Superior rectus'],
    [CTR_ORIG],
    [SCLERA('superior aspect')],
    [
      ac('Elevation of the eye', 'elevat | upward'),
      ac('Adduction of the eye', 'adduct'),
      ac('Intorsion (medial rotation) of the eye', 'intor | medial rotat | internal rotat | inward rotat'),
    ],
    [nv('Oculomotor nerve (CN III), superior division', kOculomotor)],
  ),
  mu('Inferior rectus', 'head', ['Inferior rectus'],
    [CTR_ORIG],
    [SCLERA('inferior aspect')],
    [
      ac('Depression of the eye', 'depress | downward'),
      ac('Adduction of the eye', 'adduct'),
      ac('Extorsion (lateral rotation) of the eye', 'extor | lateral rotat | external rotat | outward rotat'),
    ],
    [nv('Oculomotor nerve (CN III), inferior division', kOculomotor)],
  ),
  mu('Medial rectus', 'head', ['Medial rectus'],
    [CTR_ORIG],
    [SCLERA('medial aspect')],
    [ac('Adduction of the eye', 'adduct')],
    [nv('Oculomotor nerve (CN III), inferior division', kOculomotor)],
  ),
  mu('Lateral rectus', 'head', ['Lateral rectus'],
    [CTR_ORIG],
    [SCLERA('lateral aspect')],
    [ac('Abduction of the eye', 'abduct')],
    [nv('Abducens nerve (CN VI)', 'abducen | cn vi | cranial vi | sixth cranial')],
  ),
  mu('Superior oblique', 'head', ['Superior oblique'],
    [at('Body of the sphenoid, superomedial to the optic canal', 'sphenoid | body', ['Sphenoid bone'])],
    [at('Tendon passes through the trochlea and inserts on the sclera, superolateral posterior quadrant (deep to superior rectus)', 'sclera | trochlea | eyeball | globe', ['Trochlea of superior oblique'])],
    [
      ac('Depression of the eye (especially when adducted)', 'depress | downward'),
      ac('Abduction of the eye', 'abduct'),
      ac('Intorsion (medial rotation) of the eye', 'intor | medial rotat | internal rotat | inward rotat'),
    ],
    [nv('Trochlear nerve (CN IV)', 'trochlear | cn iv | cranial iv | fourth cranial')],
  ),
  mu('Inferior oblique', 'head', ['Inferior oblique'],
    [at('Anterior part of the floor of the orbit (orbital surface of the maxilla, lateral to the nasolacrimal canal)', 'maxill | floor | orbit', ['Maxilla'])],
    [SCLERA('inferolateral posterior quadrant (deep to lateral rectus)')],
    [
      ac('Elevation of the eye (especially when adducted)', 'elevat | upward'),
      ac('Abduction of the eye', 'abduct'),
      ac('Extorsion (lateral rotation) of the eye', 'extor | lateral rotat | external rotat | outward rotat'),
    ],
    [nv('Oculomotor nerve (CN III), inferior division', kOculomotor)],
  ),
];
