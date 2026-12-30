/**
 * Muscle and bone groups for the "Groups" game: select every member on the model.
 * Members are the model's group names (structure names without left / right); `optional`
 * members are accepted when selected but not required (e.g. plantaris in the triceps surae).
 */
export interface StructureGroup {
  name: string;
  sys: 'muscular' | 'skeletal' | 'arterial' | 'venous';
  region: 'head' | 'trunk' | 'upper-limb' | 'lower-limb';
  /** group names; 'a|b': either name (the models do not always agree) */
  members: string[];
  optional?: string[];
  note?: string;
  /** camera direction (from the group towards the eye), when the automatic one is poor */
  view?: [number, number, number];
  /** only this side makes sense (the aortic arch's branches are the left ones) */
  side?: 'left' | 'right';
}

export const GROUPS: StructureGroup[] = [
  // lower limb
  { name: 'Quadriceps femoris', sys: 'muscular', region: 'lower-limb', members: ['Rectus femoris', 'Vastus lateralis', 'Vastus medialis', 'Vastus intermedius'], note: 'Knee extensors, all supplied by the femoral nerve.' },
  { name: 'Hamstrings', sys: 'muscular', region: 'lower-limb', members: ['Long head of biceps femoris', 'Semitendinosus', 'Semimembranosus'], optional: ['Short head of biceps femoris', 'Adductor magnus'], note: 'From the ischial tuberosity: extend the hip, flex the knee. The short head of biceps femoris (from the femur) is not a true hamstring.' },
  { name: 'Adductors of the thigh', sys: 'muscular', region: 'lower-limb', members: ['Adductor longus', 'Adductor brevis', 'Adductor magnus', 'Gracilis', 'Pectineus'], optional: ['Adductor minimus', 'Obturator externus'], note: 'Medial compartment, mostly obturator nerve.' },
  { name: 'Gluteal muscles', sys: 'muscular', region: 'lower-limb', members: ['Gluteus maximus', 'Gluteus medius', 'Gluteus minimus'], optional: ['Tensor fasciae latae'] },
  { name: 'Deep lateral rotators of the hip', sys: 'muscular', region: 'lower-limb', members: ['Piriformis', 'Gemellus superior', 'Obturator internus', 'Gemellus inferior', 'Quadratus femoris'], optional: ['Obturator externus'], note: 'Under gluteus maximus: peel it away (Alt+click).' },
  { name: 'Hip flexors', sys: 'muscular', region: 'lower-limb', members: ['Psoas major', 'Iliacus', 'Rectus femoris', 'Sartorius'], optional: ['Tensor fasciae latae', 'Pectineus', 'Adductor longus', 'Adductor brevis', 'Gracilis'] },
  { name: 'Triceps surae', sys: 'muscular', region: 'lower-limb', members: ['Lateral head of gastrocnemius', 'Medial head of gastrocnemius', 'Soleus'], optional: ['Plantaris'], note: 'The calf: plantarflexion through the calcaneal tendon.' },
  { name: 'Anterior compartment of the leg', sys: 'muscular', region: 'lower-limb', members: ['Tibialis anterior', 'Extensor digitorum longus', 'Extensor hallucis longus'], optional: ['Fibularis tertius'], note: 'Dorsiflexors, deep fibular nerve.' },
  { name: 'Lateral compartment of the leg', sys: 'muscular', region: 'lower-limb', members: ['Fibularis longus', 'Fibularis brevis'], note: 'Evertors, superficial fibular nerve.' },
  { name: 'Deep posterior compartment of the leg', sys: 'muscular', region: 'lower-limb', members: ['Tibialis posterior', 'Flexor digitorum longus', 'Flexor hallucis longus'], optional: ['Popliteus'], note: '"Tom, Dick and Harry" behind the medial malleolus.' },
  { name: 'Tarsal bones', sys: 'skeletal', region: 'lower-limb', members: ['Talus', 'Calcaneus', 'Navicular bone of foot', 'Cuboid bone', 'Medial cuneiform bone', 'Intermediate cuneiform bone', 'Lateral cuneiform bone'] },
  // upper limb
  { name: 'Rotator cuff', sys: 'muscular', region: 'upper-limb', members: ['Supraspinatus', 'Infraspinatus muscle', 'Teres minor', 'Subscapularis'], note: 'SITS: they hold the humeral head in the glenoid.' },
  { name: 'Elbow flexors', sys: 'muscular', region: 'upper-limb', members: ['Long head of biceps brachii', 'Short head of biceps brachii', 'Brachialis', 'Brachioradialis'], optional: ['Humeral head of pronator teres', 'Ulnar head of pronator teres'] },
  { name: 'Triceps brachii', sys: 'muscular', region: 'upper-limb', members: ['Long head of triceps brachii', 'Lateral head of triceps brachii', 'Medial head of triceps brachii'], optional: ['Anconeus'] },
  { name: 'Superficial forearm flexors', sys: 'muscular', region: 'upper-limb', members: ['Humeral head of pronator teres', 'Flexor carpi radialis', 'Palmaris longus', 'Flexor digitorum superficialis', 'Humeral head of flexor carpi ulnaris'], optional: ['Ulnar head of pronator teres', 'Ulnar head of flexor carpi ulnaris'], note: 'From the medial epicondyle (common flexor origin).' },
  { name: 'Forearm extensors from the lateral epicondyle', sys: 'muscular', region: 'upper-limb', members: ['Extensor carpi radialis brevis', 'Extensor digitorum', 'Extensor digiti minimi', 'Extensor carpi ulnaris'], optional: ['Extensor carpi radialis longus', 'Brachioradialis', 'Anconeus', 'Supinator'], note: 'Common extensor origin.' },
  { name: 'Thenar muscles', sys: 'muscular', region: 'upper-limb', members: ['Abductor pollicis brevis', 'Superficial head of flexor pollicis brevis|Flexor pollicis brevis', 'Opponens pollicis'], optional: ['Flexor pollicis brevis', 'Oblique head of adductor pollicis', 'Transverse head of adductor pollicis'] },
  { name: 'Hypothenar muscles', sys: 'muscular', region: 'upper-limb', members: ['Abductor digiti minimi of hand', 'Flexor digiti minimi brevis of hand', 'Opponens digiti minimi of hand'] },
  { name: 'Carpal bones', sys: 'skeletal', region: 'upper-limb', members: ['Scaphoid', 'Lunate', 'Triquetral', 'Pisiform', 'Trapezium', 'Trapezoid', 'Capitate', 'Hamate'], note: '"Some lovers try positions that they can\'t handle".' },
  // trunk
  { name: 'Anterolateral abdominal wall', sys: 'muscular', region: 'trunk', members: ['Rectus abdominis', 'External oblique', 'Internal oblique', 'Transversus abdominis'], optional: ['Pyramidalis'] },
  { name: 'Erector spinae', sys: 'muscular', region: 'trunk', members: ['Iliocostalis lumborum', 'Iliocostalis thoracis', 'Longissimus thoracis', 'Spinalis thoracis'], optional: ['Iliocostalis cervicis', 'Longissimus cervicis', 'Longissimus capitis', 'Spinalis'], note: 'Iliocostalis, longissimus, spinalis: lateral to medial ("I love spaghetti").' },
  { name: 'Levator ani', sys: 'muscular', region: 'trunk', members: ['Iliococcygeus', 'Pubococcygeus', 'Puborectalis'], optional: ['Coccygeus'], view: [0.25, -1, 0.35], note: 'The pelvic floor, seen from below.' },
  { name: 'Lumbar vertebrae', sys: 'skeletal', region: 'trunk', members: ['First lumbar vertebra', 'Second lumbar vertebra', 'Third lumbar vertebra', 'Fourth lumbar vertebra', 'Fifth lumbar vertebra'] },
  { name: 'True ribs', sys: 'skeletal', region: 'trunk', members: ['First rib', 'Second rib', 'Third rib', 'Fourth rib', 'Fifth rib', 'Sixth rib', 'Seventh rib'], note: 'Ribs 1–7 reach the sternum through their own costal cartilage.' },
  // head and neck
  { name: 'Muscles of mastication', sys: 'muscular', region: 'head', members: ['Temporalis', 'Superficial part of masseter', 'Deep part of masseter', 'Medial pterygoid', 'Inferior head of lateral pterygoid', 'Superior head of lateral pterygoid'], note: 'All supplied by the mandibular nerve (V3).' },
  { name: 'Scalene muscles', sys: 'muscular', region: 'head', members: ['Scalenus anterior', 'Scalenus medius', 'Scalenus posterior'] },
  { name: 'Infrahyoid muscles', sys: 'muscular', region: 'head', members: ['Sternohyoid', 'Sternothyroid', 'Thyrohyoid', 'Omohyoid'], note: 'The "strap muscles".' },
  { name: 'Suprahyoid muscles', sys: 'muscular', region: 'head', members: ['Digastric', 'Stylohyoid', 'Mylohyoid', 'Geniohyoid'] },
  { name: 'Extra-ocular muscles', sys: 'muscular', region: 'head', members: ['Superior rectus', 'Inferior rectus', 'Medial rectus', 'Lateral rectus', 'Superior oblique', 'Inferior oblique'], optional: ['Levator palpebrae superioris'], note: 'LR6 SO4, the rest III.' },
  { name: 'Suboccipital muscles', sys: 'muscular', region: 'head', members: ['Rectus capitis posterior major', 'Rectus capitis posterior minor', 'Obliquus capitis superior', 'Obliquus capitis inferior'] },
  { name: 'Cranial bones', sys: 'skeletal', region: 'head', members: ['Frontal bone', 'Parietal bone', 'Temporal bone', 'Occipital bone', 'Sphenoid bone', 'Ethmoid'] },
  // arteries
  { name: 'Branches of the aortic arch', sys: 'arterial', region: 'trunk', side: 'left', members: ['Brachiocephalic artery', 'Common carotid artery', 'Subclavian artery'], note: 'On the right, the common carotid and subclavian arise from the brachiocephalic trunk.' },
  { name: 'Branches of the subclavian artery', sys: 'arterial', region: 'trunk', members: ['Vertebral artery', 'Thyrocervical trunk', 'Internal thoracic artery', 'Costocervical trunk'], optional: ['Dorsal scapular artery', 'Inferior thyroid artery', 'Suprascapular artery', 'Transverse cervical artery', 'Superficial cervical artery', 'Superior intercostal artery', 'Deep cervical artery', 'Superior epigastric artery', 'Musculophrenic artery'], note: '"VITamin C & D": vertebral, internal thoracic, thyrocervical, costocervical, dorsal scapular.' },
  { name: 'Branches of the external carotid artery', sys: 'arterial', region: 'head', members: ['Ascending pharyngeal artery', 'Facial artery', 'Occipital artery', 'Maxillary artery', 'Superficial temporal artery'], optional: ['Superior thyroid artery', 'Lingual artery', 'Posterior auricular artery', 'External carotid artery', 'Submental artery', 'Inferior labial artery', 'Superior labial artery', 'Angular artery', 'Transverse facial artery', 'Frontal branch of superficial temporal artery', 'Middle meningeal artery', 'Accessory branch of middle meningeal artery', 'Inferior alveolar artery', 'Mental branch of inferior alveolar artery', 'Mylohyoid branch of inferior alveolar artery', 'Anterior deep temporal artery', 'Posterior deep temporal artery', 'Buccal artery', 'Posterior superior alveolar artery', 'Infra-orbital artery', 'Descending palatine artery', 'Greater palatine artery'], note: '"Some anatomists like freaking out poor medical students": superior thyroid, ascending pharyngeal, lingual, facial, occipital, posterior auricular, maxillary, superficial temporal (the model lacks three of them). Their own branches count too; the supra-orbital and supratrochlear come from the ophthalmic artery (internal carotid).' },
  { name: 'Unpaired branches of the abdominal aorta', sys: 'arterial', region: 'trunk', members: ['Celiac trunk|Celiac artery', 'Superior mesenteric artery', 'Inferior mesenteric artery'], optional: ['Median sacral artery'], note: 'Foregut, midgut, hindgut.' },
  { name: 'Branches of the internal iliac artery', sys: 'arterial', region: 'trunk', members: ['Superior gluteal artery', 'Inferior gluteal artery', 'Internal pudendal artery', 'Obturator artery', 'Iliolumbar artery'], optional: ['Iliacus branch of iliolumbar artery', 'Lumbar branch of iliolumbar artery'] },
  { name: 'Dural venous sinuses', sys: 'venous', region: 'head', members: ['Superior sagittal sinus', 'Inferior sagittal sinus', 'Straight sinus', 'Transverse sinus', 'Sigmoid sinus'], optional: ['Occipital sinus', 'Superior petrosal sinus', 'Inferior petrosal sinus', 'Anterior intercavernous sinus', 'Posterior intercavernous sinus'], view: [0.9, 0.35, -0.3], note: 'Superior sagittal → confluence → transverse → sigmoid → internal jugular vein.' },
  { name: 'Arteries of the leg', sys: 'arterial', region: 'lower-limb', members: ['Popliteal artery', 'Anterior tibial artery', 'Posterior tibial artery', 'Fibular artery'], optional: ['Dorsalis pedis artery', 'Femoral artery', 'Anterior tibial recurrent artery', 'Calcaneal branches of fibular artery', 'Set of calcaneal branches of posterior tibial artery', 'Inferior lateral genicular artery', 'Inferior medial genicular artery', 'Lateral superior genicular artery', 'Medial superior genicular artery', 'Middle genicular artery', 'Descending genicular artery'], note: 'Their own branches (genicular, recurrent, calcaneal) count too.' },
];
