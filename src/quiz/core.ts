/** The vessels and nerves every first-year course teaches: the Easy level asks only these (size
 * alone would put long, thin branches like the musculophrenic artery among the "large" ones). */
export const CORE = new Set(
  [
    // arteries
    'Ascending aorta', 'Arch of aorta', 'Descending thoracic aorta', 'Descending aorta', 'Abdominal aorta', 'Brachiocephalic artery',
    'Common carotid artery', 'Internal carotid artery', 'External carotid artery', 'Subclavian artery', 'Vertebral artery',
    'Basilar artery', 'Axillary artery', 'Brachial artery', 'Radial artery', 'Ulnar artery', 'Superficial palmar arch',
    'Superficial palmar arterial arch', 'Deep palmar arch', 'Internal thoracic artery', 'Celiac artery', 'Celiac trunk',
    'Splenic artery', 'Common hepatic artery', 'Superior mesenteric artery', 'Inferior mesenteric artery', 'Renal artery',
    'Common iliac artery', 'External iliac artery', 'Internal iliac artery', 'Femoral artery', 'Deep femoral artery',
    'Popliteal artery', 'Anterior tibial artery', 'Posterior tibial artery', 'Fibular artery', 'Dorsalis pedis artery',
    'Pulmonary trunk', 'Pulmonary artery', 'Trunk of coronary artery', 'Facial artery', 'Superficial temporal artery',
    'Middle cerebral artery', 'Anterior cerebral artery', 'Testicular artery',
    'Insular part of middle cerebral artery', 'Sphenoid part of middle cerebral artery', 'Anterior communicating artery',
    'Posterior communicating artery', 'Precommunicating part of posterior cerebral artery', 'Postcommunicating part of posterior cerebral artery',
    'Gastric artery',
    // veins
    'Superior vena cava', 'Inferior vena cava', 'Brachiocephalic vein', 'Internal jugular vein', 'External jugular vein',
    'Subclavian vein', 'Axillary vein', 'Cephalic vein', 'Basilic vein', 'Median cubital vein', 'Azygos vein',
    'Hepatic portal vein', 'Portal vein', 'Splenic vein', 'Superior mesenteric vein', 'Renal vein', 'Hepatic vein',
    'Common iliac vein', 'External iliac vein', 'Internal iliac vein', 'Femoral vein', 'Great saphenous vein',
    'Small saphenous vein', 'Popliteal vein', 'Superior pulmonary vein', 'Inferior pulmonary vein', 'Coronary sinus',
    'Superior sagittal sinus', 'Transverse sinus', 'Sigmoid sinus', 'Facial vein',
    // nerves and the brain
    'Brachial plexus', 'Musculocutaneous nerve', 'Axillary nerve', 'Radial nerve', 'Median nerve', 'Ulnar nerve',
    'Femoral nerve', 'Obturator nerve', 'Sciatic nerve', 'Tibial nerve', 'Common fibular nerve', 'Deep fibular nerve',
    'Superficial fibular nerve', 'Saphenous nerve', 'Sural nerve', 'Pudendal nerve', 'Vagus nerve X', 'Phrenic nerve',
    'Intercostal nerves', 'Sympathetic trunk', 'Long thoracic nerve', 'Optic nerve', 'Optic nerve II', 'Oculomotor nerve III',
    'Trigeminal nerve V', 'Facial nerve VII', 'Hypoglossal nerve XII', 'Accessory nerve XI', 'Spinal cord', 'Cauda equina',
    'Cerebellum', 'Pons', 'Medulla oblongata', 'Midbrain', 'Corpus callosum', 'Thalamus', 'Hypothalamus', 'Hippocampus',
    'Lateral ventricle', 'Third ventricle', 'Fourth ventricle', 'Precentral gyrus', 'Postcentral gyrus', 'Insula',
    'Optic chiasm',
    'Olfactory nerve I', 'Trochlear nerve', 'Abducens nerve VI', 'Vestibulocochlear nerve VIII', 'Glossopharyngeal nerve IX',
    'Superior trunk of brachial plexus', 'Middle trunk of brachial plexus', 'Inferior trunk of brachial plexus',
    'Posterior cord of brachial plexus', 'Lateral cord of brachial plexus', 'Medial cord of brachial plexus',
  ].map((n) => n.toLowerCase()),
);
/** systems whose Easy level is CORE rather than size */
export const CORE_SYSTEMS = new Set(['arterial', 'venous', 'nervous']);
