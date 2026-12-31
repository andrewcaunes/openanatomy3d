/** French interface text, keyed by the English source text (see src/i18n.ts). */
import { FR_APP } from './fr-app';
import { FR_QUIZ } from './fr-quiz';
import { FR_CLINIC } from './fr-clinic';

export const FR_UI: Record<string, string> = { ...FR_APP, ...FR_QUIZ, ...FR_CLINIC };
