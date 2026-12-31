/** French interface text, keyed by the English source text (see src/i18n.ts). */
import { FR_APP } from './fr-app';
import { FR_QUIZ } from './fr-quiz';

export const FR_UI: Record<string, string> = { ...FR_APP, ...FR_QUIZ };
