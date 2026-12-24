/**
 * The reader's unit system. Forecast data is always inches, feet and mph; this
 * only chooses how it is written.
 */

const KEY = 'snow-units';

let units = null;

function initialUnits() {
  try {
    const saved = localStorage.getItem(KEY);
    if (saved === 'imperial' || saved === 'metric') return saved;
  } catch {
    // Storage is blocked: fall back to the language default.
  }
  return /^(en|fr)-CA$/i.test(navigator.language) ? 'metric' : 'imperial';
}

/** @returns {'imperial' | 'metric'} */
export function getUnits() {
  units ??= initialUnits();
  return units;
}

/** @param {'imperial' | 'metric'} value */
export function setUnits(value) {
  units = value;
  try {
    localStorage.setItem(KEY, value);
  } catch {
    // Storage is blocked: the choice lasts for this visit.
  }
  window.dispatchEvent(new Event('unitschange'));
}
