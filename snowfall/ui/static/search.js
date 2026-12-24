/**
 * Place search: curated places and ski resorts match as you type, other towns and ZIP codes
 * come from public geocoders.
 */
import { US_PLACES } from './places.js';
import { loadResorts } from './resorts.js';

const GEOCODER_URL = 'https://geocoding-api.open-meteo.com/v1/search';
/** The geocoder answers ZIP codes with places in other countries, so they are looked up here. */
const ZIP_URL = 'https://api.zippopotam.us/us/';
const MAX_ROWS = 8;
const DEBOUNCE_MS = 250;
/** A geocoder result this close to a curated place of the same name is that place. */
const SAME_PLACE_KM = 15;
const HINT = 'Try a town, ski resort or ZIP code.';

const STATES = {
  AL: 'Alabama', AK: 'Alaska', AZ: 'Arizona', AR: 'Arkansas', CA: 'California', CO: 'Colorado',
  CT: 'Connecticut', DE: 'Delaware', DC: 'District of Columbia', FL: 'Florida', GA: 'Georgia',
  HI: 'Hawaii', ID: 'Idaho', IL: 'Illinois', IN: 'Indiana', IA: 'Iowa', KS: 'Kansas', KY: 'Kentucky',
  LA: 'Louisiana', ME: 'Maine', MD: 'Maryland', MA: 'Massachusetts', MI: 'Michigan', MN: 'Minnesota',
  MS: 'Mississippi', MO: 'Missouri', MT: 'Montana', NE: 'Nebraska', NV: 'Nevada', NH: 'New Hampshire',
  NJ: 'New Jersey', NM: 'New Mexico', NY: 'New York', NC: 'North Carolina', ND: 'North Dakota',
  OH: 'Ohio', OK: 'Oklahoma', OR: 'Oregon', PA: 'Pennsylvania', RI: 'Rhode Island',
  SC: 'South Carolina', SD: 'South Dakota', TN: 'Tennessee', TX: 'Texas', UT: 'Utah', VT: 'Vermont',
  VA: 'Virginia', WA: 'Washington', WV: 'West Virginia', WI: 'Wisconsin', WY: 'Wyoming',
  AB: 'Alberta', BC: 'British Columbia', MB: 'Manitoba', NB: 'New Brunswick',
  NL: 'Newfoundland and Labrador', NS: 'Nova Scotia', NT: 'Northwest Territories', NU: 'Nunavut',
  ON: 'Ontario', PE: 'Prince Edward Island', QC: 'Quebec', SK: 'Saskatchewan', YT: 'Yukon',
};

/** Lower case, without accents or punctuation. */
const fold = (text) =>
  text
    .normalize('NFD')
    .replace(/[\p{M}'’.]/gu, '')
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, ' ')
    .trim();

const STATE_CODES = new Map(Object.entries(STATES).map(([code, name]) => [fold(name), code]));

function entry(place) {
  const names = [fold(place.name)];
  if (place.basemapName) names.push(fold(place.basemapName));
  // "Mt Washington" and "St. Louis" are also typed in full.
  const long = names[0].replace(/\bmt\b/, 'mount').replace(/\bst\b/, 'saint');
  if (long !== names[0]) names.push(long);
  const code = place.state.toLowerCase();
  const words = [...names, fold(STATES[place.state] ?? '')].join(' ').split(' ');
  return { place, names, code, words };
}

const CURATED = [...US_PLACES].sort((a, b) => a.priority - b.priority).map(entry);

/** How well a local place matches: 0 exact, 1 name prefix, 2 word prefix, 3 with its state, -1 not. */
function rank({ names, code, words }, query, tokens) {
  if (names.includes(query)) return 0;
  if (names.some((name) => name.startsWith(query))) return 1;
  if (names.some((name) => name.includes(` ${query}`))) return 2;
  return tokens.every((token) => token === code || words.some((word) => word.startsWith(token))) ? 3 : -1;
}

async function getJson(url, signal) {
  const response = await fetch(url, { signal });
  // The ZIP service answers 404 for a ZIP code that does not exist.
  if (response.status === 404) return {};
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

function distanceKm(a, b) {
  const x = (b.lon - a.lon) * Math.cos(((a.lat + b.lat) * Math.PI) / 360);
  return 111.2 * Math.hypot(x, b.lat - a.lat);
}

/** Keeps places the forecast covers, and swaps in the curated place a result duplicates. */
function inForecast(places) {
  const found = new Set();
  for (const place of places) {
    const { lat, lon } = place;
    if (lat < 24 || lat > 55.6 || lon < -128 || lon > -66.5) continue;
    const name = fold(place.name);
    const curated = CURATED.find((c) => c.names.includes(name) && distanceKm(c.place, place) < SAME_PLACE_KM);
    found.add(curated ? curated.place : place);
  }
  return [...found];
}

const town = (name, state, lat, lon, elevationM) => ({
  id: null,
  name,
  state,
  lat,
  lon,
  elev_ft: elevationM === undefined ? null : Math.round(elevationM * 3.28084),
  kind: 'town',
});

async function searchZip(zip, signal) {
  const { places = [] } = await getJson(ZIP_URL + zip, signal);
  return places
    .slice(0, 1)
    .map((p) => town(p['place name'], p['state abbreviation'], Number(p.latitude), Number(p.longitude)));
}

async function geocode(name, country, signal) {
  const params = new URLSearchParams({ name, count: '10', language: 'en', format: 'json', countryCode: country });
  return (await getJson(`${GEOCODER_URL}?${params}`, signal)).results ?? [];
}

/** The remote lookup a query calls for, or null when there is nothing to ask yet. */
function remoteSearch(text) {
  const zip = /^(\d{5})(-\d{4})?$/.exec(text)?.[1];
  if (zip) return (signal) => searchZip(zip, signal).then(inForecast);
  if (/^[\d\s-]+$/.test(text)) return null;

  // A Canadian postal code is listed by its first three characters.
  const postal = /^([a-z]\d[a-z])(\s?\d[a-z]\d)?$/i.exec(text)?.[1];
  // "Sandy, UT": the geocoder takes only the name, so the state narrows its answers.
  const [before, after = ''] = text.split(',');
  const name = postal ?? before.trim();
  if (name.length < 2) return null;
  const state = fold(after);

  return async (signal) => {
    const countries = postal ? ['CA'] : ['US', 'CA'];
    const results = (await Promise.all(countries.map((c) => geocode(name, c, signal)))).flat();
    const wanted = fold(name);
    const exact = (r) => Number(fold(r.name) === wanted);
    const towns = new Map();
    for (const r of results
      .filter((result) => result.feature_code?.startsWith('PPL'))
      .sort((a, b) => exact(b) - exact(a) || (b.population ?? 0) - (a.population ?? 0))) {
      const admin = fold(r.admin1 ?? '');
      const code = STATE_CODES.get(admin) ?? r.admin1 ?? '';
      if (state && !(admin.startsWith(state) || code.toLowerCase() === state)) continue;
      // Two places with one name and state cannot be told apart, so only the larger is offered.
      const key = `${fold(r.name)},${code}`;
      if (!towns.has(key)) towns.set(key, town(r.name, code, r.latitude, r.longitude, r.elevation));
    }
    return inForecast(towns.values());
  };
}

const svg = (paths) =>
  `<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true">${paths}</svg>`;
const MAGNIFIER = svg('<circle cx="11" cy="11" r="6.5"/><path d="m16 16 4.5 4.5"/>');

export function createSearch({ onPick, onOpen }) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'search-button';
  button.setAttribute('aria-label', 'Search places');
  button.setAttribute('aria-haspopup', 'dialog');
  button.setAttribute('aria-expanded', 'false');
  button.innerHTML = MAGNIFIER;

  const dialog = document.createElement('dialog');
  dialog.className = 'search';
  dialog.setAttribute('aria-label', 'Search places');
  dialog.innerHTML = `
    <div class="search-field">
      ${MAGNIFIER}
      <input type="text" role="combobox" aria-label="Town, ski resort or ZIP code" aria-autocomplete="list"
        aria-controls="search-list" aria-expanded="false" placeholder="Town, ski resort or ZIP" autofocus
        autocomplete="off" autocorrect="off" autocapitalize="words" spellcheck="false" enterkeyhint="search" />
      <button type="button" class="search-close" aria-label="Close search">${svg('<path d="m6 6 12 12M18 6 6 18"/>')}</button>
    </div>
    <ul id="search-list" role="listbox" aria-label="Places"></ul>
    <p class="search-status" role="status"></p>`;
  document.body.append(dialog);

  const input = dialog.querySelector('input');
  const list = dialog.querySelector('ul');
  const status = dialog.querySelector('.search-status');

  let resorts = [];
  let resortState = 'idle'; // 'idle' | 'loading' | 'ready' | 'failed'
  let towns = [];
  let townState = 'idle'; // 'idle' | 'loading' | 'ready' | 'failed'
  let rows = [];
  let active = 0;
  let request = null;
  let timer = 0;

  function matches() {
    const text = input.value;
    const query = fold(text);
    if (!query) return [];
    const tokens = query.split(' ');
    const local = [...CURATED, ...resorts]
      .map((e) => ({ place: e.place, rank: rank(e, query, tokens) }))
      .filter((m) => m.rank >= 0)
      .sort((a, b) => a.rank - b.rank);
    const strong = local.filter((m) => m.rank < 2).map((m) => m.place);
    const weak = local.filter((m) => m.rank >= 2).map((m) => m.place);
    const name = fold(text.split(',')[0]);
    const exact = towns.filter((t) => fold(t.name) === name);
    // A few of the best local matches, then towns of exactly that name, then the rest.
    const ordered = [...strong.slice(0, 5), ...exact.slice(0, 3), ...strong.slice(5), ...weak, ...towns];
    return [...new Set(ordered)].slice(0, MAX_ROWS);
  }

  function setActive(index) {
    active = index;
    [...list.children].forEach((li, i) => li.setAttribute('aria-selected', String(i === active)));
    const current = list.children[active];
    if (current) {
      input.setAttribute('aria-activedescendant', current.id);
      current.scrollIntoView({ block: 'nearest' });
    } else input.removeAttribute('aria-activedescendant');
  }

  function statusText() {
    const query = input.value.trim();
    if (!query) return HINT;
    const notes = [];
    if (townState === 'loading' || resortState === 'loading') notes.push('Searching…');
    else if (!rows.length) {
      if (/^[\d\s-]+$/.test(query) && !/^\d{5}(-\d{4})?$/.test(query)) notes.push('Type all 5 digits of the ZIP code.');
      else if (townState !== 'failed')
        notes.push(`No match for “${query}”. The map covers the lower 48 states and southern Canada.`);
    }
    if (townState === 'failed') notes.push('Town search is not working right now. Check your connection.');
    if (resortState === 'failed') notes.push('Ski resorts could not be loaded.');
    return notes.join(' ');
  }

  /** `keep` holds the highlighted place while late results arrive around it. */
  function render(keep) {
    const kept = keep && rows[active];
    rows = matches();
    list.replaceChildren(
      ...rows.map((place, i) => {
        const li = document.createElement('li');
        li.id = `search-option-${i}`;
        li.setAttribute('role', 'option');
        const name = document.createElement('span');
        name.textContent = place.name;
        const meta = document.createElement('small');
        const kind = { resort: 'Ski resort', pass: 'Mountain pass' }[place.kind];
        meta.textContent = [STATES[place.state] ?? place.state, kind].filter(Boolean).join(' · ');
        li.append(name, ' ', meta);
        return li;
      }),
    );
    input.setAttribute('aria-expanded', String(rows.length > 0));
    const text = statusText();
    // With results on screen, the count is only for screen readers.
    status.classList.toggle('is-quiet', !text);
    status.textContent = text || `${rows.length} ${rows.length === 1 ? 'place' : 'places'} found`;
    setActive(Math.max(0, rows.indexOf(kept)));
  }

  function cancelRemote() {
    clearTimeout(timer);
    request?.abort();
    request = null;
  }

  function onInput() {
    cancelRemote();
    const text = input.value.trim();
    const lookup = remoteSearch(text);
    // Towns that still fit stay put while the new answer is on its way.
    const query = fold(text);
    towns = lookup ? towns.filter((t) => fold(t.name).startsWith(query)) : [];
    townState = lookup ? 'loading' : 'idle';
    if (lookup) {
      const controller = (request = new AbortController());
      timer = setTimeout(async () => {
        let found = [];
        let state = 'ready';
        try {
          found = await lookup(controller.signal);
        } catch {
          state = 'failed';
        }
        if (controller.signal.aborted) return;
        towns = found;
        townState = state;
        render(true);
      }, DEBOUNCE_MS);
    }
    render();
    list.scrollTop = 0;
  }

  function fetchResorts() {
    if (resortState === 'ready' || resortState === 'loading') return;
    resortState = 'loading';
    loadResorts().then(
      (places) => {
        resorts = places.map(entry).sort((a, b) => a.place.name.localeCompare(b.place.name));
        resortState = 'ready';
        render(true);
      },
      () => {
        resortState = 'failed';
        render(true);
      },
    );
  }

  function open() {
    if (dialog.open) return;
    input.value = '';
    towns = [];
    townState = 'idle';
    dialog.showModal();
    input.focus();
    button.setAttribute('aria-expanded', 'true');
    fetchResorts();
    render();
    onOpen?.();
  }

  function close() {
    if (!dialog.open) return;
    cancelRemote();
    dialog.close();
    button.setAttribute('aria-expanded', 'false');
    button.focus();
  }

  function pick(index) {
    const place = rows[index];
    if (!place) return;
    // Close first: the caller may move focus to what it opens.
    close();
    onPick(place);
  }

  button.addEventListener('click', open);
  input.addEventListener('input', onInput);
  dialog.querySelector('.search-close').addEventListener('click', close);
  dialog.addEventListener('cancel', (event) => {
    event.preventDefault();
    close();
  });
  dialog.addEventListener('keydown', (event) => {
    // Typing here must not reach the page's keyboard shortcuts.
    event.stopPropagation();
    if (event.isComposing) return;
    if (event.key === 'Escape') {
      event.preventDefault();
      close();
    } else if (event.target !== input) {
      return;
    } else if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      const step = event.key === 'ArrowDown' ? 1 : -1;
      if (rows.length) setActive((active + step + rows.length) % rows.length);
    } else if (event.key === 'Enter') {
      event.preventDefault();
      pick(active);
    }
  });
  // Keeps the caret, and the phone keyboard, while a result is tapped or clicked.
  list.addEventListener('mousedown', (event) => event.preventDefault());
  list.addEventListener('mousemove', (event) => {
    const li = event.target.closest('li');
    if (li) setActive([...list.children].indexOf(li));
  });
  list.addEventListener('click', (event) => {
    const li = event.target.closest('li');
    if (li) pick([...list.children].indexOf(li));
  });
  // Only the backdrop reports the dialog itself: its content fills it.
  dialog.addEventListener('click', (event) => {
    if (event.target === dialog) close();
  });

  return { button, open, close, isOpen: () => dialog.open };
}
