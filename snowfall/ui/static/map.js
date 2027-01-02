/**
 * Snow Forecast map.
 *
 * Layer order, bottom to top:
 *   land, hillshade, water   OpenFreeMap vectors over AWS terrain relief
 *   weather                  forecast grids drawn by ConusTextureArrayLayer
 *   roads, borders, names    OpenFreeMap vectors
 *   place pills              one HTML button per place: name and value together
 *   ski resorts              zoomed in only: a dot, and the name where there is room
 *
 * Markers never overlap each other, the floating panels or basemap names: they
 * are placed greedily, pills before resorts, and an invisible symbol layer
 * reserves their space so MapLibre hides any basemap label that would print
 * underneath.
 */

import { clamp, fmtFt, fmtSnow } from './charts.js';
import { ConusTextureArrayLayer } from './conus_layer.js';
import { US_PLACES } from './places.js';
import { loadResorts } from './resorts.js';
import { getUnits } from './units.js';

const BASEMAP_STYLE = 'https://tiles.openfreemap.org/styles/positron';
const TERRAIN_TILES = `${location.origin}/api/dem/{z}/{x}/{y}`;
/** The opening view: the contiguous USA and southern Canada, on phones both coasts with a margin. */
const HOME_BOUNDS = [[-125, 25], [-66.5, 54]];
const PHONE_BOUNDS = [[-125.5, 25], [-66.5, 52]];
/** From this zoom ski resorts appear. */
const RESORT_ZOOM = 7;
/** The zoom a picked place is shown at, unless the map is already closer. */
const PLACE_ZOOM = 7.5;
/** The only countries the basemap names. */
const COUNTRIES = ['US', 'CA', 'MX'];
/** Basemap city names stay hidden below this zoom, where pills carry the names. */
const CITY_LABEL_ZOOM = 6;
const PLACE_LABEL_LAYERS = ['label_city', 'label_city_capital', 'label_town', 'label_village'];

/** Pill geometry in CSS pixels; keep in step with `.pill` in styles.css. */
const PILL_PADDING = 9 + 1;
const PILL_GAP = 5;
const PILL_HEIGHT = 26;
const TOUCH_HEIGHT = 40;
const PILL_MARGIN = 3;
/** Resort marker geometry, as half sizes; keep in step with `.resort` in map.css. */
const DOT_REACH = [8, 9];
const DOT_TOUCH_REACH = [20, 20];
const RESORT_NAME_START = 8;
const RESORT_NAME_REACH = 8;
const PIN_REACH = 11;
const NAME_FONT = '500 12px Inter, system-ui, sans-serif';
const VALUE_FONT = '500 12px "JetBrains Mono", ui-monospace, monospace';

const PTYPE_WORDS = { snow: 'Snow', mix: 'Mix', rain: 'Rain' };

/**
 * What a place's pill says in one view, or null when there is nothing worth
 * saying there. `rank` orders pills when space runs out.
 */
function pillValue(sample, { mode, percentile }) {
  if (!sample) return null;
  if (mode === 'snowfall') {
    const inches = sample[`cum_${percentile}_in`];
    return inches >= 0.95 ? { text: fmtSnow(inches), rank: Math.round(inches) } : null;
  }
  if (mode === 'prob6') {
    const pct = Math.round(sample.prob6);
    return pct >= 10 ? { text: `${pct}%`, rank: pct } : null;
  }
  if (mode === 'precip') {
    const word = PTYPE_WORDS[sample.ptype];
    return word ? { text: word, rank: 0 } : null;
  }
  if (mode === 'snowlevel') {
    const ft = sample.snow_level_ft;
    if (!(ft > 0)) return null;
    // Round in the reader's unit: to 100 ft, or to 50 m.
    const step = getUnits() === 'metric' ? 50 / 0.3048 : 100;
    return { text: fmtFt(Math.round(ft / step) * step), rank: 0 };
  }
  const falling = sample.ptype === 'snow' || sample.ptype === 'mix';
  return falling && sample.slr >= 2 ? { text: `${Math.round(sample.slr)}:1`, rank: 0 } : null;
}

const overlaps = (a, b) => a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1];

/** Returns null when MapLibre failed to load or the browser has no WebGL. */
export function createMap({
  container,
  manifest,
  style,
  ageElement,
  header,
  timebar,
  card,
  onSelect,
  onGridReady,
  onError,
  onPhaseState,
  onFirstPaint,
}) {
  const maplibregl = window.maplibregl;
  if (!maplibregl) return null;

  const narrow = matchMedia('(max-width: 820px)');
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  // The opening view fits between the header and the time bar.
  const top = header.getBoundingClientRect().bottom + 8;
  const bottom = container.clientHeight - timebar.getBoundingClientRect().top + 8;
  const side = narrow.matches ? 6 : 24;

  let map;
  try {
    map = new maplibregl.Map({
      container,
      style: style || BASEMAP_STYLE,
      bounds: narrow.matches ? PHONE_BOUNDS : HOME_BOUNDS,
      fitBoundsOptions: { padding: { top, bottom, left: side, right: side } },
      minZoom: 2,
      maxZoom: 14.5,
      dragRotate: false,
      pitchWithRotate: false,
      touchPitch: false,
      attributionControl: false,
    });
  } catch (error) {
    console.error(error);
    return null;
  }
  map.touchZoomRotate.disableRotation();
  map.keyboard.disableRotation();
  map.addControl(new maplibregl.AttributionControl({ compact: false, customAttribution: 'Forecast: NOAA' }));
  // Bottom corners stack upward, so the data age sits just above the credits.
  map.addControl({ onAdd: () => ageElement, onRemove: () => ageElement.remove() }, 'bottom-right');

  const forecastLayer = (source, id, onGridError) =>
    new ConusTextureArrayLayer({
      id,
      manifest: source,
      onGridLoaded: () => {
        refresh();
        onGridReady();
      },
      onGridError,
      onPhaseState,
    });
  const normal = forecastLayer(manifest, 'weather', (gridId) => {
    if (gridId === 'conus') onError();
  });
  /** The experimental forecast's layer, made on first use and kept so switching back to it is instant. */
  let experimental = null;
  /** The one of the two that is on the map. */
  let weather = normal;
  /** The style layer the weather is drawn beneath. */
  let above;
  /** The forecast changed under an unchanged view. */
  let swapped = false;
  if (onFirstPaint) map.once('style.load', () => map.once('render', onFirstPaint));

  const measure = document.createElement('canvas').getContext('2d');
  const widths = new Map();
  function textWidth(font, text) {
    const key = font + text;
    let width = widths.get(key);
    if (width === undefined) {
      measure.font = font;
      width = measure.measureText(text).width;
      widths.set(key, width);
    }
    return width;
  }

  /** Places with something to say, most deserving first. */
  let candidates = [];
  let resorts = [];
  let resortsLoading = false;
  const nodes = new Map();
  let view = null;
  let units = null;
  let reserved = '';
  let hiddenNames = '';
  let labelFilters = null;
  let pin = null;
  let panelRects = null;
  let layoutRaf = 0;
  let layoutTimer = null;
  let lastLayoutAt = 0;
  let basemapTimer = null;
  /** The place the map is currently travelling to. */
  let showing = null;

  function getPanelRects() {
    if (panelRects) return panelRects;
    const rects = [];
    for (const element of [header, timebar, card, map.getContainer().querySelector('.maplibregl-ctrl-bottom-right')]) {
      if (!element) continue;
      const r = element.getBoundingClientRect();
      if (r.width && r.height) rects.push([r.left, r.top, r.right, r.bottom]);
    }
    panelRects = rects;
    return rects;
  }

  function fetchResorts() {
    if (resorts.length || resortsLoading || map.getZoom() < RESORT_ZOOM) return;
    resortsLoading = true;
    loadResorts()
      .then((list) => {
        resorts = list;
        layout();
      })
      // The next move tries again.
      .catch((error) => console.warn('Ski resorts failed to load:', error))
      .finally(() => {
        resortsLoading = false;
      });
  }

  function refresh() {
    if (!view) return;
    candidates = [];
    for (const place of US_PLACES) {
      const value = pillValue(weather.samplePointAtFrame(place.lat, place.lon, view.frame), view);
      if (value) candidates.push({ place, ...value });
    }
    const selected = (c) => c.place.id === view.selectedId;
    candidates.sort(
      (a, b) =>
        selected(b) - selected(a) ||
        b.rank - a.rank ||
        a.place.priority - b.place.priority ||
        (b.place.kind === 'city') - (a.place.kind === 'city')
    );
    layout();
  }

  const keyOf = (place) => (place.kind === 'resort' ? `resort:${place.id}` : place.id);

  function markerNode(place) {
    const key = keyOf(place);
    let entry = nodes.get(key);
    if (entry) return entry;
    const resort = place.kind === 'resort';
    const node = document.createElement('button');
    node.type = 'button';
    node.className = resort ? 'resort' : 'pill';
    node.innerHTML = resort ? '<i></i><span></span>' : '<span></span><b></b>';
    node.querySelector('span').textContent = place.name;
    if (resort) node.title = place.name;
    node.addEventListener('click', () => onSelect({ lat: place.lat, lon: place.lon, place }));
    const marker = new maplibregl.Marker({ element: node }).setLngLat([place.lon, place.lat]);
    if (resort) node.setAttribute('aria-label', `${place.name} ski resort, ${place.state}`);
    entry = { node, marker, mounted: false, text: null };
    nodes.set(key, entry);
    return entry;
  }

  function layout() {
    if (!view) return;
    lastLayoutAt = performance.now();
    const { clientWidth: width, clientHeight: height } = container;
    const bounds = map.getBounds();
    const south = bounds.getSouth();
    const north = bounds.getNorth();
    const west = bounds.getWest();
    const east = bounds.getEast();
    const cull = east - west < 300;
    const latPad = Math.max(0.5, (north - south) * 0.08);
    const lonPad = Math.max(0.5, (east - west) * 0.08);
    const inView = (lat, lon) =>
      !cull || (lat >= south - latPad && lat <= north + latPad && lon >= west - lonPad && lon <= east + lonPad);
    const taken = getPanelRects().slice();
    const free = (box) =>
      box[0] >= 0 && box[1] >= 0 && box[2] <= width && box[3] <= height && !taken.some((t) => overlaps(box, t));
    const shown = new Map();

    const tall = narrow.matches ? TOUCH_HEIGHT : PILL_HEIGHT;
    function placePill({ place, text }) {
      if (!inView(place.lat, place.lon)) return;
      const { x, y } = map.project([place.lon, place.lat]);
      if (x < 0 || x > width) return;
      const reach =
        (textWidth(NAME_FONT, place.name) + textWidth(VALUE_FONT, text) + PILL_GAP) / 2 + PILL_PADDING + PILL_MARGIN;
      // A pill near a side edge slides inward rather than being cut off.
      const shift = Math.round(clamp(x, reach, width - reach) - x);
      const box = [x + shift - reach, y - tall / 2 - PILL_MARGIN, x + shift + reach, y + tall / 2 + PILL_MARGIN];
      if (!free(box)) return;
      taken.push(box);
      shown.set(place.id, { place, text, shift });
    }

    const [dotX, dotY] = narrow.matches ? DOT_TOUCH_REACH : DOT_REACH;
    function placeDot(place) {
      if (!inView(place.lat, place.lon)) return null;
      const { x, y } = map.project([place.lon, place.lat]);
      const box = [x - dotX, y - dotY, x + dotX, y + dotY];
      if (!free(box)) return null;
      taken.push(box);
      const entry = { place, x, y, box, side: null };
      shown.set(keyOf(place), entry);
      return entry;
    }

    /** Right of the dot, else left of it, else no name. */
    function placeName(entry) {
      const { place, x, y, box: own } = entry;
      const end = RESORT_NAME_START + textWidth(NAME_FONT, place.name) + 4;
      for (const side of ['right', 'left']) {
        const box = [
          side === 'right' ? x + RESORT_NAME_START : x - end,
          y - RESORT_NAME_REACH,
          side === 'right' ? x + end : x - RESORT_NAME_START,
          y + RESORT_NAME_REACH,
        ];
        if (box[0] < 0 || box[1] < 0 || box[2] > width || box[3] > height) continue;
        if (taken.some((t) => t !== own && overlaps(box, t))) continue;
        taken.push(box);
        entry.side = side;
        return;
      }
    }

    const zoomedIn = map.getZoom() >= RESORT_ZOOM;
    const chosen = zoomedIn && resorts.find((r) => r.id === view.selectedId);
    const chosenDot = chosen && placeDot(chosen);
    if (chosenDot) placeName(chosenDot);
    // `candidates` lists the selected place first.
    const [first] = candidates;
    const chosenPill = first?.place.id === view.selectedId;
    if (chosenPill) placePill(first);
    // The pin marks the open point unless that place's own marker is showing.
    if (pin) {
      const marked = chosenDot || (chosenPill && shown.has(view.selectedId));
      pin.getElement().hidden = Boolean(marked);
      if (!marked) {
        const { x, y } = map.project(pin.getLngLat());
        taken.push([x - PIN_REACH, y - PIN_REACH, x + PIN_REACH, y + PIN_REACH]);
      }
    }
    for (let i = chosenPill ? 1 : 0; i < candidates.length; i++) placePill(candidates[i]);
    if (zoomedIn) {
      const dots = [];
      for (const resort of resorts) {
        if (resort === chosen) continue;
        const dot = placeDot(resort);
        if (dot) dots.push(dot);
      }
      dots.forEach(placeName);
    }

    for (const [key, entry] of nodes) {
      if (entry.mounted && !shown.has(key)) {
        entry.marker.remove();
        entry.mounted = false;
      }
    }
    for (const { place, text, shift, side } of shown.values()) {
      const entry = markerNode(place);
      if (place.kind === 'resort') {
        entry.node.dataset.name = side ?? 'none';
      } else {
        if (entry.text !== text) {
          entry.node.lastChild.textContent = text;
          entry.node.setAttribute('aria-label', `${place.name}, ${place.state}: ${text}`);
          entry.text = text;
        }
        entry.marker.setOffset([shift, 0]);
      }
      entry.node.setAttribute('aria-pressed', String(place.id === view.selectedId));
      if (!entry.mounted) {
        entry.marker.addTo(map);
        entry.mounted = true;
      }
    }
    clearBasemap(shown);
  }

  function applyBasemap(list) {
    const source = map.getSource('pill-space');
    if (!source) return;
    const key = list.map((s) => `${keyOf(s.place)}${s.text ?? s.side}`).join();
    if (key !== reserved) {
      reserved = key;
      source.setData({
        type: 'FeatureCollection',
        features: list.map(({ place, text, side }) => ({
          type: 'Feature',
          geometry: { type: 'Point', coordinates: [place.lon, place.lat] },
          properties:
            place.kind !== 'resort'
              ? { text: `${place.name} ${text}`, anchor: 'center' }
              : side
                ? { text: place.name, anchor: side === 'right' ? 'left' : 'right' }
                : { text: '•', anchor: 'center' },
        })),
      });
    }
    // A resort shown as a bare dot leaves the basemap free to name the town.
    const named = list.filter((s) => s.text || s.side);
    const names = [...new Set(named.map((s) => s.place.basemapName ?? s.place.name))].sort();
    if (names.join() === hiddenNames) return;
    hiddenNames = names.join();
    for (const [id, filter] of labelFilters) {
      map.setFilter(
        id,
        names.length ? ['all', filter, ['match', ['get', 'name'], names, false, true]] : filter
      );
    }
  }

  /** Keep basemap names from printing under, or repeating, the markers. */
  function clearBasemap(shown) {
    const list = [...shown.values()];
    clearTimeout(basemapTimer);
    if (reserved === '') {
      applyBasemap(list);
      return;
    }
    basemapTimer = setTimeout(() => {
      basemapTimer = null;
      if (map.isMoving()) return;
      applyBasemap(list);
    }, 220);
  }

  function addTerrainRelief() {
    if (map.getSource('terrain-dem')) return;
    const { layers } = map.getStyle();
    const water = layers.find((l) => l.id === 'water') ?? layers.find((l) => l.id === 'waterway');
    map.addSource('terrain-dem', {
      type: 'raster-dem',
      tiles: [TERRAIN_TILES],
      encoding: 'terrarium',
      // The images are 256px; declaring 512 fetches one zoom level lower, a quarter of the tiles.
      tileSize: 512,
      maxzoom: 12,
    });
    map.addLayer(
      {
        id: 'terrain-hillshade',
        type: 'hillshade',
        source: 'terrain-dem',
        paint: {
          'hillshade-exaggeration': 0.42,
          'hillshade-exaggeration-transition': { duration: 250, delay: 0 },
          'hillshade-shadow-color': '#78716c',
          'hillshade-highlight-color': '#ffffff',
          'hillshade-accent-color': '#57534e',
        },
      },
      water?.id
    );
  }

  function addLayers() {
    const { layers } = map.getStyle();
    const lines = layers.find(
      (l) => l['source-layer'] === 'transportation' || l['source-layer'] === 'boundary' || l.type === 'symbol'
    );

    above = lines?.id;
    map.addLayer(weather, above);
    const scheduleTerrainRelief = () => {
      if (map.isMoving()) {
        map.once('idle', scheduleTerrainRelief);
        return;
      }
      const run = () => {
        if (map.isMoving()) {
          map.once('idle', scheduleTerrainRelief);
          return;
        }
        addTerrainRelief();
      };
      if (typeof requestIdleCallback === 'function') requestIdleCallback(run, { timeout: 1200 });
      else setTimeout(run, 300);
    };
    map.once('idle', scheduleTerrainRelief);

    labelFilters = PLACE_LABEL_LAYERS.filter((id) => map.getLayer(id)).map((id) => [id, map.getFilter(id)]);
    for (const [id] of labelFilters) {
      const { minzoom = 0, maxzoom = 24 } = map.getLayer(id);
      map.setLayerZoomRange(id, Math.max(minzoom, CITY_LABEL_ZOOM), maxzoom);
    }
    for (const { id } of layers) {
      if (!id.startsWith('label_country')) continue;
      map.setFilter(id, ['all', map.getFilter(id), ['match', ['get', 'iso_a2'], COUNTRIES, true, false]]);
    }
    // MapLibre places symbols from the top layer down, so these claim their space first.
    map.addSource('pill-space', { type: 'geojson', data: { type: 'FeatureCollection', features: [] } });
    map.addLayer({
      id: 'pill-space',
      type: 'symbol',
      source: 'pill-space',
      layout: {
        'text-field': ['get', 'text'],
        'text-font': ['Noto Sans Regular'],
        'text-size': 13,
        'text-anchor': ['get', 'anchor'],
        'text-offset': [
          'match',
          ['get', 'anchor'],
          'left', ['literal', [0.6, 0]],
          'right', ['literal', [-0.6, 0]],
          ['literal', [0, 0]],
        ],
        'text-max-width': 40,
        'text-padding': 10,
        'text-allow-overlap': true,
      },
      paint: { 'text-opacity': 0 },
    });
    layout();
  }

  function scheduleLayout() {
    if (layoutRaf || layoutTimer) return;
    const wait = Math.max(0, 100 - (performance.now() - lastLayoutAt));
    const run = () => {
      layoutTimer = null;
      layoutRaf = requestAnimationFrame(() => {
        layoutRaf = 0;
        layout();
      });
    };
    if (wait > 0) layoutTimer = setTimeout(run, wait);
    else run();
  }

  map.once('style.load', addLayers);
  map.on('move', scheduleLayout);
  map.on('resize', () => {
    panelRects = null;
    layout();
  });
  map.on('moveend', () => {
    showing = null;
    if (layoutTimer) {
      clearTimeout(layoutTimer);
      layoutTimer = null;
    }
    layout();
    fetchResorts();
  });
  // Pill widths depend on the web fonts.
  document.fonts.addEventListener('loadingdone', () => {
    widths.clear();
    panelRects = null;
    layout();
  });
  map.on('click', (event) => {
    if (event.originalEvent.target.closest('.pill, .resort, .map-pin')) return;
    const { lat, lng } = event.lngLat.wrap();
    onSelect({ lat, lon: lng });
  });

  /** Bring a place into the part of the map no panel covers, at a regional zoom. */
  function showPlace(place) {
    const { clientWidth: width, clientHeight: height } = container;
    let left = 0;
    let right = width;
    const top = header.getBoundingClientRect().bottom;
    let bottom = height;
    const sheet = card.getBoundingClientRect();
    // A phone's bottom sheet is still growing while its forecast loads: allow for all of it.
    if (sheet.width > width / 2) bottom = sheet.bottom - parseFloat(getComputedStyle(card).maxHeight);
    else {
      const bar = timebar.getBoundingClientRect();
      if (bar.height) bottom = bar.top;
      if (sheet.width) {
        if (sheet.left > width / 2) right = sheet.left;
        else left = sheet.right;
      }
    }
    // `flyTo` drops the offset under reduced motion; an instant `easeTo` keeps it.
    map[reducedMotion.matches ? 'easeTo' : 'flyTo']({
      center: [place.lon, place.lat],
      zoom: Math.max(map.getZoom(), PLACE_ZOOM),
      offset: [(left + right - width) / 2, (top + bottom - height) / 2],
      duration: reducedMotion.matches ? 0 : 900,
    });
    showing = map.isMoving() ? place : null;
  }

  /** Snow amounts from the experimental forecast; snow level, type, ratio and wind from the normal one. */
  function sampleBoth(lat, lon) {
    const sample = weather.samplePoint(lat, lon);
    if (!sample || weather === normal) return sample;
    const other = normal.samplePoint(lat, lon);
    const byTime = new Map(other?.frames.map((f) => [Date.parse(f.valid_time_utc), f]));
    const frames = sample.frames.map((f) => {
      const match = byTime.get(Date.parse(f.valid_time_utc));
      // Only a time both forecasts have; other times say nothing rather than guess.
      if (!match) return { ...f, noPhase: true };
      const { snow_level_ft, slr, ptype, gust_mph } = match;
      return { ...f, snow_level_ft, slr, ptype, gust_mph };
    });
    return { gridId: sample.gridId, phaseReady: other?.phaseReady ?? false, frames };
  }

  return {
    /** Fetch what the view needs of another forecast ahead of `show`; resolves to whether it can be drawn. */
    prepare(source) {
      if (experimental?.manifest !== source) experimental = forecastLayer(source, 'weather-experimental', () => {});
      return experimental.loadSnow(map);
    },

    /** Draw the normal forecast, or the prepared one. Hidden layers keep their shaders and GPU textures. */
    show(source) {
      const next = source === manifest ? normal : experimental;
      if (next === weather) return;
      const styleReady = Boolean(map.getLayer(weather.id));
      weather.setVisible(false);
      weather = next;
      if (view) weather.setState(view);
      weather.setVisible(true);
      if (styleReady && !map.getLayer(weather.id)) map.addLayer(weather, above);
      // Cards borrow from the normal forecast, which may never have been on the map to load itself.
      normal.preloadGrid('conus');
      swapped = true;
    },

    update(next) {
      const clearPanels = !view || view.selectedId !== next.selectedId || swapped;
      const changed =
        swapped ||
        !view ||
        view.mode !== next.mode ||
        view.percentile !== next.percentile ||
        view.frame !== next.frame ||
        view.selectedId !== next.selectedId ||
        units !== getUnits();
      view = next;
      units = getUnits();
      swapped = false;
      if (clearPanels) panelRects = null;
      weather.setState(next);
      if (changed) refresh();
      // The panels may have resized even when the forecast did not.
      else layout();
    },

    showPlace,

    /** The current view, for carrying over to another map. */
    getCamera() {
      const center = map.getCenter();
      return { lat: center.lat, lon: center.lng, zoom: map.getZoom() };
    },

    /** Move instantly to a view from the address, replacing any animation in flight. */
    setCamera({ lat, lon, zoom }) {
      map.jumpTo({ center: [lon, lat], zoom });
      showing = null;
    },

    samplePoint: sampleBoth,

    /** Mark a clicked spot, or clear the mark with null. */
    setPin(at) {
      pin?.remove();
      pin = null;
      if (at) {
        const node = document.createElement('div');
        node.className = 'map-pin';
        pin = new maplibregl.Marker({ element: node }).setLngLat([at.lon, at.lat]).addTo(map);
      }
      panelRects = null;
      layout();
    },

    /** Pan so the point is not hidden behind the card, or then under the header or time bar. */
    reveal(lat, lon, card) {
      // Already on the way there: aim again, now that the card takes up room.
      if (showing?.lat === lat && showing.lon === lon) {
        showPlace(showing);
        return;
      }
      const { x, y } = map.project([lon, lat]);
      if (x < card.left - 40 || x > card.right || y < card.top - 40 || y > card.bottom) return;
      const sheet = card.width > container.clientWidth / 2;
      const bar = timebar.getBoundingClientRect();
      const floor = bar.height ? bar.top : container.clientHeight;
      const target = sheet
        ? [x, Math.max(120, card.top / 2 + 40)]
        : [card.left / 2, clamp(y, header.getBoundingClientRect().bottom + 40, floor - 40)];
      map.panBy([x - target[0], y - target[1]], { duration: 300 });
    },

    focusPlace(id) {
      (nodes.get(id) ?? nodes.get(`resort:${id}`))?.node.focus({ preventScroll: true });
    },
  };
}
