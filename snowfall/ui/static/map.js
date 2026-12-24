/**
 * Snow Forecast map.
 *
 * Layer order, bottom to top:
 *   land, hillshade, water   OpenFreeMap vectors over AWS terrain relief
 *   weather                  forecast grids drawn by ConusTextureArrayLayer
 *   roads, borders, names    OpenFreeMap vectors
 *   place pills              one HTML button per place: name and value together
 *
 * Pills never overlap each other, the floating panels or basemap names: they are
 * placed greedily, and an invisible symbol layer reserves their space so
 * MapLibre hides any basemap label that would print underneath.
 */

import { clamp, fmtSnow } from './charts.js';
import { ConusTextureArrayLayer } from './conus_layer.js';
import { US_PLACES } from './places.js';

const maplibregl = window.maplibregl;

const BASEMAP_STYLE = 'https://tiles.openfreemap.org/styles/positron';
const TERRAIN_TILES = 'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png';
/** The opening view: the contiguous USA and southern Canada, or on phones the USA edge to edge. */
const HOME_BOUNDS = [[-125, 25], [-66.5, 54]];
const PHONE_BOUNDS = [[-124.8, 24.5], [-66.9, 49.4]];
/** Pixels the phone view sits below center, so Canada rather than Latin America fills the slack. */
const PHONE_DROP = 60;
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
const NAME_FONT = '500 12px Inter, system-ui, sans-serif';
const VALUE_FONT = '600 12px "JetBrains Mono", ui-monospace, monospace';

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
    return ft > 0 ? { text: `${(Math.round(ft / 100) * 100).toLocaleString('en-US')} ft`, rank: 0 } : null;
  }
  const falling = sample.ptype === 'snow' || sample.ptype === 'mix';
  return falling && sample.slr >= 2 ? { text: `${Math.round(sample.slr)}:1`, rank: 0 } : null;
}

const overlaps = (a, b) => a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1];

/** Returns null when MapLibre failed to load or the browser has no WebGL. */
export function createMap({ container, manifest, ageElement, header, timebar, card, onSelect, onGridReady, onError }) {
  if (!maplibregl) return null;

  const narrow = matchMedia('(max-width: 820px)');
  // The opening view fits between the header and the time bar.
  const top = header.getBoundingClientRect().bottom + 8;
  const bottom = container.clientHeight - timebar.getBoundingClientRect().top + 8;
  const side = narrow.matches ? 4 : 24;

  let map;
  try {
    map = new maplibregl.Map({
      container,
      style: BASEMAP_STYLE,
      bounds: narrow.matches ? PHONE_BOUNDS : HOME_BOUNDS,
      fitBoundsOptions: {
        padding: { top, bottom, left: side, right: side },
        offset: [0, narrow.matches ? PHONE_DROP : 0],
      },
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

  const weather = new ConusTextureArrayLayer({
    id: 'weather',
    manifest,
    onGridLoaded: () => {
      refresh();
      onGridReady();
    },
    onGridError: (gridId) => {
      if (gridId === 'conus') onError();
    },
  });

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
  const nodes = new Map();
  let view = null;
  let reserved = '';
  let hiddenNames = '';
  let labelFilters = null;
  let pin = null;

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

  function pillNode(place) {
    let entry = nodes.get(place.id);
    if (entry) return entry;
    const node = document.createElement('button');
    node.type = 'button';
    node.className = 'pill';
    node.innerHTML = '<span></span><b></b>';
    node.firstChild.textContent = place.name;
    node.addEventListener('click', () => onSelect({ lat: place.lat, lon: place.lon, place }));
    const marker = new maplibregl.Marker({ element: node }).setLngLat([place.lon, place.lat]);
    entry = { node, marker, value: node.lastChild, mounted: false, text: null };
    nodes.set(place.id, entry);
    return entry;
  }

  function layout() {
    const { clientWidth: width, clientHeight: height } = container;
    const taken = [];
    for (const element of [header, timebar, card, map.getContainer().querySelector('.maplibregl-ctrl-bottom-right')]) {
      const r = element.getBoundingClientRect();
      if (r.width && r.height) taken.push([r.left, r.top, r.right, r.bottom]);
    }
    const tall = narrow.matches ? TOUCH_HEIGHT : PILL_HEIGHT;
    const shown = new Map();
    for (const { place, text } of candidates) {
      const { x, y } = map.project([place.lon, place.lat]);
      const half =
        (textWidth(NAME_FONT, place.name) + textWidth(VALUE_FONT, text) + PILL_GAP) / 2 + PILL_PADDING;
      if (x < 0 || x > width) continue;
      const reach = half + PILL_MARGIN;
      // A pill near a side edge slides inward rather than being cut off.
      const shift = Math.round(clamp(x, reach, width - reach) - x);
      const box = [x + shift - reach, y - tall / 2 - PILL_MARGIN, x + shift + reach, y + tall / 2 + PILL_MARGIN];
      if (box[1] < 0 || box[3] > height) continue;
      if (taken.some((t) => overlaps(box, t))) continue;
      taken.push(box);
      shown.set(place.id, { place, text, shift });
    }

    for (const [id, entry] of nodes) {
      if (entry.mounted && !shown.has(id)) {
        entry.marker.remove();
        entry.mounted = false;
      }
    }
    for (const { place, text, shift } of shown.values()) {
      const entry = pillNode(place);
      if (entry.text !== text) {
        entry.value.textContent = text;
        entry.node.setAttribute('aria-label', `${place.name}, ${place.state}: ${text}`);
        entry.text = text;
      }
      entry.node.setAttribute('aria-pressed', String(place.id === view.selectedId));
      entry.marker.setOffset([shift, 0]);
      if (!entry.mounted) {
        entry.marker.addTo(map);
        entry.mounted = true;
      }
    }
    clearBasemap(shown);
  }

  /** Keep basemap names from printing under, or repeating, the pills. */
  function clearBasemap(shown) {
    const source = map.getSource('pill-space');
    if (!source) return;
    const list = [...shown.values()];
    const key = list.map((s) => `${s.place.id}${s.text}`).join();
    if (key !== reserved) {
      reserved = key;
      source.setData({
        type: 'FeatureCollection',
        features: list.map(({ place, text }) => ({
          type: 'Feature',
          geometry: { type: 'Point', coordinates: [place.lon, place.lat] },
          properties: { text: `${place.name} ${text}` },
        })),
      });
    }
    const names = [...new Set(list.map((s) => s.place.basemapName ?? s.place.name))].sort();
    if (names.join() === hiddenNames) return;
    hiddenNames = names.join();
    for (const [id, filter] of labelFilters) {
      map.setFilter(
        id,
        names.length ? ['all', filter, ['match', ['get', 'name'], names, false, true]] : filter
      );
    }
  }

  function addLayers() {
    const { layers } = map.getStyle();
    const water = layers.find((l) => l.id === 'water') ?? layers.find((l) => l.id === 'waterway');
    const lines = layers.find(
      (l) => l['source-layer'] === 'transportation' || l['source-layer'] === 'boundary' || l.type === 'symbol'
    );

    map.addSource('terrain-dem', {
      type: 'raster-dem',
      tiles: [TERRAIN_TILES],
      encoding: 'terrarium',
      tileSize: 256,
      maxzoom: 15,
    });
    map.addLayer(
      {
        id: 'terrain-hillshade',
        type: 'hillshade',
        source: 'terrain-dem',
        paint: {
          'hillshade-exaggeration': 0.42,
          'hillshade-shadow-color': '#64748b',
          'hillshade-highlight-color': '#ffffff',
          'hillshade-accent-color': '#475569',
        },
      },
      water?.id
    );
    map.addLayer(weather, lines?.id);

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
        'text-max-width': 40,
        'text-padding': 10,
        'text-allow-overlap': true,
      },
      paint: { 'text-opacity': 0 },
    });
    layout();
  }

  map.once('style.load', addLayers);
  map.on('move', layout);
  map.on('resize', layout);
  // Pill widths depend on the web fonts.
  document.fonts.addEventListener('loadingdone', () => {
    widths.clear();
    layout();
  });
  map.on('click', (event) => {
    if (event.originalEvent.target.closest('.pill, .map-pin')) return;
    const { lat, lng } = event.lngLat.wrap();
    onSelect({ lat, lon: lng });
  });

  return {
    update(next) {
      const changed =
        !view ||
        view.mode !== next.mode ||
        view.percentile !== next.percentile ||
        view.frame !== next.frame ||
        view.selectedId !== next.selectedId;
      view = next;
      weather.setState(next);
      if (changed) refresh();
      // The panels may have resized even when the forecast did not.
      else layout();
    },

    samplePoint: (lat, lon) => weather.samplePoint(lat, lon),

    /** Mark a clicked spot, or clear the mark with null. */
    setPin(at) {
      pin?.remove();
      if (!at) return;
      if (!pin) {
        const node = document.createElement('div');
        node.className = 'map-pin';
        pin = new maplibregl.Marker({ element: node });
      }
      pin.setLngLat([at.lon, at.lat]).addTo(map);
    },

    /** Pan so the point is not hidden behind the card. */
    reveal(lat, lon, card) {
      const { x, y } = map.project([lon, lat]);
      if (x < card.left - 40 || x > card.right || y < card.top - 40 || y > card.bottom) return;
      const sheet = card.width > container.clientWidth / 2;
      const target = sheet ? [x, Math.max(120, card.top / 2 + 40)] : [card.left / 2, y];
      map.panBy([x - target[0], y - target[1]], { duration: 300 });
    },

    focusPlace(id) {
      nodes.get(id)?.node.focus({ preventScroll: true });
    },
  };
}
