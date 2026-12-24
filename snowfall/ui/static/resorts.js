/** The ski site's resorts as places, loaded from the forecast summary on first use. */

let resorts = null;

export function loadResorts() {
  resorts ??= fetch('/api/conus/summary')
    .then((response) => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return response.json();
    })
    .then((rows) =>
      rows.map(({ slug, name, state, lat, lon, mid_ft }) => ({
        id: slug,
        name,
        state,
        lat,
        lon,
        elev_ft: mid_ft,
        kind: 'resort',
      })),
    )
    .catch((error) => {
      resorts = null;
      throw error;
    });
  return resorts;
}
