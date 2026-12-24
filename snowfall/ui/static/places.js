/**
 * Curated winter cities and mountain passes in the USA and southern Canada, for snow.immemorized.com.
 * `priority` (1 = highest) breaks ties when map pills compete for space.
 * `basemapName` is the basemap's spelling where it differs from the pill's.
 */

export const US_PLACES = [
  // ---------------------------------------------------------------------------
  // Mountain passes (priority 1-2)
  // ---------------------------------------------------------------------------
  { "id": "donner-pass-ca", "name": "Donner Pass", "state": "CA", "lat": 39.3176, "lon": -120.3269, "elev_ft": 7056, "kind": "pass", "priority": 1 },
  { "id": "echo-summit-ca", "name": "Echo Summit", "state": "CA", "lat": 38.8135, "lon": -120.0305, "elev_ft": 7382, "kind": "pass", "priority": 2 },
  { "id": "tioga-pass-ca", "name": "Tioga Pass", "state": "CA", "lat": 37.9108, "lon": -119.2579, "elev_ft": 9943, "kind": "pass", "priority": 2 },
  { "id": "snoqualmie-pass-wa", "name": "Snoqualmie Pass", "state": "WA", "lat": 47.4204, "lon": -121.4139, "elev_ft": 3022, "kind": "pass", "priority": 1 },
  { "id": "stevens-pass-wa", "name": "Stevens Pass", "state": "WA", "lat": 47.7448, "lon": -121.0890, "elev_ft": 4061, "kind": "pass", "priority": 1 },
  { "id": "white-pass-wa", "name": "White Pass", "state": "WA", "lat": 46.6384, "lon": -121.3895, "elev_ft": 4500, "kind": "pass", "priority": 2 },
  { "id": "santiam-pass-or", "name": "Santiam Pass", "state": "OR", "lat": 44.4265, "lon": -121.8606, "elev_ft": 4817, "kind": "pass", "priority": 2 },
  { "id": "government-camp-or", "name": "Government Camp", "state": "OR", "lat": 45.3046, "lon": -121.7556, "elev_ft": 3980, "kind": "pass", "priority": 2 },
  { "id": "parleys-summit-ut", "name": "Parleys Summit", "state": "UT", "lat": 40.7524, "lon": -111.6188, "elev_ft": 7120, "kind": "pass", "priority": 1 },
  { "id": "little-cottonwood-ut", "name": "Little Cottonwood", "state": "UT", "lat": 40.5888, "lon": -111.6378, "elev_ft": 8530, "kind": "pass", "priority": 1 },
  { "id": "teton-pass-wy", "name": "Teton Pass", "state": "WY", "lat": 43.4974, "lon": -110.9558, "elev_ft": 8431, "kind": "pass", "priority": 1 },
  { "id": "togwotee-pass-wy", "name": "Togwotee Pass", "state": "WY", "lat": 43.7519, "lon": -110.0724, "elev_ft": 9658, "kind": "pass", "priority": 2 },
  { "id": "eisenhower-tunnel-co", "name": "Eisenhower Tunnel", "state": "CO", "lat": 39.6797, "lon": -105.9186, "elev_ft": 11158, "kind": "pass", "priority": 1 },
  { "id": "vail-pass-co", "name": "Vail Pass", "state": "CO", "lat": 39.5308, "lon": -106.2164, "elev_ft": 10662, "kind": "pass", "priority": 1 },
  { "id": "berthoud-pass-co", "name": "Berthoud Pass", "state": "CO", "lat": 39.7983, "lon": -105.7775, "elev_ft": 11307, "kind": "pass", "priority": 2 },
  { "id": "wolf-creek-pass-co", "name": "Wolf Creek Pass", "state": "CO", "lat": 37.4847, "lon": -106.8017, "elev_ft": 10857, "kind": "pass", "priority": 1 },
  { "id": "rabbit-ears-pass-co", "name": "Rabbit Ears Pass", "state": "CO", "lat": 40.3869, "lon": -106.6114, "elev_ft": 9426, "kind": "pass", "priority": 2 },
  { "id": "red-mountain-pass-co", "name": "Red Mountain Pass", "state": "CO", "lat": 37.8994, "lon": -107.7117, "elev_ft": 11018, "kind": "pass", "priority": 2 },
  { "id": "lookout-pass-id", "name": "Lookout Pass", "state": "ID", "lat": 47.4547, "lon": -115.6988, "elev_ft": 4710, "kind": "pass", "priority": 1 },
  { "id": "marias-pass-mt", "name": "Marias Pass", "state": "MT", "lat": 48.3161, "lon": -113.3564, "elev_ft": 5213, "kind": "pass", "priority": 2 },
  { "id": "bozeman-pass-mt", "name": "Bozeman Pass", "state": "MT", "lat": 45.6683, "lon": -110.8058, "elev_ft": 5712, "kind": "pass", "priority": 2 },
  { "id": "franconia-notch-nh", "name": "Franconia Notch", "state": "NH", "lat": 44.1603, "lon": -71.6820, "elev_ft": 1775, "kind": "pass", "priority": 2 },
  { "id": "pinkham-notch-nh", "name": "Pinkham Notch", "state": "NH", "lat": 44.2573, "lon": -71.2531, "elev_ft": 2032, "kind": "pass", "priority": 2 },
  { "id": "mount-washington-nh", "name": "Mt Washington", "state": "NH", "lat": 44.2706, "lon": -71.3033, "elev_ft": 6288, "kind": "pass", "priority": 1 },
  { "id": "smugglers-notch-vt", "name": "Smugglers' Notch", "state": "VT", "lat": 44.5570, "lon": -72.7907, "elev_ft": 2162, "kind": "pass", "priority": 2 },
  { "id": "appalachian-gap-vt", "name": "Appalachian Gap", "state": "VT", "lat": 44.2053, "lon": -72.9301, "elev_ft": 2365, "kind": "pass", "priority": 2 },
  { "id": "sherburne-pass-vt", "name": "Sherburne Pass", "state": "VT", "lat": 43.6634, "lon": -72.8268, "elev_ft": 2150, "kind": "pass", "priority": 2 },
  { "id": "lake-placid-ny", "name": "Lake Placid", "state": "NY", "lat": 44.2795, "lon": -73.9799, "elev_ft": 1857, "kind": "pass", "priority": 1 },

  // ---------------------------------------------------------------------------
  // West Coast & Sierra
  // ---------------------------------------------------------------------------
  { "id": "seattle-wa", "name": "Seattle", "state": "WA", "lat": 47.6062, "lon": -122.3321, "elev_ft": 184, "kind": "city", "priority": 1 },
  { "id": "portland-or", "name": "Portland", "state": "OR", "lat": 45.5152, "lon": -122.6784, "elev_ft": 50, "kind": "city", "priority": 1 },
  { "id": "spokane-wa", "name": "Spokane", "state": "WA", "lat": 47.6588, "lon": -117.4260, "elev_ft": 1843, "kind": "city", "priority": 2 },
  { "id": "bend-or", "name": "Bend", "state": "OR", "lat": 44.0582, "lon": -121.3153, "elev_ft": 3623, "kind": "city", "priority": 2 },
  { "id": "san-francisco-ca", "name": "San Francisco", "state": "CA", "lat": 37.7749, "lon": -122.4194, "elev_ft": 52, "kind": "city", "priority": 1 },
  { "id": "sacramento-ca", "name": "Sacramento", "state": "CA", "lat": 38.5816, "lon": -121.4944, "elev_ft": 30, "kind": "city", "priority": 2 },
  { "id": "reno-nv", "name": "Reno", "state": "NV", "lat": 39.5296, "lon": -119.8138, "elev_ft": 4505, "kind": "city", "priority": 1 },
  { "id": "truckee-ca", "name": "Truckee", "state": "CA", "lat": 39.3280, "lon": -120.1833, "elev_ft": 5817, "kind": "city", "priority": 2 },
  { "id": "south-lake-tahoe-ca", "name": "S. Lake Tahoe", "basemapName": "South Lake Tahoe", "state": "CA", "lat": 38.9399, "lon": -119.9772, "elev_ft": 6237, "kind": "city", "priority": 2 },
  { "id": "mammoth-lakes-ca", "name": "Mammoth Lakes", "state": "CA", "lat": 37.6485, "lon": -118.9721, "elev_ft": 7880, "kind": "city", "priority": 1 },
  { "id": "flagstaff-az", "name": "Flagstaff", "state": "AZ", "lat": 35.1983, "lon": -111.6513, "elev_ft": 6910, "kind": "city", "priority": 1 },

  // ---------------------------------------------------------------------------
  // Intermountain West & Rockies
  // ---------------------------------------------------------------------------
  { "id": "salt-lake-city-ut", "name": "Salt Lake City", "state": "UT", "lat": 40.7608, "lon": -111.8910, "elev_ft": 4226, "kind": "city", "priority": 1 },
  { "id": "park-city-ut", "name": "Park City", "state": "UT", "lat": 40.6461, "lon": -111.4980, "elev_ft": 7000, "kind": "city", "priority": 2 },
  { "id": "boise-id", "name": "Boise", "state": "ID", "lat": 43.6150, "lon": -116.2023, "elev_ft": 2730, "kind": "city", "priority": 1 },
  { "id": "sun-valley-id", "name": "Sun Valley", "state": "ID", "lat": 43.6971, "lon": -114.3517, "elev_ft": 5920, "kind": "city", "priority": 2 },
  { "id": "jackson-wy", "name": "Jackson", "state": "WY", "lat": 43.4799, "lon": -110.7624, "elev_ft": 6237, "kind": "city", "priority": 1 },
  { "id": "bozeman-mt", "name": "Bozeman", "state": "MT", "lat": 45.6770, "lon": -111.0429, "elev_ft": 4820, "kind": "city", "priority": 1 },
  { "id": "missoula-mt", "name": "Missoula", "state": "MT", "lat": 46.8721, "lon": -113.9940, "elev_ft": 3209, "kind": "city", "priority": 2 },
  { "id": "kalispell-mt", "name": "Kalispell", "state": "MT", "lat": 48.1920, "lon": -114.3168, "elev_ft": 2956, "kind": "city", "priority": 2 },
  { "id": "billings-mt", "name": "Billings", "state": "MT", "lat": 45.7833, "lon": -108.5007, "elev_ft": 3123, "kind": "city", "priority": 2 },
  { "id": "denver-co", "name": "Denver", "state": "CO", "lat": 39.7392, "lon": -104.9903, "elev_ft": 5280, "kind": "city", "priority": 1 },
  { "id": "boulder-co", "name": "Boulder", "state": "CO", "lat": 40.0150, "lon": -105.2705, "elev_ft": 5328, "kind": "city", "priority": 2 },
  { "id": "aspen-co", "name": "Aspen", "state": "CO", "lat": 39.1911, "lon": -106.8175, "elev_ft": 7908, "kind": "city", "priority": 2 },
  { "id": "steamboat-springs-co", "name": "Steamboat", "basemapName": "Steamboat Springs", "state": "CO", "lat": 40.4850, "lon": -106.8317, "elev_ft": 6732, "kind": "city", "priority": 2 },
  { "id": "durango-co", "name": "Durango", "state": "CO", "lat": 37.2753, "lon": -107.8801, "elev_ft": 6512, "kind": "city", "priority": 2 },
  { "id": "santa-fe-nm", "name": "Santa Fe", "state": "NM", "lat": 35.6870, "lon": -105.9378, "elev_ft": 7199, "kind": "city", "priority": 1 },
  { "id": "cheyenne-wy", "name": "Cheyenne", "state": "WY", "lat": 41.1400, "lon": -104.8202, "elev_ft": 6062, "kind": "city", "priority": 2 },
  { "id": "casper-wy", "name": "Casper", "state": "WY", "lat": 42.8501, "lon": -106.3252, "elev_ft": 5150, "kind": "city", "priority": 2 },
  { "id": "rapid-city-sd", "name": "Rapid City", "state": "SD", "lat": 44.0805, "lon": -103.2310, "elev_ft": 3202, "kind": "city", "priority": 1 },

  // ---------------------------------------------------------------------------
  // Plains & Midwest
  // ---------------------------------------------------------------------------
  { "id": "fargo-nd", "name": "Fargo", "state": "ND", "lat": 46.8772, "lon": -96.7898, "elev_ft": 902, "kind": "city", "priority": 1 },
  { "id": "bismarck-nd", "name": "Bismarck", "state": "ND", "lat": 46.8083, "lon": -100.7837, "elev_ft": 1686, "kind": "city", "priority": 2 },
  { "id": "sioux-falls-sd", "name": "Sioux Falls", "state": "SD", "lat": 43.5460, "lon": -96.7313, "elev_ft": 1463, "kind": "city", "priority": 2 },
  { "id": "omaha-ne", "name": "Omaha", "state": "NE", "lat": 41.2565, "lon": -95.9345, "elev_ft": 1090, "kind": "city", "priority": 1 },
  { "id": "kansas-city-mo", "name": "Kansas City", "state": "MO", "lat": 39.0997, "lon": -94.5786, "elev_ft": 909, "kind": "city", "priority": 1 },
  { "id": "des-moines-ia", "name": "Des Moines", "state": "IA", "lat": 41.5868, "lon": -93.6250, "elev_ft": 955, "kind": "city", "priority": 1 },
  { "id": "minneapolis-mn", "name": "Minneapolis", "state": "MN", "lat": 44.9778, "lon": -93.2650, "elev_ft": 830, "kind": "city", "priority": 1 },
  { "id": "duluth-mn", "name": "Duluth", "state": "MN", "lat": 46.7867, "lon": -92.1005, "elev_ft": 699, "kind": "city", "priority": 1 },
  { "id": "marquette-mi", "name": "Marquette", "state": "MI", "lat": 46.5436, "lon": -87.3954, "elev_ft": 663, "kind": "city", "priority": 1 },
  { "id": "green-bay-wi", "name": "Green Bay", "state": "WI", "lat": 44.5133, "lon": -88.0133, "elev_ft": 591, "kind": "city", "priority": 2 },
  { "id": "milwaukee-wi", "name": "Milwaukee", "state": "WI", "lat": 43.0389, "lon": -87.9065, "elev_ft": 617, "kind": "city", "priority": 1 },
  { "id": "chicago-il", "name": "Chicago", "state": "IL", "lat": 41.8781, "lon": -87.6298, "elev_ft": 597, "kind": "city", "priority": 1 },
  { "id": "st-louis-mo", "name": "St. Louis", "state": "MO", "lat": 38.6270, "lon": -90.1994, "elev_ft": 466, "kind": "city", "priority": 2 },
  { "id": "detroit-mi", "name": "Detroit", "state": "MI", "lat": 42.3314, "lon": -83.0458, "elev_ft": 600, "kind": "city", "priority": 1 },
  { "id": "grand-rapids-mi", "name": "Grand Rapids", "state": "MI", "lat": 42.9634, "lon": -85.6681, "elev_ft": 653, "kind": "city", "priority": 2 },
  { "id": "cleveland-oh", "name": "Cleveland", "state": "OH", "lat": 41.4993, "lon": -81.6944, "elev_ft": 653, "kind": "city", "priority": 1 },
  { "id": "columbus-oh", "name": "Columbus", "state": "OH", "lat": 39.9612, "lon": -82.9988, "elev_ft": 902, "kind": "city", "priority": 2 },

  // ---------------------------------------------------------------------------
  // Great Lakes, Northeast & Mid-Atlantic
  // ---------------------------------------------------------------------------
  { "id": "erie-pa", "name": "Erie", "state": "PA", "lat": 42.1292, "lon": -80.0851, "elev_ft": 732, "kind": "city", "priority": 2 },
  { "id": "buffalo-ny", "name": "Buffalo", "state": "NY", "lat": 42.8864, "lon": -78.8784, "elev_ft": 600, "kind": "city", "priority": 1 },
  { "id": "rochester-ny", "name": "Rochester", "state": "NY", "lat": 43.1566, "lon": -77.6088, "elev_ft": 505, "kind": "city", "priority": 2 },
  { "id": "syracuse-ny", "name": "Syracuse", "state": "NY", "lat": 43.0481, "lon": -76.1474, "elev_ft": 407, "kind": "city", "priority": 2 },
  { "id": "watertown-ny", "name": "Watertown", "state": "NY", "lat": 43.9748, "lon": -75.9108, "elev_ft": 469, "kind": "city", "priority": 2 },
  { "id": "albany-ny", "name": "Albany", "state": "NY", "lat": 42.6526, "lon": -73.7562, "elev_ft": 141, "kind": "city", "priority": 2 },
  { "id": "burlington-vt", "name": "Burlington", "state": "VT", "lat": 44.4759, "lon": -73.2121, "elev_ft": 200, "kind": "city", "priority": 1 },
  { "id": "montpelier-vt", "name": "Montpelier", "state": "VT", "lat": 44.2601, "lon": -72.5754, "elev_ft": 597, "kind": "city", "priority": 2 },
  { "id": "portland-me", "name": "Portland", "state": "ME", "lat": 43.6591, "lon": -70.2568, "elev_ft": 62, "kind": "city", "priority": 1 },
  { "id": "bangor-me", "name": "Bangor", "state": "ME", "lat": 44.8012, "lon": -68.7778, "elev_ft": 118, "kind": "city", "priority": 1 },
  { "id": "concord-nh", "name": "Concord", "state": "NH", "lat": 43.2081, "lon": -71.5376, "elev_ft": 289, "kind": "city", "priority": 2 },
  { "id": "boston-ma", "name": "Boston", "state": "MA", "lat": 42.3601, "lon": -71.0589, "elev_ft": 141, "kind": "city", "priority": 1 },
  { "id": "new-york-ny", "name": "New York", "state": "NY", "lat": 40.7128, "lon": -74.0060, "elev_ft": 33, "kind": "city", "priority": 1 },
  { "id": "philadelphia-pa", "name": "Philadelphia", "state": "PA", "lat": 39.9526, "lon": -75.1652, "elev_ft": 39, "kind": "city", "priority": 2 },
  { "id": "pittsburgh-pa", "name": "Pittsburgh", "state": "PA", "lat": 40.4406, "lon": -79.9959, "elev_ft": 730, "kind": "city", "priority": 1 },
  { "id": "washington-dc", "name": "Washington", "state": "DC", "lat": 38.9072, "lon": -77.0369, "elev_ft": 72, "kind": "city", "priority": 1 },
  { "id": "charleston-wv", "name": "Charleston", "state": "WV", "lat": 38.3498, "lon": -81.6326, "elev_ft": 601, "kind": "city", "priority": 1 },

  // ---------------------------------------------------------------------------
  // Southern Canada (state holds the province code)
  // ---------------------------------------------------------------------------
  { "id": "rogers-pass-bc", "name": "Rogers Pass", "state": "BC", "lat": 51.2999, "lon": -117.5189, "elev_ft": 4331, "kind": "pass", "priority": 1 },
  { "id": "whistler-bc", "name": "Whistler", "state": "BC", "lat": 50.1182, "lon": -122.9540, "elev_ft": 2208, "kind": "city", "priority": 1 },
  { "id": "revelstoke-bc", "name": "Revelstoke", "state": "BC", "lat": 50.9971, "lon": -118.1953, "elev_ft": 1506, "kind": "city", "priority": 2 },
  { "id": "kelowna-bc", "name": "Kelowna", "state": "BC", "lat": 49.8831, "lon": -119.4857, "elev_ft": 1148, "kind": "city", "priority": 2 },
  { "id": "prince-george-bc", "name": "Prince George", "state": "BC", "lat": 53.9166, "lon": -122.7530, "elev_ft": 1896, "kind": "city", "priority": 2 },
  { "id": "banff-ab", "name": "Banff", "state": "AB", "lat": 51.1762, "lon": -115.5698, "elev_ft": 4554, "kind": "city", "priority": 1 },
  { "id": "jasper-ab", "name": "Jasper", "state": "AB", "lat": 52.8795, "lon": -118.0804, "elev_ft": 3484, "kind": "city", "priority": 2 },
  { "id": "calgary-ab", "name": "Calgary", "state": "AB", "lat": 51.0501, "lon": -114.0853, "elev_ft": 3438, "kind": "city", "priority": 1 },
  { "id": "thunder-bay-on", "name": "Thunder Bay", "state": "ON", "lat": 48.3820, "lon": -89.2502, "elev_ft": 617, "kind": "city", "priority": 1 },
  { "id": "sault-ste-marie-on", "name": "Sault Ste. Marie", "state": "ON", "lat": 46.5168, "lon": -84.3333, "elev_ft": 610, "kind": "city", "priority": 2 },
  { "id": "ottawa-on", "name": "Ottawa", "state": "ON", "lat": 45.4112, "lon": -75.6981, "elev_ft": 233, "kind": "city", "priority": 1 },
  { "id": "mont-tremblant-qc", "name": "Mont-Tremblant", "state": "QC", "lat": 46.2127, "lon": -74.5844, "elev_ft": 843, "kind": "city", "priority": 2 },
  { "id": "montreal-qc", "name": "Montréal", "state": "QC", "lat": 45.5088, "lon": -73.5878, "elev_ft": 118, "kind": "city", "priority": 1 },
  { "id": "quebec-city-qc", "name": "Québec City", "basemapName": "Québec", "state": "QC", "lat": 46.8123, "lon": -71.2145, "elev_ft": 177, "kind": "city", "priority": 1 }
];
