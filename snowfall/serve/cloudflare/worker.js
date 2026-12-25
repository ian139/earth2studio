/**
 * Cloudflare Worker for Snowfall Studio (snow.immemorized.com).
 *
 * Static UI assets (/about, /styles.css, /app.js, ...) are served directly from
 * Cloudflare's edge via Workers Static Assets, unknown paths as 404.html.
 * Requests under /api/* hit this Worker first so extensionless API endpoints map
 * cleanly to pre-built JSON files with explicit Content-Type and Cache-Control
 * headers. So does /, whose head tags name the place of a shared link (?p=, ?r=).
 * /vendor/* files are version-pinned, so they are cached for a year.
 */

const JSON_ROUTES = new Map([
  ["/api/health", { asset: "/api/health.json", cache: "no-store" }],
]);

const CONUS_LATEST_CACHE = "public, max-age=60, stale-while-revalidate=300";
const CONUS_IMMUTABLE_CACHE = "public, max-age=31536000, immutable";
const SLUG_RE = /^[A-Za-z0-9][A-Za-z0-9._-]*$/;
const ID_RE = /^[A-Za-z0-9_]+$/;
const DEM_PATH_RE = /^\/api\/dem\/(\d{1,2})\/(\d+)\/(\d+)$/;
const TERRARIUM_ORIGIN = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium";
let cachedCycle = { path: null, exp: 0 };

function jsonError(error, status, extraHeaders = {}) {
  return new Response(JSON.stringify({ error }), {
    status,
    headers: {
      "content-type": "application/json; charset=utf-8",
      "cache-control": "no-store",
      ...extraHeaders,
    },
  });
}

function isSafeRelPath(rel) {
  if (!rel || typeof rel !== "string" || rel.includes("\0") || rel.includes("\\") || rel.startsWith("/")) {
    return false;
  }
  const parts = rel.split("/");
  return parts.every((p) => p.length > 0 && p !== "." && p !== "..");
}

function acceptsGzip(request) {
  const header = request.headers.get("accept-encoding") || "";
  for (const part of header.split(",")) {
    const [encoding, ...params] = part.trim().toLowerCase().split(";");
    if (encoding.trim() !== "gzip") continue;
    for (const p of params) {
      const trimmed = p.trim();
      if (trimmed.startsWith("q=")) {
        const q = Number.parseFloat(trimmed.slice(2));
        return Number.isFinite(q) && q > 0;
      }
    }
    return true;
  }
  return false;
}

async function fetchConusObject(key, request, url, env) {
  if (env.CONUS_BUCKET) {
    if (request.method === "HEAD") {
      const head = await env.CONUS_BUCKET.head(key);
      return head ? new Response(null, { status: 200 }) : null;
    }
    const obj = await env.CONUS_BUCKET.get(key);
    if (!obj) return null;
    return new Response(obj.body, { status: 200 });
  }
  const assetKey = key === "latest.json" ? "/api/latest.json" : `/${key}`;
  const assetResp = await env.ASSETS.fetch(new Request(new URL(assetKey, url.origin), { method: request.method }));
  return assetResp.ok ? assetResp : null;
}

async function resolveActiveCyclePath(request, url, env) {
  const now = Date.now();
  if (cachedCycle.path && now < cachedCycle.exp) return cachedCycle.path;
  const resp = await fetchConusObject("latest.json", new Request(url.origin, { method: "GET" }), url, env);
  if (!resp) return null;
  let latest;
  try {
    latest = await resp.json();
  } catch {
    return null;
  }
  const cyclePath = latest?.path || (latest?.cycle_id ? `cycles/${latest.cycle_id}` : null);
  if (!isSafeRelPath(cyclePath)) return null;
  cachedCycle = { path: cyclePath, exp: now + 30_000 };
  return cyclePath;
}

async function serveConusBinary(key, request, url, env, ctx) {
  const isVersioned = url.pathname.startsWith("/cycles/") || url.searchParams.has("v");
  const cacheControl = isVersioned ? CONUS_IMMUTABLE_CACHE : CONUS_LATEST_CACHE;
  const gzipOk = acceptsGzip(request);
  const canCache = request.method === "GET" && typeof caches !== "undefined" && caches.default;
  // Store raw .bin.gz bytes without Content-Encoding so caches.default never re-gzips on put/match.
  const cacheKey = canCache ? new Request(`${url.origin}${url.pathname}${url.search}`) : null;
  let body = null;
  if (cacheKey) {
    const hit = await caches.default.match(cacheKey);
    if (hit) body = hit.body;
  }
  if (!body) {
    const resp = await fetchConusObject(key, request, url, env);
    if (!resp) return jsonError("Artifact unavailable", 404);
    if (request.method === "HEAD") {
      const headers = new Headers();
      headers.set("content-type", "application/octet-stream");
      headers.set("cache-control", cacheControl);
      headers.set("vary", "Accept-Encoding");
      headers.set("content-encoding", "gzip");
      return new Response(null, { status: 200, headers, encodeBody: "manual" });
    }
    if (cacheKey && ctx && resp.body) {
      const [toCache, toSend] = resp.body.tee();
      const cacheResp = new Response(toCache, {
        status: 200,
        headers: {
          "content-type": "application/octet-stream",
          "cache-control": cacheControl,
        },
      });
      ctx.waitUntil(caches.default.put(cacheKey, cacheResp));
      body = toSend;
    } else {
      body = resp.body;
    }
  }
  const headers = new Headers();
  headers.set("content-type", "application/octet-stream");
  headers.set("cache-control", cacheControl);
  headers.set("vary", "Accept-Encoding");
  if (gzipOk) {
    headers.set("content-encoding", "gzip");
    return new Response(body, { status: 200, headers, encodeBody: "manual" });
  }
  if (typeof DecompressionStream === "function" && body) {
    return new Response(body.pipeThrough(new DecompressionStream("gzip")), { status: 200, headers });
  }
  headers.set("content-encoding", "gzip");
  return new Response(body, { status: 200, headers, encodeBody: "manual" });
}

async function handleConusRoute(request, url, env, ctx) {
  if (request.method !== "GET" && request.method !== "HEAD") {
    return jsonError("Method not allowed", 405, { allow: "GET, HEAD" });
  }

  if (url.pathname === "/api/latest.json") {
    const resp = await fetchConusObject("latest.json", request, url, env);
    if (!resp) return jsonError("Artifact unavailable", 404);
    const headers = new Headers();
    headers.set("content-type", "application/json; charset=utf-8");
    headers.set("cache-control", CONUS_LATEST_CACHE);
    return new Response(request.method === "HEAD" ? null : resp.body, { status: 200, headers });
  }

  if (url.pathname.startsWith("/cycles/")) {
    const key = url.pathname.slice(1);
    if (!isSafeRelPath(key)) return jsonError("Invalid path", 400);
    if (key.endsWith(".bin.gz") || key.endsWith(".gz")) {
      return serveConusBinary(key, request, url, env, ctx);
    }
    const resp = await fetchConusObject(key, request, url, env);
    if (!resp) return jsonError("Artifact unavailable", 404);
    const headers = new Headers();
    headers.set(
      "content-type",
      key.endsWith(".json") ? "application/json; charset=utf-8" : "application/octet-stream",
    );
    headers.set("cache-control", CONUS_IMMUTABLE_CACHE);
    return new Response(request.method === "HEAD" ? null : resp.body, { status: 200, headers });
  }

  if (!url.pathname.startsWith("/api/conus/")) return null;
  const sub = url.pathname.slice("/api/conus/".length);

  if (sub === "manifest" || sub === "summary") {
    const cyclePath = await resolveActiveCyclePath(request, url, env);
    if (!cyclePath) return jsonError("CONUS unavailable", 404);
    const resp = await fetchConusObject(`${cyclePath}/${sub}.json`, request, url, env);
    if (!resp) return jsonError("Artifact unavailable", 404);
    const headers = new Headers();
    headers.set("content-type", "application/json; charset=utf-8");
    headers.set("cache-control", CONUS_LATEST_CACHE);
    return new Response(request.method === "HEAD" ? null : resp.body, { status: 200, headers });
  }

  if (sub === "scorecard") {
    const resp = await env.ASSETS.fetch(
      new Request(new URL("/api/conus/scorecard.json", url.origin), { method: request.method }),
    );
    if (!resp.ok) return jsonError("Artifact unavailable", 404);
    const headers = new Headers();
    headers.set("content-type", "application/json; charset=utf-8");
    headers.set("cache-control", CONUS_LATEST_CACHE);
    return new Response(request.method === "HEAD" ? null : resp.body, { status: 200, headers });
  }

  if (sub.startsWith("resort/")) {
    const slug = sub.slice("resort/".length);
    if (!SLUG_RE.test(slug) || slug.includes("..")) return jsonError("Invalid resort slug", 400);
    const cyclePath = await resolveActiveCyclePath(request, url, env);
    if (!cyclePath) return jsonError("CONUS unavailable", 404);
    const resp = await fetchConusObject(`${cyclePath}/resorts/${slug}.json`, request, url, env);
    if (!resp) return jsonError("Artifact unavailable", 404);
    const headers = new Headers();
    headers.set("content-type", "application/json; charset=utf-8");
    headers.set("cache-control", CONUS_LATEST_CACHE);
    return new Response(request.method === "HEAD" ? null : resp.body, { status: 200, headers });
  }

  if (sub.startsWith("grid/")) {
    const parts = sub.slice("grid/".length).split("/");
    if (parts.length !== 2 || !parts[1].endsWith(".bin")) return jsonError("Invalid grid path", 400);
    const [gridId, layerBin] = parts;
    const layer = layerBin.slice(0, -4);
    if (!ID_RE.test(gridId) || !ID_RE.test(layer)) return jsonError("Invalid grid path", 400);
    const cyclePath = await resolveActiveCyclePath(request, url, env);
    if (!cyclePath) return jsonError("CONUS unavailable", 404);
    return serveConusBinary(`${cyclePath}/${gridId}/${layer}.bin.gz`, request, url, env, ctx);
  }

  return jsonError("Not found", 404);
}

/** Head tags prebuilt for the place or resort in the address; null for a plain or unknown one. */
async function shareTags(url, env) {
  for (const kind of ["p", "r"]) {
    const id = url.searchParams.get(kind);
    if (!id || !SLUG_RE.test(id)) continue;
    const resp = await env.ASSETS.fetch(new Request(new URL(`/share/${kind}/${id}.json`, url.origin)));
    if (resp.ok) return resp.json();
  }
  return null;
}

async function serveHome(request, url, env) {
  const tags = url.search && (request.method === "GET" || request.method === "HEAD")
    ? await shareTags(url, env)
    : null;
  if (!tags) return env.ASSETS.fetch(request);

  // Without the browser's validators: index.html can be unchanged while its tags are not.
  const page = await env.ASSETS.fetch(new Request(new URL("/", url.origin), { method: request.method }));
  const headers = new Headers(page.headers);
  headers.delete("etag");
  headers.delete("last-modified");
  headers.set("cache-control", "public, max-age=300");

  const content = (value) => ({ element: (el) => el.setAttribute("content", value) });
  const rewriter = new HTMLRewriter()
    .on("title", { element: (el) => el.setInnerContent(tags.title) })
    .on('meta[name="description"]', content(tags.description))
    .on('meta[property="og:title"]', content(tags.title))
    .on('meta[property="og:description"]', content(tags.description))
    .on('meta[property="og:url"]', content(tags.url))
    .on('link[rel="canonical"]', { element: (el) => el.setAttribute("href", tags.canonical) });
  // A publish whose cards failed leaves the home image in place.
  if (tags.image) rewriter.on('meta[property="og:image"]', content(tags.image));
  return rewriter.transform(new Response(page.body, { status: page.status, headers }));
}

async function serveDemTile(match, request, url, env, ctx) {
  if (request.method !== "GET" && request.method !== "HEAD") {
    return jsonError("Method not allowed", 405, { allow: "GET, HEAD" });
  }
  const z = Number.parseInt(match[1], 10);
  const x = Number.parseInt(match[2], 10);
  const y = Number.parseInt(match[3], 10);
  const maxTile = 1 << z;
  if (!Number.isInteger(z) || z < 0 || z > 12 || x < 0 || x >= maxTile || y < 0 || y >= maxTile) {
    return jsonError("Invalid DEM tile", 400);
  }
  if (z <= 5) {
    const assetResp = await env.ASSETS.fetch(
      new Request(new URL(`/dem/${z}/${x}/${y}.webp`, url.origin), { method: request.method }),
    );
    if (assetResp.ok) {
      const headers = new Headers(assetResp.headers);
      headers.set("content-type", "image/webp");
      headers.set("cache-control", CONUS_IMMUTABLE_CACHE);
      headers.set("access-control-allow-origin", "*");
      return new Response(request.method === "HEAD" ? null : assetResp.body, { status: 200, headers });
    }
  }
  const canCache = request.method === "GET" && typeof caches !== "undefined" && caches.default;
  const cacheKey = canCache ? new Request(`${url.origin}/api/dem/${z}/${x}/${y}`) : null;
  if (cacheKey) {
    const hit = await caches.default.match(cacheKey);
    if (hit) return hit;
  }
  const upstream = `${TERRARIUM_ORIGIN}/${z}/${x}/${y}.png`;
  const resp = await fetch(upstream, {
    method: request.method,
    cf: { cacheEverything: true, cacheTtl: 2592000 },
  });
  if (!resp.ok) return new Response(null, { status: resp.status });
  const headers = new Headers();
  headers.set("content-type", resp.headers.get("content-type") || "image/png");
  headers.set("cache-control", CONUS_IMMUTABLE_CACHE);
  headers.set("access-control-allow-origin", "*");
  const out = new Response(request.method === "HEAD" ? null : resp.body, { status: 200, headers });
  if (cacheKey && ctx) ctx.waitUntil(caches.default.put(cacheKey, out.clone()));
  return out;
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    // Opt-in redirect (disabled by default until the entire map is forecasted).
    // Set REDIRECT_ORIGIN="https://ski.immemorized.com" in wrangler vars to enable.
    if (env.REDIRECT_ORIGIN && !url.pathname.startsWith("/api/")) {
      const target = new URL(url.pathname + url.search, env.REDIRECT_ORIGIN);
      return Response.redirect(target.toString(), 302);
    }

    if (url.pathname === "/") return serveHome(request, url, env);

    const demMatch = DEM_PATH_RE.exec(url.pathname);
    if (demMatch) return serveDemTile(demMatch, request, url, env, ctx);

    if (
      url.pathname === "/api/latest.json"
      || url.pathname.startsWith("/cycles/")
      || url.pathname.startsWith("/api/conus/")
    ) {
      return handleConusRoute(request, url, env, ctx);
    }

    const route = JSON_ROUTES.get(url.pathname);

    if (route) {
      if (request.method !== "GET" && request.method !== "HEAD") {
        return jsonError("Method not allowed", 405, { allow: "GET, HEAD" });
      }
      const assetUrl = new URL(route.asset, url.origin);
      const assetResp = await env.ASSETS.fetch(new Request(assetUrl, { method: request.method }));
      if (!assetResp.ok) return jsonError("Artifact unavailable", 404);
      const headers = new Headers(assetResp.headers);
      headers.set("content-type", "application/json; charset=utf-8");
      headers.set("cache-control", route.cache);
      return new Response(assetResp.body, { status: 200, headers });
    }

    if (url.pathname.startsWith("/api/")) {
      return new Response(JSON.stringify({ error: "Not found", path: url.pathname }), {
        status: 404,
        headers: { "content-type": "application/json; charset=utf-8", "cache-control": "no-store" },
      });
    }

    const assetResp = await env.ASSETS.fetch(request);
    if (!url.pathname.startsWith("/vendor/") || assetResp.status >= 400) return assetResp;
    const headers = new Headers(assetResp.headers);
    headers.set("cache-control", "public, max-age=31536000, immutable");
    return new Response(assetResp.body, { status: assetResp.status, headers });
  },
};
