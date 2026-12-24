/**
 * Cloudflare Worker for Snowfall Studio (snow.immemorized.com).
 *
 * Static UI assets (/, /styles.css, /app.js, /map.js, /charts.js) are served
 * directly from Cloudflare's edge via Workers Static Assets. Requests under
 * /api/* hit this Worker first so extensionless API endpoints map cleanly to
 * pre-built JSON files with explicit Content-Type and Cache-Control headers.
 * /vendor/* files are version-pinned, so they are cached for a year.
 */

const JSON_ROUTES = new Map([
  ["/api/health", { asset: "/api/health.json", cache: "no-store" }],
  ["/api/bundle", { asset: "/api/bundle.json", cache: "public, max-age=120, stale-while-revalidate=300" }],
  ["/api/bundle-fast", { asset: "/api/bundle-fast.json", cache: "public, max-age=120, stale-while-revalidate=300" }],
  ["/api/dem/green_mountains", { asset: "/api/dem/green_mountains.json", cache: "public, max-age=86400, immutable" }],
  ["/api/dem/wasatch", { asset: "/api/dem/wasatch.json", cache: "public, max-age=86400, immutable" }],
]);

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    // Opt-in redirect (disabled by default until the entire map is forecasted).
    // Set REDIRECT_ORIGIN="https://ski.immemorized.com" in wrangler vars to enable.
    if (env.REDIRECT_ORIGIN && !url.pathname.startsWith("/api/")) {
      const target = new URL(url.pathname + url.search, env.REDIRECT_ORIGIN);
      return Response.redirect(target.toString(), 302);
    }
    const route = JSON_ROUTES.get(url.pathname);

    if (route) {
      if (request.method !== "GET" && request.method !== "HEAD") {
        return new Response(JSON.stringify({ error: "Method not allowed" }), {
          status: 405,
          headers: { "content-type": "application/json; charset=utf-8", allow: "GET, HEAD" },
        });
      }
      const assetUrl = new URL(route.asset, url.origin);
      const assetResp = await env.ASSETS.fetch(new Request(assetUrl, { method: request.method }));
      if (!assetResp.ok) {
        return new Response(JSON.stringify({ error: "Artifact unavailable" }), {
          status: 404,
          headers: { "content-type": "application/json; charset=utf-8", "cache-control": "no-store" },
        });
      }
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
