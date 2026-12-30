import http from 'node:http';
import fs from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const PUBLIC = path.join(path.dirname(fileURLToPath(import.meta.url)), 'public');
const PORT = Number(process.env.PORT || 3000);
const BACKEND_PORT = Number(process.env.BACKEND_PORT || 8000);
const LIMIT = 2 * Math.ceil(6 * 1024 * 1024 / 3) * 4 + 2048;
const GALLERY_LIMIT = 4096;
const galleryAssets = new Set(['variant-a','variant-b','variant-c','variant-d','challenging','held-out'].map(token=>'/api/gallery/query/'+token));
for (const p of [PORT, BACKEND_PORT]) {
  if (!Number.isInteger(p) || p < 1024 || p > 65535) throw new Error('Invalid local port');
}
const hostnames = new Set([`127.0.0.1:${PORT}`, `localhost:${PORT}`]);
const files = new Map([['/', ['index.html', 'text/html; charset=utf-8']], ['/styles.css', ['styles.css', 'text/css; charset=utf-8']], ['/app.js', ['app.js', 'text/javascript; charset=utf-8']], ['/logo.svg', ['logo.svg', 'image/svg+xml']]]);
const headers = {
  'Cache-Control': 'no-store',
  'X-Content-Type-Options': 'nosniff',
  'X-Frame-Options': 'DENY',
  'Referrer-Policy': 'no-referrer',
  'Permissions-Policy': 'camera=(), microphone=(), geolocation=()',
  'Content-Security-Policy': "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob:; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'"
};
function json(res, status, value) {
  if (res.destroyed || res.writableEnded) return;
  res.writeHead(status, {...headers, 'Content-Type':'application/json; charset=utf-8'});
  res.end(JSON.stringify(value));
}
let requestActive = false;

async function proxy(req, res, endpoint) {
  const isVerify = endpoint === '/api/verify' || endpoint === '/api/gallery/lookup';
  const limit = endpoint === '/api/gallery/lookup' ? GALLERY_LIMIT : LIMIT;
  const validContentType = (req.headers['content-type'] || '').split(';')[0].trim().toLowerCase() === 'application/json';
  if (isVerify && !validContentType) return json(res, 415, {error:'invalid_content_type',message:'Expected JSON.'});
  if (isVerify && req.headers.origin && req.headers.origin !== `http://${req.headers.host}`) return json(res,403,{error:'invalid_origin',message:'Only local same-origin requests are allowed.'});
  if (isVerify && requestActive) return json(res, 429, {error:'busy',message:'A previous comparison is still finishing. Try again shortly.'});
  if (isVerify && req.headers['content-length'] && (Number(req.headers['content-length']) > limit || !/^\d+$/.test(req.headers['content-length']))) return json(res,413,{error:'body_too_large',message:'Request is too large.'});
  if (isVerify) requestActive = true;
  const abort = new AbortController();
  const cancel = () => { if (!res.writableEnded) abort.abort(); };
  // A reset/navigation closes the browser connection. Stop upstream network
  // work immediately, while FastAPI remains busy until any started model work ends.
  req.once('aborted', cancel);
  res.once('close', cancel);
  let timeout;
  try {
    const chunks = [];
    let bytes = 0;
    if (isVerify) {
      for await (const chunk of req) {
        bytes += chunk.length;
        if (bytes > limit) {
          json(res,413,{error:'body_too_large',message:'Request is too large.'});
          req.resume();
          return;
        }
        chunks.push(chunk);
      }
    }
    // Never start forwarding if the client disappeared while sending the body.
    if (abort.signal.aborted || res.destroyed) return;
    // Only the two local paths below are proxied; no user-supplied destination or cookies.
    timeout = setTimeout(() => abort.abort(), 30_000);
    const upstream = await fetch(`http://127.0.0.1:${BACKEND_PORT}${endpoint}`, {
      method: isVerify ? 'POST' : 'GET',
      headers: isVerify ? {'Content-Type':'application/json'} : {},
      body: isVerify ? Buffer.concat(chunks, bytes) : undefined,
      signal: abort.signal
    });
    if (galleryAssets.has(endpoint) && upstream.ok) {
      const type=upstream.headers.get('content-type');
      const length=Number(upstream.headers.get('content-length'));
      if (!['image/png','image/jpeg'].includes(type) || !Number.isSafeInteger(length) || length<1 || length>64*1024)
        return json(res,503,{error:'invalid_gallery_asset',message:'Invalid fictional sample.'});
      const data=Buffer.from(await upstream.arrayBuffer());
      if (data.length!==length) return json(res,503,{error:'invalid_gallery_asset',message:'Invalid fictional sample.'});
      if (!res.destroyed && !res.writableEnded) {
        res.writeHead(200,{...headers,'Content-Type':type,'Content-Length':length});
        res.end(data);
      }
      return;
    }
    const data = await upstream.json();
    return json(res, upstream.status, data);
  } catch {
    return json(res,503,{error:'backend_unavailable',message:'Local Python service is unavailable. Follow setup instructions and retry.'});
  } finally {
    clearTimeout(timeout);
    req.removeListener('aborted', cancel);
    res.removeListener('close', cancel);
    if (isVerify) requestActive = false;
  }
}

const server = http.createServer(async (req,res) => {
  if (!hostnames.has(req.headers.host)) return json(res,403,{error:'invalid_host',message:'This demo is loopback-only.'});
  const url = req.url;
  if ((url === '/health' || url === '/api/gallery' || galleryAssets.has(url)) && req.method === 'GET') return proxy(req,res,url);
  if ((url === '/api/verify' || url === '/api/gallery/lookup') && req.method === 'POST') return proxy(req,res,url);
  if (files.has(url) && (req.method === 'GET' || req.method === 'HEAD')) {
    const [file, type] = files.get(url);
    try {
      const contents = await fs.readFile(path.join(PUBLIC,file));
      res.writeHead(200, {...headers,'Content-Type':type,'Content-Length':contents.length});
      return res.end(req.method === 'HEAD' ? undefined : contents);
    } catch { return json(res,500,{error:'asset_missing',message:'Application file not found.'}); }
  }
  if (url === '/api/verify' || url === '/health' || url === '/api/gallery' || url === '/api/gallery/lookup' || galleryAssets.has(url)) return json(res,405,{error:'method_not_allowed',message:'Invalid HTTP method.'});
  json(res,404,{error:'not_found',message:'Page not found.'});
});
server.requestTimeout = 40_000;
server.headersTimeout = 10_000;
server.listen(PORT,'127.0.0.1',()=>console.log(`FacePair: http://127.0.0.1:${PORT} (local only)`));
