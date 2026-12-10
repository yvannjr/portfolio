// Contenu modifié dans le mode édition, enregistré dans Vercel Blob (store privé, accès par OIDC) pour que tous les visiteurs le voient.
// GET  : renvoie le dernier contenu publié (ou null).
// POST : { code, data } publie ; { code, reset: true } revient au contenu d'origine. Le code est vérifié ici.
const crypto = require('crypto');
const { put, list, del, get } = require('@vercel/blob');

const OWNER_HASH = '2fd34a374718cca0de95eb62b99d397ddb38ecd16019ca084e19ea3484bbdfcf';
const PREFIX = 'portfolio/contenu-';
const KEEP = 10; // versions gardées (historique)
const ALLOWED = ['https://yvannzobo.vercel.app', 'http://localhost:8771'];

const hash = code => crypto.createHash('sha256').update('yvann-portfolio:' + code).digest('hex');
const sameHash = (a, b) => a.length === b.length && crypto.timingSafeEqual(Buffer.from(a), Buffer.from(b));

async function versions() {
  const out = [];
  let cursor;
  do {
    const r = await list({ prefix: PREFIX, cursor, limit: 1000 });
    out.push(...r.blobs);
    cursor = r.hasMore ? r.cursor : undefined;
  } while (cursor);
  return out.sort((a, b) => new Date(b.uploadedAt) - new Date(a.uploadedAt));
}

module.exports = async (req, res) => {
  res.setHeader('Cache-Control', 'no-store');
  if (!process.env.BLOB_STORE_ID && !process.env.BLOB_READ_WRITE_TOKEN) {
    return res.status(503).json({ ok: false, error: 'stockage', message: 'Le stockage Vercel Blob n\'est pas encore relié au projet.' });
  }

  if (req.method === 'GET') {
    try {
      const [last] = await versions();
      if (!last) return res.status(200).json({ ok: true, data: null });
      const { stream } = await get(last.pathname, { access: 'private', useCache: false });
      const saved = JSON.parse(await new Response(stream).text());
      if (saved && saved.reset) return res.status(200).json({ ok: true, data: null });
      return res.status(200).json({ ok: true, data: saved.data, date: last.uploadedAt });
    } catch (e) {
      console.error('lecture', e);
      return res.status(200).json({ ok: false, data: null });
    }
  }

  if (req.method !== 'POST') return res.status(405).json({ ok: false });
  const origin = req.headers.origin || '';
  if (origin && !ALLOWED.includes(origin) && !/^https:\/\/portfolio-[a-z0-9-]+-yvannjr\.vercel\.app$/.test(origin)) {
    return res.status(403).json({ ok: false });
  }
  const body = typeof req.body === 'string' ? JSON.parse(req.body || '{}') : (req.body || {});
  if (!sameHash(hash(String(body.code || '')), OWNER_HASH)) {
    await new Promise(r => setTimeout(r, 1500)); // ralentit les essais au hasard
    return res.status(401).json({ ok: false, error: 'code', message: 'Code incorrect.' });
  }

  const payload = body.reset ? { reset: true } : { data: body.data };
  if (!body.reset && (typeof body.data !== 'object' || body.data === null || Array.isArray(body.data))) {
    return res.status(400).json({ ok: false, message: 'Contenu invalide.' });
  }
  const json = JSON.stringify(payload);
  if (json.length > 4_000_000) return res.status(413).json({ ok: false, message: 'Contenu trop lourd (images ?).' });

  const stamp = new Date().toISOString().replace(/[:.]/g, '-');
  try {
    await put(PREFIX + stamp + '.json', json, { access: 'private', contentType: 'application/json', addRandomSuffix: true });
  } catch (e) {
    console.error('écriture', e);
    return res.status(500).json({ ok: false, message: 'Le stockage a refusé l\'enregistrement.' });
  }
  const old = (await versions().catch(() => [])).slice(KEEP).map(b => b.url);
  if (old.length) await del(old).catch(() => {});
  return res.status(200).json({ ok: true });
};
