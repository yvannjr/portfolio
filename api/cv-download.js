// Notification (téléphone + e-mail) envoyée à Yvann quand quelqu'un télécharge son CV.
// Notification via ntfy (variable NTFY_TOPIC), e-mail via FormSubmit (variable NOTIFY_EMAIL).
// Le canal ntfy est secret : il vient de la variable d'environnement NTFY_TOPIC (réglée sur Vercel),
// jamais du code, car ce dépôt est public.

const ALLOWED_HOSTS = ['yvannzobo.vercel.app', 'localhost', '127.0.0.1'];

function clean(value, max) {
  return String(value ?? '')
    .replace(/[\u0000-\u001f\u007f]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, max);
}

function header(req, name) {
  const v = req.headers[name];
  return v ? decodeURIComponent(String(v)) : '';
}

module.exports = async (req, res) => {
  if (req.method !== 'POST') {
    res.setHeader('Allow', 'POST');
    return res.status(405).json({ ok: false });
  }

  // Seules les pages du portfolio peuvent déclencher une notification.
  let host = '';
  try { host = new URL(req.headers.origin || req.headers.referer || '').hostname; } catch { /* vide */ }
  if (!ALLOWED_HOSTS.includes(host) && !host.endsWith('-yvann-jr.vercel.app')) {
    return res.status(403).json({ ok: false });
  }

  const topic = process.env.NTFY_TOPIC;

  let body = req.body;
  if (typeof body === 'string') { try { body = JSON.parse(body); } catch { body = {}; } }
  body = body && typeof body === 'object' ? body : {};

  const name = clean(body.name, 80);
  const org = clean(body.org, 100);
  const rawEmail = clean(body.email, 120);
  const email = /^[^\s@<>"]+@[^\s@<>"]+\.[a-z]{2,}$/i.test(rawEmail) ? rawEmail : '';
  const city = clean(header(req, 'x-vercel-ip-city'), 60);
  const country = clean(header(req, 'x-vercel-ip-country'), 4);
  const ua = String(req.headers['user-agent'] || '');
  const device = /Mobi|Android|iPhone|iPad/i.test(ua) ? 'téléphone' : 'ordinateur';
  const date = new Date().toLocaleString('fr-FR', { timeZone: 'Africa/Abidjan' });

  const lines = [
    name && `Qui : ${name}`,
    org && `Entreprise / école : ${org}`,
    email && `E-mail : ${email}`,
    `Lieu approximatif : ${[city, country].filter(Boolean).join(', ') || 'inconnu'}`,
    `Appareil : ${device}`,
    `Date : ${date}`,
  ].filter(Boolean);

  const title = name ? `CV téléchargé par ${name}` : 'Ton CV a été téléchargé';

  // 1) Notification sur le téléphone (application ntfy, canal secret)
  const push = topic ? fetch('https://ntfy.sh/', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      topic,
      title,
      message: lines.join('\n'),
      tags: ['page_facing_up'],
      priority: 4,
      ...(email ? { actions: [{ action: 'view', label: 'Répondre', url: `mailto:${email}` }] } : {}),
    }),
    signal: AbortSignal.timeout(5000),
  }).then(r => r.ok) : Promise.resolve(false);

  // 2) E-mail (FormSubmit, gratuit, sans compte ; la 1re fois, il faut confirmer l'adresse)
  const to = process.env.NOTIFY_EMAIL;
  const mail = to ? fetch(`https://formsubmit.co/ajax/${encodeURIComponent(to)}`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
      Origin: 'https://yvannzobo.vercel.app',
      Referer: 'https://yvannzobo.vercel.app/',
    },
    body: JSON.stringify({ _subject: title, _template: 'table', _captcha: 'false', Notification: title, Détails: lines.join(' · ') }),
    signal: AbortSignal.timeout(25000),
  }).then(async r => {
    const j = await r.json().catch(() => ({}));
    return { ok: r.ok && String(j.success) === 'true', info: `${r.status} ${String(j.message || '').slice(0, 120)}` };
  }) : Promise.resolve({ ok: false, info: 'adresse non configurée' });

  const [p, m] = await Promise.allSettled([push, mail]);
  return res.status(200).json({
    ok: true,
    push: p.value === true,
    email: m.status === 'fulfilled' && m.value.ok === true,
    emailInfo: m.status === 'fulfilled' ? m.value.info : String(m.reason && m.reason.name || 'erreur'),
  });
};
