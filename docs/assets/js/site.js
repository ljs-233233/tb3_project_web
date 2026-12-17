// Small progressive enhancements; the page reads fine without them.
// Copied to docs/assets/js/site.js by website/build.py.
{
  // 1. Label table cells for the stacked phone layout (.stack tables).
  for (const table of document.querySelectorAll('table.stack')) {
    const head = table.tHead && table.tHead.rows[table.tHead.rows.length - 1];
    if (!head) continue;
    const labels = [];
    for (const th of head.cells) for (let i = 0; i < th.colSpan; i++) labels.push(th.textContent.trim());
    for (const row of table.tBodies[0] ? table.tBodies[0].rows : []) {
      let i = 0;
      for (const cell of row.cells) {
        if (!cell.hasAttribute('data-l')) cell.setAttribute('data-l', labels[i] || '');
        i += cell.colSpan;
      }
    }
  }

  // 2. Highlight the nav link of the section in view.
  const links = new Map();
  for (const a of document.querySelectorAll('.nav a[href*="#"]')) {
    const id = a.getAttribute('href').split('#')[1];
    const sec = id && document.getElementById(id);
    if (sec) links.set(sec, a);
  }
  if (links.size) {
    const seen = new Map();
    const io = new IntersectionObserver((entries) => {
      for (const e of entries) seen.set(e.target, e.isIntersecting ? e.intersectionRatio : 0);
      let best = null, bestRatio = 0;
      for (const [sec, r] of seen) if (r > bestRatio) { best = sec; bestRatio = r; }
      for (const [sec, a] of links) a.classList.toggle('on', sec === best);
    }, { threshold: [0, 0.05, 0.2, 0.5], rootMargin: '-70px 0px -40% 0px' });
    for (const sec of links.keys()) io.observe(sec);
  }

  // 3. Click a figure image to see it larger.
  const dlg = document.getElementById('zoom');
  if (dlg && dlg.showModal) {
    const big = dlg.querySelector('img');
    for (const img of document.querySelectorAll('img[data-zoom]')) {
      img.tabIndex = 0;
      img.setAttribute('role', 'button');
      img.setAttribute('aria-label', 'Enlarge: ' + (img.alt || 'figure'));
      const open = () => { big.src = img.dataset.zoom || img.currentSrc || img.src; big.alt = img.alt; dlg.showModal(); };
      img.addEventListener('click', open);
      img.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(); } });
    }
    dlg.addEventListener('click', (e) => { if (e.target === dlg || e.target.hasAttribute('data-close')) dlg.close(); });
  }

  // 4. Only one gallery video plays at a time.
  const vids = [...document.querySelectorAll('video:not([autoplay])')];
  for (const v of vids) v.addEventListener('play', () => { for (const o of vids) if (o !== v) o.pause(); });
}
