// Small progressive enhancements; the page reads fine without them.
// Copied to docs/assets/js/site.js by website/build.py.
{
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;

  // 1. Label table cells for the stacked phone layout (.stack tables). The CSS stacks only the tables
  //    marked .labelled here, so without this script a table keeps its header row and scrolls sideways.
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
    table.classList.add('labelled');
  }

  // Mark boxes that scroll sideways (the header nav on phones, wide diagrams) so the CSS can show it.
  const markScroll = (els) => {
    if (!els.length || !('ResizeObserver' in window)) return;
    const mark = () => { for (const el of els) el.classList.toggle('is-scrollable', el.scrollWidth > el.clientWidth + 1); };
    const ro = new ResizeObserver(mark);
    for (const el of els) ro.observe(el);
    if (document.fonts) document.fonts.ready.then(mark);
  };

  // 2. Highlight the nav link of the section in view; on phones, scroll the nav so that link shows.
  const links = new Map();
  for (const a of document.querySelectorAll('.nav a[href*="#"]')) {
    const id = a.getAttribute('href').split('#')[1];
    const sec = id && document.getElementById(id);
    if (sec) links.set(sec, a);
  }
  markScroll([...document.querySelectorAll('.nav')]);
  if (links.size) {
    const seen = new Map();
    let current = null;
    const io = new IntersectionObserver((entries) => {
      for (const e of entries) seen.set(e.target, e.isIntersecting ? e.intersectionRatio : 0);
      let best = null, bestRatio = 0;
      for (const [sec, r] of seen) if (r > bestRatio) { best = sec; bestRatio = r; }
      if (best === current) return;
      current = best;
      for (const [sec, a] of links) {
        const on = sec === best;
        a.classList.toggle('on', on);
        if (on) a.setAttribute('aria-current', 'true'); else a.removeAttribute('aria-current');
      }
      const a = best && links.get(best), nav = a && a.closest('.nav');
      if (nav && nav.scrollWidth > nav.clientWidth + 1) {
        const ar = a.getBoundingClientRect(), nr = nav.getBoundingClientRect();
        if (ar.left < nr.left || ar.right > nr.right - 28) {   // hidden, or under the fade: centre it
          nav.scrollBy({ left: (ar.left + ar.right - nr.left - nr.right) / 2, behavior: reduce ? 'auto' : 'smooth' });
        }
      }
    }, { threshold: [0, 0.05, 0.2, 0.5], rootMargin: '-70px 0px -40% 0px' });
    for (const sec of links.keys()) io.observe(sec);
  }

  // 3. Click a figure image to see it larger.
  const dlg = document.getElementById('zoom');
  if (dlg && dlg.showModal) {
    let big = dlg.querySelector('img');   // made on the first click, so the page holds no image without a source
    for (const img of document.querySelectorAll('img[data-zoom]')) {
      img.tabIndex = 0;
      img.setAttribute('role', 'button');
      img.setAttribute('aria-label', 'Enlarge: ' + (img.alt || 'figure'));
      const open = () => {
        big = big || dlg.appendChild(Object.assign(document.createElement('img'), { alt: '' }));
        big.src = img.dataset.zoom || img.currentSrc || img.src;
        big.alt = img.alt;
        dlg.showModal();
        dlg.scrollTo(0, 0);   // phones: the enlarged figure is wider than the screen and scrolls
      };
      img.addEventListener('click', open);
      img.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(); } });
    }
    dlg.addEventListener('click', (e) => { if (e.target === dlg || e.target.hasAttribute('data-close')) dlg.close(); });
  }

  // 4. Only one gallery video plays at a time.
  const vids = [...document.querySelectorAll('video:not([autoplay])')];
  for (const v of vids) v.addEventListener('play', () => { for (const o of vids) if (o !== v) o.pause(); });

  // 5. Gallery videos load nothing until they come near the screen. Then show the poster (build.py
  //    moves it to data-poster, so a visit does not download every poster up front) and load the
  //    metadata: Chromium ignores a click on the picture of a video that has loaded nothing yet.
  const lazy = [...document.querySelectorAll('video[data-poster], video[preload="none"]')].filter((v) => !v.closest('dialog'));
  const wake = (v) => {
    if (v.dataset.poster && !v.getAttribute('poster')) v.poster = v.dataset.poster;
    if (v.preload === 'none') v.preload = 'metadata';
  };
  if ('IntersectionObserver' in window) {
    const near = new IntersectionObserver((entries) => {
      for (const e of entries) if (e.isIntersecting) { wake(e.target); near.unobserve(e.target); }
    }, { rootMargin: '1000px 0px' });
    for (const v of lazy) near.observe(v);
  } else {
    lazy.forEach(wake);
  }

  // 6. The looping hero video does not move for visitors who ask for reduced motion. A video marked
  //    data-autoplay is started here; one with the autoplay attribute is stopped.
  for (const v of document.querySelectorAll('video[autoplay], video[data-autoplay]')) {
    if (reduce) { v.removeAttribute('autoplay'); v.pause(); }
    else if (!v.autoplay) { v.muted = true; v.play().catch(() => {}); }
  }

  // 7. Diagrams wider than the screen scroll sideways: the CSS adds a hint to the ones that do.
  markScroll([...document.querySelectorAll('.diagram-wrap')]);
}
