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

  // 2. On phones, bring the active page link into view in the scrolling nav.
  markScroll([...document.querySelectorAll('.nav')]);
  const active = document.querySelector('.nav a[aria-current="page"]');
  if (active) {
    const nav = active.closest('.nav');
    const ar = active.getBoundingClientRect(), nr = nav.getBoundingClientRect();
    if (nav.scrollWidth > nav.clientWidth + 1 && (ar.left < nr.left || ar.right > nr.right - 28)) {
      nav.scrollBy({ left: (ar.left + ar.right - nr.left - nr.right) / 2, behavior: reduce ? 'auto' : 'smooth' });
    }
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

  // 4. Only one gallery video plays at a time. A synced follower (8) plays with its lead, so it is left out.
  const vids = [...document.querySelectorAll('video:not([autoplay]):not([data-sync="follow"])')];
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

  // 8. Synced pairs (the Implementation demo). In a [data-sync-pair] box the video marked data-sync="lead"
  //    drives the one marked data-sync="follow": play, pause, seek and speed are copied to it, and drift
  //    of more than 0.15 s is corrected while playing. The follower's data-offset (seconds, default 0) is
  //    its time when the lead is at 0. Without this script both videos keep their own controls.
  for (const box of document.querySelectorAll('[data-sync-pair]')) {
    const lead = box.querySelector('video[data-sync="lead"]');
    const follow = box.querySelector('video[data-sync="follow"]');
    if (!lead || !follow) continue;
    const offset = parseFloat(follow.dataset.offset) || 0;
    follow.controls = false;
    const target = () => {
      const t = Math.max(0, lead.currentTime + offset), end = follow.duration;
      return Number.isFinite(end) ? Math.min(t, Math.max(0, end - 0.05)) : t;
    };
    const align = (tol) => { const t = target(); if (Math.abs(follow.currentTime - t) > tol) follow.currentTime = t; };
    const go = () => { follow.playbackRate = lead.playbackRate; align(0.05); follow.play().catch(() => {}); };
    const stop = () => { follow.pause(); align(0.05); };
    lead.addEventListener('play', go);
    lead.addEventListener('playing', go);
    lead.addEventListener('pause', stop);
    lead.addEventListener('waiting', () => follow.pause());
    lead.addEventListener('seeked', () => align(0.05));
    lead.addEventListener('ratechange', () => { follow.playbackRate = lead.playbackRate; });
    lead.addEventListener('timeupdate', () => { if (!lead.paused && !lead.seeking) align(0.15); });
    follow.addEventListener('click', () => { if (lead.paused) lead.play().catch(() => {}); else lead.pause(); });
  }
}
