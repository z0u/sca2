// Figures on a published page: how they load, and the overlay that enlarges them.
// Inlined into the page by mini.reports.set_lightbox, with __ZOOM__ standing for the
// attribute a zoomable figure carries (mini.reports.ZOOM_ATTR).
(function () {
  'use strict';
  var ZOOM = '[__ZOOM__]';
  var DARK = 'prefers-color-scheme: dark';

  // --- Loading -------------------------------------------------------------------
  // mark_figures defers every figure (loading=lazy), and the browser then fetches one
  // only when it is nearly on screen, so a quick scroll outruns it. Three things load
  // them sooner: a wide margin around the viewport, a walk through the rest once the
  // page is quiet, and a full load before printing, since paper has no viewport.

  function lazy() { return [].slice.call(document.querySelectorAll('img[loading=lazy]')); }
  function eager(img) { if (img.loading === 'lazy') img.loading = 'eager'; }
  function settled(img) { return img.complete; }
  function loaded(img, ms) {
    return new Promise(function (done) {
      if (settled(img)) return done();
      var t = setTimeout(done, ms || 15000);
      function end() { clearTimeout(t); done(); }
      img.addEventListener('load', end, { once: true });
      img.addEventListener('error', end, { once: true });
    });
  }
  var thrifty = (function () {
    var c = navigator.connection;
    return !!(c && (c.saveData || /(^|-)2g$/.test(c.effectiveType || '')));
  })();

  if (window.IntersectionObserver && !thrifty) {
    // Three screens ahead and behind: a fast scroll finds its figures already there.
    var near = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) { eager(e.target); near.unobserve(e.target); }
      });
    }, { rootMargin: '300% 0px' });
    var watch = function () { lazy().forEach(function (img) { near.observe(img); }); };
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', watch);
    else watch();
  }

  // The light variant of each themed figure, for paper (below). A page read in a dark
  // scheme has fetched only the dark one.
  function lightSources() {
    return [].slice.call(document.querySelectorAll('picture > source[media]')).filter(function (s) {
      return s.media.indexOf(DARK) >= 0;
    });
  }
  function warmLight() {
    if (!matchMedia('(' + DARK + ')').matches) return [];
    return lightSources().map(function (s) {
      var img = s.parentNode.querySelector('img'), pre = new Image();
      pre.src = img.getAttribute('src');
      return pre;
    });
  }

  // Once the page has loaded, fetch the remaining figures one at a time in reading
  // order, each when the browser is idle, so they never compete with what is on
  // screen. Then a print, from the menu as well as the keyboard, finds them all.
  function idle(fn) { (window.requestIdleCallback || function (f) { setTimeout(f, 200); })(fn); }
  function walk() {
    var rest = lazy().filter(function (img) { return !settled(img); });
    (function next() {
      var img = rest.shift();
      if (!img) { warmLight().forEach(function (pre) { pre.decoding = 'async'; }); return; }
      idle(function () { eager(img); loaded(img).then(next); });
    })();
  }
  if (!thrifty) {
    if (document.readyState === 'complete') idle(walk);
    else window.addEventListener('load', function () { idle(walk); });
  }

  // Paper takes the light variant, whatever the screen's scheme: a <picture> doesn't
  // choose again for print, so its dark source steps aside until the print is done.
  var pinned = [];
  function pinLight() {
    if (pinned.length) return;
    pinned = lightSources();
    pinned.forEach(function (s) { s.setAttribute('data-mini-media', s.media); s.media = 'not all'; });
  }
  function unpin() {
    pinned.forEach(function (s) { s.media = s.getAttribute('data-mini-media'); s.removeAttribute('data-mini-media'); });
    pinned = [];
  }
  function readyForPaper() {
    pinLight();
    var all = [].slice.call(document.images);
    all.forEach(eager);
    return all;
  }
  window.addEventListener('beforeprint', readyForPaper);
  window.addEventListener('afterprint', unpin);

  // Cmd/Ctrl-P is the one way into print that can wait: when figures are still to come,
  // hold it, load them, then print.
  var toast;
  function say(text) {
    if (!toast) {
      toast = document.createElement('div');
      toast.className = 'mini-print-toast';
      toast.setAttribute('role', 'status');
      document.body.appendChild(toast);
    }
    toast.textContent = text;
    toast.hidden = !text;
  }
  var printing = false;
  document.addEventListener('keydown', function (ev) {
    if (!(ev.metaKey || ev.ctrlKey) || ev.altKey || ev.shiftKey || (ev.key !== 'p' && ev.key !== 'P')) return;
    if (printing) { ev.preventDefault(); return; }
    var dark = matchMedia('(' + DARK + ')').matches && lightSources().length;
    var all = readyForPaper();
    if (!dark && all.every(settled)) return;  // nothing to wait for: the browser's own print
    ev.preventDefault();
    printing = true;
    var left = all.filter(function (img) { return !settled(img); }).length;
    say('Loading ' + (left || 'the') + ' figure' + (left === 1 ? '' : 's') + ' for print\u2026');
    Promise.all(all.map(function (img) { return loaded(img, 10000); })).then(function () {
      say('');
      // One frame so the light variants paint before the print takes its snapshot.
      requestAnimationFrame(function () {
        printing = false;
        window.print();
      });
    });
  });

  // --- Lightbox ------------------------------------------------------------------
  if (!window.HTMLDialogElement) return;  // no dialog: the figures simply stay static

  // A <dialog> opened with showModal renders in the top layer, so it needs no z-index,
  // and brings Escape to close, a focus trap and an inert page behind it.
  var dlg, stage, big, cap, count, zoomBtn, prevBtn, nextBtn, gotoBtn;
  var seq = 0, set = [], at = 0, opener = null, going = false;
  // The zoom level by name, kept from one figure to the next while stepping through a set.
  var mode = 'fit';
  var cur = { ar: 0, base: 0, natural: 0 };

  function chrome() {
    if (dlg) return dlg;
    dlg = document.createElement('dialog');
    dlg.className = 'mini-lightbox';
    dlg.setAttribute('aria-label', 'Figure');
    dlg.innerHTML =
      '<div class="mini-lightbox-tools">' +
      '<span class="mini-lightbox-count" aria-live="polite"></span>' +
      '<button type="button" class="mini-lightbox-goto" title="Close, and scroll the page to this figure">Go to figure</button>' +
      '<button type="button" class="mini-lightbox-zoom" aria-keyshortcuts="Z"></button>' +
      '<button type="button" class="mini-lightbox-close" aria-label="Close">' +
      '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M1.5 1.5l9 9M10.5 1.5l-9 9" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg></button>' +
      '</div>' +
      '<figure><div class="mini-lightbox-stage"><img alt=""></div><figcaption></figcaption></figure>' +
      '<button type="button" class="mini-lightbox-step mini-lightbox-prev" aria-label="Previous figure" aria-keyshortcuts="ArrowLeft"><span>\u2039</span></button>' +
      '<button type="button" class="mini-lightbox-step mini-lightbox-next" aria-label="Next figure" aria-keyshortcuts="ArrowRight"><span>\u203a</span></button>';
    stage = dlg.querySelector('.mini-lightbox-stage');
    big = stage.querySelector('img');
    cap = dlg.querySelector('figcaption');
    count = dlg.querySelector('.mini-lightbox-count');
    zoomBtn = dlg.querySelector('.mini-lightbox-zoom');
    prevBtn = dlg.querySelector('.mini-lightbox-prev');
    nextBtn = dlg.querySelector('.mini-lightbox-next');
    gotoBtn = dlg.querySelector('.mini-lightbox-goto');

    dlg.addEventListener('click', function (ev) {
      var t = ev.target;
      // The dialog box is exactly the panel, so a click reported against the dialog
      // itself landed on the backdrop around it.
      if (t === dlg || t.closest('.mini-lightbox-close')) dlg.close();
      else if (t.closest('.mini-lightbox-prev')) step(-1);
      else if (t.closest('.mini-lightbox-next')) step(1);
      else if (t.closest('.mini-lightbox-zoom')) zoom(1, null, true);
      else if (t.closest('.mini-lightbox-goto')) { going = true; dlg.close(); }
    });
    // On the document rather than the dialog: a step button that has just disabled itself
    // (the end of the set) drops focus to the body, and the keys should still work.
    document.addEventListener('keydown', function (ev) {
      if (!dlg.open || ev.metaKey || ev.ctrlKey || ev.altKey) return;
      var k = ev.key, done = true;
      if (k === 'ArrowRight' || k === 'PageDown') step(1);
      else if (k === 'ArrowLeft' || k === 'PageUp') step(-1);
      else if (k === 'Home') go(0);
      else if (k === 'End') go(set.length - 1);
      else if (k === 'z' || k === 'Z') zoom(1, null, true);
      else if (k === '+' || k === '=') zoom(1);
      else if (k === '-' || k === '_') zoom(-1);
      else if (k === '0') setMode('fit');
      else done = false;
      if (done) ev.preventDefault();
    });
    dlg.addEventListener('close', function () {
      // Go to figure: leave the reader at the figure they were looking at. Otherwise the
      // page stays where it was, and focus goes back to the figure they opened.
      var last = set[at];
      if (going && last && last.isConnected) {
        last.scrollIntoView({ block: 'center' });
        last.focus({ preventScroll: true });
      }
      going = false; set = []; opener = null;
    });
    pan();
    swipe();
    document.body.appendChild(dlg);
    return dlg;
  }

  // The full-size file behind a figure on the page.
  function fullSrc(img) {
    var light = img.getAttribute('data-mini-full'), dark = img.getAttribute('data-mini-full-dark');
    var pic = img.parentNode && img.parentNode.tagName === 'PICTURE' ? img.parentNode : null;
    if (light || dark) {
      // An index thumbnail names its full-size counterparts. The index is a plain page
      // with no theme of its own, so the device preference is the whole of the answer.
      return (dark && matchMedia('(' + DARK + ')').matches && dark) || light || dark;
    }
    // A themed report figure is a <picture>: its first source whose media matches, else
    // its <img>. Worked out here rather than read from currentSrc, which lags a change of
    // scheme until the page's own copy has loaded.
    if (pic) {
      var srcs = pic.querySelectorAll('source');
      for (var i = 0; i < srcs.length; i++) {
        var m = srcs[i].getAttribute('media');
        if (!m || matchMedia(m).matches) return new URL(srcs[i].getAttribute('srcset').trim().split(/\s/)[0], document.baseURI).href;
      }
      return img.src;
    }
    return img.currentSrc || img.src;
  }
  // The size the report asked for, stamped by the export on the figure's tag and on the
  // index thumbnail made from it: the figure's *physical* size (see mini.vis.figures),
  // which for a plot saved at 2x is half its pixels. It is the size the figure is meant
  // to be drawn at, and it is in the markup before the panel has any bytes.
  function want(img) {
    return { w: +img.getAttribute('width') || 0, h: +img.getAttribute('height') || 0 };
  }
  function ratio(img) {
    var d = want(img), w = d.w, h = d.h;
    if (!(w > 0 && h > 0)) { w = img.naturalWidth; h = img.naturalHeight; }  // unstamped: what it measures
    return w > 0 && h > 0 ? w / h : 0;
  }

  // Zoom levels, as widths in CSS px. Fit is as large as the window allows, up to the
  // figure's own size. 1x is that size, and 2x twice it. "Pixels" puts one image pixel
  // on each device pixel, which for a figure saved at 2x is 2x on an ordinary screen
  // and 1x on a dense one; it is offered on its own only where it differs from both.
  function fitCss(ar, px) {
    if (!ar) return '';
    return 'min(var(--lb-w),calc(var(--lb-h) * ' + ar.toFixed(4) + ')' + (px ? ',' + px + 'px' : '') + ')';
  }
  function levels() {
    var base = cur.base || (cur.natural && cur.natural / (window.devicePixelRatio || 1)), out = [];
    var fitW = fitWidth();
    if (!base) return [{ name: 'fit', label: 'Fit', w: fitW, title: 'Fit the window' }];
    function add(name, label, w, title) {
      for (var i = 0; i < out.length; i++) if (Math.abs(out[i].w - w) <= Math.max(2, w * 0.02)) return;
      out.push({ name: name, label: label, w: w, title: title });
    }
    // A figure that fits at its own size has nothing to shrink, so Fit is 1x there.
    add('fit', Math.abs(fitW - base) <= 2 ? '1\u00d7' : 'Fit', fitW, 'Fit the window');
    add('1x', '1\u00d7', base, 'The size the report sets');
    add('2x', '2\u00d7', 2 * base, 'Twice the size the report sets');
    if (cur.natural) {
      var px = cur.natural / (window.devicePixelRatio || 1);
      if (px > base) add('px', (px / base).toFixed(2).replace(/\.?0+$/, '') + '\u00d7', px, 'One image pixel per screen pixel');
    }
    out.sort(function (a, b) { return a.w - b.w; });
    return out;
  }
  // The room the panel has, as the stylesheet sets it (--lb-w, --lb-h), resolved to px.
  function fitWidth() {
    var st = getComputedStyle(stage);
    var w = parseFloat(st.maxWidth) || window.innerWidth * 0.96;
    var h = parseFloat(st.maxHeight) || window.innerHeight * 0.84;
    var base = cur.base || cur.natural || Infinity;
    return cur.ar ? Math.min(w, h * cur.ar, base) : Math.min(w, base);
  }
  function setMode(name, anchor) {
    mode = name;
    apply(anchor);
  }
  // The button, a click on the figure and Z go round (the last level back to Fit);
  // + and - stop at the ends.
  function zoom(dir, anchor, wrap) {
    var ls = levels(), i = 0, n = ls.length;
    for (var j = 0; j < n; j++) if (ls[j].name === mode) i = j;
    var k = wrap ? (i + dir + n) % n : Math.max(0, Math.min(n - 1, i + dir));
    setMode(ls[k].name, anchor);
  }
  function apply(anchor) {
    var ls = levels(), lv = null;
    for (var j = 0; j < ls.length; j++) if (ls[j].name === mode) lv = ls[j];
    if (!lv) { lv = ls[0]; mode = lv.name; }
    var zoomed = mode !== 'fit' && lv.w > fitWidth() + 1;
    // Where the anchor (the click, or the middle) sits within the figure, to keep it there.
    var r = stage.getBoundingClientRect(), bw = big.getBoundingClientRect();
    var ax = anchor ? anchor.x - r.left : r.width / 2, ay = anchor ? anchor.y - r.top : r.height / 2;
    var fx = bw.width ? (stage.scrollLeft + ax) / bw.width : 0.5, fy = bw.height ? (stage.scrollTop + ay) / bw.height : 0.5;
    // A change of zoom lands at once: an animated width would leave nothing to scroll to.
    big.style.transition = 'none';
    big.style.width = mode === 'fit' ? fitCss(cur.ar, cur.base || cur.natural) : Math.round(lv.w) + 'px';
    dlg.classList.toggle('mini-lightbox-zoomed', zoomed);
    zoomBtn.textContent = lv.label;
    var nxt = ls[(ls.indexOf(lv) + 1) % ls.length];
    zoomBtn.title = 'Zoom ' + lv.label + ': ' + lv.title.toLowerCase() + '. Next: ' + nxt.label + ' (Z)';
    zoomBtn.setAttribute('aria-label', zoomBtn.title);
    zoomBtn.hidden = ls.length < 2;
    big.classList.toggle('mini-lightbox-last-zoom', ls.indexOf(lv) === ls.length - 1 && ls.length > 1);
    if (zoomed) {
      // The panel resizes and recentres with the figure, so place the anchor against its new box.
      var nb = big.getBoundingClientRect(), nr = stage.getBoundingClientRect();
      var nx = anchor ? anchor.x - nr.left : nr.width / 2, ny = anchor ? anchor.y - nr.top : nr.height / 2;
      stage.scrollLeft = fx * nb.width - nx;
      stage.scrollTop = fy * nb.height - ny;
    }
    void big.offsetWidth;
    big.style.transition = '';
    // The tools sit above the panel where the window has room for them, and over its
    // corner where it doesn't.
    if (dlg.open) {
      dlg.classList.remove('mini-lightbox-tools-out');
      var room = dlg.getBoundingClientRect().top, need = dlg.querySelector('.mini-lightbox-tools').offsetHeight + 8;
      dlg.classList.toggle('mini-lightbox-tools-out', room >= need);
    }
  }

  // Drag to move a zoomed figure about; a press that doesn't move is a click, which zooms.
  var dragged = false;
  function pan() {
    var start = null;
    stage.addEventListener('pointerdown', function (ev) {
      dragged = false;
      if (ev.pointerType !== 'mouse' || ev.button || !dlg.classList.contains('mini-lightbox-zoomed')) return;
      start = { x: ev.clientX, y: ev.clientY, l: stage.scrollLeft, t: stage.scrollTop };
      stage.setPointerCapture(ev.pointerId);
    });
    stage.addEventListener('pointermove', function (ev) {
      if (!start) return;
      var dx = ev.clientX - start.x, dy = ev.clientY - start.y;
      if (!dragged && Math.abs(dx) + Math.abs(dy) < 4) return;
      dragged = true;
      stage.classList.add('mini-lightbox-dragging');
      stage.scrollLeft = start.l - dx;
      stage.scrollTop = start.t - dy;
    });
    function end() { start = null; stage.classList.remove('mini-lightbox-dragging'); }
    stage.addEventListener('pointerup', end);
    stage.addEventListener('pointercancel', end);
    stage.addEventListener('click', function (ev) {
      // A press on a zoomed figure captures the pointer for a drag, so the click that
      // follows is reported against the stage rather than the image.
      if (dragged || (ev.target !== big && ev.target !== stage)) return;
      zoom(1, { x: ev.clientX, y: ev.clientY }, true);
    });
  }
  // A sideways swipe on a touch screen steps through the set, while the figure fits.
  function swipe() {
    var s = null;
    stage.addEventListener('pointerdown', function (ev) {
      s = ev.pointerType === 'touch' && mode === 'fit' ? { x: ev.clientX, y: ev.clientY } : null;
    });
    stage.addEventListener('pointerup', function (ev) {
      if (!s) return;
      var dx = ev.clientX - s.x, dy = ev.clientY - s.y;
      s = null;
      if (Math.abs(dx) > 48 && Math.abs(dx) > 2 * Math.abs(dy)) { dragged = true; step(dx < 0 ? 1 : -1); }
    });
  }

  // The figures a reader can step through from this one: its own strip on an index
  // page, or every figure on a report.
  function members(img) {
    var scope = img.closest('.fig-strip') || document;
    return [].slice.call(scope.querySelectorAll(ZOOM)).filter(function (el) {
      return el.tagName === 'IMG' && (scope !== document || !el.closest('.fig-strip'));
    });
  }
  function step(d) { go(at + d); }
  function go(i) {
    if (i < 0 || i >= set.length || i === at) return;
    at = i;
    show(set[at]);
  }
  function preload(i) {
    var el = set[i];
    if (!el) return;
    var src = fullSrc(el);
    if (src) { var p = new Image(); p.src = src; }
  }

  // *again* is the same figure in its other variant: the one on screen stands in, at its
  // zoom and scroll, until the new one has loaded.
  function show(img, again) {
    var fig = img.closest('figure'), own = fig && fig.querySelector('figcaption'),
      full = fullSrc(img), shown = img.currentSrc || img.src, d = want(img);
    if (!again) cur = { ar: ratio(img), base: d.w, natural: shown === full ? img.naturalWidth : 0 };
    // Fix the box before any bytes arrive: an image that hasn't loaded has no intrinsic
    // size, so without this the panel opens flat and jumps open when the figure lands.
    big.style.aspectRatio = cur.ar ? cur.ar.toFixed(4) : '';
    big.alt = img.alt || '';
    cap.textContent = ((own && own.textContent) || img.alt || '').trim();
    cap.hidden = !cap.textContent;
    var many = set.length > 1;
    dlg.classList.toggle('mini-lightbox-set', many);
    count.textContent = many ? at + 1 + ' / ' + set.length : '';
    prevBtn.hidden = nextBtn.hidden = !many;
    prevBtn.disabled = at === 0;
    nextBtn.disabled = at === set.length - 1;
    // Go to figure only where it would move the page: not for the figure the panel opened
    // on, nor one already in full view (an index thumbnail beside the one opened).
    var r = img.getBoundingClientRect();
    gotoBtn.hidden = img === opener || (r.top >= 0 && r.bottom <= window.innerHeight && r.width > 0);
    // Start from the image the page is already showing (on the index a cached
    // thumbnail, on a report the figure itself), so the panel paints this frame rather
    // than holding the figure opened before it. Blown up from a thumbnail it is soft, so
    // it reads as a placeholder until the real one arrives.
    var turn = ++seq;
    if (!again) {
      if (img.complete && img.naturalWidth) big.src = shown;
      else big.removeAttribute('src');
      big.classList.toggle('mini-lightbox-loading', shown !== full || !img.complete);
      stage.scrollLeft = stage.scrollTop = 0;
    }
    apply();
    var pre = new Image();
    // Swapping to a decoded image paints without an empty frame in between. A step
    // while this one loads takes the panel, so a stale arrival is dropped.
    pre.onload = pre.onerror = function () {
      if (turn !== seq) return;
      if (pre.naturalWidth) {
        big.src = full;
        cur.natural = pre.naturalWidth;
        if (!cur.ar) cur.ar = pre.naturalWidth / pre.naturalHeight;
        apply();
      }
      big.classList.remove('mini-lightbox-loading');
      preload(at + 1);
      preload(at - 1);
    };
    pre.src = full;
  }
  function open(img) {
    chrome();
    set = members(img);
    at = Math.max(0, set.indexOf(img));
    if (set.indexOf(img) < 0) set = [img];
    opener = img;
    show(img);
    if (!dlg.open) dlg.showModal();
    apply();  // the panel has a size now, so Fit can be measured
  }

  function target(ev) {
    return ev.target.closest ? ev.target.closest(ZOOM) : null;
  }
  document.addEventListener('click', function (ev) {
    if (ev.button || ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
    var img = target(ev);
    if (img && !(dlg && dlg.contains(img))) { ev.preventDefault(); open(img); }
  });
  document.addEventListener('keydown', function (ev) {
    if (ev.key !== 'Enter' && ev.key !== ' ') return;
    var img = target(ev);
    if (img) { ev.preventDefault(); open(img); }
  });
  window.addEventListener('resize', function () { if (dlg && dlg.open) apply(); });
  // A change of colour scheme while the panel is open: show the other variant, at the same zoom.
  var scheme = matchMedia('(' + DARK + ')');
  function rescheme() {
    if (!dlg || !dlg.open || !set[at]) return;
    show(set[at], true);
  }
  if (scheme.addEventListener) scheme.addEventListener('change', rescheme);
  else if (scheme.addListener) scheme.addListener(rescheme);
})();
