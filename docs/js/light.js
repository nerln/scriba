// The light, and what moves as the page goes by: the window that opens, the lines that end
// in the two dots. Only transforms and opacity. With reduced motion, or without this file,
// the page is the same page standing still.
(function () {
  "use strict";

  var root = document.documentElement;
  var calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (!calm) root.classList.add("play3d");

  function all(sel, el) { return [].slice.call((el || document).querySelectorAll(sel)); }
  function clamp(v) { return v < 0 ? 0 : v > 1 ? 1 : v; }
  function between(p, a, b) { var t = clamp((p - a) / (b - a)); return t * t * (3 - 2 * t); }
  function mix(a, b, t) { return a + (b - a) * t; }
  function centre(el) { var q = el.getBoundingClientRect(); return { x: q.left + q.width / 2, y: q.top + q.height / 2 }; }
  function through(section) {
    var q = section.getBoundingClientRect(), room = q.height - innerHeight;
    return { p: clamp(-q.top / room), here: q.top < innerHeight * 0.5 && q.bottom > innerHeight * 0.5, near: q.top < innerHeight && q.bottom > 0 };
  }

  // === where the light is =================================================

  var lamp = document.getElementById("light");
  var spots = all("[data-speaks] > .who > .colon");
  var at = null, word = null, run = null, until = 0, busy = false;

  function aim(now) {
    if (run) {
      var n = Math.floor((now - run.from) / 120);
      if (n < run.dots.length) return centre(run.dots[Math.max(0, n)]);
      if (now - run.from > run.dots.length * 120 + 500) run = null;
      else return centre(run.dots[run.dots.length - 1]);
    }
    if (word) {
      var w = centre(word);
      if (w.y > 0 && w.y < innerHeight) return w;
    }
    var held = window3d.hold() || ending.hold();
    lamp.classList.toggle("wide", !!(held && held.wide));
    if (held) return held;
    var spot = spots[0];
    spots.forEach(function (s) { if (s.getBoundingClientRect().top < innerHeight * 0.66) spot = s; });
    var c = centre(spot);
    // Hung on the line, it never leaves the screen: what was said last goes on being lit.
    c.y = Math.max(c.y, innerHeight * 0.2);
    return c;
  }

  function frame(now) {
    window3d.draw();
    ending.draw();
    var to = aim(now), pull = calm || !at ? 1 : word || run ? 0.2 : 0.13;
    at = at ? { x: mix(at.x, to.x, pull), y: mix(at.y, to.y, pull) } : to;
    lamp.style.setProperty("--x", at.x.toFixed(1) + "px");
    lamp.style.transform = "translate3d(" + at.x.toFixed(1) + "px," + at.y.toFixed(1) + "px,0)";
    var there = Math.abs(at.x - to.x) + Math.abs(at.y - to.y) < 0.6;
    if (word || run || !there || now < until) requestAnimationFrame(frame);
    else busy = false;
  }
  function wake() {
    until = performance.now() + 250;
    if (!busy) { busy = true; requestAnimationFrame(frame); }
  }

  // === the window =========================================================

  // Two real pictures of the app, 2522 by 1738, and what is lifted out of them. A piece is
  // its place in the picture (x, y, width, height), then how far it comes out and how far it
  // goes sideways and down, then where it sits when that is not where it was: x, y, width.
  // On a phone the window is drawn again with the same pieces, at a size that can be read.
  var WIDE = {
    w: 2522, h: 1738, side: 210, turn: [12, 38, -3], back: 1.15,
    plates: [[0, 0, 599, 1738], [601, 0, 1921, 1738]],
    before: [
      [20, 225, 561, 77, 150, -30, -10], [27, 312, 553, 68, 90, -20, 0], [27, 455, 520, 62, 60, -10, 10],
      [990, 160, 330, 46, 90, 0, -40], [997, 308, 1130, 172, 170, 10, -30], [997, 482, 1130, 148, 260, 20, 0],
      [997, 754, 1130, 59, 440, -70, 90], [23, 1615, 554, 58, 110, -30, 20]
    ],
    after: [
      [20, 225, 561, 77, 120, -30, -10], [655, 160, 560, 90, 120, 0, -40], [1990, 160, 450, 46, 200, 30, -30],
      [655, 336, 230, 34, 60, 0, -20], [657, 396, 1312, 138, 430, 40, -20], [657, 562, 1584, 138, 320, 20, 0],
      [655, 724, 530, 40, 200, 0, 10], [657, 839, 519, 58, 260, 0, 20], [657, 1036, 864, 44, 160, 0, 30],
      [655, 1324, 1000, 40, 120, 0, 20], [655, 1370, 1240, 40, 180, 10, 34], [655, 1416, 540, 40, 240, 20, 48],
      [655, 1462, 1210, 40, 300, 30, 62], [655, 1508, 1760, 72, 360, 40, 78], [655, 1584, 1230, 40, 420, 50, 96],
      [655, 1630, 860, 40, 470, 60, 114]
    ]
  };
  var PHONE = {
    w: 700, h: 690, side: 0, turn: [9, 17, -2], back: 0.3,
    plates: [[0, 0, 700, 690]],
    before: [
      [601, 0, 700, 105, 0, 0, 0, 0, 0, 700], [20, 225, 561, 77, 60, 0, -24, 40, 128, 561],
      [990, 160, 330, 46, 30, 0, -10, 40, 246, 330], [1010, 326, 620, 52, 70, 6, 4, 40, 322, 620],
      [1010, 503, 330, 56, 50, 0, 16, 40, 406, 330], [1262, 754, 600, 59, 120, 0, 34, 50, 520, 600]
    ],
    after: [
      [601, 0, 700, 105, 0, 0, 0, 0, 0, 700], [657, 396, 760, 100, 90, 0, -22, 36, 122, 628], [657, 562, 760, 86, 70, 0, -8, 36, 226, 628],
      [657, 839, 519, 58, 50, 0, 6, 36, 336, 519], [655, 1324, 652, 40, 40, 0, 14, 40, 438, 620],
      [655, 1370, 450, 40, 55, 0, 20, 40, 494, 428], [655, 1416, 510, 40, 70, 0, 26, 40, 550, 485], [655, 1462, 530, 40, 85, 0, 32, 40, 606, 504]
    ]
  };

  var window3d = (function () {
    var stage = document.getElementById("window"), none = { draw: function () {}, hold: function () { return null; } };
    if (calm || !stage) return none;
    var win = stage.querySelector(".win"), says = all(".say", stage), now = { p: 0 };
    var form, before, after, k = 1;

    function part(cls, from, to, img) {
      var el = document.createElement("div"), high = to[2] * from[3] / from[2];
      el.className = cls;
      el.style.left = 100 * to[0] / form.w + "%";
      el.style.top = 100 * to[1] / form.h + "%";
      el.style.width = 100 * to[2] / form.w + "%";
      el.style.height = 100 * high / form.h + "%";
      if (img) {
        el.style.backgroundImage = "url(" + img + ")";
        el.style.backgroundSize = 252200 / from[2] + "% auto";
        el.style.backgroundPosition = 100 * from[0] / (2522 - from[2]) + "% " + 100 * from[1] / Math.max(1, 1738 - from[3]) + "%";
      }
      return el;
    }
    function build(img, list) {
      var set = document.createElement("div"), made = { plates: [], shades: [], holes: [], pieces: [] };
      set.className = "set";
      form.plates.forEach(function (r) {
        var el = part(form === PHONE ? "plate plain" : "plate", r, r, form === PHONE ? "" : img), shade = document.createElement("div");
        shade.className = "shade";
        el.append(shade);
        made.plates.push(el);
        made.shades.push(shade);
        set.append(el);
      });
      list.forEach(function (r) {
        var to = r.length > 7 ? r.slice(7) : r, hole = part("hole", r, to), el = part("piece", r, to, img);
        made.holes.push(hole);
        made.pieces.push({ el: el, z: r[4], x: r[5], y: r[6], aside: form.side && r[0] < 600 ? 1 : 0 });
        set.append(hole);
      });
      made.pieces.forEach(function (piece) { set.append(piece.el); });
      win.append(set);
      return made;
    }
    function shape() {
      var next = innerWidth < 700 ? PHONE : WIDE;
      if (next !== form) {
        form = next;
        all(".set", win).forEach(function (el) { el.remove(); });
        win.style.aspectRatio = form.w + " / " + form.h;
        before = build("img/window-start.webp", form.before);
        after = build("img/window-names.webp", form.after);
      }
      k = win.offsetWidth / form.w;
    }
    shape();
    addEventListener("resize", shape);

    // `open` is how far the window has come apart, `there` how much of its pieces is in it:
    // the first ones leave past the reader, and only then the others rise out of the window.
    function place(set, shown, open, there, leaving) {
      var n = set.pieces.length, wide = form.w;
      set.plates.forEach(function (el, i) {
        el.style.visibility = shown ? "" : "hidden";
        el.style.transform = "translate3d(" + (i || !form.side ? 0 : -form.side * k * open) + "px,0," + (i || !form.side ? 0 : 120 * k * open) + "px)";
        set.shades[i].style.opacity = clamp(open * 1.15);
      });
      set.pieces.forEach(function (piece, i) {
        var t = clamp(open * 1.3 - i * 0.3 / n), here = clamp(there * 1.6 - (n - 1 - i) * 0.6 / n), aside = piece.aside;
        t = t * t * (3 - 2 * t);
        here = here * here * (3 - 2 * here);
        var gone = 1 - here, hole = set.holes[i];
        var x = (piece.x * 1.6 - piece.z * form.back) * t - aside * form.side * open, y = piece.y * 1.6 * t;
        var z = 1 + piece.z * 1.7 * t * (leaving ? 1 : 0.15 + 0.85 * here) + aside * 120 * open;
        if (leaving) { x += gone * wide * 0.5; y -= gone * wide * 0.1; z += gone * wide * 0.16; } else y += gone * wide * 0.02;
        hole.style.opacity = clamp(open * 6) * here;
        hole.style.transform = "translate3d(" + (aside ? -form.side * k * open : 0) + "px,0," + (aside ? 120 * k * open + 0.5 : 0.5) + "px)";
        piece.el.style.visibility = here > 0.01 ? "" : "hidden";
        piece.el.style.opacity = leaving ? clamp(here * 2.4) : here;
        piece.el.style.setProperty("--e", (t * (piece.z ? 1 : 0)).toFixed(3));
        piece.el.style.transform = "translate3d(" + x * k + "px," + y * k + "px," + z * k + "px)";
      });
    }
    function draw() {
      now = through(stage);
      if (!now.near) return;
      var p = now.p, open = p < 0.48 ? between(p, 0.03, 0.3) : 1 - between(p, 0.62, 0.86);
      var left = between(p, 0.31, 0.45), come = between(p, 0.4, 0.57), first = p < 0.4, turn = form.turn;
      win.style.transform = "rotateX(" + mix(3, turn[0], open) + "deg) rotateY(" + mix(first ? 13 : 9, turn[1], open) + "deg) rotateZ(" + mix(0, turn[2], open) + "deg) scale(" + mix(0.98, form.side ? 0.92 : 0.9, open) + ")";
      // The frame is one and the same by now, so it can change hands with nobody seeing it.
      place(before, first, open, 1 - left, true);
      place(after, !first, open, come, false);
      // One answer pushes the other up and takes its place.
      var next = between(p, 0.44, 0.58), base = innerWidth < 900 ? 0 : -50;
      says.forEach(function (say, i) {
        var seen = i ? between(next, 0.35, 1) : 1 - between(next, 0, 0.6), way = i ? 1 - next : -next;
        say.style.opacity = seen;
        say.style.visibility = seen ? "" : "hidden";
        say.style.transform = "translate3d(0,calc(" + base + "% + " + way * 34 + "vh),0)";
      });
    }
    function hold() {
      if (!now.here) return null;
      if (now.p < 0.05 || now.p > 0.52) return centre(says[now.p < 0.5 ? 0 : 1].querySelector(".scriba .colon"));
      var set = now.p < 0.4 ? before : after, q = set.plates[set.plates.length - 1].getBoundingClientRect();
      return { x: q.left + (form.side ? 0 : q.width * 0.5), y: q.top + q.height * 0.56, wide: true };
    }
    return { draw: draw, hold: hold };
  })();

  // === the end ============================================================

  var ending = (function () {
    var section = document.querySelector(".end"), none = { draw: function () {}, hold: function () { return null; }, set: function () {} };
    if (!section) return none;
    var dots = section.querySelector(".word .colon"), now = { p: 1, here: false };
    function hold() { return now.here ? centre(dots) : null; }
    if (calm) return { draw: function () { now = { here: section.getBoundingClientRect().top < innerHeight * 0.6 }; }, hold: hold, set: none.set };

    var pin = section.querySelector(".pin"), letters = all(".word > span:not(.colon)", section), foot = all(".tag, .small", section);
    var list = document.createElement("ol"), flash = document.createElement("div"), bars = [], homes = [], goal = { x: 0, y: 0 };
    list.className = "bars";
    list.setAttribute("aria-hidden", "true");
    flash.className = "flash";
    pin.prepend(flash, list);

    function measure() {
      var p = pin.getBoundingClientRect(), d = centre(dots);
      goal = { x: d.x - p.left, y: d.y - p.top };
      list.style.top = (pin.offsetHeight - list.offsetHeight) / 2 + "px";
      homes = bars.map(function (b) { return { x: list.offsetLeft + b.offsetLeft + b.offsetWidth / 2, y: list.offsetTop + b.offsetTop + b.offsetHeight / 2 }; });
      flash.style.left = goal.x + "px";
      flash.style.top = goal.y + "px";
    }
    function set(lines) {
      list.textContent = "";
      bars = lines.map(function (l) {
        var li = document.createElement("li"), b = document.createElement("b"), dot = document.createElement("span");
        li.className = "glass";
        b.textContent = l[0];
        dot.className = "colon";
        dot.textContent = ":";
        b.append(dot);
        var rest = document.createElement("span");
        rest.textContent = l[1];
        li.append(b, rest);
        list.append(li);
        return li;
      });
      measure();
    }
    addEventListener("resize", measure);

    function draw() {
      now = through(section);
      if (!now.near) return;
      var p = now.p;
      bars.forEach(function (b, i) {
        var t = clamp((p - 0.05 - i * 0.015) / 0.32), pull = t * t * (1.6 - 0.6 * t), bend = Math.sin(Math.PI * Math.min(1, pull)), h = homes[i];
        if (!h) return;
        b.style.opacity = 1 - between(t, 0.86, 1);
        b.style.transform = "translate3d(" + (goal.x - h.x) * pull + "px," + ((goal.y - h.y) * pull + bend * (150 - i * 14)) + "px,0) rotate(" + (-26 * bend + 8 * pull) + "deg) scale(" + mix(1, 0.05, pull) + "," + mix(1, 0.3, pull) + ")";
      });
      flash.style.opacity = between(p, 0.2, 0.34) * (1 - between(p, 0.36, 0.56));
      flash.style.transform = "scale(" + mix(0.12, 1.15, between(p, 0.18, 0.4)) + ")";
      letters.forEach(function (s, i) {
        var n = letters.length - 1 - i, t = between(p, 0.27 + n * 0.02, 0.4 + n * 0.02);
        s.style.opacity = t;
        s.style.transform = "translate3d(" + (1 - t) * (n + 1) * 46 + "%,0,0) scale(" + mix(0.5, 1, t) + ",1)";
      });
      var last = between(p, 0.34, 0.47);
      foot.forEach(function (el) {
        el.style.opacity = last;
        el.style.transform = "translate3d(0," + (1 - last) * 1.6 + "rem,0)";
        el.style.visibility = last ? "" : "hidden";
      });
    }
    return { draw: draw, hold: hold, set: set };
  })();

  // === what page.js says to it ============================================

  window.scribaLight = {
    // The word being heard, or nothing.
    word: function (el) { word = el; lamp.classList.toggle("word", !!el); wake(); },
    // The lines that have just taken a name: light runs through them, one after the other.
    wave: function (items) {
      items.forEach(function (li, n) {
        li.style.setProperty("--n", n);
        li.classList.remove("wave");
        void li.offsetWidth;
        li.classList.add("wave");
      });
      run = { from: performance.now(), dots: items.map(function (li) { return li.querySelector(".colon"); }) };
      wake();
    },
    end: ending.set,
    wake: wake
  };

  addEventListener("scroll", wake, { passive: true });
  addEventListener("resize", wake);
  addEventListener("load", wake);
  if (document.fonts) document.fonts.ready.then(wake);
})();
