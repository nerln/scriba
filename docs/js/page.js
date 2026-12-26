// The page, working. Everything it says about a recording comes from recordings.js, which
// tools/site-data.py writes: swap the data and nothing in here changes.
(function () {
  "use strict";

  var root = document.documentElement;
  var data = window.scribaRecordings;
  if (!data) { root.className = ""; return; }

  var calm = matchMedia("(prefers-reduced-motion: reduce)");
  var lamp = window.scribaLight || { word: function () {}, wave: function () {}, end: function () {}, wake: function () {} };
  var PAUSE = 4;           // as in WordTrack.swift: after this a voice starts a new line
  var sections = [].slice.call(document.querySelectorAll("[data-recording]"));
  var asked = sections.filter(function (s) { return s.dataset.names === "ask"; })[0];
  var first = data[asked.dataset.recording];
  var labels = Object.keys(first.voices).sort();

  // === names ==============================================================

  // Who has a name so far, under the name the run had for them. Kept in this page only.
  var typed = {};
  var redraw = [];

  function named(person) { return typed[person] || person; }
  function numbered(label) { return "Voice " + (parseInt(label.slice(8), 10) + 1); }
  function changed(what) { redraw.forEach(function (f) { f(what); }); }

  // === small things =======================================================

  function make(tag, cls, text) {
    var el = document.createElement(tag);
    if (cls) el.className = cls;
    if (text != null) el.textContent = text;
    return el;
  }
  function button(cls, text, onClick) {
    var el = make("button", cls, text);
    el.type = "button";
    el.addEventListener("click", onClick);
    return el;
  }
  function clock(seconds) {
    var s = Math.max(0, Math.floor(seconds)), two = function (n) { return (n < 10 ? "0" : "") + n; };
    return two(Math.floor(s / 60)) + ":" + two(s % 60);
  }
  function linesOf(words) {
    var lines = [];
    words.forEach(function (w, i) {
      var before = words[i - 1];
      if (before && before[3] === w[3] && w[0] - before[1] <= PAUSE) lines[lines.length - 1].push(i);
      else lines.push([i]);
    });
    return lines;
  }

  // The two dots land after a name the moment it has one, line after line.
  function land(items) {
    items.forEach(function (li, n) {
      var dots = li.querySelector(".colon");
      dots.classList.remove("falls");
      void dots.offsetWidth;
      dots.style.setProperty("--n", n);
      dots.classList.add("falls");
    });
    lamp.wave(items);
  }

  // === one recording ======================================================

  var playing = null;      // one is heard at a time

  function show(section) {
    var stem = section.dataset.recording, rec = data[stem];
    if (!rec) return;
    var words = rec.words, lines = linesOf(words), spans = [], items = [];
    var list = section.querySelector(".turns");
    var film = section.querySelector("video");
    var media = film || new Audio();
    if (!film) { media.preload = asked === section ? "metadata" : "none"; media.src = "audio/" + stem + ".m4a"; }

    list.textContent = "";
    lines.forEach(function (line) {
      var li = make("li"), at = words[line[0]][0], label = words[line[0]][3];
      li.dataset.voice = label;
      if (film && (rec.voices[label] || {}).name === "You") li.className = "asks";
      var cell = make("div", "cell");
      if (!film) {
        var go = button("at", clock(at), function () { play(at); });
        go.setAttribute("aria-label", "Listen from " + clock(at));
        cell.append(go);
      }
      var who = make("span", "who");
      who.append(make("span", "name"), make("span", "colon", ":"));
      cell.append(who);
      var said = make("p");
      line.forEach(function (i, n) {
        var w = make("span", "w", words[i][2]);
        w.dataset.i = i;
        spans[i] = w;
        if (n) said.append(" ");
        said.append(w);
      });
      li.append(cell, " ", said);
      items.push(li);
      list.append(li);
    });
    function linesOfVoice(label) { return items.filter(function (li) { return li.dataset.voice === label; }); }

    // --- listening

    var bar = section.querySelector(".player");
    var toggle = section.querySelector(".play"), range = bar && bar.querySelector("input");
    var now = bar && bar.querySelector(".now"), lit = -1, follow = false, frame = 0;

    function wordAt(t) {
      if (!words.length || t < words[0][0]) return -1;
      var lo = 0, hi = words.length - 1;
      while (lo < hi) {
        var mid = (lo + hi + 1) >> 1;
        if (words[mid][0] <= t) lo = mid; else hi = mid - 1;
      }
      return lo;
    }
    function light(i) {
      if (i === lit) return;
      if (spans[lit]) spans[lit].classList.remove("lit");
      lit = i;
      if (!spans[i]) return;
      spans[i].classList.add("lit");
      if (!media.paused) lamp.word(spans[i]);
      var li = spans[i].closest("li");
      if (li.hidden) unfold();
      if (follow) keepInView(spans[i]);
    }
    // Follow, as in the app: the word being heard stays in view, until the reader scrolls.
    function keepInView(el) {
      var box = el.getBoundingClientRect(), high = innerHeight;
      if (box.bottom > high * 0.86 || box.top < 90) scrollBy({ top: box.top - high * 0.4, behavior: "smooth" });
    }
    function progress() {
      if (!bar) return;
      var t = media.currentTime;
      now.textContent = clock(t);
      range.style.setProperty("--p", 100 * t / range.max + "%");
      // Left alone while it has the focus: a screen reader says every change of it.
      if (document.activeElement !== range || media.paused) range.value = t;
    }
    function tick() {
      light(wordAt(media.currentTime));
      progress();
      frame = media.paused ? 0 : requestAnimationFrame(tick);
    }
    function seek(t) {
      var reach = media.seekable;
      if (media.readyState && (!reach.length || reach.end(reach.length - 1) < t)) {
        // A server that does not send parts of a file: take all of it, then go there.
        return fetch(media.src).then(function (r) { return r.blob(); }).then(function (b) {
          media.src = URL.createObjectURL(b);
          media.currentTime = t;
        });
      }
      media.currentTime = t;
      return Promise.resolve();
    }
    function play(from) {
      if (playing && playing !== media) playing.pause();
      playing = media;
      follow = !calm.matches && !film;
      seek(from == null ? (media.ended ? 0 : media.currentTime) : from)
        .then(function () { return media.play(); }).catch(function () {});
    }

    media.addEventListener("play", function () {
      if (toggle) toggle.textContent = "Pause";
      cancelAnimationFrame(frame);
      tick();
    });
    media.addEventListener("pause", function () {
      if (toggle) toggle.textContent = "Play and read";
      tick();
      lamp.word(null);
    });
    media.addEventListener("ended", function () { light(-1); });
    media.addEventListener("seeked", function () { if (media.paused) tick(); });
    ["wheel", "touchmove", "keydown"].forEach(function (e) {
      addEventListener(e, function () { follow = false; }, { passive: true });
    });

    list.addEventListener("click", function (e) {
      var w = e.target.closest(".w");
      // A drag still selects the text, as in the app.
      if (w && !String(getSelection())) play(words[w.dataset.i][0]);
    });

    if (bar) {
      var total = rec.duration || words[words.length - 1][1];
      range.max = total;
      bar.querySelector(".all").textContent = " / " + clock(total);
      var people = Object.keys(rec.voices).length;
      bar.querySelector(".facts").textContent = rec.language + ", " + people + (people === 1 ? " speaker" : " speakers");
      range.addEventListener("input", function () {
        range.setAttribute("aria-valuetext", clock(range.value));
        seek(+range.value).then(tick);
      });
      // With the keys it goes from word to word, which is what a click does.
      range.addEventListener("keydown", function (e) {
        var step = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[e.code];
        if (!step) return;
        e.preventDefault();
        var i = Math.min(words.length - 1, Math.max(0, wordAt(media.currentTime) + step));
        range.setAttribute("aria-valuetext", clock(words[i][0]) + ", " + words[i][2]);
        seek(words[i][0]).then(function () { range.value = words[i][0]; tick(); });
      });
    }
    if (toggle) {
      toggle.addEventListener("click", function () { if (media.paused) play(); else media.pause(); });
      // On a phone the player goes down where the thumb is, for as long as there is
      // something of this recording to read.
      var dock = bar && bar.parentNode, small = matchMedia("(max-width: 699px)");
      if (dock) {
        var hang = function () {
          var held = small.matches && dock.getBoundingClientRect().bottom < 0 &&
            section.getBoundingClientRect().bottom > innerHeight * 0.55;
          if (held !== bar.classList.contains("held")) {
            dock.style.minHeight = held ? bar.offsetHeight + "px" : "";
            bar.classList.toggle("held", held);
          }
        };
        addEventListener("scroll", hang, { passive: true });
        addEventListener("resize", hang);
        hang();
      }
      // The pause button leaves with the section, so the sound does too.
      new IntersectionObserver(function (seen) {
        if (!seen[0].isIntersecting) media.pause();
      }).observe(section);
    }

    // --- part of it folded away

    var more = section.querySelector(".more"), shown = +section.dataset.show || items.length;
    function unfold() {
      items.forEach(function (li) { li.hidden = false; });
      if (more) more.hidden = true;
    }
    if (more) {
      var rest = items.length - shown;
      items.slice(shown).forEach(function (li) { li.hidden = true; });
      more.hidden = rest <= 0;
      var unfolds = more.querySelector("button");
      unfolds.textContent = "…and " + rest + (rest === 1 ? " more turn" : " more turns");
      unfolds.addEventListener("click", function () {
        unfold();
        items[shown].querySelector(".at").focus({ preventScroll: true });
      });
    }

    // --- who

    var answer = "";       // what was said to the question, where there is one
    function name(label, text) {
      linesOfVoice(label).forEach(function (li) {
        li.classList.toggle("bare", !text);
        li.querySelector(".name").textContent = text || numbered(label);
      });
    }
    Object.keys(rec.voices).forEach(function (label) {
      var voice = rec.voices[label], mine = linesOfVoice(label), top = mine[0];
      if (!top) return;
      if (section === asked) return field(label, voice.name, mine);
      if (voice.how === "maybe") return question(label, voice, top);
      if (voice.how === "registry") {
        // The two that were known, as the app says it: who, from where, how alike.
        var card = make("li", "glass"), who = make("span"), text = make("span");
        who.append(text, make("span", "colon", ":"));
        card.append(who, make("small", "", "from the voice registry" + (voice.score ? " · " + voice.score.toFixed(2) : "")));
        section.querySelector(".known").append(card);
        redraw.push(function () { text.textContent = named(voice.name); });
        text.textContent = named(voice.name);
      }
      function draw() { name(label, voice.name && named(voice.name)); }
      redraw.push(draw);
      draw();
    });

    function field(label, person, mine) {
      var input = make("input"), old = mine[0].querySelector(".name");
      input.type = "text";
      input.placeholder = numbered(label);
      input.setAttribute("aria-label", "Name of " + numbered(label));
      input.autocomplete = "off";
      input.spellcheck = false;
      input.maxLength = 24;
      input.dataset.person = person;
      old.replaceWith(input);
      function draw() {
        var text = typed[person] || "";
        if (input.value.trim() !== text) input.value = text;
        mine.forEach(function (li, n) {
          li.classList.toggle("bare", !text);
          if (n) li.querySelector(".name").textContent = text || numbered(label);
        });
      }
      input.addEventListener("input", function () {
        var had = typed[person];
        typed[person] = input.value.trim();
        changed();
        if (!had && typed[person]) land(mine);
        count(typed[person], mine.length);
      });
      input.addEventListener("keydown", function (e) { if (e.code === "Enter") input.blur(); });
      redraw.push(draw);
      draw();
    }

    // The answer is the button: press it and the question becomes a name.
    function question(label, voice, top) {
      var pill = section.querySelector(".pill"), text = pill.querySelector(".answer"), leave = section.querySelector(".leave");
      if (voice.score) section.querySelector(".score").textContent = voice.score.toFixed(2);
      function say(what) {
        // The glass keeps the size of the question.
        if (what) pill.style.minWidth = pill.offsetWidth / parseFloat(getComputedStyle(pill).fontSize) + "em";
        else pill.style.minWidth = "";
        answer = what;
        draw();
        if (what === "yes") land([top]);
      }
      function draw() {
        var person = named(voice.name);
        name(label, answer === "yes" ? person : "");
        text.textContent = "";
        if (answer) text.append(answer === "yes" ? "It is " : "", make(answer === "yes" ? "em" : "span", "", answer === "yes" ? person : numbered(label)), make("span", "colon", ":"));
        else text.append("Maybe ", make("em", "", person), "?");
        pill.classList.toggle("yes", answer === "yes");
        pill.classList.toggle("no", answer === "no");
        pill.classList.toggle("bare", answer === "no");
        leave.textContent = answer ? "Ask me again" : "Leave it";
      }
      pill.addEventListener("click", function () { if (answer !== "yes") say("yes"); });
      leave.addEventListener("click", function () { say(answer ? "" : "no"); });
      redraw.push(draw);
      draw();
    }
  }

  // === the line above the interview ======================================

  var said = document.getElementById("count"), saying = 0;
  function count(who, n) {
    clearTimeout(saying);
    saying = setTimeout(function () { said.textContent = who ? who + " is on " + n + " lines." : ""; }, 500);
  }

  function fillIn() {
    var inputs = labels.map(function (l) {
      return asked.querySelector('input[data-person="' + first.voices[l].name + '"]');
    });
    var letters = [];
    inputs.forEach(function (input) {
      var whole = input.dataset.person;
      for (var i = 1; i <= whole.length; i++) letters.push([input, whole.slice(0, i)]);
    });
    (function next() {
      var step = letters.shift();
      if (!step) return;
      step[0].value = step[1];
      step[0].dispatchEvent(new Event("input"));
      if (calm.matches) next(); else setTimeout(next, letters.length && letters[0][0] !== step[0] ? 420 : 95);
    })();
  }

  // === the files ==========================================================

  // The text of a file is shown as it is, every character of it. What is there for a
  // program and not for a reader is only paler: the marks of Markdown, and the times.
  var PIECES = /([\uE000-\uE0FF]|\*\*|^#+ |\[\d\d:\d\d\]|^(?:\d+\n)?[\d:.,]{9,} --> [\d:.,]{9,}$|<v |>|\[(?=[\uE000-\uE0FF])|\](?= ))/m;
  var MARKS = /^(\*\*|#+ |<v |>|\[|\])$/, TIMES = /^\[\d\d:\d\d\]$| --> /;

  function files() {
    var tabs = document.querySelector("#files .names"), panel = document.getElementById("file"), open = 0;
    var people = labels.map(function (l) { return first.voices[l].name; });
    var stem = asked.dataset.recording;

    // The names are marks in the text, one character each, so they can be typed over.
    function fill() {
      var file = first.files[open], json = file.format === "json";
      panel.textContent = "";
      file.text.split(PIECES).forEach(function (part) {
        if (!part) return;
        var person = part.length === 1 && people[part.charCodeAt(0) - 0xE000];
        if (person) {
          var who = named(person);
          panel.append(make("b", "", json ? JSON.stringify(who).slice(1, -1) : who));
        } else if (!json && MARKS.test(part)) panel.append(make("i", "mark", part));
        else if (!json && TIMES.test(part)) panel.append(make("i", "", part));
        else panel.append(part);
      });
    }
    function choose(n) {
      open = n;
      [].forEach.call(tabs.children, function (tab, i) {
        tab.setAttribute("aria-selected", i === n);
        tab.tabIndex = i === n ? 0 : -1;
      });
      panel.setAttribute("aria-labelledby", "file-" + n);
      panel.scrollTop = 0;
      fill();
    }
    first.files.forEach(function (file, n) {
      var tab = button("", "", function () { choose(n); });
      tab.id = "file-" + n;
      tab.setAttribute("role", "tab");
      tab.setAttribute("aria-controls", "file");
      var end = file.name.slice(stem.length).trim(), plain = end.replace(/^\(source\)/, "");
      tab.className = "glass";
      tab.style.setProperty("--r", (n - (first.files.length - 1) / 2) * 1.5 + "deg");
      tab.append(make("b", "", plain), make("small", "", { source: "to read", md: "for notes", txt: "plain text", srt: "subtitles", vtt: "subtitles", json: "for a program" }[file.format]));
      tab.setAttribute("aria-label", file.name);
      tabs.append(tab);
    });
    tabs.addEventListener("keydown", function (e) {
      var step = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.code], n = first.files.length;
      if (!step) return;
      e.preventDefault();
      choose((open + step + n) % n);
      tabs.children[open].focus();
    });
    panel.setAttribute("role", "tabpanel");
    panel.removeAttribute("aria-label");
    redraw.push(fill);
    choose(0);
  }

  // === all of it ==========================================================

  sections.forEach(show);
  files();

  var filler = document.getElementById("fill");
  filler.textContent = labels.map(function (l) { return numbered(l) + " is " + first.voices[l].name; }).join(", ");
  filler.addEventListener("click", fillIn);

  // The interview once more, for the end of the page.
  var closing = linesOf(first.words).map(function (line) {
    return [first.words[line[0]][3], line.map(function (i) { return first.words[i][2]; }).join(" ")];
  });
  function close() {
    lamp.end(closing.map(function (l) { return [named(first.voices[l[0]].name), l[1]]; }));
  }
  redraw.push(close);

  root.classList.add("ready");
  close();
  lamp.wake();
})();
