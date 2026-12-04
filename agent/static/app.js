"use strict";

(function () {
  const POLL_MS = 2000;
  const PENDING_MS = 20000;
  const STATUS_MS = 30000;
  const THEME_KEY = "reading-room-theme";
  const SVG_NS = "http://www.w3.org/2000/svg";
  const TITLES = { ask: "Ask", library: "Library", add: "Add video", approvals: "Approvals", activity: "Activity" };
  const SOURCE_LABEL = { youtube: "YouTube", instagram: "Instagram", note: "Note" };
  const SOURCE_ICON = { youtube: "icon-youtube.svg", instagram: "icon-instagram.svg", note: "icon-note.svg" };
  const STATE_WORD = { done: "Answered", approval: "Waiting for approval", error: "Failed" };
  const JOB_WORD = { queued: "Queued", running: "Running", done: "Done", error: "Failed" };
  const TRANSCRIPT_WORD = { "captions (uploaded)": "YouTube captions (uploaded)",
    "captions (automatic)": "YouTube captions (automatic)", whisper: "Whisper" };
  const MODE_HINT = {
    captions: "Uses the video's captions when it has them. Otherwise each video is downloaded and transcribed on this computer.",
    whisper: "Each video is downloaded and transcribed on this computer.",
    combined: "Experimental. Each video is downloaded and transcribed on this computer, and the local model merges it with the captions piece by piece. Slow."
  };
  const COVER_INK = ["#2e5e50", "#9a6512", "#3e5a78", "#7a3f6e", "#8a3b2e", "#4f6b3a", "#2f4f6f"];
  const COVER_TINT = ["#dfe9e2", "#f3e6c8", "#dde6ef", "#eadbe7", "#efd9d1", "#e1ebd6", "#d9e4ee"];
  const EXAMPLES = [
    "What ratio should I feed my sourdough starter?",
    "Which notes mention cooking?",
    "Summarize what my saved notes say about bread."
  ];

  const state = {
    notes: null,
    history: [],
    pending: [],
    pendingLoaded: false,
    pendingError: "",
    pendingBox: null,
    jobs: [],
    jobsError: "",
    jobsBox: null,
    pollTimer: 0,
    routeSeq: 0
  };

  const $ = (sel) => document.querySelector(sel);
  const enc = (s) => encodeURIComponent(String(s));
  const noteHref = (id) => "#/library/" + enc(id);
  const reducedMotion = () => !!(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);

  // ---------- DOM helpers (no innerHTML; server data only ever becomes text) ----------

  function el(tag, props, ...kids) {
    const node = document.createElement(tag);
    if (props) {
      for (const [key, value] of Object.entries(props)) {
        if (value === null || value === undefined || value === false) continue;
        if (key === "class") node.className = value;
        else if (key.startsWith("on") && typeof value === "function") node.addEventListener(key.slice(2), value);
        else if (value === true) node.setAttribute(key, "");
        else node.setAttribute(key, String(value));
      }
    }
    for (const kid of kids.flat()) {
      if (kid === null || kid === undefined || kid === false) continue;
      node.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
    }
    return node;
  }

  function text(s) {
    return document.createTextNode(s == null ? "" : String(s));
  }

  function svgEl(tag, attrs) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
    return node;
  }

  function pageHead(title, intro) {
    return el("header", { class: "page-head" },
      el("h1", { tabindex: "-1" }, title),
      intro ? el("p", { class: "lede" }, intro) : null);
  }

  function alertBox(title, detail, extra) {
    return el("div", { class: "alert", role: "alert" },
      el("p", { class: "alert-title" }, title),
      detail ? el("p", null, detail) : null,
      extra || null);
  }

  function emptyState(src, title, body, action) {
    return el("div", { class: "empty" },
      el("img", { src: src, alt: "", width: "240", height: "160" }),
      el("h2", null, title),
      el("p", null, body),
      action || null);
  }

  function announce(message) {
    const box = $("#announcer");
    if (box) box.textContent = message;
  }

  function reveal(node) {
    node.scrollIntoView({ block: "start", behavior: reducedMotion() ? "auto" : "smooth" });
  }

  // ---------- API ----------

  async function api(path, options) {
    const opts = options || {};
    const init = { method: opts.method || "GET", headers: {} };
    if (opts.body !== undefined) {
      init.headers["Content-Type"] = "application/json";
      init.body = JSON.stringify(opts.body);
    }
    let res;
    try {
      res = await fetch(path, init);
    } catch (_) {
      throw new Error("The local server did not answer. Check that it is running, then try again.");
    }
    let data = null;
    try {
      data = await res.json();
    } catch (_) {
      data = null;
    }
    if (!res.ok) {
      const msg = data && typeof data.error === "string" ? data.error : "The request failed with status " + res.status + ".";
      throw new Error(msg);
    }
    return data;
  }

  // ---------- Pure helpers ----------

  function safeExternalHref(url) {
    return typeof url === "string" && /^https:\/\/\S+$/.test(url) ? url : null;
  }

  function sourceFromUrl(url) {
    try {
      const host = new URL(url).hostname.toLowerCase();
      if (host === "youtu.be" || host.endsWith("youtube.com")) return "youtube";
      if (host.endsWith("instagram.com")) return "instagram";
    } catch (_) {
      /* not a parseable URL: fall through */
    }
    return "note";
  }

  function isVideo(source) {
    return source === "youtube" || source === "instagram";
  }

  function normalizeTag(s) {
    return String(s || "").trim().replace(/\s+/g, " ").slice(0, 40);
  }

  function sameTags(a, b) {
    return a.length === b.length && a.every((t) => b.includes(t));
  }

  function isActive(job) {
    return job.status === "queued" || job.status === "running";
  }

  function safeDecode(s) {
    try {
      return decodeURIComponent(s);
    } catch (_) {
      return s;
    }
  }

  function parseHash() {
    const parts = location.hash.replace(/^#\/?/, "").split("/").filter(Boolean).map(safeDecode);
    return [parts[0] || "ask", parts[1] || ""];
  }

  function hash32(s) {
    let h = 2166136261;
    for (const ch of String(s)) {
      h ^= ch.charCodeAt(0);
      h = Math.imul(h, 16777619);
    }
    return h >>> 0;
  }

  function oneLine(s, max) {
    const t = String(s == null ? "" : s).replace(/\s+/g, " ").trim();
    return t.length > max ? t.slice(0, max - 3) + "..." : t;
  }

  // ---------- Markdown (safe subset, built with createElement) ----------

  const INLINE = /(`[^`\n]+`|\*\*[^*\n]+\*\*|\[note-\d+(?:\s*,\s*note-\d+)*\])/;

  function inline(line) {
    const out = [];
    for (const part of String(line).split(INLINE)) {
      if (!part) continue;
      if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
        out.push(el("code", null, part.slice(1, -1)));
      } else if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
        out.push(el("strong", null, part.slice(2, -2)));
      } else if (part.startsWith("[note-")) {
        part.match(/note-\d+/g).forEach((id, i) => {
          if (i) out.push(" ");
          out.push(el("a", { class: "cite", href: noteHref(id), "aria-label": "Open cited note " + id }, id));
        });
      } else {
        out.push(part);
      }
    }
    return out;
  }

  function withBreaks(lines) {
    const out = [];
    lines.forEach((l, i) => {
      if (i) out.push(el("br"));
      out.push(...inline(l));
    });
    return out;
  }

  function renderMarkdown(src) {
    const lines = String(src || "").replace(/\r\n?/g, "\n").split("\n");
    const blocks = [];
    const UL = /^\s*[-*]\s+/;
    const OL = /^\s*\d+[.)]\s+/;
    const HEAD = /^(#{1,4})\s+(.*)$/;
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) {
        i++;
        continue;
      }
      const h = HEAD.exec(line);
      if (h) {
        blocks.push(el(h[1].length <= 2 ? "h3" : "h4", null, inline(h[2])));
        i++;
      } else if (UL.test(line) || OL.test(line)) {
        const ordered = OL.test(line);
        const re = ordered ? OL : UL;
        const items = [];
        while (i < lines.length && re.test(lines[i])) {
          items.push(el("li", null, inline(lines[i].replace(re, ""))));
          i++;
        }
        blocks.push(el(ordered ? "ol" : "ul", null, items));
      } else {
        const para = [];
        while (i < lines.length && lines[i].trim() && !HEAD.test(lines[i]) && !UL.test(lines[i]) && !OL.test(lines[i])) {
          para.push(lines[i]);
          i++;
        }
        blocks.push(el("p", null, withBreaks(para)));
      }
    }
    return blocks;
  }

  // ---------- Covers for video notes (generated per note id) ----------

  function coverArt(id) {
    const h = hash32(id);
    const c = h % COVER_INK.length;
    const ink = COVER_INK[c];
    const svg = svgEl("svg", { class: "note-cover", viewBox: "0 0 320 180", "aria-hidden": "true", focusable: "false" });
    svg.append(svgEl("rect", { width: 320, height: 180, fill: COVER_TINT[c] }));
    let s = h || 1;
    const rnd = (n) => {
      s ^= s << 13;
      s >>>= 0;
      s ^= s >>> 17;
      s ^= s << 5;
      s >>>= 0;
      return s % n;
    };
    const pattern = (h >>> 9) % 3;
    if (pattern === 0) {
      const cx = 40 + rnd(240);
      const cy = 30 + rnd(120);
      for (let r = 20; r <= 180; r += 26) {
        svg.append(svgEl("circle", { cx, cy, r, fill: "none", stroke: ink, "stroke-width": 2, "stroke-opacity": 0.5 }));
      }
    } else if (pattern === 1) {
      for (let k = 0; k < 5; k++) {
        const y = 30 + k * 32 + rnd(10);
        svg.append(svgEl("path", {
          d: `M0 ${y} Q 80 ${y - 26} 160 ${y} T 320 ${y}`,
          fill: "none", stroke: ink, "stroke-width": 7, "stroke-opacity": 0.35 + k * 0.1
        }));
      }
    } else {
      for (let k = 0; k < 9; k++) {
        const bh = 30 + rnd(110);
        svg.append(svgEl("rect", { x: 14 + k * 34, y: 170 - bh, width: 20, height: bh, fill: ink, "fill-opacity": 0.55 }));
      }
    }
    svg.append(svgEl("circle", { cx: 160, cy: 90, r: 26, fill: "#fdfaf3", "fill-opacity": 0.92 }));
    svg.append(svgEl("path", { d: "M153 77 L175 90 L153 103 Z", fill: ink }));
    return svg;
  }

  // ---------- Theme ----------

  function readTheme() {
    try {
      const v = localStorage.getItem(THEME_KEY);
      return v === "light" || v === "dark" ? v : null;
    } catch (_) {
      return null;
    }
  }

  function saveTheme(v) {
    try {
      localStorage.setItem(THEME_KEY, v);
    } catch (_) {
      /* storage blocked: the choice lasts for this page only */
    }
  }

  function effectiveTheme() {
    const set = document.documentElement.getAttribute("data-theme");
    if (set === "light" || set === "dark") return set;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }

  function updateThemeButton() {
    const dark = effectiveTheme() === "dark";
    const btn = $("#theme-toggle");
    const label = dark ? "Switch to light theme" : "Switch to dark theme";
    btn.setAttribute("aria-label", label);
    btn.title = label;
    btn.querySelector(".icon-moon").hidden = dark;
    btn.querySelector(".icon-sun").hidden = !dark;
  }

  // ---------- Status, approvals, jobs ----------

  async function refreshStatus() {
    const server = $("#server-state");
    try {
      const s = await api("/api/status");
      state.transcriptMode = s.transcript_mode;
      const modeSelect = $("#transcript-mode");
      if (modeSelect && !modeSelect.dataset.chosen) modeSelect.value = s.transcript_mode;
      $("#model-name").textContent = "Model: " + s.model;
      $("#notes-count").textContent = s.notes + (s.notes === 1 ? " note saved" : " notes saved");
      server.querySelector(".label").textContent = s.model_server_ok ? "Model server running" : "Model server not reachable";
      server.className = "server-state " + (s.model_server_ok ? "is-ok" : "is-bad");
    } catch (e) {
      $("#model-name").textContent = "Model: unknown";
      server.querySelector(".label").textContent = e.message;
      server.className = "server-state is-bad";
    }
  }

  function updateBadges() {
    const n = state.pending.length;
    document.querySelectorAll("[data-approval-count]").forEach((badge) => {
      badge.textContent = String(n);
      badge.hidden = n === 0;
    });
  }

  async function refreshPending() {
    try {
      const d = await api("/api/pending");
      state.pending = Array.isArray(d.pending) ? d.pending : [];
      state.pendingError = "";
      state.pendingLoaded = true;
    } catch (e) {
      state.pendingError = e.message;
    }
    updateBadges();
    if (state.pendingBox && state.pendingBox.isConnected) paintPending();
  }

  function paintPending() {
    const box = state.pendingBox;
    if (!box) return;
    if (!state.pendingLoaded) {
      box.replaceChildren(el("p", { class: "muted" }, state.pendingError || "Loading pending changes."));
      return;
    }
    if (state.pendingError) {
      box.replaceChildren(alertBox("Pending changes could not be refreshed.", state.pendingError));
      return;
    }
    if (state.pending.length === 0) {
      box.replaceChildren(emptyState("empty-approvals.svg", "Nothing waits for you",
        "Tag changes you propose from a note appear here. Approving one writes it. Rejecting one writes nothing."));
      return;
    }
    const n = state.pending.length;
    box.replaceChildren(
      el("p", { class: "muted" }, n + (n === 1 ? " change waits for your decision." : " changes wait for your decision.")),
      el("ul", { class: "stack-list" }, state.pending.map((r) => el("li", null, renderProposal(r))))
    );
  }

  function openApproval(result) {
    const dialog = $("#approval-dialog");
    $("#approval-body").replaceChildren(renderProposal(result));
    if (!dialog.open) dialog.showModal();
    announce("A tag change is waiting for your approval.");
  }

  function tagList(tags, changed, kind) {
    if (!tags.length) return el("p", { class: "muted" }, "No tags.");
    return el("ul", { class: "tag-list" }, tags.map((t) =>
      el("li", { class: "tag" + (changed.includes(t) ? " tag-" + kind : "") }, t)));
  }

  function summarize(added, removed) {
    const parts = [];
    if (added.length) parts.push("Adds " + added.join(", ") + ".");
    if (removed.length) parts.push("Removes " + removed.join(", ") + ".");
    return parts.length ? parts.join(" ") : "No tag changes.";
  }

  function renderProposal(result) {
    const p = result.proposal;
    const current = p && Array.isArray(p.current_tags) ? p.current_tags : [];
    const next = p && Array.isArray(p.new_tags) ? p.new_tags : [];
    const added = next.filter((t) => !current.includes(t));
    const removed = current.filter((t) => !next.includes(t));
    const msg = el("div", { class: "decision-msg", "aria-live": "polite" });
    const approve = el("button", { type: "button", class: "btn btn-primary" }, "Approve");
    const reject = el("button", { type: "button", class: "btn" }, "Reject");
    const controls = [approve, reject];
    approve.addEventListener("click", () => decideChange(result.thread_id, "yes", controls, msg));
    reject.addEventListener("click", () => decideChange(result.thread_id, "no", controls, msg));
    if (!p) {
      return el("article", { class: "proposal" },
        el("p", null, "A change is waiting for approval, but the run did not include its details."),
        msg,
        el("div", { class: "actions" }, approve, reject));
    }
    return el("article", { class: "proposal" },
      el("h3", null, p.title || p.note_id),
      el("div", { class: "diff" },
        el("section", { class: "diff-side" }, el("h4", null, "Now"), tagList(current, removed, "removed")),
        el("section", { class: "diff-side" }, el("h4", null, "After approval"), tagList(next, added, "added"))),
      el("p", { class: "diff-summary" }, summarize(added, removed)),
      msg,
      el("div", { class: "actions" }, approve, reject));
  }

  async function decideChange(threadId, decision, controls, msg) {
    controls.forEach((b) => (b.disabled = true));
    msg.replaceChildren();
    try {
      const res = await api("/api/decision", { method: "POST", body: { thread_id: threadId, decision: decision } });
      state.notes = null;
      if (res.status === "approval") {
        openApproval(res);
        return;
      }
      if (res.status === "error") throw new Error(res.error || "The run ended with an error.");
      const dialog = $("#approval-dialog");
      if (dialog.open) dialog.close();
      announce(decision === "yes" ? "Change approved." : "Change rejected. No tags were changed.");
      await refreshPending();
    } catch (e) {
      msg.replaceChildren(alertBox("The decision did not complete.",
        e.message + " Check Activity to see whether anything was recorded."));
      controls.forEach((b) => (b.disabled = false));
    }
  }

  function isJobsVisible() {
    return state.jobsBox && state.jobsBox.isConnected;
  }

  async function refreshJobs() {
    clearTimeout(state.pollTimer);
    state.pollTimer = 0;
    try {
      const d = await api("/api/jobs");
      state.jobs = Array.isArray(d.jobs) ? d.jobs : [];
      state.jobsError = "";
    } catch (e) {
      state.jobsError = e.message;
    }
    paintJobs();
    if (!state.jobsError && state.jobs.some(isActive)) {
      state.pollTimer = setTimeout(refreshJobs, POLL_MS);
    }
  }

  function paintJobs() {
    if (!isJobsVisible()) return;
    const children = [];
    if (state.jobsError) {
      children.push(alertBox("Job progress is not updating.", state.jobsError,
        el("div", { class: "actions" }, el("button", { type: "button", class: "btn", onclick: refreshJobs }, "Try again"))));
    }
    if (state.jobs.length === 0) {
      children.push(emptyState("empty-jobs.svg", "No jobs yet",
        "Paste a link next to this. Its progress appears here while it runs."));
    } else {
      const active = state.jobs.filter(isActive).length;
      children.push(el("p", { class: "muted", "aria-live": "polite" },
        active ? active + " running or queued." : "All jobs finished."));
      children.push(el("ul", { class: "jobs" }, state.jobs.map(jobItem)));
    }
    state.jobsBox.replaceChildren(...children);
  }

  const ACTIVE_TRANSCRIPT = { whisper: "Transcript: Whisper", combined: "Transcript: captions and Whisper, merged by the local model",
    captions: "Transcript: captions, Whisper if none" };

  function transcriptText(job) {
    if (!job.transcript) return isActive(job) ? ACTIVE_TRANSCRIPT[job.mode] || ACTIVE_TRANSCRIPT.captions : "";
    const fellBack = job.mode !== "whisper" && job.transcript === "whisper";
    return "Transcript: " + (TRANSCRIPT_WORD[job.transcript] || job.transcript) +
      (fellBack ? " (no usable captions, so Whisper was used)" : "");
  }

  function jobItem(job) {
    const src = sourceFromUrl(job.url);
    const children = [
      el("div", { class: "job-head" },
        el("img", { src: SOURCE_ICON[src], alt: "", width: "32", height: "32" }),
        el("div", { class: "job-main" },
          el("p", { class: "job-url-text" }, job.url),
          el("p", { class: "job-status" }, JOB_WORD[job.status] || job.status)))
    ];
    const sourceLine = transcriptText(job);
    if (sourceLine) children.push(el("p", { class: "muted" }, sourceLine));
    if (isActive(job)) {
      children.push(el("progress", { "aria-label": "Job progress" }));
      if (job.progress) children.push(el("p", { class: "muted" }, job.progress));
    } else if (job.status === "done") {
      children.push(job.note_id
        ? el("div", { class: "actions" }, el("a", { class: "btn", href: noteHref(job.note_id) }, "Open note"))
        : el("p", { class: "muted" }, "Done. No note ID was returned."));
    } else if (job.status === "error") {
      children.push(el("p", { class: "job-error" }, job.error || "The job failed without a message."));
    }
    return el("li", { class: "job job-" + job.status }, children);
  }

  // ---------- Ask ----------

  function answerCard(question, r) {
    const kids = [];
    if (question) kids.push(el("p", { class: "question-echo" }, "Question: ", question));
    if (r.status === "error") {
      kids.push(alertBox("The run ended with an error.", r.error || "No details were returned."));
    }
    if (r.status === "approval") {
      kids.push(el("div", { class: "notice" },
        el("p", null, "This run proposes a tag change. Nothing is written until you approve it."),
        el("button", { type: "button", class: "btn btn-primary", onclick: () => openApproval(r) }, "Review change")));
    }
    if (r.answer) {
      kids.push(el("div", { class: "answer" }, renderMarkdown(r.answer)));
    } else if (r.status === "done") {
      kids.push(el("p", { class: "muted" }, "The model returned no answer text."));
    }
    const sources = (Array.isArray(r.sources) ? r.sources : []).filter((s) => s && s.id);
    if (sources.length) {
      kids.push(el("section", { class: "sources" },
        el("h3", null, "Cited notes"),
        el("ul", { class: "chips" }, sources.map((s) =>
          el("li", null, el("a", { class: "chip", href: noteHref(s.id) }, s.title || s.id))))));
    } else if (r.status === "done") {
      kids.push(el("p", { class: "muted" }, "No notes were cited."));
    }
    const heading = r.status === "error" ? "Error" : r.status === "approval" ? "Waiting for approval" : "Answer";
    return el("article", { class: "answer-card" }, el("h2", null, heading), kids);
  }

  function viewAsk(alive) {
    const input = el("textarea", {
      id: "question",
      name: "question",
      rows: "2",
      placeholder: "Ask about your saved notes and transcripts",
      "aria-describedby": "question-hint"
    });
    const submit = el("button", { type: "submit", class: "btn btn-primary" }, "Ask");
    const statusBox = el("div", { class: "ask-status" });
    const resultBox = el("div", { class: "answer-region", "aria-live": "polite" });
    const historyBox = el("section", { class: "history", "aria-labelledby": "history-heading" });

    function paintHistory() {
      if (!state.history.length) {
        historyBox.replaceChildren(
          el("h2", { id: "history-heading" }, "This session"),
          el("p", { class: "muted" }, "Questions you ask appear here, so you can open an earlier answer."));
        return;
      }
      historyBox.replaceChildren(
        el("div", { class: "history-head" },
          el("h2", { id: "history-heading" }, "This session"),
          el("button", {
            type: "button",
            class: "btn btn-ghost",
            onclick: () => {
              state.history = [];
              resultBox.replaceChildren();
              paintHistory();
            }
          }, "Clear")),
        el("ol", { class: "history-list", "aria-labelledby": "history-heading" }, state.history.map((item) =>
          el("li", null, el("button", {
            type: "button",
            class: "history-item",
            onclick: () => resultBox.replaceChildren(answerCard(item.question, item.result))
          }, el("span", null, oneLine(item.question, 90)), el("span", { class: "state" }, STATE_WORD[item.result.status] || item.result.status))))));
    }

    async function send() {
      const q = input.value.trim();
      if (!q) {
        statusBox.replaceChildren(alertBox("Type a question first.", ""));
        input.focus();
        return;
      }
      submit.disabled = true;
      resultBox.replaceChildren();
      const started = Date.now();
      const elapsed = el("span", null, "0 s");
      const timer = setInterval(() => {
        elapsed.textContent = Math.round((Date.now() - started) / 1000) + " s";
      }, 1000);
      if (alive()) {
        statusBox.replaceChildren(el("div", { class: "loading" },
          el("p", null, "Asking the local model. Local models can take a while, sometimes a minute or more. Keep this tab open."),
          el("progress", { "aria-label": "Waiting for the model" }),
          el("p", { class: "muted" }, "Waiting for ", elapsed)));
        reveal(statusBox);
      }
      try {
        const r = await api("/api/ask", { method: "POST", body: { question: q } });
        state.history.unshift({ question: q, result: r });
        if (r.status === "approval") {
          openApproval(r);
          refreshPending();
        }
        if (alive()) {
          statusBox.replaceChildren();
          const card = answerCard(q, r);
          resultBox.replaceChildren(card);
          paintHistory();
          reveal(card);
        }
      } catch (e) {
        if (alive()) {
          statusBox.replaceChildren(alertBox("The question was not answered.", e.message,
            el("p", { class: "muted" }, "Check that the model server is running, then ask again.")));
        }
      } finally {
        clearInterval(timer);
        submit.disabled = false;
      }
    }

    const form = el("form", {
      class: "composer",
      "aria-label": "Ask a question",
      onsubmit: (e) => {
        e.preventDefault();
        send();
      }
    },
      el("label", { for: "question" }, "Your question"),
      input,
      el("div", { class: "composer-foot" },
        el("p", { id: "question-hint", class: "hint" }, "Enter sends. Shift+Enter starts a new line."),
        submit));

    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        form.requestSubmit();
      }
    });

    const examples = el("ul", { class: "examples", "aria-label": "Example questions" },
      EXAMPLES.map((q) => el("li", null, el("button", {
        type: "button",
        class: "example",
        onclick: () => {
          input.value = q;
          input.focus();
        }
      }, q))));

    paintHistory();

    return el("div", { class: "stack" },
      el("div", { class: "ask-head" },
        pageHead("Ask your notes", "Answers come from your saved notes and transcripts. Each answer shows the notes it used."),
        el("img", { class: "hero-art", src: "hero-ask.svg", alt: "", width: "560", height: "340" })),
      form,
      examples,
      el("div", { class: "ask-layout" },
        el("div", { class: "ask-main" }, statusBox, resultBox),
        historyBox));
  }

  // ---------- Library ----------

  function noteCard(n) {
    const tags = Array.isArray(n.tags) ? n.tags : [];
    const source = SOURCE_LABEL[n.source] ? n.source : "note";
    const video = isVideo(source);
    return el("li", null, el("article", { class: video ? "note-card is-video" : "note-card is-text" },
      video ? coverArt(n.id) : null,
      el("div", { class: "card-body" },
        el("div", { class: "note-meta" },
          el("img", { src: SOURCE_ICON[source], alt: "", width: "24", height: "24" }),
          el("span", null, SOURCE_LABEL[source]),
          el("span", { class: n.has_transcript ? "flag" : "flag flag-muted" }, n.has_transcript ? "Transcript" : "No transcript")),
        el("h2", null, el("a", { href: noteHref(n.id) }, n.title || n.id)),
        n.preview ? el("p", { class: "preview" }, n.preview) : null,
        tags.length ? el("ul", { class: "tag-list" }, tags.map((t) => el("li", { class: "tag" }, t))) : el("p", { class: "muted" }, "No tags."))));
  }

  function newestFirst(a, b) {
    return String(b.id).localeCompare(String(a.id), undefined, { numeric: true });
  }

  function viewLibrary(alive) {
    const search = el("input", { type: "search", id: "lib-search", autocomplete: "off", placeholder: "Title, text or tag" });
    const tagSelect = el("select", { id: "lib-tag" }, el("option", { value: "all" }, "All tags"));
    const sourceSelect = el("select", { id: "lib-source" },
      el("option", { value: "all" }, "All sources"),
      el("option", { value: "youtube" }, "YouTube"),
      el("option", { value: "instagram" }, "Instagram"),
      el("option", { value: "note" }, "Note"));
    const countLine = el("p", { class: "muted", "aria-live": "polite" });
    const listBox = el("div");

    function fillTags() {
      const prev = tagSelect.value;
      const tags = [...new Set((state.notes || []).flatMap((n) => (Array.isArray(n.tags) ? n.tags : [])))]
        .sort((a, b) => a.localeCompare(b));
      tagSelect.replaceChildren(el("option", { value: "all" }, "All tags"), ...tags.map((t) => el("option", { value: t }, t)));
      tagSelect.value = tags.includes(prev) ? prev : "all";
    }

    function draw() {
      const notes = state.notes || [];
      const q = search.value.trim().toLowerCase();
      const tag = tagSelect.value;
      const src = sourceSelect.value;
      const shown = notes.filter((n) => {
        const tags = Array.isArray(n.tags) ? n.tags : [];
        if (src !== "all" && n.source !== src) return false;
        if (tag !== "all" && !tags.includes(tag)) return false;
        if (!q) return true;
        return [n.title, n.preview, ...tags].join(" ").toLowerCase().includes(q);
      }).sort(newestFirst);
      countLine.textContent = notes.length ? "Showing " + shown.length + " of " + notes.length + " notes, newest first." : "";
      if (!notes.length) {
        listBox.replaceChildren(emptyState("empty-library.svg", "No notes yet",
          "Add a video from the Add video screen. Its note appears here once the transcript is ready.",
          el("a", { class: "btn btn-primary", href: "#/add" }, "Add a video")));
      } else if (!shown.length) {
        listBox.replaceChildren(emptyState("empty-search.svg", "No notes match",
          "Try another word, or clear the filters.",
          el("button", {
            type: "button",
            class: "btn",
            onclick: () => {
              search.value = "";
              tagSelect.value = "all";
              sourceSelect.value = "all";
              draw();
            }
          }, "Clear filters")));
      } else {
        listBox.replaceChildren(el("ul", { class: "note-grid" }, shown.map((n) => noteCard(n))));
      }
    }

    search.addEventListener("input", draw);
    tagSelect.addEventListener("change", draw);
    sourceSelect.addEventListener("change", draw);

    if (state.notes) {
      fillTags();
      draw();
    } else {
      listBox.replaceChildren(el("p", { class: "muted" }, "Loading notes."));
    }

    api("/api/notes")
      .then((d) => {
        if (!alive()) return;
        state.notes = Array.isArray(d.notes) ? d.notes : [];
        fillTags();
        draw();
      })
      .catch((e) => {
        if (!alive()) return;
        countLine.textContent = "";
        listBox.replaceChildren(alertBox("Notes could not be loaded.", e.message));
      });

    return el("div", { class: "stack" },
      pageHead("Library", "Every saved note. Search, filter by tag or source, and open a note to read its transcript."),
      el("form", { class: "filters", role: "search", onsubmit: (e) => e.preventDefault() },
        el("div", { class: "field" }, el("label", { for: "lib-search" }, "Search"), search),
        el("div", { class: "field" }, el("label", { for: "lib-tag" }, "Tag"), tagSelect),
        el("div", { class: "field" }, el("label", { for: "lib-source" }, "Source"), sourceSelect)),
      countLine,
      listBox);
  }

  function viewNote(id, alive) {
    const box = el("div", { class: "stack" }, backLink(), el("p", { class: "muted" }, "Loading note."));
    api("/api/notes/" + enc(id))
      .then((note) => {
        if (!alive()) return;
        box.replaceChildren(backLink(), ...buildNote(note, alive));
      })
      .catch((e) => {
        if (!alive()) return;
        box.replaceChildren(backLink(), alertBox("This note could not be loaded.", e.message));
      });
    return box;
  }

  function backLink() {
    return el("a", { class: "back-link", href: "#/library" }, "Back to library");
  }

  function paragraphBlock(raw) {
    const parts = String(raw).split(/\n\s*\n/).map((s) => s.trim()).filter(Boolean);
    return el("div", { class: "reading" }, parts.map((p) => el("p", null, p)));
  }

  function buildNote(note, alive) {
    const src = SOURCE_LABEL[note.source] ? note.source : "note";
    const link = safeExternalHref(note.url);
    return [
      el("header", { class: "note-head" },
        el("img", { class: "source-art", src: SOURCE_ICON[src], alt: "", width: "48", height: "48" }),
        el("div", null,
          el("p", { class: "muted" }, SOURCE_LABEL[src] + " · " + note.id),
          el("h1", { tabindex: "-1" }, note.title || note.id))),
      el("div", { class: "note-layout" },
        el("div", { class: "note-main" },
          el("section", { class: "note-section", "aria-labelledby": "text-heading" },
            el("h2", { id: "text-heading" }, "Notes"),
            note.text ? paragraphBlock(note.text) : el("p", { class: "muted" }, "No text is saved for this note.")),
          transcriptSection(note.transcript),
          originalsSection(note)),
        el("div", { class: "note-aside" },
          el("section", { class: "panel" },
            el("h2", null, "Source"),
            link
              ? el("a", { class: "btn", href: link, target: "_blank", rel: "noopener noreferrer" }, "Open original")
              : el("p", { class: "muted" }, "No source link is saved for this note.")),
          tagEditor(note, alive)))
    ];
  }

  function tagEditor(note, alive) {
    const original = Array.isArray(note.tags) ? note.tags.slice() : [];
    let draft = original.slice();
    const list = el("ul", { class: "tag-list", "aria-label": "Tags on this note" });
    const msg = el("div", { class: "decision-msg", "aria-live": "polite" });
    const input = el("input", { type: "text", id: "new-tag", maxlength: "40", autocomplete: "off", "aria-describedby": "tag-hint" });
    const propose = el("button", { type: "button", class: "btn btn-primary" }, "Propose change");

    function showMsg(node) {
      msg.replaceChildren(node || "");
    }

    function paint() {
      list.replaceChildren(...(draft.length
        ? draft.map((t) => el("li", { class: "tag" }, t,
          el("button", {
            type: "button",
            class: "tag-remove",
            "aria-label": "Remove tag " + t,
            onclick: () => {
              draft = draft.filter((x) => x !== t);
              paint();
            }
          }, "Remove")))
        : [el("li", { class: "muted" }, "No tags yet.")]));
      propose.disabled = sameTags(draft, original);
    }

    const addForm = el("form", {
      class: "tag-add",
      onsubmit: (e) => {
        e.preventDefault();
        const t = normalizeTag(input.value);
        if (!t) {
          showMsg(el("p", { class: "muted" }, "Type a tag first."));
          input.focus();
          return;
        }
        if (draft.includes(t)) {
          showMsg(el("p", { class: "muted" }, "That tag is already on this note."));
          return;
        }
        draft = [...draft, t];
        input.value = "";
        showMsg(null);
        paint();
        input.focus();
      }
    },
      el("div", { class: "field" }, el("label", { for: "new-tag" }, "Add a tag"), input),
      el("button", { type: "submit", class: "btn" }, "Add tag"));

    propose.addEventListener("click", async () => {
      propose.disabled = true;
      showMsg(null);
      try {
        const r = await api("/api/tags", { method: "POST", body: { note_id: note.id, tags: draft } });
        if (r.status === "approval") {
          openApproval(r);
          showMsg(el("p", { class: "muted" }, "Proposed. The change waits in Approvals until you approve it."));
          refreshPending();
        } else if (r.status === "error") {
          showMsg(alertBox("The change was not proposed.", r.error || "The run ended with an error."));
        } else {
          state.notes = null;
          showMsg(el("p", { class: "muted" }, "Saved."));
        }
      } catch (e) {
        if (alive()) showMsg(alertBox("The change was not proposed.", e.message));
      } finally {
        propose.disabled = sameTags(draft, original);
      }
    });

    paint();

    return el("section", { class: "panel", "aria-labelledby": "tags-heading" },
      el("h2", { id: "tags-heading" }, "Tags"),
      el("p", { id: "tag-hint", class: "hint" },
        "Proposing a change does not write it. The change waits in Approvals until you approve it."),
      list,
      addForm,
      el("div", { class: "actions" }, propose),
      msg);
  }

  // Combined notes keep both sources as saved. Shown collapsed; text only, never HTML.
  function originalsSection(note) {
    const sources = [["Captions transcript (original)", note.transcript_captions],
      ["Whisper transcript (original)", note.transcript_whisper]].filter(([, body]) => body && String(body).trim());
    if (!sources.length) return null;
    return el("section", { class: "note-section", "aria-labelledby": "originals-heading" },
      el("h2", { id: "originals-heading" }, "Source transcripts"),
      sources.map(([title, body]) => el("details", { class: "original" },
        el("summary", null, title),
        el("div", { class: "reading" }, String(body).split(/\n+/).filter((p) => p.trim()).map((p) => el("p", null, p))))));
  }

  function transcriptSection(transcript) {
    if (!transcript || !String(transcript).trim()) {
      return el("section", { class: "note-section", "aria-labelledby": "transcript-heading" },
        el("h2", { id: "transcript-heading" }, "Transcript"),
        el("p", { class: "muted" }, "No transcript for this note."));
    }
    const findInput = el("input", { type: "search", id: "find-input", autocomplete: "off", placeholder: "Word or phrase" });
    const countLine = el("p", { id: "find-count", class: "muted", "aria-live": "polite" });
    const body = el("div", { class: "reading" });
    let hits = [];
    let current = 0;

    function paint() {
      const q = findInput.value.trim().toLowerCase();
      hits = [];
      const nodes = [];
      for (const para of String(transcript).split(/\n+/).filter((p) => p.trim())) {
        const p = el("p");
        if (!q) {
          p.append(text(para));
        } else {
          const lower = para.toLowerCase();
          let pos = 0;
          let idx;
          while ((idx = lower.indexOf(q, pos)) !== -1) {
            if (idx > pos) p.append(text(para.slice(pos, idx)));
            const mark = el("mark", { class: "hit" }, para.slice(idx, idx + q.length));
            hits.push(mark);
            p.append(mark);
            pos = idx + q.length;
          }
          if (pos < para.length) p.append(text(para.slice(pos)));
        }
        nodes.push(p);
      }
      body.replaceChildren(...nodes);
      if (!q) {
        countLine.textContent = "";
        return;
      }
      if (!hits.length) {
        countLine.textContent = "No matches.";
        return;
      }
      current = Math.min(current, hits.length - 1);
      hits.forEach((m, i) => m.classList.toggle("current", i === current));
      countLine.textContent = (current + 1) + " of " + hits.length + (hits.length === 1 ? " match." : " matches.");
    }

    function scrollToCurrent() {
      if (hits.length) hits[current].scrollIntoView({ block: "center" });
    }

    function step(d) {
      if (!hits.length) return;
      current = (current + d + hits.length) % hits.length;
      paint();
      scrollToCurrent();
    }

    findInput.addEventListener("input", () => {
      current = 0;
      paint();
      scrollToCurrent();
    });

    paint();

    return el("section", { class: "note-section", "aria-labelledby": "transcript-heading" },
      el("h2", { id: "transcript-heading" }, "Transcript"),
      el("form", {
        class: "find-row",
        role: "search",
        onsubmit: (e) => {
          e.preventDefault();
          step(1);
        }
      },
        el("div", { class: "field" }, el("label", { for: "find-input" }, "Find in transcript"), findInput),
        el("button", { type: "button", class: "btn", onclick: () => step(-1) }, "Previous match"),
        el("button", { type: "button", class: "btn", onclick: () => step(1) }, "Next match")),
      countLine,
      body);
  }

  // ---------- Add video ----------

  function plural(n, one, many) {
    return n + " " + (n === 1 ? one : many);
  }

  function skippedItem(s) {
    const why = s.note_id
      ? ["already saved as ", el("a", { href: noteHref(s.note_id) }, s.note_id)]
      : "already queued or running";
    return el("li", null, el("span", { class: "job-url-text" }, s.url), " (", why, ")");
  }

  function ingestSummary(d) {
    const jobs = Array.isArray(d.jobs) ? d.jobs : [];
    const skipped = Array.isArray(d.skipped) ? d.skipped : [];
    const remaining = Array.isArray(d.remaining) ? d.remaining : [];
    const ignored = Number(d.ignored) || 0;
    const lines = [el("p", null, "Queued " + plural(jobs.length, "video.", "videos."))];
    if (skipped.length) {
      lines.push(el("p", null, "Skipped " + plural(skipped.length, "link:", "links:")));
      lines.push(el("ul", { class: "skipped" }, skipped.map(skippedItem)));
    }
    if (ignored) lines.push(el("p", null, "Ignored " + plural(ignored, "link", "links") + " that are not single videos (channels, playlists, other sites)."));
    if (remaining.length) {
      lines.push(el("p", null, plural(remaining.length, "link was", "links were") + " left in the box. Submit again to queue them."));
    }
    return el("div", { class: "notice" }, lines);
  }

  function viewAdd(alive) {
    const urls = el("textarea", {
      id: "urls",
      rows: "5",
      spellcheck: "false",
      placeholder: "Paste text with YouTube or Instagram video links",
      "aria-describedby": "urls-hint"
    });
    const redo = el("input", { type: "checkbox", id: "redo" });
    const footHint = el("span", { class: "hint" }, MODE_HINT.captions);
    const modeSelect = el("select", { id: "transcript-mode", "aria-describedby": "mode-hint",
      onchange: () => { modeSelect.dataset.chosen = "1"; footHint.textContent = MODE_HINT[modeSelect.value]; } },
      el("option", { value: "captions" }, "Captions, Whisper if none (fast)"),
      el("option", { value: "whisper" }, "Whisper (download and transcribe)"),
      el("option", { value: "combined" }, "Combined, experimental (captions and Whisper, merged by the local model)"));
    modeSelect.value = state.transcriptMode || "captions";
    footHint.textContent = MODE_HINT[modeSelect.value];
    const submit = el("button", { type: "submit", class: "btn btn-primary" }, "Add to queue");
    const msgBox = el("div", { "aria-live": "polite" });
    const jobsBox = el("div", { class: "stack" }, el("p", { class: "muted" }, "Loading jobs."));
    state.jobsBox = jobsBox;

    const form = el("form", {
      class: "composer",
      onsubmit: async (e) => {
        e.preventDefault();
        if (!urls.value.trim()) {
          msgBox.replaceChildren(alertBox("No links to add.", "Paste text that contains at least one YouTube or Instagram video link."));
          return;
        }
        submit.disabled = true;
        msgBox.replaceChildren();
        try {
          const d = await api("/api/ingest", { method: "POST",
            body: { text: urls.value, redo: redo.checked, mode: modeSelect.value } });
          const remaining = Array.isArray(d.remaining) ? d.remaining : [];
          urls.value = remaining.join("\n");
          if (alive()) msgBox.replaceChildren(ingestSummary(d));
          refreshJobs();
        } catch (err) {
          if (alive()) msgBox.replaceChildren(alertBox("The links were not added.", err.message));
        } finally {
          submit.disabled = false;
        }
      }
    },
      el("div", { class: "field" },
        el("label", { for: "urls" }, "Text with video links"),
        urls,
        el("p", { id: "urls-hint", class: "hint" },
          "Paste any text. Each YouTube or Instagram video link in it is found, including links with tracking parameters. Up to 50 new videos are queued at a time; the rest stay in the box. Channels, playlists and other sites are ignored.")),
      el("label", { class: "redo-toggle" }, redo, " Redo saved videos (replace their notes)"),
      el("div", { class: "field" }, el("label", { for: "transcript-mode" }, "Transcript source"), modeSelect),
      el("p", { id: "mode-hint", class: "hint" }, "Applies to every video in this batch."),
      el("div", { class: "composer-foot" }, footHint, submit),
      msgBox);

    refreshJobs();

    return el("div", { class: "stack" },
      pageHead("Add video", "Paste text with video links. Each video is saved as a searchable note with its transcript."),
      el("div", { class: "add-layout" },
        el("section", { class: "stack", "aria-labelledby": "add-heading" },
          el("h2", { id: "add-heading" }, "New links"),
          form),
        el("section", { class: "stack", "aria-labelledby": "jobs-heading" },
          el("h2", { id: "jobs-heading" }, "Jobs"),
          jobsBox)));
  }

  // ---------- Approvals ----------

  function viewApprovals() {
    const box = el("div", { class: "stack" });
    state.pendingBox = box;
    paintPending();
    refreshPending();
    return el("div", { class: "stack" },
      pageHead("Approvals", "Tag changes wait here until you approve or reject them. Nothing is written before you choose Approve."),
      box);
  }

  // ---------- Activity ----------

  function eventType(e) {
    return String(e.event || e.type || e.kind || "event");
  }

  function eventTime(e) {
    const raw = e.ts || e.timestamp || e.time;
    if (!raw) return "";
    const d = new Date(raw);
    return isNaN(d.getTime()) ? String(raw) : d.toLocaleString();
  }

  function compactArgs(args) {
    if (!args || typeof args !== "object") return args == null ? "" : String(args);
    return Object.entries(args).map(([k, v]) => k + "=" + JSON.stringify(v)).join(" ");
  }

  function eventSummary(e) {
    const type = eventType(e);
    if (type === "request") return oneLine(e.question, 160);
    if (type === "tool_call") return oneLine((e.name || "tool") + " " + compactArgs(e.arguments), 160);
    if (type === "tool_result") return oneLine((e.name || "tool") + " returned: " + e.result, 160);
    if (type === "answer") {
      const src = Array.isArray(e.sources) && e.sources.length ? " Sources: " + e.sources.map((s) => (s && s.id) || s).join(", ") : "";
      return oneLine(e.answer, 140) + src;
    }
    const bits = [];
    if (e.note_id) bits.push(e.note_id);
    if (e.decision) bits.push("decision " + e.decision);
    if (Array.isArray(e.new_tags)) bits.push("tags " + e.new_tags.join(", "));
    if (e.error) bits.push("error: " + oneLine(e.error, 80));
    if (e.message) bits.push((e.url ? e.url + ": " : "") + e.message);
    return oneLine(bits.join("; ") || compactArgs(e), 160);
  }

  function eventItem(e) {
    const type = eventType(e);
    const key = /approv|decision/.test(type) ? "approval" : type.replace(/[^a-z_]/g, "") || "other";
    return el("li", { class: "event-item" },
      el("details", { class: "event ev-" + key },
        el("summary", null,
          el("span", { class: "ev-dot", "aria-hidden": "true" }),
          el("span", { class: "ev-type" }, type),
          el("span", { class: "ev-time" }, eventTime(e)),
          el("span", { class: "ev-text" }, eventSummary(e))),
        el("pre", { class: "event-json" }, JSON.stringify(e, null, 2))));
  }

  function viewActivity() {
    let events = [];
    const select = el("select", { id: "event-filter" }, el("option", { value: "all" }, "All events"));
    const countLine = el("p", { class: "muted", "aria-live": "polite" });
    const listBox = el("div", { class: "stack" }, el("p", { class: "muted" }, "Loading activity."));

    function fillTypes() {
      const prev = select.value;
      const types = [...new Set(events.map(eventType))].sort();
      select.replaceChildren(el("option", { value: "all" }, "All events"), ...types.map((t) => el("option", { value: t }, t)));
      select.value = types.includes(prev) ? prev : "all";
    }

    function draw() {
      const want = select.value;
      const shown = events.filter((e) => want === "all" || eventType(e) === want);
      countLine.textContent = "Showing " + shown.length + " of " + events.length + " events, newest first.";
      if (!events.length) {
        listBox.replaceChildren(emptyState("empty-activity.svg", "No activity yet",
          "Ask a question or propose a tag change. Each step is logged here."));
      } else {
        listBox.replaceChildren(el("ol", { class: "events" }, shown.map(eventItem)));
      }
    }

    async function load() {
      try {
        const d = await api("/api/audit?limit=100");
        events = Array.isArray(d.events) ? d.events : [];
        fillTypes();
        draw();
      } catch (e) {
        listBox.replaceChildren(alertBox("The activity log could not be loaded.", e.message));
      }
    }

    select.addEventListener("change", draw);
    load();

    return el("div", { class: "stack" },
      pageHead("Activity", "Every request, tool call, approval and answer, newest first. Open a row to see its full record."),
      el("div", { class: "toolbar" },
        el("div", { class: "field" }, el("label", { for: "event-filter" }, "Event type"), select),
        el("button", { type: "button", class: "btn", onclick: load }, "Refresh")),
      countLine,
      listBox);
  }

  // ---------- Routing ----------

  const VIEWS = { ask: viewAsk, library: viewLibrary, add: viewAdd, approvals: viewApprovals, activity: viewActivity };

  function setCurrent(key) {
    document.querySelectorAll("[data-route]").forEach((a) => {
      if (a.dataset.route === key) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    });
  }

  function route() {
    const seq = ++state.routeSeq;
    const alive = () => seq === state.routeSeq;
    const [name, arg] = parseHash();
    const key = Object.prototype.hasOwnProperty.call(VIEWS, name) ? name : "ask";
    const node = name === "library" && arg ? viewNote(arg, alive) : VIEWS[key](alive);
    node.classList.add("view");
    $("#view").replaceChildren(node);
    setCurrent(name === "library" ? "library" : key);
    document.title = (name === "library" && arg ? "Note" : TITLES[key]) + " | Reading room";
    const h1 = node.querySelector("h1");
    if (h1) h1.focus();
  }

  // ---------- Boot ----------

  function boot() {
    const stored = readTheme();
    if (stored) document.documentElement.setAttribute("data-theme", stored);
    updateThemeButton();

    $("#theme-toggle").addEventListener("click", () => {
      const next = effectiveTheme() === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      saveTheme(next);
      updateThemeButton();
    });
    if (window.matchMedia) {
      const mq = window.matchMedia("(prefers-color-scheme: dark)");
      if (mq.addEventListener) mq.addEventListener("change", updateThemeButton);
    }

    $("#dialog-close").addEventListener("click", () => $("#approval-dialog").close());

    window.addEventListener("hashchange", route);
    if (!location.hash) history.replaceState(null, "", "#/ask");
    route();

    refreshStatus();
    refreshPending();
    setInterval(refreshStatus, STATUS_MS);
    setInterval(refreshPending, PENDING_MS);
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
