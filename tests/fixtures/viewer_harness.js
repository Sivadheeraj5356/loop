// Run the viewer's own <script> under a tiny fake DOM; print what the hero, stage and strip say.
const vm = require("vm"), fs = require("fs");
const page = fs.readFileSync(process.argv[2], "utf8");
const data = page.match(/id="loop-data">([\s\S]*?)<\/script>/)[1];
const code = page.match(/<script>\n([\s\S]*?)<\/script>/)[1];
class Node {
  constructor(tag) { this.tagName = (tag || "#text").toUpperCase(); this.childNodes = []; this.dataset = {}; this.attrs = {}; this.hidden = false;
    this.style = {setProperty() {}, cssText: ""}; this.className = ""; this._text = ""; this.value = ""; this.clientWidth = 600; }
  get textContent() { return this._text + this.childNodes.map(c => c.textContent).join(""); }
  set textContent(t) { this._text = String(t); this.childNodes = []; }
  get children() { return this.childNodes; } get firstChild() { return this.childNodes[0] || null; }
  get classList() { const n = this, cl = () => n.className.split(/\s+/).filter(Boolean);
    return {add: c => { if (!cl().includes(c)) n.className += " " + c; }, remove: c => { n.className = cl().filter(x => x !== c).join(" "); },
      toggle: (c, on) => { const has = cl().includes(c); if (on === undefined ? !has : on) { if (!has) n.className += " " + c; } else n.className = cl().filter(x => x !== c).join(" "); },
      contains: c => cl().includes(c)}; }
  append(...xs) { for (const x of xs) this.childNodes.push(typeof x === "string" ? Object.assign(new Node(), {_text: x}) : x); }
  prepend(...xs) { this.childNodes.unshift(...xs); }
  replaceChildren(...xs) { this.childNodes = []; this._text = ""; this.append(...xs); }
  insertBefore(x, ref) { const i = this.childNodes.indexOf(ref); if (i < 0) this.childNodes.push(x); else this.childNodes.splice(i, 0, x); }
  setAttribute(k, v) { this.attrs[k] = String(v); } getAttribute(k) { return this.attrs[k] ?? null; }
  addEventListener() {} querySelectorAll(sel) { const [tag, cls] = sel.split("."), out = [];
    const go = n => { for (const c of n.childNodes) { if (c.tagName === tag.toUpperCase() && (!cls || c.classList.contains(cls))) out.push(c); go(c); } }; go(this); return out; }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  getContext() { return new Proxy({}, {get: (t, k) => k in t ? t[k] : () => {}, set: (t, k, v) => { t[k] = v; return true; }}); }
  focus() {} click() { if (this.onclick) this.onclick({currentTarget: this}); }
}
const ids = {};
const document = {
  getElementById: id => ids[id] || (ids[id] = Object.assign(new Node("div"), id === "loop-data" ? {_text: data} : {}, id === "svg-ns" ? {namespaceURI: "svg"} : {})),
  createElement: t => new Node(t), createElementNS: (ns, t) => new Node(t), createTextNode: t => Object.assign(new Node(), {_text: String(t)}),
  documentElement: new Node("html"), querySelectorAll: () => [], addEventListener() {},
};
const warnings = [];
const ctx = {document, Node, HTMLInputElement: class {}, HTMLSelectElement: class {}, console: {log() {}, warn: (...a) => warnings.push(a.join(" ")), error: (...a) => warnings.push(a.join(" "))},
  window: {devicePixelRatio: 1, addEventListener() {}}, getComputedStyle: () => ({getPropertyValue: () => "#888"}), navigator: {}, setTimeout, clearInterval, setInterval};
vm.createContext(ctx);
const walk = (n, f) => { f(n); for (const c of n.childNodes) walk(c, f); };
const find = (n, cls) => { const out = []; walk(n, x => { if (x.classList.contains(cls)) out.push(x); }); return out; };
vm.runInContext(code + `
;globalThis.__probe = () => ({stage: STAGE && STAGE.id, standKey, chaps: CHAPS.length, top: TOP, hilite: HILITE,
  series: SERIES.length && SERIES[0].name, refs: SERIES.length ? refsFor(SERIES[0]).map(r => r.v) : []});
globalThis.__frames = [];
for (let i = 0; i < CHAPS.length; i++) { activeTick = i; renderTimeline(); __frames.push(document.getElementById("stage").textContent); }  // play every frame
activeTick = null; renderTimeline();`, ctx);
const hero = ids.hero, probe = ctx.__probe();
const text = n => n ? n.textContent : "";
console.log(JSON.stringify({...probe, warnings,
  title: text(find(hero, "hero-t")[0]), sub: text(find(hero, "hero-s")[0]), kpis: text(find(hero, "kpis")[0]),
  stand: text(find(hero, "hero-stand")[0]), flags: find(hero, "flags").length, you: text(find(hero, "you")[0]),
  strip: text(ids.strip), meta: text(ids.meta), tickLabel: text(ids["tick-label"]), lanes: ids["lane-pills"].childNodes.length,
  chartTitle: text(ids["chart-title"]), stageHidden: ids.stage.hidden, stageText: text(ids.stage).slice(0, 400),
  frames: ctx.__frames, blurb: ids.blurb.hidden ? "" : text(ids.blurb), thoughts: ids.thoughts.hidden ? "" : text(ids.thoughts),
  story: text(ids.story), theme: document.documentElement.getAttribute("data-theme"), themeBtn: text(ids["theme-btn"]),
  persp: ids.persp.hidden ? [] : ids.persp.childNodes.map(b => {  // every perspective, clicked in turn: its final table
    b.click(); return {label: text(b), stage: text(ids.stage), thoughts: ids.thoughts.hidden ? "" : text(ids.thoughts)}; })}));
