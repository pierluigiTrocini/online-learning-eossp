// "Layers" panel: grouped toggles, saved in localStorage so the view looks the same on reload.

const KEY = "eosol.viewer.layers.v1";

export const LAYER_GROUPS = [
  { title: "Map", items: [
    { id: "tracks", label: "Ground tracks", on: true },
    { id: "rounds", label: "Round boundaries", on: true },
    { id: "cells", label: "Cells (classes c)", on: false },
    { id: "clouds", label: "Cloud probability 1 − θ (true, hidden from the learner)", on: false },
    { id: "targets", label: "Targets", on: true },
    { id: "stations", label: "Ground stations", on: true },
    { id: "daynight", label: "Day / night (3D, approximate Sun)", on: true },
  ] },
  { title: "Activity", items: [
    { id: "footprint", label: "Imaging field of regard", on: true },
    { id: "coverage", label: "Station coverage", on: false },
    { id: "links", label: "Imaging / downlink links", on: true },
    { id: "labels", label: "State labels", on: true },
  ] },
  { title: "Satellite", items: [
    { id: "follow", label: "Follow selected", on: false },
    { id: "card", label: "Info card when following", on: true },
  ] },
];

export class LayersPanel {
  /** @param {HTMLElement} root container; @param {(opts) => void} onChange */
  constructor(root, onChange) {
    this.onChange = onChange;
    let saved = {};
    try { saved = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch { saved = {}; }
    this.opts = {};
    for (const g of LAYER_GROUPS) for (const it of g.items) this.opts[it.id] = it.id in saved ? !!saved[it.id] : it.on;
    this.opts.follow = false;                       // following is a per-session choice, never restored
    this.inputs = {};
    root.replaceChildren(...LAYER_GROUPS.map(g => {
      const box = document.createElement("fieldset");
      const lg = document.createElement("legend"); lg.textContent = g.title; box.append(lg);
      for (const it of g.items) {
        const lab = document.createElement("label"), inp = document.createElement("input");
        inp.type = "checkbox"; inp.checked = this.opts[it.id]; inp.id = `ly-${it.id}`;
        inp.addEventListener("change", () => this.set(it.id, inp.checked));
        lab.append(inp, document.createTextNode(it.label)); box.append(lab);
        this.inputs[it.id] = inp;
      }
      return box;
    }));
  }

  set(id, value) {
    this.opts[id] = value; if (this.inputs[id]) this.inputs[id].checked = value;
    const { follow, ...persist } = this.opts;
    try { localStorage.setItem(KEY, JSON.stringify(persist)); } catch { /* private mode */ }
    this.onChange(this.opts, id);
  }
}
