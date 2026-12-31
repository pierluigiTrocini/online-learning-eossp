// "Layers" panel: grouped toggles and the choice of the cell map, saved in localStorage so the view looks the same on reload.

const KEY = "eosol.viewer.layers.v1";

export const LAYER_GROUPS = [
  { title: "Map", items: [
    { id: "tracks", label: "Ground tracks", on: true },
    { id: "rounds", label: "Round boundaries", on: true },
    { id: "cells", label: "Cells (classes c)", on: false },
    { id: "targets", label: "Targets", on: true },
    { id: "stations", label: "Ground stations", on: true },
    { id: "daynight", label: "Day / night (3D, approximate Sun)", on: true },
  ] },
  { title: "Clear-sky probability θ of the cells", choice: "cellmap", items: [
    { id: "off", label: "Off" },
    { id: "estimated", label: "Estimated by the learner", needs: "estimates" },
    { id: "true", label: "True, not visible to the learner" },
    { id: "error", label: "Error: estimated − true", needs: "estimates" },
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
    for (const g of LAYER_GROUPS) {
      if (g.choice) this.opts[g.choice] = g.items.some(it => it.id === saved[g.choice]) ? saved[g.choice] : g.items[0].id;
      else for (const it of g.items) this.opts[it.id] = it.id in saved ? !!saved[it.id] : it.on;
    }
    this.opts.follow = false;                       // following is a per-session choice, never restored
    this.inputs = {};
    root.replaceChildren(...LAYER_GROUPS.map(g => {
      const box = document.createElement("fieldset");
      const lg = document.createElement("legend"); lg.textContent = g.title; box.append(lg);
      for (const it of g.items) {
        const lab = document.createElement("label"), inp = document.createElement("input");
        inp.id = g.choice ? `ly-${g.choice}-${it.id}` : `ly-${it.id}`;
        if (g.choice) {
          inp.type = "radio"; inp.name = g.choice; inp.checked = this.opts[g.choice] === it.id;
          inp.addEventListener("change", () => this.set(g.choice, it.id));
        } else {
          inp.type = "checkbox"; inp.checked = this.opts[it.id];
          inp.addEventListener("change", () => this.set(it.id, inp.checked));
        }
        lab.append(inp, document.createTextNode(it.label)); box.append(lab);
        this.inputs[g.choice ? `${g.choice}-${it.id}` : it.id] = inp;
      }
      if (g.choice) { const x = document.createElement("div"); x.id = `${g.choice}-legend`; box.append(x); }
      return box;
    }));
  }

  /** Disable the choices that need estimates when the policy of the episode has none. */
  setEstimates(available) {
    for (const g of LAYER_GROUPS) for (const it of g.items) if (it.needs === "estimates") {
      const inp = this.inputs[`${g.choice}-${it.id}`];
      inp.disabled = !available; inp.parentElement.title = available ? "" : "The policy of this episode has no estimates";
      inp.parentElement.classList.toggle("off", !available);
    }
  }

  set(id, value) {
    this.opts[id] = value;
    if (this.inputs[id]) this.inputs[id].checked = value;
    if (this.inputs[`${id}-${value}`]) this.inputs[`${id}-${value}`].checked = true;
    const { follow, ...persist } = this.opts;
    try { localStorage.setItem(KEY, JSON.stringify(persist)); } catch { /* private mode */ }
    this.onChange(this.opts, id);
  }
}
