"use strict";

/* Fills the "Results on the test set" section from /api/metrics
   (models/trained/metrics.json, written by src/models/classification/evaluate.py). */

const GRADE_COLORS = ["var(--g0)", "var(--g1)", "var(--g2)", "var(--g3)", "var(--g4)"];

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") node.className = v;
    else if (k === "style") node.setAttribute("style", v);
    else node[k] = v;
  }
  for (const c of children) if (c != null) node.append(c);
  return node;
}

const pct = (v) => `${(v * 100).toFixed(1)}%`;

function stat(value, label) {
  return el("li", {}, el("b", { textContent: value }), el("span", { textContent: label }));
}

// Until results are published (python -m src.models.classification.evaluate writes
// models/trained/metrics.json) the section and its menu link stay hidden.
function hideResults() {
  document.getElementById("results").hidden = true;
  const link = document.querySelector('.toc a[href="#results"]');
  if (link) link.hidden = true;
}

function render(m) {
  const body = document.getElementById("resultsBody");
  const facts = el("ul", { class: "facts" },
    stat(pct(m.accuracy), "accuracy"),
    stat(m.qwk.toFixed(3), "quadratic weighted kappa"));
  if (m.referable_dr) {
    facts.append(stat(pct(m.referable_dr.sensitivity), "sensitivity, referable DR"),
                 stat(pct(m.referable_dr.specificity), "specificity, referable DR"));
  }

  const perClass = el("table", { class: "grade-table" },
    el("thead", {}, el("tr", {}, ...["Grade", "Precision", "Recall", "F1", "Images"].map((h) => el("th", { textContent: h })))),
    el("tbody", {}, ...m.per_class.map((c, i) => el("tr", {},
      el("td", {}, el("span", { class: "dot", style: `background:${GRADE_COLORS[i]}` }), c.name),
      el("td", { textContent: pct(c.precision) }),
      el("td", { textContent: pct(c.recall) }),
      el("td", { textContent: pct(c.f1) }),
      el("td", { textContent: String(c.support) })))));

  const names = m.per_class.map((c) => c.name);
  const max = Math.max(...m.confusion_matrix.flat(), 1);
  const matrix = el("table", { class: "confusion" },
    el("thead", {}, el("tr", {}, el("th", { textContent: "True ↓ / Predicted →" }), ...names.map((n) => el("th", { textContent: n })))),
    el("tbody", {}, ...m.confusion_matrix.map((row, i) => el("tr", {},
      el("th", { textContent: names[i] }),
      ...row.map((v, j) => el("td", {
        textContent: String(v),
        class: i === j ? "diag" : "",
        style: `--a:${(v / max).toFixed(3)}`,
      }))))));

  const external = m.external && m.external.full_resolution ? renderExternal(m.external) : null;
  body.replaceChildren(
    facts,
    el("p", { class: "muted small", textContent:
      `${m.model} · ${m.test_images.toLocaleString()} held-out test images · evaluated ${m.evaluated_on}. ` +
      "Referable DR means Moderate or worse, the usual threshold for referring to a specialist." }),
    el("div", { class: "two-col" },
      el("div", { class: "panel table-wrap" }, el("h3", { textContent: "Per-grade performance" }), perClass),
      el("div", { class: "panel table-wrap" }, el("h3", { textContent: "Confusion matrix" }), matrix)),
    external);
}

function renderExternal(x) {
  const r = x.full_resolution;
  const row = (label, v) => el("tr", {},
    el("td", { textContent: label }),
    el("td", { textContent: pct(v.accuracy) }),
    el("td", { textContent: v.qwk.toFixed(3) }),
    el("td", { textContent: pct(v.sensitivity) }),
    el("td", { textContent: pct(v.specificity) }));
  const rows = [row("Full-size camera photos", x.full_resolution)];
  if (x.small_upload) rows.push(row("Small 512 px uploads", x.small_upload));
  if (x.previous_full_resolution) rows.push(row("Full-size photos, before the scale fix", x.previous_full_resolution));
  return el("div", { class: "external" },
    el("h3", { class: "external-title", textContent: "External validation: IDRiD (different clinic and camera)" }),
    el("ul", { class: "facts" },
      stat(pct(r.accuracy), "accuracy"),
      stat(r.qwk.toFixed(3), "quadratic weighted kappa"),
      stat(pct(r.sensitivity), "sensitivity, referable DR"),
      stat(pct(r.specificity), "specificity, referable DR")),
    el("div", { class: "panel table-wrap" },
      el("table", { class: "grade-table" },
        el("thead", {}, el("tr", {}, ...["Input", "Accuracy", "QWK", "Sensitivity", "Specificity"].map((h) => el("th", { textContent: h })))),
        el("tbody", {}, ...rows))),
    el("p", { class: "muted small", textContent:
      "All 516 graded images of the Indian Diabetic Retinopathy Image Dataset (Porwal et al., 2018, CC BY 4.0), " +
      "which the model never saw in training. Lower than the in-distribution test set, as expected under domain shift; " +
      "the model mostly under-grades Severe and Proliferative cases as Moderate." }));
}

fetch("/api/metrics")
  .then((r) => (r.ok ? r.json() : null))
  .then((m) => {
    if (m && m.published) {
      document.getElementById("results").hidden = false;
      document.querySelector('.toc a[href="#results"]').hidden = false;
      render(m);
    } else {
      hideResults();
    }
  })
  .catch(hideResults);
