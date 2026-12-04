"use strict";
const records = [...document.querySelectorAll(".experiment")];
const search = document.querySelector("#search");
const filters = [...document.querySelectorAll("[data-filter]")];
const expand = document.querySelector("#expand-all");
const count = document.querySelector("#result-count");
let category = "all";
const normalize = (value) => value.normalize("NFKC").toLocaleLowerCase("ja");
// 各記録の本文を正規化して検索する。
const searchable = new Map(records.map((record) => [record, normalize(record.textContent)]));

function updateExpandLabel() {
  const visible = records.filter((record) => !record.hidden);
  const allOpen = visible.length > 0 && visible.every((record) => record.querySelector("details").open);
  expand.textContent = allOpen ? "表示中の詳細をすべて閉じる" : "表示中の詳細をすべて開く";
  expand.disabled = visible.length === 0;
}

function applyFilters() {
  const query = normalize(search.value.trim());
  let visible = 0;
  for (const record of records) {
    const match = (category === "all" || record.dataset.category === category) && searchable.get(record).includes(query);
    record.hidden = !match;
    document.querySelector(`[data-nav="${record.id}"]`).hidden = !match;
    if (match) {
      visible += 1;
      if (query) record.querySelector("details").open = true;
    }
  }
  count.textContent = `${visible}件の記録`;
  document.querySelector(".no-results").hidden = visible !== 0;
  for (const button of filters) {
    const active = button.dataset.filter === category;
    button.classList.toggle("active", active);
    button.setAttribute("aria-pressed", String(active));
  }
  updateExpandLabel();
}

for (const button of filters) button.addEventListener("click", () => { category = button.dataset.filter; applyFilters(); });
search.addEventListener("input", applyFilters);
expand.addEventListener("click", () => {
  const visible = records.filter((record) => !record.hidden);
  const shouldOpen = !visible.every((record) => record.querySelector("details").open);
  for (const record of visible) record.querySelector("details").open = shouldOpen;
  updateExpandLabel();
});
for (const record of records) record.querySelector("details").addEventListener("toggle", updateExpandLabel);

function revealHash() {
  const target = records.find((record) => `#${record.id}` === location.hash);
  if (!target) return;
  category = "all";
  search.value = "";
  applyFilters();
  target.querySelector("details").open = true;
  requestAnimationFrame(() => target.scrollIntoView({ block: "start" }));
}
window.addEventListener("hashchange", revealHash);
// 同じアンカーを再度クリックした場合も、閉じた詳細を開く。
document.addEventListener("click", (event) => {
  const link = event.target.closest("a[href^='#']");
  if (link && link.hash === location.hash) revealHash();
});
if (window.matchMedia("(max-width: 760px)").matches) document.querySelector(".contents").open = false;
document.querySelector(".tools").hidden = false;
applyFilters();
revealHash();
