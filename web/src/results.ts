import { CLASSES, CLASS_MEANING, loadJson, type Results } from "./data";
import { bar, element, percent } from "./dom";

function heading(text: string, span = 1, scope = "col"): HTMLTableCellElement {
  const cell = element("th", text);
  cell.colSpan = span;
  cell.scope = scope;
  return cell;
}

/** The scores on every test patient, copied from the reports when the page was built. */
export async function showResults(note: HTMLElement, table: HTMLTableElement, average: HTMLElement): Promise<void> {
  const results = await loadJson<Results>("results.json");
  const { m2, m3 } = results.models;
  note.textContent =
    `${m3.beats.toLocaleString("en")} beats from ${m3.patients} patients, averaged over ${m3.seeds} training ` +
    `runs. This page uses one of those runs, so it can differ. Recall is the share of a class that was found; ` +
    `precision is the share of the model's calls that were right.`;

  const groups = element("tr");
  groups.append(heading("Class"), heading("Recall", 2, "colgroup"), heading("Precision", 2, "colgroup"));
  const columns = element("tr");
  columns.append(element("td"), ...["Shape only", "With timing", "Shape only", "With timing"].map((t) => heading(t)));
  table.createTHead().append(groups, columns);

  const body = table.createTBody();
  for (const name of CLASSES) {
    const label = heading("", 1, "row");
    label.append(element("b", name), element("small", CLASS_MEANING[name]));
    const row = element("tr");
    row.append(label);
    for (const measure of ["recall", "precision"] as const) {
      for (const [model, kind] of [[m2, "second"], [m3, ""]] as const) {
        const value = model.classes[name]![measure];
        const cell = element("td", percent(value));
        cell.append(bar(value, kind));
        row.append(cell);
      }
    }
    body.append(row);
  }
  average.textContent =
    `Macro F1, one score that counts all four classes equally: ${m2.macro_f1.toFixed(3)} with shape only, ` +
    `${m3.macro_f1.toFixed(3)} with timing. A simpler tree model (LightGBM) scored ` +
    `${results.lightgbm_macro_f1.toFixed(3)} on the same patients.`;
}
