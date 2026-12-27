import "./style.css";
import {
  CLASSES,
  CLASS_MEANING,
  MODEL_TITLE,
  TIMING,
  loadJson,
  type Clip,
  type ClipEntry,
  type ModelName,
  type Results,
} from "./data";
import { answer, drawShape, drawTrace } from "./draw";
import { classify } from "./model";

const main = document.querySelector<HTMLElement>("#main")!;
const select = document.querySelector<HTMLSelectElement>("#clip")!;
const why = document.querySelector<HTMLElement>("#why")!;
const summary = document.querySelector<HTMLElement>("#summary")!;
const trace = document.querySelector<HTMLElement>("#trace")!;
const picked = document.querySelector<HTMLElement>("#picked")!;
const detail = document.querySelector<HTMLElement>("#detail")!;

const clips = new Map<string, Clip>();
let clip: Clip;
let model: ModelName = "m3";
let scores: number[][] = [];
let selected = 0;
let request = 0;

function element<K extends keyof HTMLElementTagNameMap>(tag: K, text = ""): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

const percent = (value: number) => `${(100 * value).toFixed(1)}%`;

function describeSummary(): string {
  const right = clip.beats.filter((b, i) => answer(scores[i]!) === b.true).length;
  const found = CLASSES.slice(1)
    .map((name) => {
      const of = clip.beats.filter((b) => b.true === name).length;
      const got = clip.beats.filter((b, i) => b.true === name && answer(scores[i]!) === name).length;
      return of ? ` ${name} beats found: ${got} of ${of}.` : "";
    })
    .join("");
  const falseAlarms = clip.beats.filter((b, i) => b.true === "N" && answer(scores[i]!) !== "N").length;
  return `${MODEL_TITLE[model]}: ${right} of ${clip.beats.length} beats right.${found} Normal beats called something else: ${falseAlarms}.`;
}

function describeTiming(timing: number[]): string {
  const early = Math.round(100 * (1 - timing[TIMING.beforeVsLocal]!));
  const verdict = Math.abs(early) < 5 ? "about on time" : early > 0 ? `${early}% early` : `${-early}% late`;
  return (
    `It came ${timing[TIMING.gapBefore]!.toFixed(2)} s after the previous beat. Around here the gap ` +
    `averages ${timing[TIMING.localGap]!.toFixed(2)} s, so it was ${verdict}. ` +
    `The next beat followed ${timing[TIMING.gapAfter]!.toFixed(2)} s later.`
  );
}

function showDetail(): void {
  const beat = clip.beats[selected]!;
  const said = answer(scores[selected]!);
  const seconds = ((beat.at - clip.before) / clip.fs).toFixed(1);
  const title = element("h2", `Beat ${selected + 1} of ${clip.beats.length}, ${seconds} s into the clip`);
  title.id = "detail-title";
  const verdict = element(
    "p",
    `Model says ${said} (${CLASS_MEANING[said]}). True class ${beat.true} (${CLASS_MEANING[beat.true]}). ` +
      (said === beat.true ? "Correct." : "✕ Mistake."),
  );
  verdict.className = said === beat.true ? "" : "mistake";

  const bars = element("div");
  bars.className = "scores";
  CLASSES.forEach((name, k) => {
    const value = scores[selected]![k]!;
    const bar = element("span");
    bar.className = "bar";
    bar.style.width = percent(value);
    const holder = element("span");
    holder.className = "holder";
    holder.append(bar);
    bars.append(element("span", `${name} ${CLASS_MEANING[name]}`), holder, element("span", percent(value)));
  });

  const scoreBlock = element("div");
  scoreBlock.append(element("h3", "Class scores"), bars);

  const window = clip.signal.slice(beat.at - clip.before, beat.at + clip.after);
  const shapeBlock = element("div");
  const key = element("p", "Solid: this beat. Dashed: average of nearby beats.");
  key.className = "note";
  shapeBlock.append(element("h3", "Shape"), drawShape(window, beat.nearby, clip.fs, clip.before), key);

  const grid = element("div");
  grid.className = "columns";
  grid.append(scoreBlock, shapeBlock);

  const timingBlock = element("div");
  timingBlock.append(element("h3", "Timing"), element("p", describeTiming(beat.timing)));
  if (model === "m2") {
    const unseen = element(
      "p",
      "The shape-only model is given neither the nearby average nor the timing. They are shown for you.",
    );
    unseen.className = "note";
    timingBlock.append(unseen);
  }
  detail.replaceChildren(title, verdict, grid, timingBlock);

  // A short version that stays on screen, because the details can be far below the beat.
  const short = picked.querySelector("span")!;
  short.textContent =
    `Beat ${selected + 1}: model ${said}, true ${beat.true}. ` + (said === beat.true ? "Correct." : "✕ Mistake.");
  short.className = verdict.className;
  picked.hidden = false;
}

/** Select a beat. One beat at a time is in the Tab order; arrow keys move it. */
function choose(index: number): void {
  selected = index;
  for (const button of trace.querySelectorAll<HTMLButtonElement>(".beat")) {
    const chosen = Number(button.dataset["beat"]) === index;
    button.tabIndex = chosen ? 0 : -1;
    button.setAttribute("aria-pressed", String(chosen));
  }
  showDetail();
}

function render(): void {
  drawTrace(trace, clip, scores);
  summary.textContent = describeSummary();
  choose(selected);
}

/** Load the chosen clip, run the chosen model and draw. Only the latest choice is drawn. */
async function update(newClip: boolean): Promise<void> {
  const mine = ++request;
  delete main.dataset["ready"];
  const id = select.value;
  summary.textContent = "Running the model…";
  try {
    const next = clips.get(id) ?? (await loadJson<Clip>(`clips/${id}.json`));
    clips.set(id, next);
    const result = await classify(model, next);
    if (mine !== request) return;
    clip = next;
    scores = result;
    if (newClip) {
      // Start on the first mistake, if there is one.
      selected = Math.max(0, clip.beats.findIndex((b, i) => answer(scores[i]!) !== b.true));
    }
    why.textContent = `${clip.chosen_by} Record ${clip.record}, from ${clip.from_seconds} s.`;
    render();
    main.dataset["ready"] = `${id}:${model}`;
  } catch (error) {
    if (mine !== request) return;
    summary.textContent = "The model could not run in this browser. Try reloading the page.";
    trace.replaceChildren();
    detail.replaceChildren();
    picked.hidden = true;
    console.error(error);
  }
}

async function showResults(): Promise<void> {
  const results = await loadJson<Results>("results.json");
  const { m2, m3 } = results.models;
  document.querySelector("#results-note")!.textContent =
    `${m3.beats.toLocaleString("en")} beats from ${m3.patients} patients, averaged over ${m3.seeds} ` +
    `training runs. This page uses one of those runs, so it can differ. Recall is the share of a class ` +
    `that was found; precision is the share of the model's calls that were right. A simpler tree model ` +
    `(LightGBM) scored macro F1 ${results.lightgbm_macro_f1.toFixed(3)} on the same patients.`;

  const table = document.querySelector<HTMLTableElement>("#results")!;
  const row = (cells: string[], tag: "th" | "td" = "td") => {
    const tr = element("tr");
    cells.forEach((text, i) => tr.append(element(i === 0 ? "th" : tag, text)));
    return tr;
  };
  table.append(row(["Class", "Shape only: recall / precision", "With timing: recall / precision"], "th"));
  for (const name of CLASSES) {
    const cell = (m: typeof m2) => `${percent(m.classes[name]!.recall)} / ${percent(m.classes[name]!.precision)}`;
    table.append(row([name, cell(m2), cell(m3)]));
  }
  table.append(row(["Macro F1", m2.macro_f1.toFixed(3), m3.macro_f1.toFixed(3)]));
}

trace.addEventListener("click", (event) => {
  const button = (event.target as Element).closest<HTMLButtonElement>(".beat");
  if (!button) return;
  choose(Number(button.dataset["beat"]));
});

trace.addEventListener("keydown", (event) => {
  const moves: Record<string, number> = {
    ArrowLeft: selected - 1,
    ArrowRight: selected + 1,
    Home: 0,
    End: clip.beats.length - 1,
  };
  const next = moves[event.key];
  if (next === undefined) return;
  event.preventDefault();
  choose(Math.min(Math.max(next, 0), clip.beats.length - 1));
  trace.querySelector<HTMLButtonElement>(`.beat[data-beat="${selected}"]`)?.focus();
});

select.addEventListener("change", () => void update(true));
for (const radio of document.querySelectorAll<HTMLInputElement>('input[name="model"]')) {
  radio.addEventListener("change", () => {
    model = radio.value as ModelName;
    void update(false);
  });
}

let drawnWidth = 0;
new ResizeObserver(() => {
  if (main.dataset["ready"] && trace.clientWidth !== drawnWidth) render();
  drawnWidth = trace.clientWidth;
}).observe(trace);

async function start(): Promise<void> {
  const index = await loadJson<ClipEntry[]>("clips/index.json");
  for (const entry of index) select.append(new Option(entry.title, entry.id));
  // The browser may restore the switch after a reload.
  model = document.querySelector<HTMLInputElement>('input[name="model"]:checked')!.value as ModelName;
  await Promise.all([showResults(), update(true)]);
}

void start().catch((error: unknown) => {
  summary.textContent = "The demo could not load. Try reloading the page.";
  console.error(error);
});
