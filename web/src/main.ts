import "./style.css";
import { CLASSES, MODEL_TITLE, loadJson, type Clip, type ClipEntry, type ModelName } from "./data";
import { showDetail } from "./detail";
import { element } from "./dom";
import { answer, drawPreview, drawTrace, showProgress } from "./draw";
import { classify } from "./model";
import { makePlayer } from "./player";
import { showResults } from "./results";
import { startTheme } from "./theme";

const get = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const main = get("main");
const cards = get("clips");
const why = get("why");
const right = get("right");
const outOf = get("of");
const summary = get("summary");
const compare = get("compare");
const playButton = get<HTMLButtonElement>("play");
const nextButton = get<HTMLButtonElement>("next");
const trace = get("trace");
const picked = get("picked");
const detail = get("detail");

const clips = new Map<string, Promise<Clip>>();
const known = new Map<string, number[][]>(); // scores by "clip:model"
let clip: Clip;
let clipId = "";
let model: ModelName = "m3";
let scores: number[][] = [];
let selected = 0;
let played: number | null = null; // seconds reached while playing, null when all is shown
let request = 0;
let playedRow: HTMLElement | undefined;

const isRight = (i: number, from = scores) => answer(from[i]!) === clip.beats[i]!.true;
const secondsOf = (i: number) => (clip.beats[i]!.at - clip.before) / clip.fs;
const checked = (name: string) => document.querySelector<HTMLInputElement>(`input[name="${name}"]:checked`)!.value;

function loadClip(id: string): Promise<Clip> {
  let found = clips.get(id);
  if (!found) {
    found = loadJson<Clip>(`clips/${id}.json`);
    found.catch(() => clips.delete(id)); // try again next time
    clips.set(id, found);
  }
  return found;
}

function describeSummary(): string {
  const all = clip.beats.map((_, i) => i);
  const found = CLASSES.slice(1)
    .map((name) => {
      const of = all.filter((i) => clip.beats[i]!.true === name);
      return of.length ? ` ${name} beats found: ${of.filter((i) => isRight(i)).length} of ${of.length}.` : "";
    })
    .join("");
  const falseAlarms = all.filter((i) => clip.beats[i]!.true === "N" && !isRight(i)).length;
  const good = all.filter((i) => isRight(i)).length;
  return `${MODEL_TITLE[model]}: ${good} of ${all.length} beats right.${found} Normal beats called something else: ${falseAlarms}.`;
}

/** The big number: beats right, among those the line has reached. */
function showScore(): void {
  const reached = clip.beats.map((_, i) => i).filter((i) => played === null || secondsOf(i) <= played);
  right.textContent = String(reached.filter((i) => isRight(i)).length);
  outOf.textContent = `of ${reached.length} right`;
}

function showComparison(): void {
  const other: ModelName = model === "m3" ? "m2" : "m3";
  const theirs = known.get(`${clipId}:${other}`);
  compare.textContent = theirs
    ? `On the same clip, "${MODEL_TITLE[other]}" gets ${clip.beats.filter((_, i) => isRight(i, theirs)).length} right.`
    : "Switch what the model sees to compare.";
}

/** Select a beat. One beat at a time is in the Tab order; arrow keys move it. */
function choose(index: number): void {
  selected = index;
  for (const button of trace.querySelectorAll<HTMLButtonElement>(".beat")) {
    const chosen = Number(button.dataset["beat"]) === index;
    button.tabIndex = chosen ? 0 : -1;
    button.setAttribute("aria-pressed", String(chosen));
  }
  showDetail(detail, clip, scores[index]!, index, model);

  const short = picked.querySelector("span")!;
  short.textContent =
    `Beat ${index + 1}: model ${answer(scores[index]!)}, true ${clip.beats[index]!.true}. ` +
    (isRight(index) ? "Correct." : "✕ Mistake.");
  short.className = isRight(index) ? "" : "mistake";
  picked.hidden = false;
}

function render(): void {
  drawTrace(trace, clip, scores);
  showProgress(trace, played);
  summary.textContent = describeSummary();
  nextButton.disabled = clip.beats.every((_, i) => isRight(i));
  showScore();
  showComparison();
  choose(selected);
}

function showPlaying(): void {
  playButton.classList.toggle("playing", player.playing);
  playButton.querySelector("span")!.textContent = player.playing ? "Pause" : "Play";
}

/** Leave playback and show the whole clip. */
function stopPlaying(): void {
  player.reset();
  played = null;
  playedRow = undefined;
  main.classList.remove("running");
  showProgress(trace, null);
  showScore();
  showPlaying();
}

const player = makePlayer(
  () => clip.shown_samples / clip.fs,
  () => Number(checked("speed")),
  (seconds) => {
    const before = played ?? -1;
    played = seconds;
    main.classList.add("running");
    const row = showProgress(trace, seconds);
    const reached = clip.beats.findLastIndex((_, i) => secondsOf(i) <= seconds && secondsOf(i) > before);
    if (reached >= 0) {
      choose(reached);
      showScore();
    } else if (before < 0) {
      showScore();
    }
    // Only when the line moves to a new row, so the reader can still scroll away.
    if (row && row !== playedRow) row.scrollIntoView({ block: "nearest" });
    playedRow = row;
  },
  stopPlaying,
);

function reveal(index: number): void {
  if (played !== null) stopPlaying();
  choose(index);
}

/** Load the chosen clip, run the chosen model and draw. Only the latest choice is drawn. */
async function update(id: string): Promise<void> {
  const mine = ++request;
  delete main.dataset["ready"];
  playButton.disabled = true;
  try {
    const next = await loadClip(id);
    const key = `${id}:${model}`;
    if (!known.has(key)) summary.textContent = "Running the model…";
    const result = known.get(key) ?? (await classify(model, next));
    known.set(key, result);
    if (mine !== request) return;
    if (clip) stopPlaying();
    const before = id === clipId ? scores : [];
    clip = next;
    clipId = id;
    scores = result;
    if (!before.length) {
      // Start on the first mistake, if there is one.
      selected = Math.max(0, clip.beats.findIndex((_, i) => !isRight(i)));
    }
    const card = cards.querySelector<HTMLElement>(".clip:has(:checked)")!;
    cards.scrollTo({ left: card.offsetLeft - (cards.clientWidth - card.offsetWidth) / 2 });
    why.textContent = `${clip.chosen_by} Record ${clip.record}, from ${clip.from_seconds} s.`;
    render();
    // Answers that differ from the other model's drop into place.
    before.forEach((old, i) => {
      if (answer(old) !== answer(scores[i]!)) {
        trace.querySelector(`.beat[data-beat="${i}"]`)!.classList.add("changed");
      }
    });
    playButton.disabled = false;
    // The address always leads back to this view.
    history.replaceState(null, "", `?clip=${id}&model=${model}`);
    main.dataset["ready"] = key;
  } catch (error) {
    if (mine !== request) return;
    summary.textContent = "The model could not run in this browser. Try reloading the page.";
    trace.replaceChildren();
    detail.replaceChildren();
    picked.hidden = true;
    console.error(error);
  }
}

function addCard(entry: ClipEntry, chosen: boolean): void {
  const card = element("label", "", "clip");
  const input = element("input");
  Object.assign(input, { type: "radio", name: "clip", value: entry.id, checked: chosen, autocomplete: "off" });
  input.addEventListener("change", () => void update(entry.id));
  const facts = element("small", " ");
  const space = element("div");
  space.style.height = "44px";
  card.append(input, space, element("b", entry.title), facts);
  cards.append(card);
  loadClip(entry.id).then(
    (loaded) => {
      space.append(drawPreview(loaded));
      facts.textContent = `Record ${loaded.record}, ${loaded.beats.length} beats`;
    },
    () => undefined, // choosing the clip reports the problem
  );
}

trace.addEventListener("click", (event) => {
  const button = (event.target as Element).closest<HTMLButtonElement>(".beat");
  if (button) reveal(Number(button.dataset["beat"]));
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
  reveal(Math.min(Math.max(next, 0), clip.beats.length - 1));
  trace.querySelector<HTMLButtonElement>(`.beat[data-beat="${selected}"]`)?.focus();
});

playButton.addEventListener("click", () => {
  if (player.playing) player.pause();
  else player.play();
  showPlaying();
});

nextButton.addEventListener("click", () => {
  const n = clip.beats.length;
  for (let k = 1; k <= n; k++) {
    const i = (selected + k) % n; // round to the start after the last
    if (isRight(i)) continue;
    reveal(i);
    trace.querySelector(`.beat[data-beat="${i}"]`)!.scrollIntoView({ block: "nearest" });
    return;
  }
});

for (const radio of document.querySelectorAll<HTMLInputElement>('input[name="model"]')) {
  radio.addEventListener("change", () => {
    model = radio.value as ModelName;
    void update(checked("clip"));
  });
}

let drawnWidth = 0;
new ResizeObserver(() => {
  if (main.dataset["ready"] && trace.clientWidth !== drawnWidth) render();
  drawnWidth = trace.clientWidth;
}).observe(trace);

async function start(): Promise<void> {
  startTheme(get<HTMLButtonElement>("theme"));
  const asked = new URLSearchParams(location.search);
  if (asked.get("model") === "m2") {
    model = "m2";
    document.querySelector<HTMLInputElement>('input[name="model"][value="m2"]')!.checked = true;
  }
  const index = await loadJson<ClipEntry[]>("clips/index.json");
  const first = (index.find((entry) => entry.id === asked.get("clip")) ?? index[0]!).id;
  for (const entry of index) addCard(entry, entry.id === first);
  await Promise.all([
    showResults(get("results-note"), get<HTMLTableElement>("results"), get("results-f1")),
    update(first),
  ]);
}

void start().catch((error: unknown) => {
  summary.textContent = "The demo could not load. Try reloading the page.";
  console.error(error);
});
