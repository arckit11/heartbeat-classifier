import { CLASSES, type Clip } from "./data";

const SVG = "http://www.w3.org/2000/svg";
const TRACE_HEIGHT = 96;
const BUTTON_WIDTH = 24;

export function svg(tag: string, attributes: Record<string, string | number>): SVGElement {
  const node = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, String(value));
  return node;
}

export function answer(scores: number[]): string {
  return CLASSES[scores.indexOf(Math.max(...scores))]!;
}

/** Light ECG paper: a line every 0.04 s, a darker one every 0.2 s. */
function paper(id: string, pxPerSecond: number): SVGElement {
  const small = pxPerSecond * 0.04;
  const defs = svg("defs", {});
  const big = svg("pattern", { id, width: small * 5, height: small * 5, patternUnits: "userSpaceOnUse" });
  for (let k = 1; k < 5; k++) {
    big.append(svg("path", { d: `M${k * small} 0V${small * 5}M0 ${k * small}H${small * 5}`, class: "grid-small" }));
  }
  big.append(svg("path", { d: `M0 0V${small * 5}M0 0H${small * 5}`, class: "grid-big" }));
  defs.append(big);
  return defs;
}

function path(values: number[], x: (i: number) => number, y: (v: number) => number): string {
  return values.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join("");
}

function beatButton(clip: Clip, scores: number[][], i: number, left: number): HTMLButtonElement {
  const beat = clip.beats[i]!;
  const said = answer(scores[i]!);
  const wrong = said !== beat.true;
  const seconds = ((beat.at - clip.before) / clip.fs).toFixed(1);
  const button = document.createElement("button");
  button.type = "button";
  button.className = wrong ? "beat wrong" : "beat";
  button.style.left = `${left}px`;
  button.dataset["beat"] = String(i);
  button.dataset["scores"] = JSON.stringify(scores[i]);
  button.setAttribute(
    "aria-label",
    `Beat ${i + 1} at ${seconds} seconds. Model: ${said}. True class: ${beat.true}.${wrong ? " Mistake." : ""}`,
  );
  for (const [kind, text] of [["said", said], ["truth", beat.true], ["cross", wrong ? "✕" : ""]] as const) {
    const span = document.createElement("span");
    span.className = kind;
    span.textContent = text;
    button.append(span);
  }
  return button;
}

/** The clip as rows, like a printed rhythm strip, with a button under every beat. */
export function drawTrace(container: HTMLElement, clip: Clip, scores: number[][]): void {
  const width = container.clientWidth;
  const seconds = clip.shown_samples / clip.fs;
  const perRow = Math.max(2, Math.floor(width / (width < 600 ? 85 : 110)));
  const pxPerSecond = width / perRow;
  const shown = clip.signal.slice(clip.before, clip.before + clip.shown_samples);
  const low = Math.min(-1, ...shown);
  const high = Math.max(1.3, ...shown);
  const y = (v: number) => 4 + ((high - v) / (high - low)) * (TRACE_HEIGHT - 8);

  container.replaceChildren();
  for (let row = 0; row * perRow < seconds; row++) {
    const first = Math.round(row * perRow * clip.fs);
    const last = Math.min(Math.round((row + 1) * perRow * clip.fs), clip.shown_samples);
    const length = ((last - first) / clip.fs) * pxPerSecond;
    const x = (i: number) => (i / clip.fs) * pxPerSecond;

    const picture = svg("svg", { width, height: TRACE_HEIGHT, "aria-hidden": "true" });
    picture.append(paper(`paper${row}`, pxPerSecond));
    picture.append(svg("rect", { width: length, height: TRACE_HEIGHT, fill: `url(#paper${row})`, class: "paper" }));
    picture.append(svg("path", { d: path(shown.slice(first, last + 1), x, y), class: "trace" }));

    const marks = document.createElement("div");
    marks.className = "marks";
    clip.beats.forEach((beat, i) => {
      const at = beat.at - clip.before;
      if (at < first || at >= last) return;
      const left = Math.min(Math.max(x(at - first) - BUTTON_WIDTH / 2, 0), width - BUTTON_WIDTH);
      marks.append(beatButton(clip, scores, i, left));
    });

    const block = document.createElement("div");
    block.className = "row";
    block.append(picture, marks);
    container.append(block);
  }
}

/** One beat against the average of the beats around it. */
export function drawShape(beat: number[], nearby: number[], fs: number, before: number): SVGElement {
  const width = 320;
  const height = 150;
  const low = Math.min(-0.5, ...beat, ...nearby);
  const high = Math.max(1, ...beat, ...nearby);
  const x = (i: number) => (i / (beat.length - 1)) * width;
  const y = (v: number) => 4 + ((high - v) / (high - low)) * (height - 8);
  const picture = svg("svg", {
    viewBox: `0 0 ${width} ${height}`,
    class: "shape",
    role: "img",
    "aria-label": "This beat as a solid line and the average of nearby beats as a dashed line.",
  });
  const centre = x(before);
  picture.append(paper("paper-shape", (width / beat.length) * fs));
  picture.append(svg("rect", { width, height, fill: "url(#paper-shape)", class: "paper" }));
  picture.append(svg("path", { d: `M${centre} 0V${height}`, class: "centre" }));
  picture.append(svg("path", { d: path(nearby, x, y), class: "average" }));
  picture.append(svg("path", { d: path(beat, x, y), class: "trace" }));
  return picture;
}
