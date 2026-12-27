import { CLASSES, type Clip } from "./data";
import { element, svg } from "./dom";

const TRACE_HEIGHT = 96;
const BUTTON_WIDTH = 24;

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
  button.append(element("span", said, "said"), element("span", beat.true, "truth"), element("span", wrong ? "✕" : "", "cross"));
  return button;
}

function secondsPerRow(width: number): number {
  return Math.max(2, Math.floor(width / (width < 600 ? 85 : 110)));
}

/** The clip as rows, like a printed rhythm strip, with a button under every beat. */
export function drawTrace(container: HTMLElement, clip: Clip, scores: number[][]): void {
  const width = container.clientWidth;
  const seconds = clip.shown_samples / clip.fs;
  const perRow = secondsPerRow(width);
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

    const marks = element("div", "", "marks");
    clip.beats.forEach((beat, i) => {
      const at = beat.at - clip.before;
      if (at < first || at >= last) return;
      const left = Math.min(Math.max(x(at - first) - BUTTON_WIDTH / 2, 0), width - BUTTON_WIDTH);
      marks.append(beatButton(clip, scores, i, left));
    });

    const ahead = element("div", "", "ahead");
    const head = element("div", "", "head");
    ahead.hidden = head.hidden = true;
    const block = element("div", "", "row");
    block.append(picture, marks, ahead, head);
    container.append(block);
  }
}

/** Fade everything after `seconds` and put the line there. null shows the whole clip.
 *  Returns the row the line is in. */
export function showProgress(container: HTMLElement, seconds: number | null): HTMLElement | undefined {
  const width = container.clientWidth;
  const perRow = secondsPerRow(width);
  let current: HTMLElement | undefined;
  container.querySelectorAll<HTMLElement>(".row").forEach((row, i) => {
    const ahead = row.querySelector<HTMLElement>(".ahead")!;
    const head = row.querySelector<HTMLElement>(".head")!;
    const inRow = seconds === null ? perRow : seconds - i * perRow;
    ahead.hidden = inRow >= perRow;
    head.hidden = inRow < 0 || inRow >= perRow;
    const x = `${(Math.max(inRow, 0) / perRow) * width}px`;
    ahead.style.left = x;
    head.style.left = x;
    if (!head.hidden) current = row;
  });
  return current;
}

/** The first seconds of a clip, for its card. */
export function drawPreview(clip: Clip): SVGElement {
  const values = clip.signal.slice(clip.before, clip.before + 5 * clip.fs);
  const low = Math.min(...values);
  const high = Math.max(...values);
  const picture = svg("svg", { viewBox: "0 0 200 44", preserveAspectRatio: "none", "aria-hidden": "true" });
  const line = path(values, (i) => (i / (values.length - 1)) * 200, (v) => 3 + ((high - v) / (high - low)) * 38);
  picture.append(svg("path", { d: line, class: "trace", "vector-effect": "non-scaling-stroke" }));
  return picture;
}

/** Three beats on a line, with a dashed mark where this one would be if it kept the usual gap. */
export function drawTiming(gapBefore: number, gapAfter: number, usual: number): SVGElement {
  const total = Math.max(gapBefore + gapAfter, usual * 1.1);
  const x = (seconds: number) => 8 + (seconds / total) * 304;
  const picture = svg("svg", { viewBox: "0 0 320 76", class: "timing", "aria-hidden": "true" });
  const mark = (at: number, className: string) => svg("path", { d: `M${x(at)} 22V54`, class: className });
  const [from, to] = [Math.min(gapBefore, usual), Math.max(gapBefore, usual)];
  picture.append(
    svg("path", { d: "M8 38H312", class: "axis" }),
    svg("rect", { x: x(from), y: 28, width: x(to) - x(from), height: 20, class: "off" }),
    mark(0, "tick"),
    mark(gapBefore + gapAfter, "tick"),
    mark(usual, "usual"),
    mark(gapBefore, "this"),
    svg("text", { x: 4, y: 14 }, "previous"),
    svg("text", { x: x(usual), y: 14, "text-anchor": "middle" }, "expected"),
    svg("text", { x: x(gapBefore), y: 70, "text-anchor": "middle" }, "this beat"),
    svg("text", { x: x(gapBefore + gapAfter) + 4, y: 70, "text-anchor": "end" }, "next"),
  );
  return picture;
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
