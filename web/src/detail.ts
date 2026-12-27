import { CLASSES, CLASS_MEANING, CLASS_SHORT, TIMING, type Clip, type ModelName } from "./data";
import { bar, element, percent } from "./dom";
import { answer, drawShape, drawTiming } from "./draw";

function describeTiming(timing: number[]): string {
  const early = Math.round(100 * (1 - timing[TIMING.beforeVsLocal]!));
  const verdict = Math.abs(early) < 5 ? "about on time" : early > 0 ? `${early}% early` : `${-early}% late`;
  return (
    `It came ${timing[TIMING.gapBefore]!.toFixed(2)} s after the previous beat. Around here the gap ` +
    `averages ${timing[TIMING.localGap]!.toFixed(2)} s, so it was ${verdict}.`
  );
}

function tile(label: string, letter: string, wrong: boolean): HTMLElement {
  const box = element("div", "", wrong ? "wrong" : "");
  box.append(element("span", label), element("strong", letter));
  return box;
}

/** Everything about one beat: the answer, the scores, the shape and the timing. */
export function showDetail(panel: HTMLElement, clip: Clip, scores: number[], index: number, model: ModelName): void {
  const beat = clip.beats[index]!;
  const said = answer(scores);
  const wrong = said !== beat.true;
  const seconds = ((beat.at - clip.before) / clip.fs).toFixed(1);

  const title = element("h2", `Beat ${index + 1} of ${clip.beats.length}, at ${seconds} s`);
  title.id = "detail-title";
  const verdict = element("div", "", "verdict");
  verdict.append(tile("Model says", said, wrong), tile("True class", beat.true, false));
  const outcome = element(
    "p",
    wrong ? `✕ Mistake: ${CLASS_MEANING[beat.true]}, called ${CLASS_MEANING[said]}.` : `Correct: ${CLASS_MEANING[said]}.`,
    wrong ? "outcome mistake" : "outcome",
  );

  const bars = element("div", "", "scores");
  CLASSES.forEach((name, k) => {
    bars.append(
      element("span", `${name} ${CLASS_SHORT[name]}`),
      bar(scores[k]!),
      element("span", percent(scores[k]!), "value"),
    );
  });

  const window = clip.signal.slice(beat.at - clip.before, beat.at + clip.after);
  const t = beat.timing;
  panel.replaceChildren(
    title,
    verdict,
    outcome,
    element("h3", "Class scores"),
    bars,
    element("h3", "Shape"),
    drawShape(window, beat.nearby, clip.fs, clip.before),
    element("p", "Solid: this beat. Dashed: average of nearby beats.", "note"),
    element("h3", "Timing"),
    drawTiming(t[TIMING.gapBefore]!, t[TIMING.gapAfter]!, t[TIMING.localGap]!),
    element("p", describeTiming(t), "note"),
  );
  if (model === "m2") {
    panel.append(element("p", "The shape-only model is not given the nearby average or the timing.", "note"));
  }
}
