import * as ort from "onnxruntime-web/wasm";
// The runtime is two files, a loader and the compiled code. The package does not export them by
// name, so they are imported by path. ?url makes Vite copy each into the build.
import loaderUrl from "../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.mjs?url";
import wasmUrl from "../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm?url";
import { CLASSES, type Clip, type ModelName } from "./data";

// GitHub Pages cannot send the headers that threads need.
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = {
  mjs: new URL(loaderUrl, import.meta.url).href,
  wasm: new URL(wasmUrl, import.meta.url).href,
};

const sessions = new Map<ModelName, Promise<ort.InferenceSession>>();

/** Each model is downloaded the first time it is asked for. */
function session(name: ModelName): Promise<ort.InferenceSession> {
  let found = sessions.get(name);
  if (!found) {
    const url = new URL(`models/${name}.onnx`, document.baseURI).href;
    found = ort.InferenceSession.create(url, { executionProviders: ["wasm"] });
    found.catch(() => sessions.delete(name)); // try again next time
    sessions.set(name, found);
  }
  return found;
}

/** The probability of each class, for every beat in the clip. */
export async function classify(name: ModelName, clip: Clip): Promise<number[][]> {
  const model = await session(name);
  const width = clip.before + clip.after;
  const n = clip.beats.length;
  const beat = new Float32Array(n * width);
  const nearby = new Float32Array(n * width);
  const timing = new Float32Array(n * 8);
  clip.beats.forEach((b, i) => {
    beat.set(clip.signal.slice(b.at - clip.before, b.at + clip.after), i * width);
    nearby.set(b.nearby, i * width);
    timing.set(b.timing, i * 8);
  });

  const inputs: Record<string, ort.Tensor> = {
    beat: new ort.Tensor("float32", beat, [n, width]),
    nearby: new ort.Tensor("float32", nearby, [n, width]),
    timing: new ort.Tensor("float32", timing, [n, 8]),
  };
  const feeds = Object.fromEntries(model.inputNames.map((key) => [key, inputs[key]!]));
  const output = await model.run(feeds);
  const flat = output["probabilities"]!.data as Float32Array;
  return clip.beats.map((_, i) => Array.from(flat.slice(i * CLASSES.length, (i + 1) * CLASSES.length)));
}
