export const CLASSES = ["N", "S", "V", "F"] as const;
export const CLASS_MEANING: Record<string, string> = {
  N: "normal",
  S: "early, from the upper heart",
  V: "early, from the lower heart",
  F: "mix of normal and V",
};

/** For tight spots. */
export const CLASS_SHORT: Record<string, string> = {
  N: "normal",
  S: "early, upper",
  V: "early, lower",
  F: "mix",
};

export type ModelName = "m2" | "m3";
export const MODEL_TITLE: Record<ModelName, string> = {
  m2: "Shape only",
  m3: "With nearby beats and timing",
};

export interface Beat {
  at: number; // position in the clip's signal
  true: string;
  nearby: number[]; // average window of the beats around it
  timing: number[]; // see TIMING
}

/** Columns of Beat.timing used by the page (the model gets all eight). */
export const TIMING = { gapBefore: 0, gapAfter: 1, beforeVsLocal: 2, localGap: 5 } as const;

export interface Clip {
  id: string;
  title: string;
  chosen_by: string;
  record: string;
  from_seconds: number;
  fs: number;
  before: number;
  after: number;
  shown_samples: number;
  signal: number[];
  beats: Beat[];
}

export type ClipEntry = Pick<Clip, "id" | "title" | "chosen_by">;

export interface Results {
  lightgbm_macro_f1: number;
  models: Record<
    ModelName,
    {
      beats: number;
      patients: number;
      seeds: number;
      macro_f1: number;
      classes: Record<string, { recall: number; precision: number }>;
    }
  >;
}

export async function loadJson<T>(path: string): Promise<T> {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`could not load ${path}`);
  return (await response.json()) as T;
}
