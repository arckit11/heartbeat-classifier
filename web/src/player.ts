export interface Player {
  readonly playing: boolean;
  /** Start, or carry on from where it was paused. */
  play(): void;
  pause(): void;
  /** Stop and go back to the start. */
  reset(): void;
}

/** A clock that runs from 0 to `length` seconds of ECG, at a speed that can change on the way. */
export function makePlayer(
  length: () => number,
  speed: () => number,
  onTime: (seconds: number) => void,
  onEnd: () => void,
): Player {
  let playing = false;
  let at = 0;
  let last = 0;
  let frame = 0;

  function step(now: number): void {
    // A hidden tab stops the frames; the cap keeps the line from leaping when it returns.
    at += Math.min((now - last) / 1000, 0.1) * speed();
    last = now;
    if (at >= length()) {
      reset();
      onEnd();
      return;
    }
    onTime(at);
    frame = requestAnimationFrame(step);
  }

  function pause(): void {
    playing = false;
    cancelAnimationFrame(frame);
  }

  function reset(): void {
    pause();
    at = 0;
  }

  return {
    get playing() {
      return playing;
    },
    play() {
      if (playing) return;
      playing = true;
      last = performance.now();
      frame = requestAnimationFrame(step);
    },
    pause,
    reset,
  };
}
